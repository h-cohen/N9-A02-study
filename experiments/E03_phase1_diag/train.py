"""E03_phase1_diag — phase-1 training entrypoint.

Usage:
    uv run --env-file .env python experiments/E03_phase1_diag/train.py \
        --stream {audio,vision} --variant {A,B} --seed S [--smoke]

Trains one phase-1 model (Variant A CoW / Variant B frozen) on base classes,
selects the best dev-mAP epoch, and writes checkpoints to
``$N9_CKPT/E03/<run_id>/`` plus ``config.json`` / ``metrics.json`` / ``log.txt``
under ``experiments/E03_phase1_diag/runs/<run_id>/``.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import fcntl
import json
import os
import subprocess
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TIMM_FUSED_ATTN", "0")

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False   # fp32 means fp32 (review R1 item i)
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(16)

from cow.backbones import wrap_backbone  # noqa: E402
from cow.loaders import load_beats, load_vit  # noqa: E402
from cow.train import data as td  # noqa: E402
from cow.train import cache as tc  # noqa: E402
from cow.train.trainer import train  # noqa: E402
from cow.train.model import save_checkpoint, checkpoint_variant  # noqa: E402

EXP_ID = "E03_phase1_diag"
N_TOKENS_AUDIO = 496   # 10 s @ 16 kHz
N_TOKENS_VISION = 196  # 14 x 14 patches
EXP_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.dirname(EXP_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stream", choices=["audio", "vision"], required=True)
    p.add_argument("--variant", choices=["A", "B"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--n-train", type=int, default=None)
    p.add_argument("--n-dev", type=int, default=None)
    p.add_argument("--target-seconds", type=float, default=None)
    p.add_argument("--no-amp", action="store_true",
                   help="disable bf16 autocast (fp32 training)")
    p.add_argument("--workers", type=int, default=8,
                   help="DataLoader workers for the input cache")
    p.add_argument("--no-cache", action="store_true",
                   help="ignore the preprocessed input caches")
    return p.parse_args()


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _load_backbone(stream, device):
    # Always construct on CPU: ``Phase1CowModel`` initialises the register from
    # the backbone's own tensors, which requires matching devices.  The trainer
    # moves the backbone to ``device`` after building the model.
    if stream == "audio":
        model, _, _ = load_beats("cpu")
    else:
        model, _ = load_vit("cpu")
    return wrap_backbone(model)


def main():
    args = parse_args()
    streams = td.read_streams(EXP_ROOT)

    if args.stream == "audio":
        num_classes = len(td.audio_base_classes(streams))
        default_epochs, default_bs, default_tgt = 30, 32, 10.0
    else:
        num_classes = len(td.vision_base_classes(streams))
        default_epochs, default_bs, default_tgt = 20, 32, None

    smoke = args.smoke
    epochs = args.epochs if args.epochs is not None else (1 if smoke else default_epochs)
    batch_size = args.batch_size if args.batch_size is not None else default_bs
    target_seconds = args.target_seconds if args.target_seconds is not None else default_tgt

    tag = f"{args.stream}{args.variant}_s{args.seed}" + ("_smoke" if smoke else "")
    run_id = f"{EXP_ID}_{_dt.datetime.now():%Y%m%d-%H%M}_{tag}"
    run_dir = os.path.join(EXP_DIR, "runs", run_id)
    os.makedirs(run_dir, exist_ok=True)
    ckpt_dir = os.path.join(os.environ["N9_CKPT"], "E03", run_id)
    os.makedirs(ckpt_dir, exist_ok=True)

    cfg = {
        "run_id": run_id, "exp_id": EXP_ID, "stream": args.stream,
        "variant": args.variant, "seed": args.seed, "smoke": smoke,
        "epochs": epochs, "batch_size": batch_size,
        "target_seconds": target_seconds, "num_classes": num_classes,
        "rank": 16, "lr_lora": 1e-4, "lr_head": 1e-3, "weight_decay": 1e-2,
        "amp": not args.no_amp, "forward": "plain (backbone + M_1 + r_1 + head)",
        "device": args.device, "git_commit": _git_commit(),
        "started_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "resampler": ("torchaudio.functional.resample (cow.data.audio.resample); "
                      "16 kHz mono cache at $N9_DATA/derived/E03/audio16k")
        if args.stream == "audio" else None,
    }
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(run_dir, "pid"), "w") as f:
        f.write(str(os.getpid()) + "\n")

    log_path = os.path.join(run_dir, "log.txt")
    log_fh = open(log_path, "w")
    _stdout, _stderr = sys.stdout, sys.stderr

    class _Tee:
        def __init__(self, *ss):
            self.ss = ss

        def write(self, s):
            for st in self.ss:
                st.write(s)

        def flush(self):
            for st in self.ss:
                st.flush()

    sys.stdout = _Tee(_stdout, log_fh)
    sys.stderr = _Tee(_stderr, log_fh)

    status = "ok"
    t0 = time.time()
    try:
        device = args.device
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        bb = _load_backbone(args.stream, device)

        # n_tokens depends on the actual front end (audio) or is fixed (vision).
        probe = torch.zeros(1, int(target_seconds * 16000)) if args.stream == "audio" \
            else torch.zeros(1, 3, 224, 224)
        with torch.no_grad():
            h0, _, _ = bb.front_end(probe)
        n_tokens = h0.shape[1]
        expected = {"audio": N_TOKENS_AUDIO, "vision": N_TOKENS_VISION}[args.stream]
        assert n_tokens == expected, (
            f"front end returns {n_tokens} tokens, expected {expected} "
            f"(no silent truncation in versioned.py)")

        # Data.
        if args.stream == "audio":
            fsd_root = os.path.join(os.environ["N9_DATA"], "fsd50k")
            data_root = os.environ["N9_DATA"]
            train_items = td.audio_phase1_items(streams, "train")
            dev_items = td.audio_phase1_items(streams, "dev", fsd_root=fsd_root)
            rng = np.random.default_rng(args.seed)
            if args.n_train:
                train_items = train_items[:args.n_train]
            if args.n_dev:
                dev_items = dev_items[:args.n_dev]
            if smoke:
                train_items = train_items[:256]
                dev_items = dev_items[:64]

            def load_input(fname):
                return td.load_audio_target(fname, fsd_root, data_root,
                                            target_seconds=target_seconds,
                                            crop="random", rng=rng)

            def load_dev_input(fname):
                return td.load_audio_target(fname, fsd_root, data_root,
                                            target_seconds=target_seconds,
                                            crop="center")
        else:
            coco_root = os.path.join(os.environ["N9_DATA"], "coco")
            img2cats, file_names = td.load_coco_base_labels(coco_root, streams)
            train_items = td.vision_phase1_items(streams, "train", coco_root,
                                                 img2cats, file_names)
            dev_items = td.vision_phase1_items(streams, "dev", coco_root,
                                               img2cats, file_names)
            if args.n_train:
                train_items = train_items[:args.n_train]
            if args.n_dev:
                dev_items = dev_items[:args.n_dev]
            if smoke:
                train_items = train_items[:256]
                dev_items = dev_items[:64]

            def load_input(iid):
                return td.load_vision_tensor(iid, coco_root, file_names[iid])

        source = dev_source = None
        if not args.no_cache and not smoke:
            try:
                if args.stream == "vision":
                    source = tc.VisionSource(
                        os.environ["N9_DATA"], "train", train_items, file_names,
                        num_classes, batch_size, workers=args.workers,
                        device=device)
                    dev_source = tc.VisionSource(
                        os.environ["N9_DATA"], "dev", dev_items, file_names,
                        num_classes, batch_size, workers=args.workers,
                        device=device)
                else:
                    source = tc.AudioSource(
                        os.environ["N9_DATA"], "train", train_items, num_classes,
                        batch_size, target_seconds, workers=args.workers,
                        device=device)
                    dev_source = tc.AudioSource(
                        os.environ["N9_DATA"], "dev", dev_items, num_classes,
                        batch_size, target_seconds, workers=args.workers,
                        device=device)
            except (FileNotFoundError, AssertionError) as e:
                print(f"[cache] not used ({type(e).__name__}: {e}); "
                      f"falling back to synchronous loading", flush=True)
                source = dev_source = None
        # Fail loudly if the dev evaluation would not cover the dev list.
        n_dev_cfg = len(dev_items)
        assert len(dev_items) == n_dev_cfg
        if dev_source is not None:
            assert len(dev_source) == n_dev_cfg, (
                f"dev source has {len(dev_source)} items, config n_dev={n_dev_cfg}")
            assert dev_source.dev_ids() == [k for k, _ in dev_items], (
                "dev source item order/ids differ from the dev item list")
        print(f"[dev-check] n_dev={n_dev_cfg} source="
              f"{'cache:' + dev_source.kind if dev_source else 'synchronous'} "
              f"ids_match={dev_source is None or len(set(dev_source.dev_ids())) == n_dev_cfg}",
              flush=True)

        cfg.update({"n_train": len(train_items), "n_dev": len(dev_items),
                    "dev_negative_clips": int(sum(1 for _, v in dev_items
                                                  if not np.any(v))),
                    "input_source": (source.kind + "_cache" if source else
                                     "synchronous"),
                    "dev_source": (dev_source.kind + "_cache" if dev_source
                                   else "synchronous"),
                    "dataloader_workers": args.workers, "dev_size": len(dev_items)})
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2)
        run_cfg = dict(cfg)
        run_cfg.update({
            "bb": bb, "device": device, "stream": args.stream,
            "variant": args.variant, "seed": args.seed,
            "train_items": train_items, "dev_items": dev_items,
            "load_input": load_input, "num_classes": num_classes,
            "n_tokens": n_tokens, "epochs": epochs, "batch_size": batch_size,
            "rank": 16, "lr_lora": 1e-4, "lr_head": 1e-3, "weight_decay": 1e-2,
            "smoke": smoke, "amp": not args.no_amp, "source": source,
            "dev_source": dev_source, "run_id": run_id,
        })
        if args.stream == "audio":
            run_cfg["load_dev_input"] = load_dev_input

        print(f"[{time.time()-t0:6.1f}s] {args.stream}/{args.variant} seed={args.seed} "
              f"n_train={len(train_items)} n_dev={len(dev_items)} n_tokens={n_tokens}")
        result = train(run_cfg)
        model = result["model"]
        model.load_state_dict(result["best_state"])
        save_checkpoint(model, os.path.join(ckpt_dir, "best.pt"), cfg)
        model.load_state_dict(result["last_state"])
        save_checkpoint(model, os.path.join(ckpt_dir, "last.pt"), cfg)

        metrics = {
            "dev_map_per_epoch": result["dev_map_per_epoch"],
            "train_loss_per_epoch": result["train_loss_per_epoch"],
            "best_dev_map": result["best_dev_map"],
            "best_epoch": result["best_epoch"],
            "wall_per_epoch_s": result["wall_per_epoch_s"],
            "peak_memory_bytes": result["peak_memory_bytes"],
            "train_loss_last": result["train_loss_last"],
            "precision": result["precision"],
            "n_train": len(train_items), "n_dev": len(dev_items),
            "n_tokens": n_tokens,
            "variant": checkpoint_variant(model),
            "best_ckpt": os.path.join(ckpt_dir, "best.pt"),
            "last_ckpt": os.path.join(ckpt_dir, "last.pt"),
        }
        with open(os.path.join(run_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)

        duration = time.time() - t0
        _append_results(run_id, status, cfg, metrics, duration, args.seed)
        print(json.dumps({"run_id": run_id, "status": status,
                          "best_dev_map": metrics["best_dev_map"],
                          "duration_sec": round(duration, 1)}, indent=2))
        return
    except Exception as e:  # noqa: BLE001
        duration = time.time() - t0
        status = "failed"
        print(f"\nRUN FAILED: {type(e).__name__}: {e}")
        try:
            _append_results(run_id, status, cfg, {}, duration, args.seed,
                            notes=f"failed: {type(e).__name__}: {e}")
        except Exception as e2:  # noqa: BLE001
            print(f"results.jsonl append failed: {e2}")
        sys.exit(1)
    finally:
        sys.stdout, sys.stderr = _stdout, _stderr
        log_fh.close()


def _append_results(run_id, status, cfg, metrics, duration, seed, notes=""):
    record = {
        "run_id": run_id, "exp_id": EXP_ID,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "git_commit": cfg.get("git_commit"), "status": status,
        "params": {"stream": cfg["stream"], "variant": cfg["variant"],
                   "seed": seed, "smoke": cfg.get("smoke")},
        "metrics": metrics, "seeds": [seed],
        "hardware": cfg.get("device"),
        "duration_sec": round(duration, 1),
        "notes": notes,
    }
    line = json.dumps(record) + "\n"
    path = os.path.join(REPO_ROOT, "experiments", "results.jsonl")
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(line)
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


if __name__ == "__main__":
    main()
