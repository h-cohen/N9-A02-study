"""G2_headroom — phase-2 trainer entrypoint (v2.5 Stage A/B, arms B0-B8).

Usage (foreground / smoke):
    uv run --env-file .env python experiments/G2_headroom/run.py \
        --arm B6 --stream vision [--smoke] [--device cpu|cuda]

B5 is the independent sparse-replacement representation; at phase 2 it equals
B6 fixed-latest, so this entrypoint only runs the numerical equivalence check
for B5 and never trains it twice.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import fcntl
import hashlib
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
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(16)

from cow.arms import registry as REG  # noqa: E402
from cow.arms.phase2_model import (  # noqa: E402
    b5_forward, init_adapter, phase2_forward, precompute_phase1_weights,
)
from cow.backbones import wrap_backbone  # noqa: E402
from cow.loaders import load_beats, load_vit  # noqa: E402
from cow.train import cache as tc  # noqa: E402
from cow.train import data as td  # noqa: E402
from cow.train import phase2 as P2  # noqa: E402
from cow.train import phase2_data as p2d  # noqa: E402
from cow.train.model import load_checkpoint  # noqa: E402

EXP_ID = "G2_headroom"
EXP_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.dirname(EXP_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=REG.ARM_IDS, required=True)
    p.add_argument("--stream", choices=["audio", "vision"], required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--n-train", type=int, default=None)
    p.add_argument("--n-dev", type=int, default=None)
    p.add_argument("--selection-F", type=int, default=None)
    p.add_argument("--train-budget-schedule", default=None,
                   help="comma-separated fork budgets for random-action training "
                        "(default: registry stream budgets)")
    p.add_argument("--fixed-F", type=int, default=None,
                   help="fixed fork budget for B6/B4 training; also sets "
                        "selection F (e.g. 16 or 8)")
    p.add_argument("--phase1-ckpt", default=None)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--select-window", choices=["all", "main_only"], default="all",
                   help="epoch-selection window applied symmetrically to every arm; "
                        "all = every epoch (default), main_only = exclude warm-up epochs")
    p.add_argument("--history-subset", type=int, default=None)
    p.add_argument("--max-train-batches", type=int, default=None)
    p.add_argument("--max-dev-batches", type=int, default=None)
    p.add_argument("--policy-target-frac", type=float, default=None)
    p.add_argument("--policy-exact-inputs", type=int, default=None)
    p.add_argument("--policy-exact-patches", type=int, default=None)
    p.add_argument("--policy-epochs", type=int, default=None)
    p.add_argument("--tag", default=None)
    return p.parse_args()


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_backbone(stream):
    if stream == "audio":
        model, _, _ = load_beats("cpu")
    else:
        model, _ = load_vit("cpu")
    return wrap_backbone(model)


def _append_results(run_id, status, cfg, metrics, duration, notes=""):
    record = {
        "run_id": run_id, "exp_id": EXP_ID,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "git_commit": cfg.get("git_commit"), "status": status,
        "params": {k: cfg.get(k) for k in (
            "arm", "stream", "seed", "smoke", "epochs", "batch_size",
            "n_train", "n_dev", "selection_F", "budgets", "fixed_F",
            "eval_F", "phase1_ckpt",
            "max_train_batches", "max_dev_batches", "device",
            "select_window")},
        "metrics": metrics, "seeds": [cfg.get("seed", 0)],
        "hardware": cfg.get("device"),
        "duration_sec": round(duration, 1),
        "notes": notes,
    }
    path = os.path.join(REPO_ROOT, "experiments", "results.jsonl")
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(json.dumps(record) + "\n")
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _build_items(args, streams):
    """Build phase-2 train/dev items (and aligned old-label dev items)."""
    data_root = os.environ["N9_DATA"]
    n_dev_limit = args.n_dev
    if args.stream == "vision":
        coco_root = os.path.join(data_root, "coco")
        img2new, img2base, file_names = p2d.load_coco_labels(coco_root, streams, 1)
        train_items = p2d.vision_phase2_items(streams, "train", coco_root,
                                              img2new, file_names, 1)
        dev_all = p2d.vision_phase2_items(streams, "dev", coco_root,
                                          img2new, file_names, 1)
        base_names = td.vision_base_classes(streams)
        old_all = {}
        for iid in streams["vision"]["splits"]["dev"]:
            old_all[iid] = td._label_vec(base_names, img2base.get(iid, set()))
        if args.smoke:
            train_items = train_items[:min(16, len(train_items))]
            dev_all = dev_all[:min(16, len(dev_all))]
        if args.n_train:
            train_items = train_items[:args.n_train]
        if n_dev_limit:
            dev_all = dev_all[:n_dev_limit]
        dev_items = dev_all
        old_dev = [(k, old_all[k]) for k, _ in dev_items]
        rng = np.random.default_rng(args.seed if args.seed is not None else 0)

        def load_input(iid):
            return td.load_vision_tensor(iid, coco_root, file_names[iid])

        def load_dev_input(iid):
            return td.load_vision_tensor(iid, coco_root, file_names[iid])
        return (train_items, dev_items, old_dev, load_input, load_dev_input,
                file_names, coco_root, None)
    fsd_root = os.path.join(data_root, "fsd50k")
    train_items = p2d.audio_phase2_items(streams, "train")
    dev_all = p2d.audio_phase2_items(streams, "dev", fsd_root=fsd_root)
    old_map = {}
    base_names = td.audio_base_classes(streams)
    for fname, row in td._read_dev_gt(fsd_root).items():
        if row["split"] == "val":
            old_map[fname] = td._label_vec(base_names, row["labels"] & set(base_names))
    if args.smoke:
        train_items = train_items[:min(16, len(train_items))]
        dev_all = dev_all[:min(16, len(dev_all))]
    if args.n_train:
        train_items = train_items[:args.n_train]
    if n_dev_limit:
        dev_all = dev_all[:n_dev_limit]
    dev_items = dev_all
    old_dev = [(k, old_map[k]) for k, _ in dev_items]
    rng = np.random.default_rng(args.seed if args.seed is not None else 0)
    tgt = 10.0

    def load_input(fname):
        return td.load_audio_target(fname, fsd_root, data_root,
                                    target_seconds=tgt, crop="random", rng=rng)

    def load_dev_input(fname):
        return td.load_audio_target(fname, fsd_root, data_root,
                                    target_seconds=tgt, crop="center")
    return (train_items, dev_items, old_dev, load_input, load_dev_input,
            None, None, fsd_root)


def _build_sources(args, stream, train_items, dev_items, num_classes,
                   batch_size, device, workers, file_names, coco_root,
                   fsd_root):
    if args.smoke or args.no_cache:
        return None, None
    data_root = os.environ["N9_DATA"]
    try:
        if stream == "vision":
            keys = [k for k, _ in train_items]
            mm_path, idx_path = tc.vision_cache_paths(data_root, "p2_train")
            need_build = True
            if os.path.exists(mm_path) and os.path.exists(idx_path):
                with open(idx_path) as f:
                    idx = json.load(f)
                need_build = idx.get("keys") != [int(k) for k in keys]
            if need_build:
                print(f"[cache] building vision_p2_train ({len(keys)} items)", flush=True)
                tc.build_vision_cache(data_root, "p2_train", keys, file_names,
                                      coco_root, workers=16)
            source = tc.VisionSource(data_root, "p2_train", train_items,
                                     file_names, num_classes, batch_size,
                                     workers=workers, device=device)
            # dev cache exists for the full dev list; only use it when untruncated
            dev_source = None
            if args.n_dev is None:
                dev_source = tc.VisionSource(data_root, "dev", dev_items,
                                             file_names, num_classes,
                                             batch_size, workers=workers,
                                             device=device)
            return source, dev_source
        # audio
        fnames = [k for k, _ in train_items]
        dev_fnames = [k for k, _ in dev_items]
        tc.ensure_audio_cache(fnames, fsd_root, data_root, workers=16)
        if args.n_dev is None:
            tc.ensure_audio_cache(dev_fnames, fsd_root, data_root, workers=16)
        source = tc.AudioSource(data_root, "train", train_items, num_classes,
                                batch_size, 10.0, workers=workers, device=device)
        dev_source = None
        if args.n_dev is None:
            dev_source = tc.AudioSource(data_root, "dev", dev_items,
                                        num_classes, batch_size, 10.0,
                                        workers=workers, device=device)
        return source, dev_source
    except (FileNotFoundError, AssertionError) as e:
        print(f"[cache] not used ({type(e).__name__}: {e}); "
              f"synchronous loading", flush=True)
        return None, None


class _Tee:
    def __init__(self, *ss):
        self.ss = ss

    def write(self, s):
        for st in self.ss:
            st.write(s)

    def flush(self):
        for st in self.ss:
            st.flush()


def main():
    args = parse_args()
    streams = td.read_streams(EXP_ROOT)
    base_cfg = REG.stream_config(args.stream, args.arm)
    smoke = bool(args.smoke)
    seed = args.seed if args.seed is not None else int(base_cfg["seed"])
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    amp = (not args.no_amp) and device == "cuda"

    tag = args.tag or f"{args.stream}{args.arm}_s{seed}" + ("_smoke" if smoke else "")
    run_id = f"{EXP_ID}_{_dt.datetime.now():%Y%m%d-%H%M}_{tag}"
    run_dir = os.path.join(EXP_DIR, "runs", run_id)
    os.makedirs(run_dir, exist_ok=True)
    ckpt_dir = os.path.join(os.environ["N9_CKPT"], "G2", run_id)
    os.makedirs(ckpt_dir, exist_ok=True)

    ckpt = args.phase1_ckpt or base_cfg["phase1_ckpt"]
    cfg_record = {
        "run_id": run_id, "exp_id": EXP_ID, "arm": args.arm,
        "stream": args.stream, "seed": seed, "smoke": smoke,
        "device": device, "phase1_ckpt": ckpt,
        "fixed_F": args.fixed_F,
        "train_budget_schedule": args.train_budget_schedule,
        "git_commit": _git_commit(),
        "started_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg_record, f, indent=2)
    with open(os.path.join(run_dir, "pid"), "w") as f:
        f.write(str(os.getpid()) + "\n")

    log_path = os.path.join(run_dir, "log.txt")
    log_fh = open(log_path, "w")
    _stdout, _stderr = sys.stdout, sys.stderr
    sys.stdout = _Tee(_stdout, log_fh)
    sys.stderr = _Tee(_stderr, log_fh)

    status = "ok"
    t0 = time.time()
    try:
        (train_items, dev_items, old_dev, load_input, load_dev_input,
         file_names, coco_root, fsd_root) = _build_items(args, streams)
        num_new = len(p2d.vision_new_classes(streams) if args.stream == "vision"
                      else p2d.audio_new_classes(streams))
        assert num_new == int(base_cfg["n_new_classes"]), (num_new, base_cfg["n_new_classes"])
        epochs = args.epochs if args.epochs is not None else int(base_cfg["epochs"])
        batch_size = args.batch_size if args.batch_size is not None else int(base_cfg["batch_size"])
        if smoke:
            epochs = 1
            batch_size = min(batch_size, 4)
        sel_F = (args.selection_F if args.selection_F is not None else
                 (int(args.fixed_F) if args.fixed_F is not None
                  else int(base_cfg["selection_F"])))
        budgets = list(base_cfg["budgets"])
        if args.train_budget_schedule is not None:
            budgets = [int(x) for x in args.train_budget_schedule.split(",")
                       if x.strip() != ""]
            if not budgets:
                raise ValueError("--train-budget-schedule is empty")
        if args.fixed_F is not None:
            if args.train_budget_schedule is not None:
                raise ValueError("give only one of --fixed-F and --train-budget-schedule")
            if int(args.fixed_F) < 0:
                raise ValueError(f"--fixed-F must be >= 0, got {args.fixed_F}")
            budgets = [int(args.fixed_F)]

        source, dev_source = _build_sources(
            args, args.stream, train_items, dev_items, num_new, batch_size,
            device, args.workers if not smoke else 0, file_names, coco_root,
            fsd_root)
        if smoke:
            source = dev_source = None

        bb = _load_backbone(args.stream)
        phase1_model = load_checkpoint(bb, ckpt)
        assert getattr(phase1_model, "num_classes", None) is not None
        bb.model.to(device)
        phase1_model.to(device)
        p1 = phase1_model._params()
        default_hist = 0 if args.max_train_batches else (2 if smoke else 500)
        cfg = REG.stream_config(
            args.stream, args.arm,
            smoke=smoke, seed=seed,
            epochs=epochs, batch_size=batch_size, selection_F=sel_F,
            budgets=budgets,
            fixed_F=(int(args.fixed_F) if args.fixed_F is not None else None),
            phase1_ckpt=ckpt, phase1_ckpt_sha256=_sha256_file(ckpt),
            select_window=args.select_window,
            amp=amp, workers=(args.workers if not smoke else 0),
            history_subset=(args.history_subset if args.history_subset is not None
                            else default_hist),
            max_train_batches=args.max_train_batches,
            max_dev_batches=args.max_dev_batches,
            policy_target_frac=(args.policy_target_frac if args.policy_target_frac is not None
                                else (0.1 if smoke else None)),
            policy_exact_inputs=(args.policy_exact_inputs if args.policy_exact_inputs is not None
                                 else (1 if smoke else None)),
            policy_exact_patches=(args.policy_exact_patches if args.policy_exact_patches is not None
                                  else (4 if smoke else None)),
            policy_epochs=(args.policy_epochs if args.policy_epochs is not None
                           else (1 if smoke else None)),
            ckpt_dir=ckpt_dir,
            measure_latency=(not smoke and not args.max_train_batches),
        )
        # extra runtime values (not serialized directly)
        cfg.update({
            "bb": bb, "p1": p1, "device": device, "run_id": run_id,
            "train_items": train_items, "dev_items": dev_items,
            "old_dev_items": old_dev, "load_input": load_input,
            "load_dev_input": load_dev_input, "source": source,
            "dev_source": dev_source,
        })
        cfg["n_train"] = len(train_items)
        cfg["n_dev"] = len(dev_items)
        cfg["git_commit"] = cfg_record["git_commit"]

        def log(msg):
            print(f"[{run_id}] {msg}", flush=True)

        log(f"arm={args.arm} stream={args.stream} smoke={smoke} device={device} "
            f"epochs={epochs} batch={batch_size} n_train={len(train_items)} "
            f"n_dev={len(dev_items)} sel_F={sel_F}")

        # ---- B5: equivalence check only (do not train twice)
        if args.arm == "B5":
            info6 = REG.arm_info("B6")
            fw = precompute_phase1_weights(bb, p1)
            adapter = init_adapter(
                bb, dim=bb.dim, num_classes=num_new, rank=int(cfg["rank"]),
                seed=seed, use_lora=bool(info6["lora"]),
                use_register=bool(info6["register"]),
                n_memory=0, use_policy=False)
            adapter.to(device)
            k = min(2, len(train_items))
            raw = torch.stack([load_dev_input(train_items[i][0]) for i in range(k)]).to(device)
            with torch.no_grad():
                h0 = bb.front_end(raw)[0].float()
                n = h0.shape[1]
                from cow.arms import masks as MM
                mask = torch.stack([
                    torch.from_numpy(MM.eval_mask(seed, train_items[i][0], n, sel_F))
                    for i in range(k)])
                z_b6 = phase2_forward(bb, fw, p1, adapter, h0, mask=mask, mode="cow")
                z_v = b5_forward(bb, p1, adapter, h0, mask=mask, path="versioned")
                z_p = b5_forward(bb, p1, adapter, h0, mask=mask, path="packed")
            d_v = float((z_b6 - z_v).abs().max())
            d_p = float((z_b6 - z_p).abs().max())
            metrics = {
                "b5_equivalence_max_abs_diff_versioned": d_v,
                "b5_equivalence_max_abs_diff_packed": d_p,
                "b5_n_inputs": k, "eval_F": sel_F,
                "note": "B5 equals B6 fixed-latest at phase 2; not trained separately",
                "phase1_ckpt": ckpt,
            }
            if max(d_v, d_p) > 1e-4:
                status = "failed"
            with open(os.path.join(run_dir, "metrics.json"), "w") as f:
                json.dump(metrics, f, indent=2)
            duration = time.time() - t0
            log(f"B5 equivalence max diff versioned={d_v:.3e} packed={d_p:.3e}")
            _append_results(run_id, status, cfg, metrics, duration,
                            notes="B5 equivalence check (no training)")
            return
        res = P2.train_phase2(cfg)
        metrics = res["metrics"]
        if metrics.get("history_error"):
            status = "failed"
        # save last adapter as well (training returns best-loaded adapter)
        last_info = P2.save_last_checkpoint(res["adapter"], cfg, metrics,
                                            last_state=res.get("last_state"))
        metrics.update(last_info)
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump({**cfg_record, "resolved_cfg": {
                k: v for k, v in cfg.items()
                if k not in ("bb", "p1", "train_items", "dev_items", "old_dev_items",
                             "load_input", "load_dev_input", "source", "dev_source")
            }}, f, indent=2)
        with open(os.path.join(run_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        duration = time.time() - t0
        _append_results(run_id, status, cfg, metrics, duration,
                        notes="phase-2 smoke" if smoke else "phase-2 run")
        print(json.dumps({"run_id": run_id, "status": status,
                          "best_dev_map": metrics.get("best_dev_map"),
                          "best_epoch": metrics.get("best_epoch"),
                          "best_ckpt_sha256": metrics.get("best_ckpt_sha256"),
                          "duration_sec": round(duration, 1)}, indent=2))
        return
    except Exception as e:  # noqa: BLE001
        duration = time.time() - t0
        status = "failed"
        print(f"\nRUN FAILED: {type(e).__name__}: {e}")
        failed_metrics = {}
        if isinstance(e, P2.HistoryMetricsError):
            failed_metrics = {"history_error": str(e)}
        try:
            _append_results(run_id, status, cfg_record, failed_metrics, duration,
                            notes=f"failed: {type(e).__name__}: {e}")
        except Exception as e2:  # noqa: BLE001
            print(f"results.jsonl append failed: {e2}")
        raise
    finally:
        sys.stdout, sys.stderr = _stdout, _stderr
        log_fh.close()


if __name__ == "__main__":
    main()
