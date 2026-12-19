"""Measure B7 policy-target generation on the real planned subset size.

Runs ``generate_policy_targets`` once on the real train stream with the planned
20% subset (all planned patches) and reports measured wall/GPU time, replacing
the earlier extrapolation in ``cost_projection.md``.

Usage:
    CUDA_VISIBLE_DEVICES=0 uv run --env-file .env python \
        experiments/G2_headroom/measure_b7_targets.py --stream vision
"""

from __future__ import annotations

import argparse
import datetime as _dt
import fcntl
import json
import os
import subprocess
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TIMM_FUSED_ATTN", "0")

import torch  # noqa: E402

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(16)

from cow.arms import registry as REG  # noqa: E402
from cow.arms.phase2_model import init_adapter, precompute_phase1_weights  # noqa: E402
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
    p.add_argument("--stream", choices=["audio", "vision"], required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--exact-inputs", type=int, default=16)
    p.add_argument("--exact-patches", type=int, default=32)
    p.add_argument("--policy-epochs", type=int, default=10)
    p.add_argument("--target-frac", type=float, default=0.2)
    return p.parse_args()


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def _append_results(run_id, status, cfg, metrics, duration, notes=""):
    record = {
        "run_id": run_id, "exp_id": EXP_ID,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "git_commit": _git_commit(), "status": status,
        "params": {k: cfg.get(k) for k in (
            "stream", "arm", "seed", "policy_target_frac", "policy_exact_inputs",
            "policy_exact_patches", "policy_epochs", "batch_size", "device")},
        "metrics": metrics, "seeds": [0],
        "hardware": cfg.get("device"), "duration_sec": round(duration, 1),
        "notes": notes,
    }
    path = os.path.join(REPO_ROOT, "experiments", "results.jsonl")
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(json.dumps(record) + "\n")
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def main():
    args = parse_args()
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    streams = td.read_streams(EXP_ROOT)
    data_root = os.environ["N9_DATA"]
    cfg = REG.stream_config(args.stream, "B7", seed=0, smoke=False,
                            device=device, batch_size=args.batch_size,
                            workers=args.workers,
                            policy_target_frac=args.target_frac,
                            policy_exact_inputs=args.exact_inputs,
                            policy_exact_patches=args.exact_patches,
                            policy_epochs=args.policy_epochs)
    cfg["amp"] = device == "cuda"
    if args.stream == "vision":
        coco_root = os.path.join(data_root, "coco")
        img2new, _, file_names = p2d.load_coco_labels(coco_root, streams, 1)
        train_items = p2d.vision_phase2_items(streams, "train", coco_root,
                                              img2new, file_names, 1)
        source = tc.VisionSource(data_root, "p2_train", train_items, file_names,
                                 int(cfg["n_new_classes"]), args.batch_size,
                                 workers=args.workers, device=device)
        bb = wrap_backbone(load_vit("cpu")[0])
    else:
        fsd_root = os.path.join(data_root, "fsd50k")
        train_items = p2d.audio_phase2_items(streams, "train")
        source = tc.AudioSource(data_root, "train", train_items,
                                int(cfg["n_new_classes"]), args.batch_size,
                                10.0, workers=args.workers, device=device)
        bb = wrap_backbone(load_beats("cpu")[0])
    bb.model.to(device)
    p1_model = load_checkpoint(bb, cfg["phase1_ckpt"])
    p1_model.to(device)
    p1 = p1_model._params()
    fw = precompute_phase1_weights(bb, p1)
    adapter = init_adapter(
        bb, dim=bb.dim, num_classes=int(cfg["n_new_classes"]),
        rank=int(cfg["rank"]), seed=0, use_lora=True, use_register=True,
        n_memory=0, use_policy=True,
        policy_hidden=int(cfg["policy_hidden"])).to(device)
    for p in adapter.parameters():
        p.requires_grad_(True)

    stamp = _dt.datetime.now()
    run_id = f"{EXP_ID}_{stamp:%Y%m%d-%H%M}_b7targets_{args.stream}"
    log_path = os.path.join(EXP_DIR, "runs", run_id)
    os.makedirs(log_path, exist_ok=True)
    t0 = time.time()

    def log(msg):
        print(f"[{run_id}] {msg}", flush=True)

    log(f"measuring B7 planned target generation stream={args.stream} "
        f"device={device} n_train={len(train_items)}")
    res = P2.generate_policy_targets(bb, fw, p1, adapter, cfg, train_items,
                                     source, None, device, log)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    wall = time.time() - t0
    n_planned = max(1, int(round(len(train_items) * float(args.target_frac))))
    metrics = {
        "target_generation_gpu_h": float(wall / 3600.0),
        "target_generation_wall_s": float(wall),
        "target_planned_inputs_expected": int(n_planned),
        "n_train": int(len(train_items)),
        **res,
        "measured_planned_subset": True,
    }
    with open(os.path.join(log_path, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    out_path = os.path.join(EXP_DIR, "b7_targets_measured.json")
    prev = {}
    if os.path.exists(out_path):
        try:
            with open(out_path) as f:
                prev = json.load(f)
        except Exception:
            prev = {}
    prev[args.stream] = {"run_id": run_id, **metrics}
    with open(out_path, "w") as f:
        json.dump(prev, f, indent=2)
    _append_results(run_id, "ok", cfg, metrics, wall,
                    notes="B7 planned-subset target generation measured")
    log(f"done targets={res['target_inputs']} patches={res['target_patches']} "
        f"wall={wall:.1f}s gpu_h={wall / 3600.0:.5f}")


if __name__ == "__main__":
    main()
