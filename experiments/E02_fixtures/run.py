"""E02 fixtures runner (F0-F10, both backbones).

Usage:
    uv run --env-file .env python experiments/E02_fixtures/run.py --smoke
    uv run --env-file .env python experiments/E02_fixtures/run.py \\
        --backbone beats --fixtures F0,F1,F2,F3,F4,F5,F6,F7,F8,F9,F10
    uv run --env-file .env python experiments/E02_fixtures/run.py --smoke \\
        --fixtures F0,F2,F3,F7

``--smoke`` uses tiny inputs and one draw; otherwise full-size inputs and three
draws (seeds 0, 1, 2).  Results are written to
``experiments/E02_fixtures/runs/<run_id>/fixtures.json`` and one line is
appended to ``experiments/results.jsonl``.
"""

from __future__ import annotations

import argparse
import datetime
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
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

from cow.backbones import wrap_backbone  # noqa: E402
from cow.loaders import load_beats, load_vit  # noqa: E402
from cow.params import make_params  # noqa: E402
from cow import fixtures  # noqa: E402

ALL_FIXTURES = ["F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10"]


def _load(backbone):
    torch.manual_seed(0)
    np.random.seed(0)
    if backbone == "beats":
        model, _, _ = load_beats("cpu")
    else:
        model, _ = load_vit("cpu")
    return wrap_backbone(model)


def run_backbone(backbone, which, short, seeds):
    bb = _load(backbone)
    results = {f: [] for f in which}
    for seed in seeds:
        params = make_params(bb, P=5, rank=16, num_classes=4, adapter_mode="cumulative",
                             seed=seed)
        raw, n = fixtures.make_input(bb, seed, short=short)
        for f in which:
            with torch.no_grad():
                r = fixtures.FIXTURES[f](bb, params, raw, n, seed=seed)
            results[f].append(r)
    return results


def _git_commit():
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _append_results(run_id, status, summary, duration_sec, short):
    metrics = {}
    for bb_name in ("beats", "vit"):
        if bb_name not in summary:
            continue
        for f, d in summary[bb_name].items():
            metrics[f"{bb_name}_{f}_maxdiff"] = d["max_diff"]
    record = {
        "run_id": run_id,
        "exp_id": "E02_fixtures",
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "status": status,
        "params": {"P": 5, "rank": 16, "num_classes": 4,
                   "adapter_mode": "cumulative", "smoke": short},
        "metrics": metrics,
        "seeds": [0] if short else [0, 1, 2],
        "hardware": "cpu",
        "duration_sec": round(duration_sec, 1),
        "notes": "fixtures F0-F10" if not short else "smoke",
    }
    line = json.dumps(record)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results.jsonl")
    path = os.path.normpath(path)
    with open(path, "a") as fh:
        fh.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny inputs, one draw")
    ap.add_argument("--backbone", default="all", choices=["beats", "vit", "all"])
    ap.add_argument("--fixtures", default="all",
                    help="comma-separated list from " + ",".join(ALL_FIXTURES) + " or 'all'")
    ap.add_argument("--seeds", type=str, default=None, help="comma-separated seeds")
    args = ap.parse_args()

    which = ALL_FIXTURES if args.fixtures == "all" else [
        s for s in args.fixtures.split(",") if s]
    for f in which:
        if f not in ALL_FIXTURES:
            print(f"unknown fixture {f}")
            sys.exit(2)

    if args.seeds is None:
        seeds = [0] if args.smoke else [0, 1, 2]
    else:
        seeds = [int(s) for s in args.seeds.split(",")]

    backbones = ["beats", "vit"] if args.backbone == "all" else [args.backbone]

    t0 = time.time()
    summary = {}
    all_pass = True
    for bb_name in backbones:
        short = args.smoke
        results = run_backbone(bb_name, which, short, seeds)
        summary[bb_name] = {}
        print(f"\n=== {bb_name} (short={short}, seeds={seeds}) ===")
        for f in which:
            passes = [r["pass"] for r in results[f]]
            maxd = max(r.get("max_diff", 0.0) for r in results[f])
            ok = all(passes)
            all_pass = all_pass and ok
            summary[bb_name][f] = {
                "pass": ok,
                "max_diff": maxd,
                "seeds": {str(s): _compact(results[f][i]) for i, s in enumerate(seeds)},
            }
            print(f"  {f}: {'PASS' if ok else 'FAIL'}  max_diff={maxd:.3e}")

    duration = time.time() - t0
    tag = "smoke" if args.smoke else "full"
    run_id = f"E02_fixtures_{datetime.datetime.now():%Y%m%d-%H%M}_{tag}"
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", run_id)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "fixtures.json")
    with open(path, "w") as fh:
        json.dump({"run_id": run_id, "fixtures": summary,
                   "duration_sec": round(duration, 1)}, fh, indent=2)
    print(f"\nwrote {path}")

    status = "ok" if all_pass else "failed"
    try:
        _append_results(run_id, status, summary, duration, args.smoke)
        print("appended results.jsonl")
    except Exception as e:  # noqa: BLE001
        print(f"results.jsonl append failed: {e}")

    print(f"\nRESULT: {'ALL PASS' if all_pass else 'FAILURES PRESENT'}  ({duration:.0f}s)")
    sys.exit(0 if all_pass else 1)


def _compact(r):
    keep = {k: v for k, v in r.items()
            if k in ("pass", "max_diff", "per_phase", "per_q", "det_max_diff",
                     "anchor_max_diff", "restricted_max_diff", "perturb_max_diff",
                     "bias_perm_max_diff", "bitwise_rate", "count", "recorded",
                     "latency_memory")}
    return keep


if __name__ == "__main__":
    main()
