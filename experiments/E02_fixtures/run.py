"""E02 fixtures runner (F0-F10 + padding, both backbones, both modes, both dtypes).

Usage:
    uv run --env-file .env python experiments/E02_fixtures/run.py --smoke
    uv run --env-file .env python experiments/E02_fixtures/run.py --fixtures all

``--smoke`` uses tiny inputs and one draw; otherwise full-size inputs and three
draws (seeds 0, 1, 2).  Equality fixtures pass/fail in float64 (fp32 diffs
reported alongside); F7/F8/F10 run in fp32.  Results go to
``experiments/E02_fixtures/runs/<run_id>/fixtures.json`` (and ``F8_latency.csv``
when latency is measured) and one line to ``experiments/results.jsonl``.
"""

from __future__ import annotations

import argparse
import csv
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

ALL_FIXTURES = ["F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "PAD"]


def _load(backbone):
    torch.manual_seed(0)
    np.random.seed(0)
    if backbone == "beats":
        model, _, _ = load_beats("cpu")
    else:
        model, _ = load_vit("cpu")
    return model


def _run_fixture(fn, bb, raw, n, seed, adapter_mode, head_mode, dtype):
    params = make_params(bb, P=5, rank=16, num_classes=4, adapter_mode=adapter_mode,
                         seed=seed, dtype=dtype)
    if head_mode is None:
        return fn(bb, params, raw, n, seed)
    return fn(bb, params, raw, n, seed, head_mode=head_mode)


def run_backbone(bb_name, which, short, seeds):
    model = _load(bb_name)
    bb = wrap_backbone(model)
    results = {}
    for f in which:
        modes = fixtures.FIXTURE_MODES[f]
        fn = fixtures.FIXTURES[f]
        fp64_rs = []
        fp32_rs = []

        if f in fixtures.FP64_FIXTURES:
            model.double()
            for seed in seeds:
                raw, n = fixtures.make_input(bb, seed, short=short)
                raw = raw.double()
                for (mode, head) in modes:
                    with torch.no_grad():
                        fp64_rs.append(_run_fixture(fn, bb, raw, n, seed, mode, head,
                                                    torch.float64))
            model.float()

        for seed in seeds:
            raw, n = fixtures.make_input(bb, seed, short=short)
            for (mode, head) in modes:
                with torch.no_grad():
                    fp32_rs.append(_run_fixture(fn, bb, raw, n, seed, mode, head,
                                                torch.float32))

        if f in fixtures.FP64_FIXTURES:
            ok = all(r["pass"] for r in fp64_rs)
            md64 = max(r.get("max_diff", 0.0) for r in fp64_rs)
        else:
            ok = all(r["pass"] for r in fp32_rs)
            md64 = None
        md32 = max(r.get("max_diff", 0.0) for r in fp32_rs)

        entry = {"pass": ok, "max_diff_fp64": md64, "max_diff_fp32": md32,
                 "modes": [list(m) for m in modes]}
        last = fp32_rs[-1] if fp32_rs else {}
        for k in ("bitwise_rate", "recorded", "count", "latency_status", "latency_rows",
                  "n_patch", "det_max_diff", "anchor_max_diff", "bias_perm_max_diff"):
            if k in last:
                entry[k] = last[k]
        results[f] = entry
    return results


def _git_commit():
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _append_results(run_id, status, summary, duration_sec, short, notes):
    metrics = {}
    for bb_name in ("beats", "vit"):
        if bb_name not in summary:
            continue
        for f, d in summary[bb_name].items():
            metrics[f"{bb_name}_{f}_fp64"] = d.get("max_diff_fp64")
            metrics[f"{bb_name}_{f}_fp32"] = d.get("max_diff_fp32")
    record = {
        "run_id": run_id,
        "exp_id": "E02_fixtures",
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "status": status,
        "params": {"P": 5, "rank": 16, "num_classes": 4, "smoke": short,
                   "dtypes": "fp64(pass/fail)+fp32(reported)"},
        "metrics": metrics,
        "seeds": [0] if short else [0, 1, 2],
        "hardware": "cpu",
        "duration_sec": round(duration_sec, 1),
        "notes": notes,
    }
    line = json.dumps(record)
    path = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "..", "results.jsonl"))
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
    latency_rows = []
    for bb_name in backbones:
        results = run_backbone(bb_name, which, args.smoke, seeds)
        summary[bb_name] = results
        print(f"\n=== {bb_name} (short={args.smoke}, seeds={seeds}) ===")
        for f in which:
            d = results[f]
            ok = d["pass"]
            all_pass = all_pass and ok
            print(f"  {f}: {'PASS' if ok else 'FAIL'}  fp64={d['max_diff_fp64']!r}  "
                  f"fp32={d['max_diff_fp32']:.3e}")
            if d.get("latency_rows"):
                latency_rows.extend(d["latency_rows"])

    f8_status = summary.get("beats", {}).get("F8", {}).get("latency_status")
    latency_pending = (f8_status == "count_pass_latency_pending")

    duration = time.time() - t0
    tag = "smoke" if args.smoke else "full"
    run_id = f"E02_fixtures_{datetime.datetime.now():%Y%m%d-%H%M}_{tag}"
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", run_id)
    os.makedirs(out_dir, exist_ok=True)

    notes = "fixtures F0-F10+PAD" if not args.smoke else "smoke"
    if latency_pending:
        notes += "; F8 latency/memory pending (no idle GPU)"
    status = "ok" if (all_pass and not latency_pending) else \
             ("ok_count_pass_latency_pending" if (all_pass and latency_pending) else "failed")

    path = os.path.join(out_dir, "fixtures.json")
    with open(path, "w") as fh:
        json.dump({"run_id": run_id, "fixtures": summary,
                   "duration_sec": round(duration, 1), "status": status}, fh, indent=2)
    print(f"\nwrote {path}")

    if latency_rows:
        csv_path = os.path.join(out_dir, "F8_latency.csv")
        with open(csv_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["backbone", "dtype", "merge_mode", "F", "P",
                                               "p50_s", "p95_s", "peak_memory_bytes"])
            w.writeheader()
            w.writerows(latency_rows)
        print(f"wrote {csv_path}")
    else:
        print("F8_latency.csv: not written (latency pending)")

    try:
        _append_results(run_id, status, summary, duration, args.smoke, notes)
        print("appended results.jsonl")
    except Exception as e:  # noqa: BLE001
        print(f"results.jsonl append failed: {e}")

    print(f"\nRESULT: {status}  ({duration:.0f}s)")
    sys.exit(0 if (all_pass or latency_pending) else 1)


if __name__ == "__main__":
    main()
