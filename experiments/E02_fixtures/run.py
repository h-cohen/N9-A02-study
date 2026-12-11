"""E02 fixtures runner (F0-F10 + padding, both backbones, both modes, both dtypes).

Usage:
    uv run --env-file .env python experiments/E02_fixtures/run.py --smoke
    uv run --env-file .env python experiments/E02_fixtures/run.py --fixtures all

``--smoke`` uses tiny inputs, one draw and fewer F5/F10 re-randomisations /
latency iterations; otherwise full-size inputs and three draws (seeds 0, 1, 2).
Equality fixtures pass/fail in float64 (fp32 diffs reported alongside);
F7/F8/F10 run in fp32.  Results go to
``experiments/E02_fixtures/runs/<run_id>/`` (fixtures.json, F8_latency.csv,
config.json, log.txt, pid) and one line to ``experiments/results.jsonl``
(appended under an exclusive flock).
"""

from __future__ import annotations

import argparse
import csv
import datetime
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
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

from cow.backbones import wrap_backbone  # noqa: E402
from cow.loaders import load_beats, load_vit  # noqa: E402
from cow.params import make_params  # noqa: E402
from cow import fixtures  # noqa: E402

ALL_FIXTURES = ["F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "PAD"]

F8_CSV_FIELDS = ["backbone", "dtype", "merge_mode", "F", "P", "p50_s", "p95_s",
                 "p95_ratio_vs_frozen", "pass_latency_1p3x", "params_bytes",
                 "activations_bytes", "workspace_bytes", "peak_memory_bytes"]

F8_CSV_HEADER_NOTE = (
    "# F8 latency/memory sweep, batch size 1, on the single visible GPU (cuda:0).\n"
    "# latency = transformer only (post front end). The BEATs front end (kaldi "
    "fbank rfft) has no bf16,\n"
    "# so the front end always runs in fp32 and only the transformer is timed in "
    "the `dtype` column.\n"
    "# The frozen baseline (merge_mode=frozen, F=P=frozen) is front end + W0 full "
    "pass (no adapters,\n"
    "# no registers); p95_ratio_vs_frozen is each config's p95 / the frozen "
    "baseline's p95 at the same dtype,\n"
    "# and pass_latency_1p3x is that ratio <= 1.3 (the spec latency budget).\n"
    "# Memory (Z4), three separate quantities:\n"
    "#   params_bytes     = persistent parameters (analytic, numel x element size);\n"
    "#   workspace_bytes  = transient LoRA-merge buffers (merged materialises "
    "W0+sum(BA) per version,\n"
    "#                      onthefly applies B(A(x)) with only the small B@A cache);\n"
    "#   peak_memory_bytes = torch.cuda.max_memory_allocated over one forward;\n"
    "#   activations_bytes = peak_memory_bytes - workspace_bytes.\n"
)


def _load(backbone):
    torch.manual_seed(0)
    np.random.seed(0)
    if backbone == "beats":
        model, _, _ = load_beats("cpu")
    else:
        model, _ = load_vit("cpu")
    return model


def _run_fixture(fname, fn, bb, raw, n, seed, adapter_mode, head_mode, dtype,
                 n_iters, lat_iters, lat_warmup):
    params = make_params(bb, P=5, rank=16, num_classes=4, adapter_mode=adapter_mode,
                         seed=seed, dtype=dtype)
    if fname in ("F5", "F10"):
        if head_mode is None:
            return fn(bb, params, raw, n, seed, n_iters=n_iters)
        return fn(bb, params, raw, n, seed, head_mode=head_mode, n_iters=n_iters)
    if fname == "F8":
        return fn(bb, params, raw, n, seed, n_iter=lat_iters, n_warmup=lat_warmup)
    if head_mode is None:
        return fn(bb, params, raw, n, seed)
    return fn(bb, params, raw, n, seed, head_mode=head_mode)


def _aggregate_extras(fname, fp32_rs):
    """Fold per-(seed, mode) extras into one value per fixture (review R2 note 5).

    ``bitwise_rate`` is reported as the worst (min) over all seeds/modes; F10's
    ``recorded`` max-change as the max over all seeds/modes.
    """
    extras = {}
    if not fp32_rs:
        return extras
    first = fp32_rs[0]
    if "bitwise_rate" in first:
        extras["bitwise_rate"] = min(r["bitwise_rate"] for r in fp32_rs)
        extras["bitwise_rate_max"] = max(r["bitwise_rate"] for r in fp32_rs)
    if "recorded" in first:
        scales = list(first["recorded"].keys())
        extras["recorded"] = {
            sc: {
                "max_change": max(r["recorded"][sc]["max_change"] for r in fp32_rs),
                "mean_change": max(r["recorded"][sc]["mean_change"] for r in fp32_rs),
            }
            for sc in scales
        }
    for k in ("det_max_diff", "anchor_max_diff", "bias_perm_max_diff"):
        if k in first:
            extras[k] = max(r.get(k, 0.0) for r in fp32_rs)
    for k in ("count", "latency_status", "latency_rows", "n_patch"):
        if k in first:
            extras[k] = first[k]
    return extras


def run_backbone(bb_name, which, short, seeds, n_iters, lat_iters, lat_warmup):
    model = _load(bb_name)
    bb = wrap_backbone(model)
    results = {}
    for f in which:
        modes = fixtures.FIXTURE_MODES[f]
        fn = fixtures.FIXTURES[f]
        fp64_rs = []
        fp32_rs = []
        # Smoke runs only the primary (adapter, head) mode per fixture in both
        # dtypes to stay under 2 minutes; the full run and the test suite sweep
        # every mode.
        run_modes = modes if not short else modes[:1]

        if f in fixtures.FP64_FIXTURES:
            model.double()
            with fixtures.fp64_gelu_override(bb):
                for seed in seeds:
                    raw, n = fixtures.make_input(bb, seed, short=short)
                    raw = raw.double()
                    for (mode, head) in run_modes:
                        with torch.no_grad():
                            fp64_rs.append(_run_fixture(
                                f, fn, bb, raw, n, seed, mode, head, torch.float64,
                                n_iters, lat_iters, lat_warmup))
            model.float()

        for seed in seeds:
            raw, n = fixtures.make_input(bb, seed, short=short)
            for (mode, head) in run_modes:
                with torch.no_grad():
                    fp32_rs.append(_run_fixture(
                        f, fn, bb, raw, n, seed, mode, head, torch.float32,
                        n_iters, lat_iters, lat_warmup))

        if f in fixtures.FP64_FIXTURES:
            ok = all(r["pass"] for r in fp64_rs)
            md64 = max(r.get("max_diff", 0.0) for r in fp64_rs)
        else:
            ok = all(r["pass"] for r in fp32_rs)
            md64 = None
        md32 = max(r.get("max_diff", 0.0) for r in fp32_rs)

        entry = {"pass": ok, "max_diff_fp64": md64, "max_diff_fp32": md32,
                 "modes": [list(m) for m in modes]}
        entry.update(_aggregate_extras(f, fp32_rs))
        results[f] = entry
    return results


def _git_commit():
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _append_results(run_id, status, summary, duration_sec, short, notes, seeds):
    metrics = {}
    hardware = "cpu"
    for bb_name in ("beats", "vit"):
        if bb_name not in summary:
            continue
        for f, d in summary[bb_name].items():
            metrics[f"{bb_name}_{f}_fp64"] = d.get("max_diff_fp64")
            metrics[f"{bb_name}_{f}_fp32"] = d.get("max_diff_fp32")
            if f == "F5" and "bitwise_rate" in d:
                metrics[f"{bb_name}_F5_bitwise_rate"] = d["bitwise_rate"]
        if summary[bb_name].get("F8", {}).get("latency_status") == "measured":
            hardware = "cpu+cuda:0 (F8 latency)"
    record = {
        "run_id": run_id,
        "exp_id": "E02_fixtures",
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "status": status,
        "params": {"P": 5, "rank": 16, "num_classes": 4, "smoke": short,
                   "dtypes": "fp64(pass/fail)+fp32(reported)"},
        "metrics": metrics,
        "seeds": seeds,
        "hardware": hardware,
        "duration_sec": round(duration_sec, 1),
        "notes": notes,
    }
    line = json.dumps(record)
    path = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "..", "results.jsonl"))
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(line + "\n")
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


class _Tee:
    """Duplicate writes to a log file while keeping the original stream."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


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

    n_iters = 2 if args.smoke else 10           # F5/F10 re-randomisations
    lat_iters = 3 if args.smoke else 30         # F8 latency timed iterations
    lat_warmup = 2 if args.smoke else 5

    backbones = ["beats", "vit"] if args.backbone == "all" else [args.backbone]

    tag = "smoke" if args.smoke else "full"
    run_id = f"E02_fixtures_{datetime.datetime.now():%Y%m%d-%H%M}_{tag}"
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", run_id)
    os.makedirs(out_dir, exist_ok=True)

    # config.json / pid / log.txt (review R2 note 5).
    cfg = {
        "run_id": run_id, "exp_id": "E02_fixtures",
        "git_commit": _git_commit(),
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "smoke": args.smoke, "backbones": backbones, "fixtures": which,
        "seeds": seeds, "n_iters_f5_f10": n_iters,
        "latency_iters": lat_iters, "latency_warmup": lat_warmup,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)
    with open(os.path.join(out_dir, "pid"), "w") as fh:
        fh.write(str(os.getpid()) + "\n")

    log_path = os.path.join(out_dir, "log.txt")
    log_fh = open(log_path, "w")
    _stdout, _stderr = sys.stdout, sys.stderr
    sys.stdout = _Tee(_stdout, log_fh)
    sys.stderr = _Tee(_stderr, log_fh)

    status = "ok"
    try:
        t0 = time.time()
        summary = {}
        all_pass = True
        latency_rows = []
        for bb_name in backbones:
            results = run_backbone(bb_name, which, args.smoke, seeds, n_iters,
                                   lat_iters, lat_warmup)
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

        duration = time.time() - t0
        latency_measured = any(
            summary.get(b, {}).get("F8", {}).get("latency_status") == "measured"
            for b in backbones)
        status = "ok" if all_pass else "failed"
        notes = "fixtures F0-F10+PAD" if not args.smoke else "smoke"
        if latency_measured:
            notes += "; F8 latency/memory measured"
        elif all_pass:
            notes += "; F8 latency/memory not measured (no GPU available)"

        fixtures_path = os.path.join(out_dir, "fixtures.json")
        with open(fixtures_path, "w") as fh:
            json.dump({"run_id": run_id, "fixtures": summary,
                       "duration_sec": round(duration, 1), "status": status}, fh, indent=2)
        print(f"\nwrote {fixtures_path}")

        if latency_rows:
            csv_path = os.path.join(out_dir, "F8_latency.csv")
            with open(csv_path, "w", newline="") as fh:
                fh.write(F8_CSV_HEADER_NOTE)
                w = csv.DictWriter(fh, fieldnames=F8_CSV_FIELDS)
                w.writeheader()
                w.writerows(latency_rows)
            print(f"wrote {csv_path}")
        else:
            print("F8_latency.csv: not written (latency not measured)")

        _append_results(run_id, status, summary, duration, args.smoke, notes, seeds)
        print("appended results.jsonl")
        print(f"\nRESULT: {status}  ({duration:.0f}s)")
        sys.exit(0 if all_pass else 1)
    except Exception as e:  # noqa: BLE001
        duration = time.time() - t0
        status = "failed"
        print(f"\nRUN FAILED: {type(e).__name__}: {e}")
        try:
            _append_results(run_id, status, {}, duration, args.smoke,
                            f"failed: {type(e).__name__}: {e}", seeds)
            print("appended results.jsonl (failed)")
        except Exception as e2:  # noqa: BLE001
            print(f"results.jsonl append failed: {e2}")
        sys.exit(1)
    finally:
        sys.stdout, sys.stderr = _stdout, _stderr
        log_fh.close()


if __name__ == "__main__":
    main()
