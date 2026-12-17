"""Tiny E02b packed-pass order-of-magnitude timing smoke (not the campaign).

Times the packed pass, the existing versioned reference pass and the frozen
W0 backbone (transformer only, shared front end precomputed) at batch 1 on a
few iterations for both modalities.  Smoke only: it does NOT run the G1 timing
campaign.  On GPU it uses one idle GPU only when at least two GPUs are idle
(leaving one free); otherwise it runs the indicative smoke on CPU.

Usage:
    uv run python experiments/E02b_packed/bench_smoke.py --smoke
"""

from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import math
import os
import subprocess
import sys
import time


def _gpu_snapshot():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None
    rows = []
    for line in out.splitlines():
        if not line.strip():
            continue
        idx, util, mem = [x.strip() for x in line.split(",")[:3]]
        rows.append({"index": int(idx), "util_pct": float(util),
                     "mem_mib": float(mem)})
    return rows


def _choose_device(requested: str):
    snap = _gpu_snapshot()
    if requested == "cpu":
        return "cpu", "requested_cpu", snap
    idle = []
    if snap:
        idle = [g["index"] for g in snap
                if g["util_pct"] <= 1.0 and g["mem_mib"] < 1024.0]
    if requested == "cuda":
        if not idle:
            raise RuntimeError("requested cuda but no idle GPU found")
        # honour requested cuda only if it leaves one idle free, else still use
        # one idle GPU; explicit opt-in overrides the auto guard.
        chosen = idle[0]
        os.environ["CUDA_VISIBLE_DEVICES"] = str(chosen)
        return "cuda", f"requested_cuda_gpu{chosen}", snap
    if snap is None:
        return "cpu", "no_nvidia_smi", snap
    if len(idle) >= 2:
        chosen = idle[0]
        os.environ["CUDA_VISIBLE_DEVICES"] = str(chosen)
        return "cuda", f"idle_pair_available_used_gpu{chosen}_left_idle", snap
    if len(idle) == 1:
        return "cpu", f"only_one_idle_gpu{idle[0]}_left_free_fallback_cpu", snap
    return "cpu", "no_idle_gpu_fallback_cpu", snap


def _p95(vals):
    s = sorted(vals)
    idx = min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1)
    return s[max(0, idx)]


def _time_fn(fn, device, warmup, iters):
    sync = device.type == "cuda"
    with torch.no_grad():
        for _ in range(warmup):
            fn()
            if sync:
                torch.cuda.synchronize(device)
        samples = []
        for _ in range(iters):
            if sync:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            fn()
            if sync:
                torch.cuda.synchronize(device)
            samples.append(time.perf_counter() - t0)
    samples.sort()
    return {"p50_s": samples[len(samples) // 2],
            "p95_s": _p95(samples),
            "samples_s": samples}


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _append_results(run_id, status, params, metrics, hardware, duration, notes):
    path = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "..", "results.jsonl"))
    record = {
        "run_id": run_id, "exp_id": "E02b_packed",
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(), "status": status,
        "params": params, "metrics": metrics, "seeds": [params.get("seed", 0)],
        "hardware": hardware, "duration_sec": round(duration, 1),
        "notes": notes,
    }
    line = json.dumps(record)
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(line + "\n")
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="tiny smoke timing: short iterations, random smoke inputs")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--short", action="store_true",
                    help="use the short smoke input (1 s audio) instead of 10 s")
    args = ap.parse_args()

    device_name, reason, snap_before = _choose_device(args.device)

    global torch
    import torch
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested cuda but torch.cuda.is_available() is False")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    import numpy as np
    from cow.backbones import wrap_backbone
    from cow.loaders import load_beats, load_vit
    from cow.params import make_params
    from cow.versioned import versioned_forward
    from cow.packed import packed_forward, build_packed_weights, pack_states_packed
    from cow import fixtures

    iters = args.iters if args.iters is not None else (3 if args.smoke else 5)
    warmup = args.warmup if args.warmup is not None else (1 if args.smoke else 2)
    tag = "smoke" if args.smoke else "bench_smoke"
    run_id = f"E02b_packed_{datetime.datetime.now():%Y%m%d-%H%M}_{tag}"
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "runs", run_id)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device(device_name)
    if device_name == "cuda":
        device = torch.device("cuda:0")
    use_short = bool(args.short)
    t_start = time.time()

    cfg = {
        "run_id": run_id, "exp_id": "E02b_packed", "smoke": args.smoke,
        "git_commit": _git_commit(), "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "device": str(device), "device_reason": reason, "iters": iters,
        "warmup": warmup, "seed": args.seed, "short_input": use_short,
        "P": 5, "rank": 16, "num_classes": 4, "adapter_mode": "cumulative",
        "masks": ["F0", "F4_random_per_phase"],
        "gpu_snapshot_before": snap_before,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)
    with open(os.path.join(out_dir, "pid"), "w") as fh:
        fh.write(str(os.getpid()) + "\n")

    summary = {}
    lines = []
    status = "ok"
    try:
        for kind in ("beats", "vit"):
            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
            if kind == "beats":
                model, _, _ = load_beats("cpu")
            else:
                model, _ = load_vit("cpu")
            bb = wrap_backbone(model)
            bb.model.to(device).float()
            raw_cpu, n = fixtures.make_input(bb, args.seed, short=use_short)
            raw = raw_cpu.to(device).float()
            with torch.no_grad():
                h0, _, _ = bb.front_end(raw)
            h0 = h0.float()
            p_cpu = make_params(bb, P=5, rank=16, num_classes=4,
                                adapter_mode="cumulative", seed=args.seed)
            params = fixtures._params_to(p_cpu, device, torch.float32)
            weights = build_packed_weights(bb, params, "merged")

            V0 = fixtures.all_reuse_map(n, 5).to(device)
            V4 = fixtures.init_version_map(1, n, 5).to(device)
            g = torch.Generator().manual_seed(args.seed + 17)
            for p in range(2, 6):
                perm = torch.randperm(n, generator=g)
                V4[0, perm[:4], p - 1] = True
            masks = {"F0": V0, "F4_random_per_phase": V4}

            def frozen_fn():
                return fixtures._frozen_encoder(bb, h0)

            summary[kind] = {}
            for mname, V in masks.items():
                def ref_fn(V=V):
                    return versioned_forward(bb, params, raw, V, h0=h0)

                def packed_fn(V=V):
                    return packed_forward(bb, params, raw, V, h0=h0, weights=weights)

                frozen = _time_fn(frozen_fn, device, warmup, iters)
                ref = _time_fn(ref_fn, device, warmup, iters)
                packed = _time_fn(packed_fn, device, warmup, iters)
                ratios = {
                    "packed_over_frozen_p50": packed["p50_s"] / frozen["p50_s"],
                    "reference_over_frozen_p50": ref["p50_s"] / frozen["p50_s"],
                    "packed_over_frozen_p95": packed["p95_s"] / frozen["p95_s"],
                    "reference_over_frozen_p95": ref["p95_s"] / frozen["p95_s"],
                }
                pad0 = torch.zeros(n, dtype=torch.bool, device=device)
                meta = pack_states_packed(V[0], pad0, 5)
                entry = {"n_tokens": int(n), "N_packed": int(meta.N),
                         "times": {"frozen": frozen, "reference": ref, "packed": packed},
                         "ratios": ratios}
                summary[kind][mname] = entry
                msg = (f"{kind} {mname} n={n}: frozen={frozen['p50_s']*1e3:.2f}ms "
                       f"ref={ref['p50_s']*1e3:.2f}ms packed={packed['p50_s']*1e3:.2f}ms "
                       f"| packed/frozen={ratios['packed_over_frozen_p50']:.2f} "
                       f"ref/frozen={ratios['reference_over_frozen_p50']:.2f}")
                print(msg)
                lines.append(msg)
            del weights, params, bb, model
            if device_name == "cuda":
                torch.cuda.empty_cache()

        snap_after = _gpu_snapshot()
        result = {
            "run_id": run_id, "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "status": status, "config": cfg, "summary": summary,
            "gpu_snapshot_after": snap_after,
            "duration_sec": round(time.time() - t_start, 1),
            "note": "smoke only, not the G1 timing campaign; transformer-only latency",
        }
        with open(os.path.join(out_dir, "smoke.json"), "w") as fh:
            json.dump(result, fh, indent=2)
        _append_results(run_id, status, cfg, summary, str(device),
                        time.time() - t_start, result["note"])
        print(f"wrote {os.path.join(out_dir, 'smoke.json')}")
        print(f"RESULT: {status} ({result['duration_sec']}s, device={device}, {reason})")
    except Exception as e:
        status = "failed"
        snap_after = _gpu_snapshot()
        result = {"run_id": run_id, "status": status, "config": cfg,
                  "error": f"{type(e).__name__}: {e}", "summary": summary,
                  "gpu_snapshot_after": snap_after,
                  "duration_sec": round(time.time() - t_start, 1)}
        with open(os.path.join(out_dir, "smoke.json"), "w") as fh:
            json.dump(result, fh, indent=2)
        _append_results(run_id, status, cfg, summary, str(device),
                        time.time() - t_start, f"failed: {type(e).__name__}: {e}")
        print(f"RESULT: failed: {type(e).__name__}: {e}")
        raise
    finally:
        with open(os.path.join(out_dir, "log.txt"), "w") as fh:
            fh.write("\n".join(lines) + "\n")
            fh.write(f"device={device} reason={reason} iters={iters} warmup={warmup}\n")


if __name__ == "__main__":
    main()
