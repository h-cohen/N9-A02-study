"""Packed-pass correctness runner (F0-F10 + PAD + R2), both backbones.

Runs the packed-pass fixtures against versioned/refs/packed_ref in float64
(pass/fail) across ALL FIXTURE_MODES and the spec draws/seeds (0, 1, 2), with
full-size inputs unless ``--smoke``.  fp32 primary-mode diffs are reported
alongside; F7/F8/F10/PAD run in fp32.

Writes config.json, log.txt, pid and correctness.json under
``experiments/E02b_packed/runs/<run_id>/`` and appends ONE compact line to
``experiments/results.jsonl`` (under flock).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime
import fcntl
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TIMM_FUSED_ATTN", "0")

ALL_FIXTURES = ["F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8",
                "F9", "F10", "PAD", "R2_distinct", "R2_forced", "R2_missing",
                "R2_policy"]
FP64_FIXTURES = {"F0", "F1", "F2", "F3", "F4", "F5", "F6", "F9",
                 "R2_distinct", "R2_forced", "R2_missing", "R2_policy"}
R2_MODES = [("cumulative", "register"), ("cumulative", "pool"),
            ("own", "register"), ("own", "pool")]


def _jsonable(v):
    import torch
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().tolist()
    if hasattr(v, "item"):
        try:
            return v.item()
        except Exception:
            pass
    return v


def _worker(task_bundle):
    """Worker: load a backbone once and run its assigned task list."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import torch
    torch.set_num_threads(int(os.environ.get("E02B_THREADS", "4")))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    from cow.backbones import wrap_backbone
    from cow.loaders import load_beats, load_vit
    from cow.params import make_params
    from cow import fixtures

    kind = task_bundle["kind"]
    tasks = task_bundle["tasks"]
    torch.manual_seed(0)
    np.random.seed(0)
    if kind == "beats":
        model, _, _ = load_beats("cpu")
    else:
        model, _ = load_vit("cpu")
    bb = wrap_backbone(model)
    raw_cache = {}
    out = []
    for t in tasks:
        fid, seed, mode, head, dtype_name, short = (
            t["fixture"], t["seed"], t["mode"], t["head"], t["dtype"],
            t["short"])
        key_raw = (seed, short)
        if key_raw not in raw_cache:
            raw_cache[key_raw] = fixtures.make_input(bb, seed, short=short)
        raw0, n = raw_cache[key_raw]
        dtype = torch.float64 if dtype_name == "fp64" else torch.float32
        if dtype_name == "fp64":
            bb.model.double()
        else:
            bb.model.float()
        try:
            params = make_params(bb, P=5, rank=16, num_classes=4,
                                 adapter_mode=mode, seed=seed, dtype=dtype)
            raw = raw0.double() if dtype_name == "fp64" else raw0
            fn = fixtures.PACKED_FIXTURES[fid]
            if dtype_name == "fp64":
                with fixtures.fp64_gelu_override(bb):
                    if head is None:
                        r = fn(bb, params, raw, n, seed)
                    else:
                        r = fn(bb, params, raw, n, seed, head_mode=head)
            else:
                if head is None:
                    r = fn(bb, params, raw, n, seed)
                else:
                    r = fn(bb, params, raw, n, seed, head_mode=head)
            r = _jsonable(r)
        finally:
            bb.model.float()
        out.append({
            "backbone": kind, "fixture": fid, "seed": seed, "mode": mode,
            "head": head, "dtype": dtype_name, "short": short,
            "pass": bool(r.get("pass")), "max_diff": r.get("max_diff"),
            "result": r,
        })
    return out


def _build_tasks(backbones, seeds, short, smoke):
    tasks = {b: [] for b in backbones}
    for b in backbones:
        for fid in ALL_FIXTURES:
            if fid in FP64_FIXTURES:
                modes = R2_MODES if fid.startswith("R2_") else [
                    tuple(m) for m in
                    __import__("cow.fixtures", fromlist=["FIXTURE_MODES"])
                    .FIXTURE_MODES[fid]]
                if smoke:
                    # smoke still covers all modes for the primary seed/draw
                    mode_list = modes if len(seeds) == 1 else modes
                else:
                    mode_list = modes
                for seed in seeds:
                    for mode, head in mode_list:
                        tasks[b].append({
                            "fixture": fid, "seed": seed, "mode": mode,
                            "head": head, "dtype": "fp64", "short": short})
                if not smoke:
                    # fp32 reported alongside in the primary mode (seed draws)
                    for seed in seeds:
                        tasks[b].append({
                            "fixture": fid, "seed": seed, "mode": "cumulative",
                            "head": "register", "dtype": "fp32",
                            "short": short})
            else:
                mode, head = __import__(
                    "cow.fixtures", fromlist=["FIXTURE_MODES"]).FIXTURE_MODES[fid][0]
                for seed in seeds:
                    tasks[b].append({
                        "fixture": fid, "seed": seed, "mode": mode,
                        "head": head, "dtype": "fp32", "short": short})
    return tasks


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def _append_results(run_id, status, params, metrics, seeds, hardware,
                    duration, notes):
    path = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "..", "results.jsonl"))
    record = {
        "run_id": run_id, "exp_id": "E02b_packed",
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(), "status": status,
        "params": params, "metrics": metrics, "seeds": seeds,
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


class _Tee:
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
    ap.add_argument("--smoke", action="store_true",
                    help="short 1 s audio input, one seed (all modes still)")
    ap.add_argument("--seeds", default=None, help="comma-separated seeds")
    ap.add_argument("--backbone", default="all",
                    choices=["beats", "vit", "all"])
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    if args.seeds is None:
        seeds = [1] if args.smoke else [0, 1, 2]
    else:
        seeds = [int(s) for s in args.seeds.split(",")]
    backbones = ["beats", "vit"] if args.backbone == "all" else [args.backbone]
    short = bool(args.smoke)

    tag = "smoke" if args.smoke else "full"
    run_id = f"E02b_packed_{datetime.datetime.now():%Y%m%d-%H%M}_correctness_{tag}"
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(here, "runs", run_id)
    os.makedirs(out_dir, exist_ok=True)
    cfg = {
        "run_id": run_id, "exp_id": "E02b_packed",
        "git_commit": _git_commit(),
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "smoke": args.smoke, "short_input": short, "backbones": backbones,
        "seeds": seeds, "P": 5, "rank": 16, "num_classes": 4,
        "modes": "FIXTURE_MODES (4 modes) for equality/R2 in fp64; primary "
                 "fp32 alongside; F7/F8/F10/PAD fp32",
        "jobs": args.jobs,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)
    with open(os.path.join(out_dir, "pid"), "w") as fh:
        fh.write(str(os.getpid()) + "\n")
    log_fh = open(os.path.join(out_dir, "log.txt"), "w")
    out_stdout, out_stderr = sys.stdout, sys.stderr
    sys.stdout = _Tee(out_stdout, log_fh)
    sys.stderr = _Tee(out_stderr, log_fh)
    t0 = time.time()
    status = "ok"

    try:
        tasks_by_bb = _build_tasks(backbones, seeds, short, args.smoke)
        # Split each backbone's tasks across workers for parallelism.
        jobs = max(1, min(args.jobs, sum(len(v) for v in tasks_by_bb.values())))
        bundles = []
        for b, tasks in tasks_by_bb.items():
            if not tasks:
                continue
            chunks = min(jobs, len(tasks))
            for i in range(chunks):
                part = tasks[i::chunks]
                if part:
                    bundles.append({"kind": b, "tasks": part})
        print(f"run_id={run_id} jobs={jobs} bundles={len(bundles)} "
              f"tasks={sum(len(b['tasks']) for b in bundles)}")
        results = []
        if len(bundles) == 1:
            results.extend(_worker(bundles[0]))
        else:
            ctx = mp.get_context("spawn")
            with cf.ProcessPoolExecutor(max_workers=min(jobs, len(bundles)),
                                        mp_context=ctx) as ex:
                for res in ex.map(_worker, bundles):
                    results.extend(res)
        duration = time.time() - t0

        # Aggregate per backbone/fixture.
        summary = {}
        all_pass = True
        metrics = {}
        for b in backbones:
            summary[b] = {}
            for fid in ALL_FIXTURES:
                rs = [r for r in results
                      if r["backbone"] == b and r["fixture"] == fid]
                if not rs:
                    continue
                ok = all(r["pass"] for r in rs)
                all_pass = all_pass and ok
                md64 = [r["max_diff"] for r in rs if r["dtype"] == "fp64"
                        and r["max_diff"] is not None]
                md32 = [r["max_diff"] for r in rs if r["dtype"] == "fp32"
                        and r["max_diff"] is not None]
                entry = {
                    "pass": ok,
                    "max_diff_fp64": max(md64) if md64 else None,
                    "max_diff_fp32": max(md32) if md32 else None,
                    "n_runs": len(rs),
                    "modes": sorted({"{}:{}".format(r["mode"], r["head"])
                                     for r in rs}),
                    "seeds": sorted({r["seed"] for r in rs}),
                }
                if fid == "R2_forced":
                    f = [r["result"] for r in rs if r["fixture"] == fid]
                    entry["base_semantics_ok"] = all(
                        x.get("base_semantics_ok", False) for x in f)
                    entry["fork_win_ok"] = all(x.get("fork_win_ok", False)
                                               for x in f)
                    entry["reader_semantics_ok"] = all(
                        x.get("reader_semantics_ok", False) for x in f)
                if fid == "F8":
                    f8 = [r["result"] for r in rs if r["fixture"] == fid]
                    entry["count"] = f8[-1].get("count")
                    entry["memory"] = f8[-1].get("memory")
                    entry["latency_status"] = sorted(
                        {x.get("latency_status") for x in f8})
                if fid == "F7" and b == "beats":
                    entry["bias_perm_calls_compared"] = max(
                        (r["result"].get("bias_perm_calls_compared", 0)
                         for r in rs), default=0)
                summary[b][fid] = entry
                metrics[f"{b}_{fid}_pass"] = ok
                metrics[f"{b}_{fid}_fp64"] = entry["max_diff_fp64"]
                metrics[f"{b}_{fid}_fp32"] = entry["max_diff_fp32"]
                if fid == "F8":
                    merged = entry["memory"]["merged"]["packed"]
                    metrics[f"{b}_F8_N"] = entry["count"]["measured"]
                    metrics[f"{b}_F8_params_bytes"] = merged["params_bytes"]
                    metrics[f"{b}_F8_merged_copies_bytes"] = \
                        merged["merged_weight_copies_bytes"]
                    metrics[f"{b}_F8_workspace_bytes"] = merged["workspace_bytes"]
                    metrics[f"{b}_F8_activations_bytes"] = merged["activations_bytes"]
                    metrics[f"{b}_F8_front_end_bytes"] = \
                        merged["front_end_params_bytes"]

        status = "ok" if all_pass else "failed"
        for b in backbones:
            print(f"\n=== {b} ({'short' if short else 'full'}, seeds={seeds}) ===")
            for fid in ALL_FIXTURES:
                if fid not in summary[b]:
                    continue
                e = summary[b][fid]
                print(f"  {fid}: {'PASS' if e['pass'] else 'FAIL'} "
                      f"fp64={e['max_diff_fp64']!r} fp32={e['max_diff_fp32']!r} "
                      f"runs={e['n_runs']}")
        duration = time.time() - t0
        correctness = {
            "run_id": run_id, "status": status, "config": cfg,
            "duration_sec": round(duration, 1),
            "all_pass": all_pass, "summary": summary,
            "results": results,
        }
        with open(os.path.join(out_dir, "correctness.json"), "w") as fh:
            json.dump(correctness, fh, indent=2)
        _append_results(run_id, status, cfg, metrics, seeds, "cpu",
                        duration,
                        "packed F0-F10+PAD+R2 correctness; modes+seeds spec grid")
        print(f"\nRESULT: {status} ({duration:.1f}s) run_id={run_id}")
    except Exception as e:
        duration = time.time() - t0
        status = "failed"
        print(f"RUN FAILED: {type(e).__name__}: {e}")
        try:
            _append_results(run_id, status, cfg, {}, seeds, "cpu", duration,
                            f"failed: {type(e).__name__}: {e}")
        except Exception:
            pass
        raise
    finally:
        sys.stdout, sys.stderr = out_stdout, out_stderr
        log_fh.close()
    sys.exit(0 if status == "ok" else 1)


if __name__ == "__main__":
    main()
