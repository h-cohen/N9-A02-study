"""G1 packed-pass timing campaign (spec.md "Timing protocol", R3-A).

TIMED path per iteration (batch 1):
  preprocessing front end (bb.front_end on raw)
  -> policy step: fork/read selection producing V and a reader-specific reads
     map [P, n]
  -> packed pass: routing/pack metadata, gather, transformer layers,
     heads and registers (packed_forward with the already-computed h0).

Policy stand-in (deployable-cost, no labels): a small shared scorer over patch
features (h0) plus candidate metadata (availability, producer age, frozen
earlier selector score, candidate kind) for the base/latest candidates at each
phase.  It is a 3-layer shared MLP (d->64, meta 4->64, 64->1) applied to both
candidates at every position/phase; fork geometry (F, random or clustered
contiguous blob) is produced in the policy step from pre-drawn geometry keys
via top-F.  The **fixed-latest control** runs the *same* scorer with the same
feature access/capacity and the same FLOPs, and only fixes the final read
choice to latest (fork still wins); the default stand-in takes argmin of the
two predicted candidate scores.  The scorer's own FLOPs and parameter bytes are
reported so the routing/scorer cost is accounted for.

Arms are interleaved within each block (frozen reference, packed@F0,
packed@random F, packed@clustered F); every arm gets warm-up and >=iters timed
iterations with CUDA synchronization around each pass when on GPU.  p95 ratios
are against the SAME block's frozen-reference p95.  Foreground nvidia-smi
util/mem + other-process PIDs are logged before/after every block.  F grids:
vision {0,4,8,16}, audio {0,4,8,16,32 (mechanism only)}.  Component timers for
F0 are included for profiling if F0 misses the cap.

Smoke: ``uv run python experiments/E02b_packed/bench_g1.py --smoke`` (<2 min,
short 1 s audio, few iterations, full F grid).  GPU use requires at least two
idle GPUs (one chosen, one left idle); otherwise falls back to CPU.
"""

from __future__ import annotations

import argparse
import csv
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
        gpu_out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True).stdout.strip()
        proc_out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True).stdout.strip()
    except Exception:
        return None
    gpus = []
    for line in gpu_out.splitlines():
        if not line.strip():
            continue
        idx, util, mem = [x.strip() for x in line.split(",")[:3]]
        gpus.append({"index": int(idx), "util_pct": float(util),
                     "mem_mib": float(mem)})
    procs = []
    for line in proc_out.splitlines():
        if not line.strip():
            continue
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 2:
            try:
                procs.append({"pid": int(parts[0]), "mem_mib": float(parts[1])})
            except ValueError:
                pass
    own = os.getpid()
    return {"timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "gpus": gpus,
            "processes": procs,
            "other_process_pids": sorted({p["pid"] for p in procs} - {own})}


def _choose_device(requested: str):
    snap = _gpu_snapshot()
    if requested == "cpu":
        return "cpu", "requested_cpu", snap
    idle = []
    if snap:
        idle = [g["index"] for g in snap["gpus"]
                if g["util_pct"] <= 1.0 and g["mem_mib"] < 1024.0]
    if requested == "cuda":
        if not idle:
            raise RuntimeError("requested cuda but no idle GPU found")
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


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True,
                              check=True).stdout.strip()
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
                    help="<2 min smoke: short input, few iters, full F grid")
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cpu", "cuda"])
    ap.add_argument("--iters", type=int, default=None,
                    help="timed iterations per arm per block (>=500 full run)")
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--P", type=int, default=5)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--num-classes", type=int, default=4)
    ap.add_argument("--policy-hidden", type=int, default=64)
    ap.add_argument("--read-rule", default="standin",
                    choices=["standin", "fixed_latest"])
    ap.add_argument("--profile-reps", type=int, default=None)
    ap.add_argument("--no-profile", action="store_true")
    args = ap.parse_args()

    device_name, reason, snap_before = _choose_device(args.device)

    import torch
    import torch.nn as nn
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested cuda but torch.cuda.is_available() is False")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    import numpy as np
    from cow.backbones import wrap_backbone
    from cow.loaders import load_beats, load_vit
    from cow.params import make_params
    from cow.packed import (packed_forward, build_packed_weights,
                            pack_states_packed)
    from cow import fixtures

    class PolicyStandin(nn.Module):
        """Shared small scorer + policy step producing V and reads [P, n]."""

        def __init__(self, dim, P, hidden):
            super().__init__()
            self.P = P
            self.patch_proj = nn.Linear(dim, hidden)
            self.meta_proj = nn.Linear(4, hidden)
            self.score = nn.Linear(hidden, 1)

        def run(self, h0, pad, geom_keys, F, read_rule):
            B, n, _ = h0.shape
            P = self.P
            dev = h0.device
            pad0 = pad[0] if pad.dim() == 2 else pad
            pad0 = pad0.to(dev).bool()
            # 1) policy fork selection from geometry keys (top-F per phase)
            V = torch.zeros((1, n, P), dtype=torch.bool, device=dev)
            V[0, :, 0] = True
            if F > 0:
                keys = geom_keys.clone()
                keys[:, pad0] = -1e9
                idx = torch.topk(keys, F, dim=-1).indices          # [P-1, F]
                rows = torch.arange(P - 1, device=dev).unsqueeze(1)
                rows = rows.expand(-1, F).reshape(-1)
                V[0, idx.reshape(-1), rows + 1] = True
            live = V[0]                                            # [n, P]
            # latest available version per reader (vectorised, no sync)
            latest = torch.zeros((P, n), dtype=torch.long, device=dev)
            cur = torch.zeros(n, dtype=torch.long, device=dev)
            for r in range(P):
                cur = torch.where(live[:, r],
                                  torch.full_like(cur, r + 1), cur)
                latest[r] = cur

            # 2) shared small scorer over patch features + candidate metadata
            patch = torch.tanh(self.patch_proj(h0[0]))             # [n, H]
            prev = torch.zeros((n, 2), device=dev)
            reads = torch.full((P, n), -1, dtype=torch.long, device=dev)
            base_ok = live[:, 0] & (~pad0)
            reads[0] = torch.where(base_ok, torch.ones_like(reads[0]),
                                   torch.full_like(reads[0], -1))
            for r in range(2, P + 1):
                lv = latest[r - 1]
                base_ok = live[:, 0] & (~pad0)
                lat_ok = (lv >= 1) & (~pad0)
                age_b = torch.full((n,), float(r - 1), device=dev)
                age_l = (r - lv.clamp(min=1)).float()
                one = torch.ones(n, device=dev)
                zero = torch.zeros(n, device=dev)
                meta = torch.stack([
                    torch.stack([base_ok.float(), age_b, prev[:, 0], zero], -1),
                    torch.stack([lat_ok.float(), age_l, prev[:, 1], one], -1),
                ], dim=1)                                          # [n, 2, 4]
                hid = torch.tanh(patch.unsqueeze(1) + self.meta_proj(meta))
                s = self.score(hid).squeeze(-1)                    # [n, 2]
                choose_latest = s[:, 1] <= s[:, 0]
                if read_rule == "fixed_latest":
                    choose_latest = torch.ones_like(choose_latest)
                own = live[:, r - 1]
                chosen = torch.where(choose_latest, lv,
                                     torch.ones_like(lv))
                row = torch.where(own, torch.full_like(lv, r), chosen)
                row = torch.where((~own) & (~base_ok) & (lv >= 1), lv, row)
                row = torch.where((~own) & (~base_ok) & (lv < 1),
                                  torch.full_like(row, -1), row)
                row = torch.where(pad0, torch.full_like(row, -1), row)
                reads[r - 1] = row
                prev = s
            return V, reads

    def _geom_keys(n, P, mask_kind, seed):
        g = torch.Generator().manual_seed(seed + 9001)
        if mask_kind == "random":
            return torch.rand((P - 1, n), generator=g)
        if mask_kind == "clustered":
            keys = torch.empty((P - 1, n))
            idx = torch.arange(n).float()
            for p in range(P - 1):
                center = int(torch.randint(0, n, (1,), generator=g))
                keys[p] = -torch.abs(idx - center)
            return keys
        if mask_kind == "f0":
            return torch.zeros((P - 1, n))
        raise ValueError(mask_kind)

    use_short = bool(args.smoke)
    iters = args.iters if args.iters is not None else (2 if args.smoke else 500)
    warmup = args.warmup if args.warmup is not None else (1 if args.smoke else 20)
    profile_reps = (args.profile_reps if args.profile_reps is not None
                    else (1 if args.smoke else 5))
    if not args.smoke and iters < 500:
        print(f"note: full campaign default is >=500 iters; using iters={iters}")
    tag = "bench_g1_smoke" if args.smoke else "bench_g1"
    run_id = f"E02b_packed_{datetime.datetime.now():%Y%m%d-%H%M}_{tag}"
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(here, "runs", run_id)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cpu") if device_name == "cpu" else torch.device("cuda:0")
    t_start = time.time()

    cfg = {
        "run_id": run_id, "exp_id": "E02b_packed",
        "git_commit": _git_commit(),
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "smoke": args.smoke, "device": str(device),
        "device_reason": reason, "iters": iters, "warmup": warmup,
        "seed": args.seed, "P": args.P, "rank": args.rank,
        "num_classes": args.num_classes, "short_input": use_short,
        "read_rule": args.read_rule, "policy_hidden": args.policy_hidden,
        "policy_standin": (
            "shared 3-layer small scorer over patch features + candidate "
            "metadata (availability, producer age, frozen earlier score, "
            "candidate kind), same feature access/capacity/FLOPs as the "
            "fixed-latest control; default stand-in picks argmin(base,latest) "
            "read, fixed_latest control picks latest; fork geometry top-F from "
            "random/clustered keys produced in policy step"),
        "F_grids": {"vision": [0, 4, 8, 16], "audio": [0, 4, 8, 16, 32]},
        "timed_path": ["front_end", "policy_step(V,reads)", "packed_forward "
                       "(routing/gather/layers/heads/registers)"],
        "gpu_snapshot_before": snap_before,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)
    with open(os.path.join(out_dir, "pid"), "w") as fh:
        fh.write(str(os.getpid()) + "\n")
    log_fh = open(os.path.join(out_dir, "log.txt"), "w")
    out_stdout, out_stderr = sys.stdout, sys.stderr
    sys.stdout = _Tee(out_stdout, log_fh)
    sys.stderr = _Tee(out_stderr, log_fh)

    summary = {}
    csv_rows = []
    status = "ok"

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def _interleaved(arms, n_warmup, n_iter):
        # warmup every arm
        with torch.no_grad():
            for _ in range(n_warmup):
                for _, fn in arms:
                    fn()
                    _sync()
            samples = {name: [] for name, _ in arms}
            for _ in range(n_iter):
                for name, fn in arms:
                    _sync()
                    t0 = time.perf_counter()
                    fn()
                    _sync()
                    samples[name].append(time.perf_counter() - t0)
        out = {}
        for name, vals in samples.items():
            s = sorted(vals)
            out[name] = {"p50_s": s[len(s) // 2], "p95_s": _p95(s),
                         "min_s": s[0], "max_s": s[-1],
                         "n_iters": len(s)}
        return out

    try:
        modalities = [("vision", "vit"), ("audio", "beats")]
        F_GRIDS = {"vision": [0, 4, 8, 16], "audio": [0, 4, 8, 16, 32]}
        for mod_name, kind in modalities:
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
            p_cpu = make_params(bb, P=args.P, rank=args.rank,
                                num_classes=args.num_classes,
                                adapter_mode="cumulative", seed=args.seed)
            params = fixtures._params_to(p_cpu, device, torch.float32)
            torch.manual_seed(args.seed + 31)
            policy = PolicyStandin(bb.dim, args.P, args.policy_hidden).to(
                device).float().eval()
            policy_params = sum(p.numel() for p in policy.parameters())
            policy_params_bytes = policy_params * 4
            # analytic scorer FLOPs per forward (patch projection + P-1 phases
            # scoring both candidates)
            policy_flops = (2 * n * bb.dim * args.policy_hidden +
                            (args.P - 1) * (2 * n * 2 * 4 * args.policy_hidden +
                                             2 * n * 2 * args.policy_hidden))
            weights = build_packed_weights(bb, params, "merged")
            with torch.no_grad():
                h0_init, pad_init, _ = bb.front_end(raw)
            pad_init = pad_init.to(device)

            summary[mod_name] = {
                "n_tokens": int(n), "policy_params": policy_params,
                "policy_params_bytes": policy_params_bytes,
                "policy_flops_estimate": policy_flops,
                "blocks": {},
            }
            print(f"\n=== {mod_name} ({kind}) n={n} policy_params={policy_params} "
                  f"policy_flops~{policy_flops/1e6:.2f}M ===")

            for F in F_GRIDS[mod_name]:
                block_start_snap = _gpu_snapshot()
                # geometry keys per mask kind for this F block
                geoms = {"f0": _geom_keys(n, args.P, "f0", args.seed).to(device)}
                if F > 0:
                    geoms["random"] = _geom_keys(n, args.P, "random",
                                                 args.seed + 100 * F).to(device)
                    geoms["clustered"] = _geom_keys(
                        n, args.P, "clustered", args.seed + 100 * F).to(device)

                def make_packed_fn(keys, F_sel):
                    def fn():
                        h0, pad, _ = bb.front_end(raw)
                        V, reads = policy.run(h0, pad, keys, F_sel,
                                              args.read_rule)
                        return packed_forward(bb, params, raw, V, pad=pad,
                                              reads=reads, h0=h0,
                                              weights=weights)
                    return fn

                def frozen_fn():
                    h0, _, _ = bb.front_end(raw)
                    return fixtures._frozen_encoder(bb, h0)

                arms = [("frozen", frozen_fn),
                        ("packed_F0", make_packed_fn(geoms["f0"], 0))]
                if F > 0:
                    arms.append((f"packed_random_F{F}",
                                 make_packed_fn(geoms["random"], F)))
                    arms.append((f"packed_clustered_F{F}",
                                 make_packed_fn(geoms["clustered"], F)))

                times = _interleaved(arms, warmup, iters)
                frozen_p95 = times["frozen"]["p95_s"]
                for name, t in times.items():
                    t["p95_ratio_vs_frozen_p95"] = t["p95_s"] / frozen_p95
                    t["p50_ratio_vs_frozen_p50"] = \
                        t["p50_s"] / times["frozen"]["p50_s"]

                # memory/params (Z4) for representative mask at this F
                rep_keys = geoms["random"] if F > 0 else geoms["f0"]
                prev_read_rule = args.read_rule
                with torch.no_grad():
                    V_rep, reads_rep = policy.run(h0_init, pad_init, rep_keys,
                                                  F, prev_read_rule)
                meta = pack_states_packed(V_rep[0], pad_init[0], args.P,
                                          reads=reads_rep)
                mem = fixtures.packed_memory_breakdown(
                    bb, params, meta, n, torch.float32, "merged")
                block_end_snap = _gpu_snapshot()
                contention = {"before": block_start_snap,
                              "after": block_end_snap}
                block_entry = {
                    "F": F, "arms": times, "memory": mem,
                    "N_packed": int(meta.N),
                    "contention": contention,
                    "device": str(device),
                }
                summary[mod_name]["blocks"][str(F)] = block_entry
                for name, t in times.items():
                    row = {
                        "run_id": run_id, "modality": mod_name,
                        "backbone": kind, "F": F, "arm": name,
                        "p50_ms": t["p50_s"] * 1e3,
                        "p95_ms": t["p95_s"] * 1e3,
                        "p95_ratio_vs_frozen": t["p95_ratio_vs_frozen_p95"],
                        "n_iters": t["n_iters"], "device": str(device),
                    }
                    csv_rows.append(row)
                msg = (f"{mod_name} F={F:>2} N={meta.N}: " +
                       " ".join(f"{name}={t['p95_s']*1e3:.2f}ms"
                                f"({t['p95_ratio_vs_frozen_p95']:.2f}x)"
                                for name, t in times.items()))
                print(msg)

            # per-component timers for F0 (profiling when F0 misses cap)
            if not args.no_profile:
                geoms_f0 = _geom_keys(n, args.P, "f0", args.seed).to(device)
                comps = []
                with torch.no_grad():
                    for _ in range(profile_reps):
                        _sync()
                        t0 = time.perf_counter()
                        h0, pad, _ = bb.front_end(raw)
                        _sync()
                        t_front = time.perf_counter() - t0
                        t0 = time.perf_counter()
                        V, reads = policy.run(h0, pad, geoms_f0, 0,
                                              args.read_rule)
                        _sync()
                        t_policy = time.perf_counter() - t0
                        prof = {}
                        t0 = time.perf_counter()
                        packed_forward(bb, params, raw, V, pad=pad,
                                       reads=reads, h0=h0, weights=weights,
                                       profile_timings=prof)
                        _sync()
                        t_total = time.perf_counter() - t0
                        entry = {"front_end_s": t_front,
                                 "policy_s": t_policy}
                        for k, v in prof.items():
                            if k != "front_end":
                                entry[f"{k}_s"] = v
                        entry["packed_total_s"] = t_total
                        entry["total_s"] = t_front + t_policy + t_total
                        comps.append(entry)
                keys = sorted({k for c in comps for k in c})
                component_summary = {
                    k: sorted(c.get(k, 0.0) for c in comps)[len(comps) // 2]
                    for k in keys}
                summary[mod_name]["component_timers_F0"] = {
                    "reps": profile_reps,
                    "median_s": component_summary,
                    "runs": comps,
                }
                print(f"{mod_name} components(F0): " +
                      " ".join(f"{k}={v*1e3:.2f}ms"
                               for k, v in component_summary.items()))
            del weights, params, policy, bb, model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        snap_after = _gpu_snapshot()
        duration = time.time() - t_start
        result = {
            "run_id": run_id, "status": status, "config": cfg,
            "summary": summary, "gpu_snapshot_after": snap_after,
            "duration_sec": round(duration, 1),
        }
        with open(os.path.join(out_dir, "bench_g1.json"), "w") as fh:
            json.dump(result, fh, indent=2)
        csv_path = os.path.join(out_dir, "latency.csv")
        fields = ["run_id", "modality", "backbone", "F", "arm", "p50_ms",
                  "p95_ms", "p95_ratio_vs_frozen", "n_iters", "device"]
        with open(csv_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(csv_rows)
        metrics = {}
        for mod_name in ("vision", "audio"):
            if mod_name not in summary:
                continue
            for F, blk in summary[mod_name]["blocks"].items():
                metrics[f"{mod_name}_F{F}"] = {
                    arm: {"p50_ms": t["p50_s"] * 1e3,
                          "p95_ms": t["p95_s"] * 1e3,
                          "p95_ratio_vs_frozen":
                              t["p95_ratio_vs_frozen_p95"]}
                    for arm, t in blk["arms"].items()}
        _append_results(run_id, status, cfg, metrics, str(device), duration,
                        f"G1 timing protocol ({tag}); interleaved blocks; "
                        "contention logged")
        print(f"wrote {os.path.join(out_dir, 'bench_g1.json')} and {csv_path}")
        print(f"RESULT: {status} ({duration:.1f}s, device={device}, {reason})")
    except Exception as e:
        status = "failed"
        duration = time.time() - t_start
        result = {"run_id": run_id, "status": status, "config": cfg,
                  "error": f"{type(e).__name__}: {e}", "summary": summary,
                  "gpu_snapshot_after": _gpu_snapshot(),
                  "duration_sec": round(duration, 1)}
        with open(os.path.join(out_dir, "bench_g1.json"), "w") as fh:
            json.dump(result, fh, indent=2)
        try:
            _append_results(run_id, status, cfg, summary, str(device),
                            duration, f"failed: {type(e).__name__}: {e}")
        except Exception:
            pass
        print(f"RESULT: failed: {type(e).__name__}: {e}")
        raise
    finally:
        sys.stdout, sys.stderr = out_stdout, out_stderr
        log_fh.close()


if __name__ == "__main__":
    main()
