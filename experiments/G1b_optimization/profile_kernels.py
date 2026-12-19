"""G1b work item 1: kernel-level profile (torch.profiler, CUDA sync).

Profiles frozen, packed zero-fork (F=0), packed random F=8 and packed
clustered F=16 for both modalities through the same timed path as G1
(front end + policy stand-in + packed forward).  Produces:

  profile_kernels.csv     annotation/component kernel counts + GPU/launch time
  profile_summary.json    arm totals, kernel categories, idle/launch/sync/alloc
  profile_bottleneck.md   ranked bottleneck table (measured timings)
  profile_trace_*.json    optional raw chrome traces (--save-traces)

Instrumentation uses torch.profiler.record_function ranges around the same
operations as packed.py / the frozen backbone; kernels are attributed through
CUPTI correlation ids in the exported chrome trace.  The original packed path
is reproduced in this script only for profiling (no change to src/cow/packed.py).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

from g1b_common import (
    PolicyStandin, Tee, append_results, assert_gpu6_exclusive, geom_keys,
    git_commit, gpu_snapshot, make_run_dir, new_run_id, p50, set_deterministic_flags,
    setup_cuda_gpu6, wait_gpu6_free,
)


def record(name):
    import torch
    return torch.profiler.record_function(name)


def _category(kernel_name):
    n = kernel_name.lower()
    if "fmha" in n or "attention" in n or "flash" in n or "cutlassf" in n:
        return "attention_kernels"
    if "softmax" in n:
        return "softmax"
    if "sgemm" in n or "gemm" in n or "gemv" in n:
        return "gemm_qkv_out_mlp"
    if "layer_norm" in n or "layernorm" in n:
        return "layernorm"
    if "indexselect" in n or "index_elementwise" in n or "nonzero" in n or "catarray" in n:
        return "gather_index_mask"
    if "memcpy" in n or "memset" in n or "copy" in n:
        return "copy_memcpy"
    if "elementwise" in n or "vectorized" in n or "pointwise" in n or "reduce" in n:
        return "elementwise_bias_residual"
    return "other"


def parse_trace(trace_path, reps=1):
    """Parse chrome trace -> per-annotation kernels/GPU/launch and totals."""
    with open(trace_path) as fh:
        data = json.load(fh)
    events = data.get("traceEvents", data if isinstance(data, list) else [])
    annotations = []
    cpu_ops = []
    runtime = []
    kernels = []
    syncs = 0
    for ev in events:
        ph = ev.get("ph")
        if ph != "X":
            continue
        cat = ev.get("cat", "")
        name = ev.get("name", "")
        ts = ev.get("ts", 0.0)
        dur = ev.get("dur", 0.0)
        tid = ev.get("tid")
        if cat == "user_annotation":
            annotations.append({"name": name, "ts": ts, "dur": dur, "tid": tid})
        elif cat in ("cpu_op", "python_function", "operator"):
            cpu_ops.append({"name": name, "ts": ts, "dur": dur, "tid": tid})
        elif cat == "cuda_runtime":
            runtime.append({"name": name, "ts": ts, "dur": dur, "tid": tid,
                            "corr": (ev.get("args") or {}).get("correlation")})
            if "Synchronize" in name:
                syncs += 1
        elif cat == "kernel":
            kernels.append({"name": name, "ts": ts, "dur": dur, "tid": tid,
                            "corr": (ev.get("args") or {}).get("correlation")})

    # CPU launch timestamp by correlation id
    corr_ts = {}
    for rt in runtime:
        c = rt["corr"]
        if c is not None:
            corr_ts[c] = (rt["ts"], rt["tid"], rt["name"], rt["dur"])

    def assign(tid_match, ts):
        best = None
        for a in annotations:
            if a["tid"] != tid_match:
                continue
            if a["ts"] <= ts <= a["ts"] + max(a["dur"], 1e-6):
                if best is None or a["dur"] < best["dur"]:
                    best = a
        return best["name"] if best is not None else "unattributed"

    ann_kern = defaultdict(lambda: {"kernels": 0, "gpu_ms": 0.0})
    ann_launch = defaultdict(lambda: {"launch_calls": 0, "launch_ms": 0.0})
    unassigned = 0
    cat_gpu = defaultdict(float)
    cat_cnt = defaultdict(int)
    for k in kernels:
        dur_ms = k["dur"] / 1000.0 / reps
        cat = _category(k["name"])
        cat_gpu[cat] += dur_ms
        cat_cnt[cat] += 1
        info = corr_ts.get(k["corr"])
        if info is None:
            ann = "unattributed"
            unassigned += 1
        else:
            rts, rtid, _, _ = info
            ann = assign(rtid, rts)
        ann_kern[ann]["kernels"] += 1
        ann_kern[ann]["gpu_ms"] += dur_ms
    for rt in runtime:
        if "Launch" in rt["name"] or "launch" in rt["name"].lower():
            ann = assign(rt["tid"], rt["ts"])
            ann_launch[ann]["launch_calls"] += 1
            ann_launch[ann]["launch_ms"] += rt["dur"] / 1000.0 / reps
    mem_alloc = sum(1 for o in cpu_ops
                    if o["name"] in ("aten::empty", "aten::empty_strided",
                                     "aten::new_empty", "aten::empty_like"))
    total_kernel_ms = sum(cat_gpu.values())
    return {
        "annotations": {
            name: {**ann_kern[name], **ann_launch.get(
                name, {"launch_calls": 0, "launch_ms": 0.0})}
            for name in set(ann_kern) | set(ann_launch)
        },
        "kernel_categories": {
            c: {"kernels": cat_cnt[c], "gpu_ms": cat_gpu[c]}
            for c in sorted(cat_gpu)
        },
        "total_kernel_ms": total_kernel_ms,
        "total_kernels": len(kernels),
        "syncs": syncs,
        "mem_alloc_calls": mem_alloc,
        "unassigned_kernels": unassigned,
    }


def instrumented_packed_forward(bb, params, raw, weights, policy, geom, F,
                                h0=None, pad=None):
    """Same operations as packed.packed_forward, with record ranges."""
    import torch
    import torch.nn.functional as Fn
    from cow.packed import (pack_states_packed, _live_and_pad, _packed_proj)
    from cow import fixtures

    profile_timings = {}
    with torch.no_grad():
        if h0 is None:
            with record("front_end"):
                h0, pad_auto, _ = bb.front_end(raw)
        else:
            pad_auto = torch.zeros(h0.shape[0], h0.shape[1],
                                   dtype=torch.bool, device=h0.device)
        if pad is None:
            pad = pad_auto
        if F is not None and policy is not None:
            with record("policy"):
                V, reads = policy.run(h0, pad, geom, F, "standin")
        else:
            raise ValueError("profile packed path requires policy/F")
        Vn, padn = _live_and_pad(V, pad)
        with record("pack_meta"):
            meta = pack_states_packed(Vn, padn, params.P, reads=reads,
                                      n_reg=params.P)
        with record("state_init"):
            d = bb.dim
            x = torch.empty((meta.N, d), device=h0.device, dtype=h0.dtype)
            patch_mask = ~meta.is_reg
            if bool(patch_mask.any()):
                x[patch_mask] = h0[0, meta.positions[patch_mask]]
            if meta.n_reg:
                reg_mask = meta.is_reg
                reg_versions = meta.versions[reg_mask]
                regs = torch.stack([params.registers[int(s) - 1].to(x.dtype)
                                    for s in reg_versions.tolist()], dim=0)
                x[reg_mask] = regs
        starts = meta.starts.tolist()
        ends = meta.ends.tolist()
        P = params.P
        H, hd = bb.num_heads, bb.head_dim

        for layer in range(bb.num_layers):
            lw = weights[layer]
            L = f"L{layer}"
            with record(f"{L}/attn_norm"):
                if bb.pre_norm:
                    x_norm = bb.attn_norm(layer)(x)
                else:
                    x_norm = x
            with record(f"{L}/qkv_proj"):
                q = _packed_proj(lw, "q", x_norm, starts, ends, P)
                k = _packed_proj(lw, "k", x_norm, starts, ends, P)
                v = _packed_proj(lw, "v", x_norm, starts, ends, P)
            qh = q.view(meta.N, H, hd)
            kh = k.view(meta.N, H, hd)
            vh = v.view(meta.N, H, hd)
            attn_out = torch.empty((meta.N, d), device=x.device, dtype=x.dtype)
            for vi in range(P):
                a, b = starts[vi], ends[vi]
                if a == b:
                    continue
                ki = meta.key_idx[vi]
                if ki.numel() == 0:
                    attn_out[a:b] = 0
                    continue
                is_reg = bool((meta.q_pos[vi] == -1).all())
                tag = "reg_attention" if is_reg else "patch_attention"
                with record(f"{L}/{tag}_gather"):
                    Q = qh[a:b].permute(1, 0, 2).contiguous()
                    K = kh[ki].permute(1, 0, 2).contiguous()
                    Vh = vh[ki].permute(1, 0, 2).contiguous()
                with record(f"{L}/{tag}_scores"):
                    q_s = Q * bb.scale
                    q_s = q_s * (1.0 / bb.alpha)
                    logits = torch.bmm(q_s, K.transpose(-1, -2))
                    if bb.subtract_max:
                        logits = (logits - logits.max(
                            dim=-1, keepdim=True).values) * bb.alpha
                with record(f"{L}/{tag}_bias_mask"):
                    bias = bb.attention_bias(layer, meta.q_pos[vi],
                                             meta.key_pos[vi], q_s.unsqueeze(0))
                    if bias is not None:
                        logits = logits + bias[0]
                with record(f"{L}/{tag}_softmax"):
                    probs = logits.softmax(dim=-1)
                with record(f"{L}/{tag}_out"):
                    out = torch.bmm(probs, Vh).permute(1, 0, 2).reshape(b - a, d)
                    attn_out[a:b] = out
            with record(f"{L}/out_proj"):
                out_p = _packed_proj(lw, "out", attn_out, starts, ends, P)
            if bb.pre_norm:
                with record(f"{L}/residual"):
                    x = x + out_p
                with record(f"{L}/mlp_norm"):
                    mlp_in = bb.mlp_norm(layer)(x)
                with record(f"{L}/fc1"):
                    h = _packed_proj(lw, "fc1", mlp_in, starts, ends, P)
                with record(f"{L}/act"):
                    h = bb.act(h)
                with record(f"{L}/fc2"):
                    h = _packed_proj(lw, "fc2", h, starts, ends, P)
                with record(f"{L}/residual"):
                    x = x + h
            else:
                with record(f"{L}/residual"):
                    x = x * bb.deep_norm_alpha + out_p
                with record(f"{L}/attn_norm"):
                    x = bb.attn_norm(layer)(x)
                residual = x
                with record(f"{L}/fc1"):
                    h = _packed_proj(lw, "fc1", x, starts, ends, P)
                with record(f"{L}/act"):
                    h = bb.act(h)
                with record(f"{L}/fc2"):
                    h = _packed_proj(lw, "fc2", h, starts, ends, P)
                with record(f"{L}/residual"):
                    x = residual * bb.deep_norm_alpha + h
                with record(f"{L}/mlp_norm"):
                    x = bb.mlp_norm(layer)(x)
        with record("final_norm"):
            fn = bb.final_norm()
            if fn is not None:
                x = fn(x)
        with record("heads"):
            outs = []
            for s in range(1, P + 1):
                ridx = int(meta.reg_idx[s - 1])
                feat = x[ridx]
                outs.append(params.heads[s - 1](feat.unsqueeze(0)))
        return outs


def instrumented_frozen(bb, raw):
    import torch
    with torch.no_grad():
        with record("front_end"):
            h0, _, _ = bb.front_end(raw)
        if bb.kind == "beats":
            with record("frozen_layers"):
                x = h0.transpose(0, 1)
                pos_bias = None
                for layer in bb.model.encoder.layers:
                    x, _, pos_bias = layer(x, need_weights=False,
                                           pos_bias=pos_bias)
                x = x.transpose(0, 1)
        else:
            x = h0
            for i, blk in enumerate(bb.model.blocks):
                with record(f"L{i}/frozen_layer"):
                    x = blk(x)
            with record("final_norm"):
                x = bb.model.norm(x)
        return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--save-traces", action="store_true")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    tag = "profile_smoke" if args.smoke else "profile"
    run_id = new_run_id(tag)
    out_dir = make_run_dir(here, run_id)
    log_fh = open(os.path.join(out_dir, "log.txt"), "w")
    out_stdout, out_stderr = sys.stdout, sys.stderr
    sys.stdout = Tee(out_stdout, log_fh)
    sys.stderr = Tee(out_stderr, log_fh)
    t_start = time.time()

    use_cuda = args.device in ("auto", "cuda") and not args.smoke
    device = None
    device_name = "cpu"
    if use_cuda:
        try:
            device, gpu_name = setup_cuda_gpu6(
                require_free=True, wait_timeout=6 * 3600, log_fn=print)
            device_name = f"cuda:0 ({gpu_name}, physical GPU 6)"
        except Exception as e:
            print(f"GPU6 unavailable/not free: {e}; profile cannot run on GPU")
            device = None
            use_cuda = False
    if device is None:
        import torch
        device = torch.device("cpu")
    set_deterministic_flags()
    provider = "cuda" if device.type == "cuda" else "cpu"
    from torch.profiler import ProfilerActivity, profile

    import torch
    from cow.backbones import wrap_backbone
    from cow.loaders import load_beats, load_vit
    from cow.params import make_params
    from cow.packed import build_packed_weights
    from cow import fixtures

    use_short = bool(args.smoke)
    reps = args.reps if not args.smoke else 1
    cfg = {
        "run_id": run_id, "exp_id": "G1b_optimization", "smoke": args.smoke,
        "git_commit": git_commit(), "device": device_name,
        "reps": reps, "P": 5, "rank": 16, "num_classes": 4,
        "short_input": use_short,
        "arms": ["frozen", "packed_zero_fork", "packed_random_F8",
                 "packed_clustered_F16"],
    }
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)

    csv_rows = []
    summary = {}
    status = "ok"
    try:
        modalities = [("vision", "vit"), ("audio", "beats")]
        for mod, kind in modalities:
            torch.manual_seed(0)
            np.random.seed(0)
            model, _, _ = load_beats("cpu") if kind == "beats" else (
                load_vit("cpu")[0], None, None)
            bb = wrap_backbone(model)
            bb.model.to(device).float()
            raw_cpu, n = fixtures.make_input(bb, 0, short=use_short)
            raw = raw_cpu.to(device).float()
            p_cpu = make_params(bb, P=5, rank=16, num_classes=4,
                                adapter_mode="cumulative", seed=0)
            params = fixtures._params_to(p_cpu, device, torch.float32)
            torch.manual_seed(31)
            policy = PolicyStandin(bb.dim, 5, 64).to(device).float().eval()
            weights = build_packed_weights(bb, params, "merged")
            with torch.no_grad():
                h0_init, pad_init, _ = bb.front_end(raw)
            geoms = {
                "f0": geom_keys(n, 5, "f0", 0).to(device),
                "random_F8": geom_keys(n, 5, "random", 0 + 100 * 8).to(device),
                "clustered_F16": geom_keys(n, 5, "clustered",
                                           0 + 100 * 16).to(device),
            }
            summary[mod] = {}
            arm_specs = [
                ("frozen", None, None),
                ("packed_zero_fork", "f0", 0),
                ("packed_random_F8", "random_F8", 8),
                ("packed_clustered_F16", "clustered_F16", 16),
            ]
            for arm, gkey, F in arm_specs:
                if device.type == "cuda":
                    if not wait_gpu6_free(timeout_s=4 * 3600, log_fn=print):
                        raise RuntimeError("GPU6 busy")
                    assert_gpu6_exclusive()
                snap_before = gpu_snapshot() if device.type == "cuda" else None

                def run_once():
                    if arm == "frozen":
                        return instrumented_frozen(bb, raw)
                    return instrumented_packed_forward(
                        bb, params, raw, weights, policy, geoms[gkey], F,
                        h0=None, pad=None)

                # warmup + cuda sync
                with torch.no_grad():
                    for _ in range(2 if args.smoke else 5):
                        run_once()
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                trace_path = os.path.join(out_dir,
                                          f"trace_{mod}_{arm}.json")
                acts = [ProfilerActivity.CPU]
                if device.type == "cuda":
                    acts.append(ProfilerActivity.CUDA)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                    base_alloc = torch.cuda.memory_allocated(device)
                t0 = time.perf_counter()
                with profile(activities=acts, record_shapes=False,
                             profile_memory=True) as prof:
                    for _ in range(reps):
                        run_once()
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                wall_ms = (time.perf_counter() - t0) * 1000.0 / reps
                if device.type == "cuda":
                    peak = torch.cuda.max_memory_allocated(device)
                    peak_delta = peak - base_alloc
                else:
                    peak = peak_delta = 0
                if args.save_traces or args.smoke:
                    prof.export_chrome_trace(trace_path)
                    parsed = parse_trace(trace_path, reps=reps)
                else:
                    trace_path = os.path.join(out_dir, f"trace_{mod}_{arm}.json")
                    prof.export_chrome_trace(trace_path)
                    parsed = parse_trace(trace_path, reps=reps)
                    if not args.save_traces:
                        try:
                            os.remove(trace_path)
                        except OSError:
                            pass
                gpu_busy = parsed["total_kernel_ms"]
                idle = max(0.0, wall_ms - gpu_busy) if device.type == "cuda" else 0.0
                entry = {
                    "wall_ms": wall_ms,
                    "gpu_busy_ms": gpu_busy,
                    "gpu_idle_ms": idle,
                    "total_kernels": parsed["total_kernels"],
                    "syncs": parsed["syncs"],
                    "mem_alloc_calls": parsed["mem_alloc_calls"],
                    "peak_gpu_alloc_delta_bytes": int(peak_delta),
                    "peak_gpu_alloc_bytes": int(peak),
                    "kernel_categories": parsed["kernel_categories"],
                    "unassigned_kernels": parsed["unassigned_kernels"],
                    "annotations": parsed["annotations"],
                    "device": device_name,
                    "snapshot_before": snap_before,
                    "snapshot_after": gpu_snapshot() if device.type == "cuda" else None,
                }
                summary[mod][arm] = entry
                for aname, vals in parsed["annotations"].items():
                    if "/" in aname and aname.startswith("L"):
                        lpart, comp = aname.split("/", 1)
                        try:
                            layer = int(lpart[1:])
                        except ValueError:
                            layer = "all"
                            comp = aname
                    else:
                        layer = "all"
                        comp = aname
                    csv_rows.append({
                        "run_id": run_id, "modality": mod, "arm": arm,
                        "layer": layer, "component": comp,
                        "kernels": int(vals["kernels"]),
                        "gpu_ms": round(float(vals["gpu_ms"]), 4),
                        "launch_calls": int(vals["launch_calls"]),
                        "launch_ms": round(float(vals["launch_ms"]), 4),
                    })
                print(f"{mod} {arm}: wall={wall_ms:.2f}ms "
                      f"gpu_busy={gpu_busy:.2f}ms idle={idle:.2f}ms "
                      f"kernels={parsed['total_kernels']} "
                      f"syncs={parsed['syncs']} "
                      f"alloc={parsed['mem_alloc_calls']} "
                      f"peak_delta={peak_delta/1e6:.1f}MB")
            del weights, params, policy, bb, model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # write csv
        import csv
        csv_path = os.path.join(out_dir, "profile_kernels.csv")
        fields = ["run_id", "modality", "arm", "layer", "component",
                  "kernels", "gpu_ms", "launch_calls", "launch_ms"]
        with open(csv_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(csv_rows)
        # ranked bottleneck md
        md = ["# G1b kernel profile — ranked bottleneck table\n",
              f"run_id: `{run_id}`, device: {device_name}\n"]
        for mod in ("vision", "audio"):
            if mod not in summary:
                continue
            md.append(f"\n## {mod}\n")
            for arm, e in summary[mod].items():
                md.append(f"\n### {arm} (wall {e['wall_ms']:.2f} ms, "
                          f"GPU busy {e['gpu_busy_ms']:.2f} ms, "
                          f"idle {e['gpu_idle_ms']:.2f} ms, "
                          f"{e['total_kernels']} kernels)\n\n")
                md.append("| component (all layers) | kernels | GPU ms | "
                          "launch calls | launch ms |\n"
                          "|---|---:|---:|---:|---:|\n")
                agg = defaultdict(lambda: [0, 0.0, 0, 0.0])
                for an, v in e["annotations"].items():
                    comp = an.split("/", 1)[1] if (
                        an.startswith("L") and "/" in an) else an
                    agg[comp][0] += v["kernels"]
                    agg[comp][1] += v["gpu_ms"]
                    agg[comp][2] += v["launch_calls"]
                    agg[comp][3] += v["launch_ms"]
                for comp, (k, gms, lc, lms) in sorted(
                        agg.items(), key=lambda kv: -kv[1][1]):
                    md.append(f"| {comp} | {k} | {gms:.3f} | {lc} | "
                              f"{lms:.3f} |\n")
                md.append("\nKernel categories (GPU ms): " + ", ".join(
                    f"{c}={v['gpu_ms']:.2f}" for c, v in sorted(
                        e["kernel_categories"].items(),
                        key=lambda kv: -kv[1]["gpu_ms"])) + "\n")
        with open(os.path.join(out_dir, "profile_bottleneck.md"), "w") as fh:
            fh.write("".join(md))
        with open(os.path.join(out_dir, "profile_summary.json"), "w") as fh:
            json.dump({"run_id": run_id, "config": cfg,
                       "status": status, "summary": summary}, fh, indent=2)
        duration = time.time() - t_start
        metrics = {}
        for mod in summary:
            for arm, e in summary[mod].items():
                metrics[f"{mod}_{arm}"] = {
                    "wall_ms": e["wall_ms"],
                    "gpu_busy_ms": e["gpu_busy_ms"],
                    "gpu_idle_ms": e["gpu_idle_ms"],
                    "kernels": e["total_kernels"],
                    "syncs": e["syncs"],
                    "mem_alloc_calls": e["mem_alloc_calls"],
                    "peak_gpu_alloc_delta_bytes":
                        e["peak_gpu_alloc_delta_bytes"],
                }
        append_results(run_id, status, cfg, metrics, [0],
                       device_name, duration,
                       "torch.profiler kernel-level profile (G1b item 1)")
        print(f"wrote {out_dir}; RESULT ok ({duration:.1f}s)")
    except Exception as e:
        status = "failed"
        duration = time.time() - t_start
        append_results(run_id, status, cfg, {}, [0], device_name, duration,
                       f"failed: {type(e).__name__}: {e}")
        print(f"RESULT failed: {type(e).__name__}: {e}")
        raise
    finally:
        sys.stdout, sys.stderr = out_stdout, out_stderr
        log_fh.close()


if __name__ == "__main__":
    main()
