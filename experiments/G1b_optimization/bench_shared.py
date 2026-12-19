"""G1b work item 3: shared projections A/B/C + hybrid + memory accounting.

Benchmarks projection representations:
  A_original : packed.py current merged per-version weights (P dense copies)
  A_merged   : optimised pass, materialised per-version weights (same P copies)
  B_shared   : shared dense base W0 + applicable low-rank corrections, per block
  C_grouped  : shared dense base W0 + grouped/batched low-rank corrections
  hybrid     : phase-1 merged base W1 (1 dense copy replaces W0) + grouped
               low-rank register/version deltas (no P dense copies) -- the
               chosen optimised representation
  frozen     : frozen backbone baseline

Measures resident parameter bytes, trainable bytes, materialised deployment
weights, persistent plan buffers, activation estimate, metadata/temp
workspace, measured peak GPU memory, and end-to-end latency (same timing
boundaries as G1: front end + policy + model).  A/B/C/hybrid all receive
exactly their producer version's corrections (verified in tests).

Writes shared_proj.csv, memory.csv, summary json and a markdown table under
runs/<run_id>/ and appends one line to experiments/results.jsonl.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

from g1b_common import (
    PolicyStandin, Tee, append_results, assert_gpu6_exclusive, geom_keys,
    git_commit, gpu_snapshot, make_run_dir, new_run_id, p50, p95,
    set_deterministic_flags, setup_cuda_gpu6, time_blocks, wait_gpu6_free,
)


def _plan_bytes(plan, exclude_ptrs):
    seen = set()
    total = 0
    count = 0

    def walk(x):
        nonlocal total, count
        import torch
        if torch.is_tensor(x):
            ptr = x.data_ptr()
            if ptr in exclude_ptrs or ptr in seen:
                return
            seen.add(ptr)
            total += x.numel() * x.element_size()
            count += 1
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)

    walk(plan)
    return total, count


def _excluded_ptrs(bb, params):
    ptrs = set()
    for p in bb.model.parameters():
        ptrs.add(p.data_ptr())
    if params is not None:
        for key in params.loras:
            for A, B in params.loras[key]:
                ptrs.add(A.data_ptr())
                ptrs.add(B.data_ptr())
        for r in params.registers:
            ptrs.add(r.data_ptr())
        for h in params.heads:
            for p in h.parameters():
                ptrs.add(p.data_ptr())
    return ptrs


def _projection_numels(bb):
    proj_w = 0
    proj_b = 0
    for layer in range(bb.num_layers):
        for key in ("q", "k", "v", "out", "fc1", "fc2"):
            W, b = bb.proj(layer, key)
            proj_w += W.numel()
            proj_b += b.numel() if b is not None else 0
    return proj_w, proj_b


def math_accounting(bb, params, dtype):
    import torch
    es = torch.tensor([], dtype=dtype).element_size()
    model_numel = sum(p.numel() for p in bb.model.parameters())
    proj_w, proj_b = _projection_numels(bb)
    nonproj = model_numel - proj_w - proj_b
    adapters_all = sum(A.numel() + B.numel()
                       for key in params.loras
                       for A, B in params.loras[key])
    adapters_phase = (sum(A.numel() + B.numel()
                          for key in params.loras
                          for A, B in params.loras[key][:1]))
    regs = sum(r.numel() for r in params.registers)
    heads = sum(p.numel() for h in params.heads for p in h.parameters())
    P = params.P
    if params.adapter_mode == "cumulative":
        hybrid_adapter_phases = max(P - 1, 0)
    else:
        hybrid_adapter_phases = P if P > 1 else 0
    hybrid_adapters = adapters_phase * hybrid_adapter_phases
    return {
        "element_size": es,
        "model_numel": model_numel,
        "proj_w_numel": proj_w, "proj_b_numel": proj_b,
        "nonproj_numel": nonproj,
        "adapters_numel": adapters_all,
        "adapters_phase_numel": adapters_phase,
        "regs_numel": regs, "heads_numel": heads,
        "P": P,
        "trainable_numel": adapters_all + regs + heads,
        "math_total_numel": model_numel + adapters_all + regs + heads,
        "mode_numels": {
            "A": {"dense_proj": P * proj_w, "adapters": 0},
            "B": {"dense_proj": proj_w, "adapters": adapters_all},
            "C": {"dense_proj": proj_w, "adapters": adapters_all},
            "hybrid": {"dense_proj": proj_w,
                       "adapters": hybrid_adapters},
        },
    }


def analytic_work(bb, params, meta, n, dtype):
    import torch
    es = torch.tensor([], dtype=dtype).element_size()
    d, H, hd, ffn = bb.dim, bb.num_heads, bb.head_dim, bb.ffn_dim
    P = params.P
    N = int(meta.N)
    meta_bytes = sum(t.numel() * t.element_size() for t in (
        meta.positions, meta.versions, meta.is_reg, meta.state_index,
        meta.reads, meta.starts, meta.ends, meta.reg_idx))
    meta_bytes += sum(t.numel() * t.element_size()
                      for lst in (meta.key_idx, meta.pool_idx, meta.q_pos,
                                  meta.key_pos) for t in lst)
    max_gather = 0
    max_logits = 0
    for r in range(P):
        nk = meta.key_idx[r].numel()
        max_gather = max(max_gather, 2 * H * nk * hd * es)
        nq = int(meta.ends[r].item() - meta.starts[r].item())
        max_logits = max(max_logits, H * nq * nk * es)
    attn_peak = (8 * N * d) * es + max_logits
    mlp_peak = (N * ffn + N * d) * es
    activations = (N * d + n * d) * es + max(attn_peak, mlp_peak)
    workspace = meta_bytes + max_gather + max_logits
    return {
        "N": N,
        "metadata_workspace_bytes": int(meta_bytes),
        "max_gather_logits_bytes": int(max_gather + max_logits),
        "temp_workspace_bytes_analytic": int(workspace),
        "activation_bytes_analytic": int(activations),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--blocks", type=int, default=None)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=None)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    tag = "shared_smoke" if args.smoke else "shared_proj"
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
            print(f"GPU6 unavailable/not free: {e}")
            use_cuda = False
    if device is None:
        import torch
        device = torch.device("cpu")
    set_deterministic_flags()
    import torch
    from cow.backbones import wrap_backbone
    from cow.loaders import load_beats, load_vit
    from cow.params import make_params
    from cow.packed import packed_forward, build_packed_weights
    from cow.packed_fast import (build_fast_weights, packed_fast_forward,
                                 packed_opt_forward)
    from cow import fixtures

    use_short = bool(args.smoke)
    n_blocks = args.blocks if args.blocks is not None else (1 if args.smoke else 3)
    iters = args.iters if args.iters is not None else (2 if args.smoke else 100)
    warmup = args.warmup if args.warmup is not None else (1 if args.smoke else 10)

    cfg = {
        "run_id": run_id, "exp_id": "G1b_optimization",
        "smoke": args.smoke, "git_commit": git_commit(),
        "device": device_name, "blocks": n_blocks, "iters": iters,
        "warmup": warmup, "P": 5, "rank": 16, "num_classes": 4,
        "short_input": use_short, "seed": 0,
        "modes": ["A_original", "A_merged", "B_shared", "C_grouped",
                  "hybrid"],
    }
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)

    latency_rows = []
    memory_rows = []
    summary = {}
    status = "ok"

    try:
        for mod, kind in (("vision", "vit"), ("audio", "beats")):
            torch.manual_seed(0)
            np.random.seed(0)
            if kind == "beats":
                model, _, _ = load_beats("cpu")
            else:
                model, _ = load_vit("cpu")
            bb = wrap_backbone(model)
            bb.model.to(device).float()
            raw_cpu, n = fixtures.make_input(bb, 0, short=use_short)
            raw = raw_cpu.to(device).float()
            p_cpu = make_params(bb, P=5, rank=16, num_classes=4,
                                adapter_mode="cumulative", seed=0)
            params = fixtures._params_to(p_cpu, device, torch.float32)
            torch.manual_seed(31)
            policy = PolicyStandin(bb.dim, 5, 64).to(device).float().eval()
            with torch.no_grad():
                h0_init, pad_init, _ = bb.front_end(raw)
            acct = math_accounting(bb, params, torch.float32)
            es = acct["element_size"]
            summary[mod] = {"accounting": acct, "memory": {}, "latency": {}}
            ex_ptrs = _excluded_ptrs(bb, params)

            # Build geometry / maps for F=0 and F=8 random
            maps = {}
            for key, F in (("F0", 0), ("random_F8", 8)):
                geom = geom_keys(n, 5, "f0" if F == 0 else "random",
                                 0 + 100 * F).to(device)
                with torch.no_grad():
                    V, reads = policy.run(h0_init, pad_init, geom, F,
                                          "standin")
                meta = fixtures.pack_states_packed(
                    V[0], pad_init[0], 5, reads=reads)
                maps[key] = {"F": F, "geom": geom, "V": V, "reads": reads,
                             "meta": meta}

            # Latency arms: frozen, A_original, A_merged, B, C, hybrid, fast
            for map_key in ("F0", "random_F8"):
                m = maps[map_key]
                F = m["F"]
                plan_Aorig = build_packed_weights(bb, params, "merged")
                plans = {
                    "A_original": ("packed", plan_Aorig),
                    "A_merged": ("opt", build_fast_weights(bb, params, "merged")),
                    "B_shared": ("opt", build_fast_weights(bb, params, "shared")),
                    "C_grouped": ("opt", build_fast_weights(bb, params, "grouped")),
                    "hybrid": ("opt", build_fast_weights(bb, params, "hybrid")),
                }

                def make_fn(mode, kind_, plan):
                    def fn():
                        h0, pad, _ = bb.front_end(raw)
                        V, reads = policy.run(h0, pad, m["geom"], F,
                                              "standin")
                        if kind_ == "packed":
                            return packed_forward(bb, params, raw, V,
                                                  pad=pad, reads=reads,
                                                  h0=h0, weights=plan)
                        return packed_opt_forward(bb, params, raw, V,
                                                  pad=pad, reads=reads,
                                                  h0=h0, weights=plan,
                                                  weight_mode=mode)
                    return fn

                arms = [("frozen", lambda: fixtures._frozen_encoder(
                    bb, bb.front_end(raw)[0]))]
                for mode, (kind_, plan) in plans.items():
                    arms.append((mode, make_fn(mode, kind_, plan)))
                if F == 0:
                    wf = plans["hybrid"][1]
                    arms.append(("fast_reg_hybrid", lambda: packed_fast_forward(
                        bb, params, raw, m["V"], pad=pad_init,
                        h0=bb.front_end(raw)[0], weights=wf,
                        weight_mode="hybrid", reads=m["reads"])))

                t_summary, blocks = time_blocks(
                    arms, device, warmup, iters, n_blocks,
                    log_fn=print, log_prefix=f"[{mod} {map_key}] ")
                frozen_p95 = t_summary["frozen"]["p95_ms_median_of_blocks"]
                for arm, s in t_summary.items():
                    ratio_p95 = None
                    if frozen_p95 > 0:
                        ratio_p95 = s["p95_ms_median_of_blocks"] / frozen_p95
                    entry = {
                        "run_id": run_id, "modality": mod, "map": map_key,
                        "F": F, "arm": arm, "device": device_name,
                        "p50_ms_median": s["p50_ms_median_of_blocks"],
                        "p50_ms_std": s["p50_ms_std_of_blocks"],
                        "p95_ms_median": s["p95_ms_median_of_blocks"],
                        "p95_ms_std": s["p95_ms_std_of_blocks"],
                        "pooled_p50_ms": s["pooled_p50_ms"],
                        "pooled_p95_ms": s["pooled_p95_ms"],
                        "p95_ratio_vs_frozen": ratio_p95,
                        "n_blocks": s["n_blocks"],
                        "n_iters_per_block": s["n_iters_per_block"],
                    }
                    latency_rows.append(entry)
                    summary[mod]["latency"][f"{map_key}_{arm}"] = entry

                # ---- memory measurement for each representation (F0 only)
                if map_key == "F0":
                    meta = m["meta"]
                    work = analytic_work(bb, params, meta, n, torch.float32)
                    # frozen memory row (peak measured over forward)
                    if device.type == "cuda":
                        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
                        with torch.no_grad():
                            _ = fixtures._frozen_encoder(bb, h0_init)
                            torch.cuda.synchronize()
                            base_f = torch.cuda.memory_allocated(device)
                            torch.cuda.reset_peak_memory_stats(device)
                            _ = fixtures._frozen_encoder(bb, h0_init)
                            torch.cuda.synchronize()
                            peak_f = torch.cuda.max_memory_allocated(device)
                        meas_peak_f = int(peak_f)
                        meas_delta_f = int(peak_f - base_f)
                    else:
                        meas_peak_f = meas_delta_f = 0
                    memory_rows.append({
                        "run_id": run_id, "modality": mod, "representation": "frozen",
                        "math_param_bytes": int(acct["model_numel"] * es),
                        "trainable_param_bytes": 0,
                        "deployment_dense_proj_bytes": int(acct["proj_w_numel"] * es),
                        "deployment_adapter_bytes": 0,
                        "deployment_total_bytes": int(acct["model_numel"] * es),
                        "plan_persistent_buffers_bytes": 0,
                        "plan_persistent_tensors": 0,
                        "metadata_workspace_bytes": 0,
                        "temp_workspace_bytes_analytic": 0,
                        "activation_bytes_analytic": int(
                            fixtures._frozen_activation_bytes(bb, n, torch.float32)),
                        "forward_peak_delta_bytes_measured": meas_delta_f,
                        "peak_gpu_alloc_bytes_measured": meas_peak_f,
                        "N_states": int(meta.N),
                    })
                    # free all simultaneously-built latency plans first so
                    # each representation's memory is measured in isolation
                    del plans, plan_Aorig
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    plan_factories = {
                        "A_original": lambda: (
                            "packed", build_packed_weights(bb, params, "merged")),
                        "A_merged": lambda: (
                            "opt", build_fast_weights(bb, params, "merged")),
                        "B_shared": lambda: (
                            "opt", build_fast_weights(bb, params, "shared")),
                        "C_grouped": lambda: (
                            "opt", build_fast_weights(bb, params, "grouped")),
                        "hybrid": lambda: (
                            "opt", build_fast_weights(bb, params, "hybrid")),
                    }
                    for mode in ("A_original", "A_merged", "B_shared",
                                 "C_grouped", "hybrid"):
                        kind_, plan = plan_factories[mode]()
                        # map representation to math mode item for deployment
                        ak = {"A_original": "A", "A_merged": "A",
                              "B_shared": "B", "C_grouped": "C",
                              "hybrid": "hybrid"}[mode]
                        pbytes, ptensors = _plan_bytes(plan, ex_ptrs)
                        mn = acct["mode_numels"][ak]
                        dep_dense = mn["dense_proj"] * es
                        dep_ad = mn["adapters"] * es
                        dep_total = int((acct["nonproj_numel"]
                                         + mn["dense_proj"] + acct["proj_b_numel"]
                                         + mn["adapters"] + acct["regs_numel"]
                                         + acct["heads_numel"]) * es)
                        if device.type == "cuda":
                            gc.collect(); torch.cuda.empty_cache()
                            torch.cuda.synchronize()
                            with torch.no_grad():
                                fn = make_fn(mode, kind_, plan)
                                fn()  # warm once
                                torch.cuda.synchronize()
                                base_alloc = torch.cuda.memory_allocated(device)
                                torch.cuda.reset_peak_memory_stats(device)
                                fn()
                                torch.cuda.synchronize()
                                peak = torch.cuda.max_memory_allocated(device)
                            meas_peak = int(peak)
                            meas_delta = int(peak - base_alloc)
                        else:
                            meas_peak = meas_delta = 0
                        memory_rows.append({
                            "run_id": run_id, "modality": mod,
                            "representation": mode,
                            "math_param_bytes": int(
                                acct["math_total_numel"] * es),
                            "trainable_param_bytes": int(
                                acct["trainable_numel"] * es),
                            "deployment_dense_proj_bytes": int(dep_dense),
                            "deployment_adapter_bytes": int(dep_ad),
                            "deployment_total_bytes": dep_total,
                            "plan_persistent_buffers_bytes": int(pbytes),
                            "plan_persistent_tensors": ptensors,
                            "metadata_workspace_bytes": work[
                                "metadata_workspace_bytes"],
                            "temp_workspace_bytes_analytic": work[
                                "temp_workspace_bytes_analytic"],
                            "activation_bytes_analytic": work[
                                "activation_bytes_analytic"],
                            "forward_peak_delta_bytes_measured": meas_delta,
                            "peak_gpu_alloc_bytes_measured": meas_peak,
                            "N_states": work["N"],
                        })
                        print(f"{mod} mem {mode}: deploy_total="
                              f"{dep_total/1e6:.2f}MB plan_buf="
                              f"{pbytes/1e6:.2f}MB peak_total="
                              f"{meas_peak/1e6:.2f}MB delta="
                              f"{meas_delta/1e6:.2f}MB")
                        if device.type == "cuda":
                            del fn
                        del plan
                        gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                if map_key != "F0":
                    del plan_Aorig, plans
            del params, policy, bb, model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        import csv
        lat_path = os.path.join(out_dir, "shared_proj.csv")
        lat_fields = ["run_id", "modality", "map", "F", "arm", "p50_ms_median",
                      "p50_ms_std", "p95_ms_median", "p95_ms_std",
                      "pooled_p50_ms", "pooled_p95_ms",
                      "p95_ratio_vs_frozen", "n_blocks", "n_iters_per_block",
                      "device"]
        with open(lat_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=lat_fields)
            w.writeheader()
            for row in latency_rows:
                w.writerow({k: row.get(k) for k in lat_fields})
        mem_path = os.path.join(out_dir, "memory.csv")
        mem_fields = list(memory_rows[0].keys()) if memory_rows else []
        with open(mem_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=mem_fields)
            w.writeheader()
            w.writerows(memory_rows)
        md = ["# G1b shared projections & memory\n",
              f"run_id: `{run_id}`, device: {device_name}\n",
              "\n## Memory (F=0, full input)\n",
              "| modality | representation | deploy_total MB | plan buffers MB "
              "| activation (analytic) MB | temp workspace (analytic) MB "
              "| peak delta MB | peak total MB |\n"
              "|---|---|---:|---:|---:|---:|---:|---:|\n"]
        for r in memory_rows:
            md.append(
                f"| {r['modality']} | {r['representation']} | "
                f"{r['deployment_total_bytes']/1e6:.2f} | "
                f"{r['plan_persistent_buffers_bytes']/1e6:.2f} | "
                f"{r['activation_bytes_analytic']/1e6:.2f} | "
                f"{r['temp_workspace_bytes_analytic']/1e6:.2f} | "
                f"{r['forward_peak_delta_bytes_measured']/1e6:.2f} | "
                f"{r['peak_gpu_alloc_bytes_measured']/1e6:.2f} |\n")
        md.append("\n## Latency (p95 ms, ratio vs same-block frozen p95)\n")
        md.append("| modality | map | arm | p50 | p95 | p95 ratio |\n"
                  "|---|---|---|---:|---:|---:|\n")
        for r in latency_rows:
            md.append(
                f"| {r['modality']} | {r['map']} | {r['arm']} | "
                f"{r['p50_ms_median']:.2f} | {r['p95_ms_median']:.2f} | "
                f"{r['p95_ratio_vs_frozen']:.2f} |\n")
        with open(os.path.join(out_dir, "shared_proj.md"), "w") as fh:
            fh.write("".join(md))
        with open(os.path.join(out_dir, "shared_summary.json"), "w") as fh:
            json.dump({"run_id": run_id, "config": cfg, "status": status,
                       "summary": summary,
                       "latency": latency_rows, "memory": memory_rows},
                      fh, indent=2)
        duration = time.time() - t_start
        metrics = {
            "memory_F0": {f"{r['modality']}_{r['representation']}": {
                "deployment_total_bytes": r["deployment_total_bytes"],
                "plan_persistent_buffers_bytes":
                    r["plan_persistent_buffers_bytes"],
                "forward_peak_delta_bytes":
                    r["forward_peak_delta_bytes_measured"],
                "peak_gpu_alloc_bytes": r["peak_gpu_alloc_bytes_measured"],
            } for r in memory_rows},
            "latency": {f"{r['modality']}_{r['map']}_{r['arm']}": {
                "p50_ms": r["p50_ms_median"], "p95_ms": r["p95_ms_median"],
                "p95_ratio_vs_frozen": r["p95_ratio_vs_frozen"],
            } for r in latency_rows},
        }
        append_results(run_id, status, cfg, metrics, [0], device_name,
                       duration,
                       "G1b item 3 shared projections A/B/C + hybrid + memory")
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
