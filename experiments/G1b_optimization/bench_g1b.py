"""G1b work item 5: latency benchmark campaign.

Same timing boundaries/settings as G1 bench_g1.py (front end + policy
stand-in + packed/optimised pass; CUDA sync around each pass; interleaved
arms within a block; physical GPU 6 exclusive; contention + device identity
logged before/after every block).

Arms:
  frozen              frozen W0 backbone (front end + encoder, eager)
  frozen_graph        same frozen W0 backbone forward with CUDA-graph replay
                      over static input buffers (front end eager, same timing
                      boundaries; like-for-like graph reference)
  opt_reg_eager       specialised zero-fork register-only baseline (eager)
  opt_reg_graph       same with CUDA graph replay (static zero-fork shape)
  packed_original     src/cow/packed.py, merged per-version weights
  opt_packed_eager    optimised general packed path (hybrid shared base,
                      fused QKV, SDPA, batched phases/corrections)
  opt_packed_graph    same with CUDA graph replay (fixed mask/shape)

Outputs under runs/<run_id>/: config.json, latency.csv, latency_blocks.csv,
latency.json, log.txt, pid; appends one line to experiments/results.jsonl.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time

import numpy as np

from g1b_common import (
    PolicyStandin, Tee, append_results, assert_gpu6_exclusive, geom_keys,
    git_commit, gpu_snapshot, make_run_dir, new_run_id, p50, p95, std,
    set_deterministic_flags, setup_cuda_gpu6, time_blocks, wait_gpu6_free,
)


def capture_graph(fn, warmup=5, stream=None):
    import torch
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.no_grad():
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g), torch.no_grad():
        out = fn()
    torch.cuda.synchronize()
    return g, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--blocks", type=int, default=None)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--P-list", default="5")
    ap.add_argument("--F-list", default=None,
                    help="comma list of F; default vision {0,4,8,16}, "
                         "audio {0,4,8,16,32}")
    ap.add_argument("--masks", default="random,clustered")
    ap.add_argument("--arms", default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--short", action="store_true",
                    help="short input (smoke test / mechanism only)")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    tag = args.tag or ("bench_g1b_smoke" if args.smoke else "bench_g1b")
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
    from cow.packed import (PackedMeta, packed_forward, build_packed_weights,
                            pack_states_packed)
    from cow.packed_fast import (
        build_fast_weights, packed_fast_forward, packed_fast_forward_ctx,
        packed_opt_forward, packed_opt_forward_ctx, prepare_fast_context,
        prepare_opt_context)
    from cow import fixtures

    use_short = bool(args.smoke or args.short)
    blocks = args.blocks if args.blocks is not None else (1 if args.smoke else 5)
    iters = args.iters if args.iters is not None else (1 if args.smoke else 500)
    warmup = args.warmup if args.warmup is not None else (0 if args.smoke else 20)
    P_list = [int(x) for x in args.P_list.split(",")]
    masks = [m.strip() for m in args.masks.split(",") if m.strip()]
    all_arms = ["frozen", "frozen_graph", "opt_reg_eager", "opt_reg_graph",
                "packed_original", "opt_packed_eager", "opt_packed_graph"]
    if args.arms == "all":
        arms_req = list(all_arms)
    else:
        arms_req = [a.strip() for a in args.arms.split(",")]
    if not use_cuda:
        arms_req = [a for a in arms_req if "graph" not in a]
    cfg = {
        "run_id": run_id, "exp_id": "G1b_optimization", "smoke": args.smoke,
        "git_commit": git_commit(), "timestamp": time.time(),
        "device": device_name, "short_input": use_short,
        "blocks": blocks, "iters": iters, "warmup": warmup,
        "P_list": P_list, "masks": masks, "arms": arms_req,
        "seed": args.seed, "rank": 16, "num_classes": 4,
        "timed_path": ["front_end", "policy_step(V,reads)",
                       "packed/optimised forward (routing/meta/layers/heads)"],
    }
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)

    summary_rows = []
    block_rows = []
    contention_rows = []
    frozen_graph_correctness = []
    summary = {}
    status = "ok"

    try:
        for mod, kind in (("vision", "vit"), ("audio", "beats")):
            if args.F_list is not None:
                F_grid = [int(x) for x in args.F_list.split(",")]
            elif args.smoke:
                F_grid = [0]
            elif mod == "vision":
                F_grid = [0, 4, 8, 16]
            else:
                F_grid = [0, 4, 8, 16, 32]
            for P in P_list:
                torch.manual_seed(args.seed)
                np.random.seed(args.seed)
                if kind == "beats":
                    model, _, _ = load_beats("cpu")
                else:
                    model, _ = load_vit("cpu")
                bb = wrap_backbone(model)
                bb.model.to(device).float()
                raw_cpu, n = fixtures.make_input(bb, args.seed,
                                                 short=use_short)
                raw = raw_cpu.to(device).float()
                p_cpu = make_params(bb, P=P, rank=16, num_classes=4,
                                    adapter_mode="cumulative", seed=args.seed)
                params = fixtures._params_to(p_cpu, device, torch.float32)
                torch.manual_seed(args.seed + 31)
                policy = PolicyStandin(bb.dim, P, 64).to(device).float().eval()
                weights_merged = build_packed_weights(bb, params, "merged")
                weights_hybrid = build_fast_weights(bb, params, "hybrid")
                with torch.no_grad():
                    h0_init, pad_init, _ = bb.front_end(raw)
                V0 = fixtures.all_reuse_map(n, P).to(device)
                # fast zero-fork context (independent of cell F/mask)
                ctx_fast = prepare_fast_context(
                    bb, params, V0, pad=pad_init, weights=weights_hybrid,
                    weight_mode="hybrid", device=device, dtype=torch.float32)
                h0_buf_fast = h0_init.clone()
                g_fast = z_fast = None
                if "opt_reg_graph" in arms_req:
                    g_fast, z_fast = capture_graph(
                        lambda: packed_fast_forward_ctx(
                            bb, params, ctx_fast, h0_buf_fast))

                def frozen_eager_fn():
                    h0, _, _ = bb.front_end(raw)
                    return fixtures._frozen_encoder(bb, h0)

                h0_buf_frozen = h0_init.clone()
                g_frozen = z_frozen = None
                if "frozen_graph" in arms_req:
                    # Front end stays eager on the same timing boundary (as
                    # in the optimised graph arms; audio fbank is not
                    # CUDA-graph-capturable); the frozen encoder runs as a
                    # CUDA graph over static input buffers.  BEATs relative
                    # position bias is precomputed eagerly (the layer's
                    # compute_bias otherwise does a CPU->GPU copy per call).
                    if kind == "beats":
                        l0 = bb.model.encoder.layers[0]
                        n_tok = h0_init.shape[1]
                        bsz = h0_init.shape[0]
                        with torch.no_grad():
                            pb0 = l0.self_attn.compute_bias(n_tok, n_tok)
                        pb0 = pb0.unsqueeze(0).repeat(bsz, 1, 1, 1).view(
                            bsz * l0.self_attn.num_heads, n_tok, n_tok)

                        def frozen_capture_fn():
                            x = h0_buf_frozen.transpose(0, 1)
                            pos_bias = pb0
                            for layer in bb.model.encoder.layers:
                                x, _, pos_bias = layer(
                                    x, need_weights=False, pos_bias=pos_bias)
                            return x.transpose(0, 1)
                    else:
                        def frozen_capture_fn():
                            return fixtures._frozen_encoder(bb, h0_buf_frozen)
                    g_frozen, z_frozen = capture_graph(frozen_capture_fn)
                    with torch.no_grad():
                        z_eager = frozen_eager_fn()
                        h0_buf_frozen.copy_(h0_init)
                        g_frozen.replay()
                        torch.cuda.synchronize()
                        max_diff = (z_frozen - z_eager).abs().max().item()
                    print(f"[{mod}] frozen_graph max_abs_diff vs eager frozen"
                          f" = {max_diff:.3e}")
                    frozen_graph_correctness.append(
                        {"modality": mod, "max_abs_diff": max_diff})

                cells = []
                for F in F_grid:
                    if F == 0:
                        cell_masks = ["f0"]
                    else:
                        cell_masks = masks
                    for mask in cell_masks:
                        cells.append((F, mask))

                for F, mask in cells:
                    if F == 0:
                        geom = geom_keys(n, P, "f0", args.seed).to(device)
                    else:
                        geom = geom_keys(n, P, mask,
                                         args.seed + 100 * F).to(device)
                    with torch.no_grad():
                        V_cell, reads_cell = policy.run(
                            h0_init, pad_init, geom, F, "standin")
                    ctx_opt = None
                    g_opt = h0_buf_opt = z_opt = None
                    if "opt_packed_graph" in arms_req:
                        ctx_opt = prepare_opt_context(
                            bb, params, V_cell, pad=pad_init,
                            reads=reads_cell, weights=weights_hybrid,
                            weight_mode="hybrid")
                        h0_buf_opt = h0_init.clone()
                        g_opt, z_opt = capture_graph(
                            lambda: packed_opt_forward_ctx(
                                bb, params, ctx_opt, h0_buf_opt))

                    def frozen_graph_fn():
                        h0, _, _ = bb.front_end(raw)
                        h0_buf_frozen.copy_(h0)
                        g_frozen.replay()
                        return z_frozen

                    def original_fn():
                        h0, pad, _ = bb.front_end(raw)
                        V, reads = policy.run(h0, pad, geom, F, "standin")
                        return packed_forward(bb, params, raw, V, pad=pad,
                                              reads=reads, h0=h0,
                                              weights=weights_merged)

                    def opt_reg_eager_fn():
                        h0, pad, _ = bb.front_end(raw)
                        V, reads = policy.run(h0, pad, geom, F, "standin")
                        return packed_fast_forward(
                            bb, params, raw, V0, pad=pad, h0=h0,
                            weights=weights_hybrid, weight_mode="hybrid")

                    def opt_reg_graph_fn():
                        h0, pad, _ = bb.front_end(raw)
                        V, reads = policy.run(h0, pad, geom, F, "standin")
                        h0_buf_fast.copy_(h0)
                        g_fast.replay()
                        return z_fast

                    def opt_packed_eager_fn():
                        h0, pad, _ = bb.front_end(raw)
                        V, reads = policy.run(h0, pad, geom, F, "standin")
                        return packed_opt_forward(
                            bb, params, raw, V, pad=pad, reads=reads, h0=h0,
                            weights=weights_hybrid, weight_mode="hybrid")

                    def opt_packed_graph_fn():
                        h0, pad, _ = bb.front_end(raw)
                        V, reads = policy.run(h0, pad, geom, F, "standin")
                        h0_buf_opt.copy_(h0)
                        g_opt.replay()
                        return z_opt

                    fns = {
                        "frozen": frozen_eager_fn,
                        "frozen_graph": frozen_graph_fn,
                        "opt_reg_eager": opt_reg_eager_fn,
                        "opt_reg_graph": opt_reg_graph_fn,
                        "packed_original": original_fn,
                        "opt_packed_eager": opt_packed_eager_fn,
                        "opt_packed_graph": opt_packed_graph_fn,
                    }
                    arms = [(name, fns[name]) for name in arms_req
                            if name in fns]
                    if not arms:
                        continue
                    t_summary, blks = time_blocks(
                        arms, device, warmup, iters, blocks,
                        log_fn=print,
                        log_prefix=f"[{mod} P={P} F={F} {mask}] ")
                    # per-block ratios vs same block's eager frozen and
                    # graph-captured frozen p95
                    def _block_ratios(ref_name):
                        out_ratios = {}
                        for name, _ in arms:
                            ratios = []
                            for b in blks:
                                rv = b["samples_s"].get(ref_name)
                                if rv is not None:
                                    rp95 = p95(rv)
                                    if rp95 > 0:
                                        ratios.append(
                                            p95(b["samples_s"][name]) / rp95)
                            out_ratios[name] = ratios
                        return out_ratios

                    ratios_frozen = _block_ratios("frozen")
                    ratios_frozen_graph = _block_ratios("frozen_graph")
                    for name, s in t_summary.items():
                        ratios = ratios_frozen.get(name, [])
                        s["p95_ratio_vs_frozen_median"] = (
                            p50(ratios) if ratios else None)
                        s["p95_ratio_vs_frozen_std"] = (
                            std(ratios) if ratios else None)
                        fg_ratios = ratios_frozen_graph.get(name, [])
                        s["p95_ratio_vs_frozen_graph_median"] = (
                            p50(fg_ratios) if fg_ratios else None)
                        s["p95_ratio_vs_frozen_graph_std"] = (
                            std(fg_ratios) if fg_ratios else None)
                        row = {
                            "run_id": run_id, "modality": mod,
                            "backbone": kind, "P": P, "F": F,
                            "mask": mask, "arm": name,
                            "device": device_name,
                            "p50_ms": s["p50_ms_median_of_blocks"],
                            "p50_ms_std": s["p50_ms_std_of_blocks"],
                            "p95_ms": s["p95_ms_median_of_blocks"],
                            "p95_ms_std": s["p95_ms_std_of_blocks"],
                            "pooled_p50_ms": s["pooled_p50_ms"],
                            "pooled_p95_ms": s["pooled_p95_ms"],
                            "p95_ratio_vs_frozen":
                                s["p95_ratio_vs_frozen_median"],
                            "p95_ratio_std":
                                s["p95_ratio_vs_frozen_std"],
                            "p95_ratio_vs_frozen_graph":
                                s["p95_ratio_vs_frozen_graph_median"],
                            "p95_ratio_vs_frozen_graph_std":
                                s["p95_ratio_vs_frozen_graph_std"],
                            "n_blocks": s["n_blocks"],
                            "n_iters_per_block": s["n_iters_per_block"],
                        }
                        summary_rows.append(row)
                        summary[f"{mod}_P{P}_F{F}_{mask}_{name}"] = row
                    for b in blks:
                        contention_rows.append({
                            "run_id": run_id, "modality": mod, "P": P,
                            "F": F, "mask": mask, "block": b["block"],
                            "device": device_name,
                            "snapshot_before": b["snapshot_before"],
                            "snapshot_after": b["snapshot_after"],
                        })
                        fv = b["samples_s"].get("frozen")
                        fp95 = p95(fv) if fv is not None else None
                        fgv = b["samples_s"].get("frozen_graph")
                        fgp95 = p95(fgv) if fgv is not None else None
                        for name, vals in b["samples_s"].items():
                            block_rows.append({
                                "run_id": run_id, "modality": mod, "P": P,
                                "F": F, "mask": mask, "arm": name,
                                "block": b["block"],
                                "p50_ms": p50(vals) * 1e3,
                                "p95_ms": p95(vals) * 1e3,
                                "min_ms": min(vals) * 1e3,
                                "max_ms": max(vals) * 1e3,
                                "p95_ratio_vs_frozen": (
                                    p95(vals) / fp95 if fp95 else None),
                                "p95_ratio_vs_frozen_graph": (
                                    p95(vals) / fgp95 if fgp95 else None),
                                "n_iters": len(vals),
                            })
                    # save block snapshots summary in summary json later
                    del ctx_opt, g_opt, h0_buf_opt
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                del g_fast, ctx_fast, h0_buf_fast, weights_merged, weights_hybrid
                del g_frozen, h0_buf_frozen, params, policy, bb, model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            print(f"done modality {mod} P={P_list}")

        lat_path = os.path.join(out_dir, "latency.csv")
        fields = ["run_id", "modality", "backbone", "P", "F", "mask", "arm",
                  "device", "p50_ms", "p50_ms_std", "p95_ms", "p95_ms_std",
                  "pooled_p50_ms", "pooled_p95_ms", "p95_ratio_vs_frozen",
                  "p95_ratio_std", "p95_ratio_vs_frozen_graph",
                  "p95_ratio_vs_frozen_graph_std", "n_blocks",
                  "n_iters_per_block"]
        with open(lat_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for r in summary_rows:
                w.writerow({k: r.get(k) for k in fields})
        blocks_path = os.path.join(out_dir, "latency_blocks.csv")
        bfields = ["run_id", "modality", "P", "F", "mask", "arm", "block",
                   "p50_ms", "p95_ms", "min_ms", "max_ms",
                   "p95_ratio_vs_frozen", "p95_ratio_vs_frozen_graph",
                   "n_iters"]
        with open(blocks_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=bfields)
            w.writeheader()
            for r in block_rows:
                w.writerow({k: r.get(k) for k in bfields})
        with open(os.path.join(out_dir, "latency.json"), "w") as fh:
            json.dump({"run_id": run_id, "config": cfg, "status": status,
                       "frozen_graph_correctness": frozen_graph_correctness,
                       "summary": summary, "blocks": block_rows},
                      fh, indent=2)
        with open(os.path.join(out_dir, "contention.json"), "w") as fh:
            json.dump({"run_id": run_id, "contention": contention_rows},
                      fh, indent=2)
        duration = time.time() - t_start
        metrics = {k: {"p50_ms": v["p50_ms"], "p95_ms": v["p95_ms"],
                       "p95_ratio_vs_frozen": v["p95_ratio_vs_frozen"],
                       "p95_ratio_std": v["p95_ratio_std"],
                       "p95_ratio_vs_frozen_graph":
                           v["p95_ratio_vs_frozen_graph"],
                       "p95_ratio_vs_frozen_graph_std":
                           v["p95_ratio_vs_frozen_graph_std"]}
                   for k, v in summary.items()}
        append_results(run_id, status, cfg,
                       {"n_cells": len(summary),
                        "frozen_graph_correctness":
                            frozen_graph_correctness,
                        "key_cells": {k: metrics[k] for k in list(metrics)[:40]}},
                       [args.seed], device_name, duration,
                       f"G1b latency campaign ({tag}); interleaved blocks; "
                       "GPU6 exclusive + contention logged")
        print(f"wrote {out_dir}; RESULT ok ({duration:.1f}s)")
    except Exception as e:
        status = "failed"
        duration = time.time() - t_start
        append_results(run_id, status, cfg, {}, [args.seed], device_name,
                       duration, f"failed: {type(e).__name__}: {e}")
        print(f"RESULT failed: {type(e).__name__}: {e}")
        raise
    finally:
        sys.stdout, sys.stderr = out_stdout, out_stderr
        log_fh.close()


if __name__ == "__main__":
    main()
