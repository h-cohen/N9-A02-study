"""G1b per-optimisation effect table (work items 2-4).

Focused ablation (interleaved blocks, GPU6 exclusive, same timed path) of:
  * projection representations A merged / B shared / C grouped / hybrid
  * SDPA vs explicit packed attention
  * cached-bias/batched-phase optimised general path vs original packed
  * prepared static context + preallocated workspace (ctx eager) and CUDA graph
  * torch.compile (evaluated when available)
  * fast zero-fork specialised path (eager and graph)
Each variant is compared numerically with the reference/original packed output
for the same map; fp64 correctness is covered by tests/test_packed_fast.py and
tests/test_packed.py.

Writes opt_effects.csv / opt_effects.json / opt_effects.md and one ledger line.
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
    PolicyStandin, Tee, append_results, geom_keys, git_commit, gpu_snapshot,
    make_run_dir, new_run_id, p50, p95, set_deterministic_flags,
    setup_cuda_gpu6, time_blocks,
)


def capture_graph(fn, warmup=5):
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


def max_diff(a, b):
    return max((x - y).abs().max().item() for x, y in zip(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--blocks", type=int, default=None)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--with-compile", action="store_true",
                    help="also evaluate torch.compile (may take minutes)")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    tag = "ablate_smoke" if args.smoke else "ablate"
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
    from cow.packed_fast import (
        build_fast_weights, packed_fast_forward, packed_fast_forward_ctx,
        packed_opt_forward, packed_opt_forward_ctx, opt_core_states,
        prepare_fast_context, prepare_opt_context)
    from cow import fixtures

    use_short = bool(args.smoke)
    blocks = args.blocks if args.blocks is not None else (1 if args.smoke else 3)
    iters = args.iters if args.iters is not None else (1 if args.smoke else 100)
    warmup = args.warmup if args.warmup is not None else (0 if args.smoke else 10)
    cfg = {
        "run_id": run_id, "exp_id": "G1b_optimization", "smoke": args.smoke,
        "git_commit": git_commit(), "device": device_name,
        "blocks": blocks, "iters": iters, "warmup": warmup,
        "short_input": use_short, "P": 5, "seed": 0,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)

    rows = []
    details = {}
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
            V0 = fixtures.all_reuse_map(n, 5).to(device)
            geom0 = geom_keys(n, 5, "f0", 0).to(device)
            geom8 = geom_keys(n, 5, "random", 0 + 100 * 8).to(device)
            with torch.no_grad():
                V8, reads8 = policy.run(h0_init, pad_init, geom8, 8,
                                        "standin")
            scales = {
                "merged": build_fast_weights(bb, params, "merged"),
                "shared": build_fast_weights(bb, params, "shared"),
                "grouped": build_fast_weights(bb, params, "grouped"),
                "hybrid": build_fast_weights(bb, params, "hybrid"),
            }
            w_orig = build_packed_weights(bb, params, "merged")
            details[mod] = {}

            # ---------------- F=0 zero-fork ablation
            ctx_fast = prepare_fast_context(
                bb, params, V0, pad=pad_init, weights=scales["hybrid"],
                weight_mode="hybrid", device=device, dtype=torch.float32)
            ctx_opt0 = prepare_opt_context(
                bb, params, V0, pad=pad_init, reads=None,
                weights=scales["hybrid"], weight_mode="hybrid")
            h0_buf_f = h0_init.clone()
            h0_buf_o = h0_init.clone()

            def ref0():
                h0, pad, _ = bb.front_end(raw)
                V, reads = policy.run(h0, pad, geom0, 0, "standin")
                return packed_forward(bb, params, raw, V0, pad=pad, h0=h0,
                                      weights=w_orig)

            with torch.no_grad():
                ref_out0 = ref0()

            def make_fast(mode, use_sdpa=True):
                def fn():
                    h0, pad, _ = bb.front_end(raw)
                    V, reads = policy.run(h0, pad, geom0, 0, "standin")
                    return packed_fast_forward(
                        bb, params, raw, V0, pad=pad, h0=h0,
                        weights=scales[mode], weight_mode=mode,
                        use_sdpa=use_sdpa)
                return fn

            def make_opt(mode, use_sdpa=True):
                def fn():
                    h0, pad, _ = bb.front_end(raw)
                    V, reads = policy.run(h0, pad, geom0, 0, "standin")
                    return packed_opt_forward(
                        bb, params, raw, V0, pad=pad, h0=h0,
                        weights=scales[mode], weight_mode=mode,
                        use_sdpa=use_sdpa)
                return fn

            arms0 = [
                ("frozen", lambda: fixtures._frozen_encoder(
                    bb, bb.front_end(raw)[0])),
                ("orig_packed", ref0),
                ("fast_merged", make_fast("merged")),
                ("fast_shared", make_fast("shared")),
                ("fast_grouped", make_fast("grouped")),
                ("fast_hybrid_eager", make_fast("hybrid")),
                ("fast_hybrid_nosdpa", make_fast("hybrid", use_sdpa=False)),
                ("opt_hybrid_F0_eager", make_opt("hybrid")),
            ]
            if use_cuda:
                g_f, z_f = capture_graph(
                    lambda: packed_fast_forward_ctx(
                        bb, params, ctx_fast, h0_buf_f))
                g_o0, z_o0 = capture_graph(
                    lambda: packed_opt_forward_ctx(
                        bb, params, ctx_opt0, h0_buf_o))

                def fast_graph_fn():
                    h0, pad, _ = bb.front_end(raw)
                    V, reads = policy.run(h0, pad, geom0, 0, "standin")
                    h0_buf_f.copy_(h0)
                    g_f.replay()
                    return z_f

                def opt_graph_fn():
                    h0, pad, _ = bb.front_end(raw)
                    V, reads = policy.run(h0, pad, geom0, 0, "standin")
                    h0_buf_o.copy_(h0)
                    g_o0.replay()
                    return z_o0

                def opt_ctx_fn():
                    h0, pad, _ = bb.front_end(raw)
                    V, reads = policy.run(h0, pad, geom0, 0, "standin")
                    h0_buf_o.copy_(h0)
                    x = opt_core_states(bb, params, ctx_opt0, h0_buf_o)
                    fn = bb.final_norm()
                    if fn is not None:
                        x = fn(x)
                    outs = []
                    meta = ctx_opt0["meta"]
                    d = bb.dim
                    for s in range(1, params.P + 1):
                        feat = x[int(meta.reg_idx[s - 1])]
                        outs.append(params.heads[s - 1](feat.unsqueeze(0)))
                    return outs

                arms0 += [
                    ("fast_hybrid_graph", fast_graph_fn),
                    ("opt_hybrid_ctx_prealloc", opt_ctx_fn),
                    ("opt_hybrid_graph", opt_graph_fn),
                ]
                if args.with_compile and not args.smoke:
                    try:
                        cache_dir = "/data/hadar/n9-cow/g1b_torchinductor"
                        os.makedirs(cache_dir, exist_ok=True)
                        os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir
                        os.environ["TRITON_CACHE_DIR"] = (
                            "/data/hadar/n9-cow/g1b_triton_cache")
                        fn_raw = make_fast("hybrid")
                        compiled = torch.compile(fn_raw, fullgraph=False)
                        c0 = compiled()  # compile + run
                        d_comp = max_diff(ref_out0, c0)
                        torch.cuda.synchronize()
                        arms0_compile = ("fast_hybrid_compile", compiled)
                        details[mod]["compile_diff"] = d_comp
                        details[mod]["compile_ok"] = d_comp <= 1e-4
                        details[mod]["diff_F0_fast_hybrid_compile"] = d_comp
                    except Exception as e:
                        arms0_compile = None
                        details[mod]["compile_error"] = (
                            f"{type(e).__name__}: {e}")
                else:
                    arms0_compile = None
            else:
                arms0_compile = None

            # numerical diff check for each non-graph arm
            for name, fn in arms0:
                try:
                    with torch.no_grad():
                        out = fn()
                        d = max_diff(ref_out0, out)
                    details[mod][f"diff_F0_{name}"] = d
                except Exception as e:
                    details[mod][f"diff_F0_{name}"] = f"error:{e}"
            if arms0_compile is not None:
                arms0.append(arms0_compile)
            # avoid timing compile if it produced no stats: time normally
            t_sum0, blk0 = time_blocks(
                arms0, device, warmup, iters, blocks,
                log_fn=print, log_prefix=f"[{mod} F0] ")
            for name, s in t_sum0.items():
                ratios = []
                for b in blk0:
                    fp = p95(b["samples_s"]["frozen"])
                    ratios.append(p95(b["samples_s"][name]) / fp)
                rows.append({
                    "run_id": run_id, "modality": mod, "map": "F0",
                    "variant": name,
                    "p50_ms": s["p50_ms_median_of_blocks"],
                    "p95_ms": s["p95_ms_median_of_blocks"],
                    "p95_ratio_vs_frozen": p50(ratios),
                    "p95_ratio_std": float(np.std(ratios, ddof=1)) if len(ratios) > 1 else 0.0,
                    "max_diff": details[mod].get(f"diff_F0_{name}"),
                    "correctness": (
                        "PASS" if isinstance(
                            details[mod].get(f"diff_F0_{name}"), float)
                        and details[mod][f"diff_F0_{name}"] <= 1e-4 else
                        "CHECK"),
                })
            if use_cuda:
                del g_f, z_f, g_o0, z_o0
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # ---------------- F=8 random forks (general optimised path)
            ctx_opt8 = prepare_opt_context(
                bb, params, V8, pad=pad_init, reads=reads8,
                weights=scales["hybrid"], weight_mode="hybrid")
            h0_buf_8 = h0_init.clone()

            def ref8():
                h0, pad, _ = bb.front_end(raw)
                V, reads = policy.run(h0, pad, geom8, 8, "standin")
                return packed_forward(bb, params, raw, V, pad=pad,
                                      reads=reads, h0=h0, weights=w_orig)

            def make_opt8(mode, use_sdpa=True):
                def fn():
                    h0, pad, _ = bb.front_end(raw)
                    V, reads = policy.run(h0, pad, geom8, 8, "standin")
                    return packed_opt_forward(
                        bb, params, raw, V, pad=pad, reads=reads, h0=h0,
                        weights=scales[mode], weight_mode=mode,
                        use_sdpa=use_sdpa)
                return fn

            with torch.no_grad():
                ref_out8 = ref8()
            arms8 = [
                ("frozen", lambda: fixtures._frozen_encoder(
                    bb, bb.front_end(raw)[0])),
                ("orig_packed", ref8),
                ("opt_merged", make_opt8("merged")),
                ("opt_shared", make_opt8("shared")),
                ("opt_grouped", make_opt8("grouped")),
                ("opt_hybrid_eager", make_opt8("hybrid")),
                ("opt_hybrid_nosdpa", make_opt8("hybrid", use_sdpa=False)),
            ]

            def opt_ctx8_fn():
                h0, pad, _ = bb.front_end(raw)
                V, reads = policy.run(h0, pad, geom8, 8, "standin")
                h0_buf_8.copy_(h0)
                x = opt_core_states(bb, params, ctx_opt8, h0_buf_8)
                fn = bb.final_norm()
                if fn is not None:
                    x = fn(x)
                meta = ctx_opt8["meta"]
                return [params.heads[s - 1](
                    x[int(meta.reg_idx[s - 1])].unsqueeze(0))
                    for s in range(1, params.P + 1)]

            arms8.append(("opt_hybrid_ctx_prealloc", opt_ctx8_fn))
            if use_cuda:
                g_8, z_8 = capture_graph(
                    lambda: packed_opt_forward_ctx(
                        bb, params, ctx_opt8, h0_buf_8))

                def opt8_graph_fn():
                    h0, pad, _ = bb.front_end(raw)
                    V, reads = policy.run(h0, pad, geom8, 8, "standin")
                    h0_buf_8.copy_(h0)
                    g_8.replay()
                    return z_8

                arms8.append(("opt_hybrid_graph", opt8_graph_fn))
            for name, fn in arms8:
                try:
                    with torch.no_grad():
                        out = fn()
                        d = max_diff(ref_out8, out)
                    details[mod][f"diff_F8_{name}"] = d
                except Exception as e:
                    details[mod][f"diff_F8_{name}"] = f"error:{e}"
            t_sum8, blk8 = time_blocks(
                arms8, device, warmup, iters, blocks,
                log_fn=print, log_prefix=f"[{mod} F8] ")
            for name, s in t_sum8.items():
                ratios = []
                for b in blk8:
                    fp = p95(b["samples_s"]["frozen"])
                    ratios.append(p95(b["samples_s"][name]) / fp)
                rows.append({
                    "run_id": run_id, "modality": mod, "map": "F8_random",
                    "variant": name,
                    "p50_ms": s["p50_ms_median_of_blocks"],
                    "p95_ms": s["p95_ms_median_of_blocks"],
                    "p95_ratio_vs_frozen": p50(ratios),
                    "p95_ratio_std": float(np.std(ratios, ddof=1)) if len(ratios) > 1 else 0.0,
                    "max_diff": details[mod].get(f"diff_F8_{name}"),
                    "correctness": (
                        "PASS" if isinstance(
                            details[mod].get(f"diff_F8_{name}"), float)
                        and details[mod][f"diff_F8_{name}"] <= 1e-4 else
                        "CHECK"),
                })
            del ctx_opt8, ctx_fast, ctx_opt0, scales, w_orig
            del params, policy, bb, model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        csv_path = os.path.join(out_dir, "opt_effects.csv")
        fields = ["run_id", "modality", "map", "variant", "p50_ms", "p95_ms",
                  "p95_ratio_vs_frozen", "p95_ratio_std", "max_diff",
                  "correctness"]
        with open(csv_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        md = ["# G1b per-optimisation effect table\n",
              f"run_id: `{run_id}`, device: {device_name}\n\n",
              "| modality | map | variant | p50 ms | p95 ms | p95 ratio | "
              "max diff vs original | correctness |\n",
              "|---|---|---|---:|---:|---:|---:|---|\n"]
        for r in rows:
            md.append(
                f"| {r['modality']} | {r['map']} | {r['variant']} | "
                f"{r['p50_ms']:.2f} | {r['p95_ms']:.2f} | "
                f"{r['p95_ratio_vs_frozen']:.2f} | {r['max_diff']} | "
                f"{r['correctness']} |\n")
        with open(os.path.join(out_dir, "opt_effects.md"), "w") as fh:
            fh.write("".join(md))
        with open(os.path.join(out_dir, "opt_effects.json"), "w") as fh:
            json.dump({"run_id": run_id, "config": cfg, "status": status,
                       "details": details, "rows": rows}, fh, indent=2)
        duration = time.time() - t_start
        append_results(run_id, status, cfg,
                       {"effects": {f"{r['modality']}_{r['map']}_{r['variant']}":
                                    {"p95_ratio_vs_frozen":
                                     r["p95_ratio_vs_frozen"],
                                     "p95_ms": r["p95_ms"],
                                     "max_diff": r["max_diff"]}
                                    for r in rows},
                        "details": details},
                       [0], device_name, duration,
                       f"G1b per-optimisation ablation ({tag})")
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
