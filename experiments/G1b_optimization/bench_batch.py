"""G1b batch-32 secondary benchmark (batch 1 is primary in bench_g1b.py).

The original packed.py and the general optimised path are batch-1 only by
design (packed.py indexes V[0]/h0[0]); this script benchmarks batch 32 for
the frozen backbone and the optimised zero-fork register-only baseline
(eager and CUDA graph), which supports B identical zero-fork maps.
Timing boundary: front end (batched) + model (no policy stand-in, which is
batch-1; zero-fork baseline needs no fork policy).  Reports p50/p95 latency
and per-sample latency, ratio vs same-block frozen p95.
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
    Tee, append_results, geom_keys, git_commit, gpu_snapshot, make_run_dir,
    new_run_id, p50, p95, set_deterministic_flags, setup_cuda_gpu6,
    time_blocks,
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--blocks", type=int, default=None)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=None)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    tag = "batch_smoke" if args.smoke else "batch32"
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
    from cow.packed_fast import (
        build_fast_weights, packed_fast_forward_batch,
        packed_fast_forward_batch_ctx, prepare_fast_context_batch)
    from cow import fixtures

    B = 2 if args.smoke else args.batch
    use_short = bool(args.smoke)
    blocks = args.blocks if args.blocks is not None else (1 if args.smoke else 3)
    iters = args.iters if args.iters is not None else (1 if args.smoke else 100)
    warmup = args.warmup if args.warmup is not None else (0 if args.smoke else 10)
    cfg = {
        "run_id": run_id, "exp_id": "G1b_optimization", "smoke": args.smoke,
        "git_commit": git_commit(), "device": device_name, "batch": B,
        "blocks": blocks, "iters": iters, "warmup": warmup,
        "short_input": use_short, "P": 5, "seed": 0,
        "arms": ["frozen", "opt_reg_batch_eager", "opt_reg_batch_graph"],
    }
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)

    rows = []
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
            rawb = raw_cpu.repeat(B, *([1] * (raw_cpu.dim() - 1))).to(device).float()
            p_cpu = make_params(bb, P=5, rank=16, num_classes=4,
                                adapter_mode="cumulative", seed=0)
            params = fixtures._params_to(p_cpu, device, torch.float32)
            w = build_fast_weights(bb, params, "hybrid")
            V0 = fixtures.all_reuse_map(n, 5)
            Vb = V0.repeat(B, 1, 1).to(device)
            with torch.no_grad():
                h0, pad, _ = bb.front_end(rawb)
            ctx = prepare_fast_context_batch(
                bb, params, Vb, pad=pad, B=B, weights=w,
                weight_mode="hybrid", device=device, dtype=torch.float32)
            h0_buf = h0.clone()
            g = z = None
            if use_cuda:
                g, z = capture_graph(
                    lambda: packed_fast_forward_batch_ctx(
                        bb, params, ctx, h0_buf))

            def frozen_fn():
                h0_, _, _ = bb.front_end(rawb)
                return fixtures._frozen_encoder(bb, h0_)

            def eager_fn():
                h0_, pad_, _ = bb.front_end(rawb)
                return packed_fast_forward_batch_ctx(bb, params, ctx, h0_)

            def graph_fn():
                h0_, pad_, _ = bb.front_end(rawb)
                h0_buf.copy_(h0_)
                g.replay()
                return z

            arms = [("frozen", frozen_fn), ("opt_reg_batch_eager", eager_fn)]
            if use_cuda:
                arms.append(("opt_reg_batch_graph", graph_fn))
            t_sum, blks = time_blocks(
                arms, device, warmup, iters, blocks, log_fn=print,
                log_prefix=f"[batch{B} {mod}] ")
            for name, s in t_sum.items():
                ratios = [p95(b["samples_s"][name]) /
                          p95(b["samples_s"]["frozen"]) for b in blks]
                row = {
                    "run_id": run_id, "modality": mod, "batch": B,
                    "arm": name, "device": device_name,
                    "p50_ms": s["p50_ms_median_of_blocks"],
                    "p95_ms": s["p95_ms_median_of_blocks"],
                    "per_sample_p50_ms": s["p50_ms_median_of_blocks"] / B,
                    "per_sample_p95_ms": s["p95_ms_median_of_blocks"] / B,
                    "p95_ratio_vs_frozen": p50(ratios),
                    "p95_ratio_std": float(np.std(ratios, ddof=1))
                    if len(ratios) > 1 else 0.0,
                    "n_blocks": s["n_blocks"],
                    "n_iters_per_block": s["n_iters_per_block"],
                }
                rows.append(row)
            summary[mod] = {
                "rows": [r for r in rows if r["modality"] == mod],
                "note": "original packed / optimised general paths are "
                        "batch-1 only (packed.py indexes V[0]/h0[0])",
            }
            del g, ctx, w, params, bb, model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        path = os.path.join(out_dir, "batch32.csv")
        fields = list(rows[0].keys())
        with open(path, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=fields)
            wr.writeheader()
            wr.writerows(rows)
        with open(os.path.join(out_dir, "batch32.json"), "w") as fh:
            json.dump({"run_id": run_id, "config": cfg, "status": status,
                       "summary": summary, "rows": rows}, fh, indent=2)
        duration = time.time() - t_start
        metrics = {f"{r['modality']}_{r['arm']}": {
            "p50_ms": r["p50_ms"], "p95_ms": r["p95_ms"],
            "p95_ratio_vs_frozen": r["p95_ratio_vs_frozen"],
            "per_sample_p95_ms": r["per_sample_p95_ms"],
        } for r in rows}
        append_results(run_id, status, cfg, metrics, [0], device_name,
                       duration, f"G1b batch-{B} secondary benchmark ({tag})")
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
