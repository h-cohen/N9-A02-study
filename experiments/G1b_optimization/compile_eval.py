"""G1b work item 4: evaluate torch.compile on the optimised zero-fork path.

Compiles ``packed_fast_forward_ctx`` (fixed zero-fork context, full input)
with torch.compile default backend, checks numerical equivalence to eager
(<= 1e-4 fp32 deployment), and times transformer-only eager vs compiled vs
frozen reference in interleaved blocks on GPU6 exclusively.  Records errors /
timeouts honestly instead of hiding a failure.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import sys
import time

from g1b_common import (
    Tee, append_results, git_commit, make_run_dir, new_run_id, p50, p95,
    set_deterministic_flags, setup_cuda_gpu6, std, time_blocks,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    tag = "compile_smoke" if args.smoke else "compile"
    run_id = new_run_id(tag)
    out_dir = make_run_dir(here, run_id)
    log_fh = open(os.path.join(out_dir, "log.txt"), "w")
    out_stdout, out_stderr = sys.stdout, sys.stderr
    sys.stdout = Tee(out_stdout, log_fh)
    sys.stderr = Tee(out_stderr, log_fh)
    t_start = time.time()
    cache_dir = "/data/hadar/n9-cow/g1b_torchinductor"
    os.makedirs(cache_dir, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir
    os.environ["TRITON_CACHE_DIR"] = "/data/hadar/n9-cow/g1b_triton_cache"

    if args.smoke:
        # CPU smoke: just verify the module imports and script plumbing.
        import torch
        print("[compile_eval smoke] CPU smoke: compile evaluation skipped "
              "(requires GPU); plumbing ok", torch.__version__)
        append_results(run_id, "ok",
                       {"run_id": run_id, "smoke": True, "git_commit":
                        git_commit()}, {}, [0], "cpu",
                       time.time() - t_start, "compile_eval CPU smoke")
        sys.stdout, sys.stderr = out_stdout, out_stderr
        log_fh.close()
        return

    device, gpu_name = setup_cuda_gpu6(
        require_free=True, wait_timeout=6 * 3600, log_fn=print)
    device_name = f"cuda:0 ({gpu_name}, physical GPU 6)"
    set_deterministic_flags()
    import numpy as np
    import torch
    from cow.backbones import wrap_backbone
    from cow.loaders import load_beats, load_vit
    from cow.params import make_params
    from cow.packed_fast import (
        build_fast_weights, packed_fast_forward_ctx,
        prepare_fast_context)
    from cow import fixtures

    cfg = {"run_id": run_id, "exp_id": "G1b_optimization", "smoke": False,
           "git_commit": git_commit(), "device": device_name,
           "blocks": args.blocks, "iters": args.iters, "warmup": args.warmup,
           "P": 5, "F": 0, "timing": "transformer-only (precomputed h0)"}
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
            raw_cpu, n = fixtures.make_input(bb, 0, short=False)
            raw = raw_cpu.to(device).float()
            p_cpu = make_params(bb, P=5, rank=16, num_classes=4,
                                adapter_mode="cumulative", seed=0)
            params = fixtures._params_to(p_cpu, device, torch.float32)
            w = build_fast_weights(bb, params, "hybrid")
            V0 = fixtures.all_reuse_map(n, 5).to(device)
            with torch.no_grad():
                h0, pad, _ = bb.front_end(raw)
            ctx = prepare_fast_context(
                bb, params, V0, pad=pad, weights=w, weight_mode="hybrid",
                device=device, dtype=torch.float32)
            details[mod] = {}

            def eager_t():
                with torch.no_grad():
                    return packed_fast_forward_ctx(bb, params, ctx, h0)

            def frozen_t():
                with torch.no_grad():
                    return fixtures._frozen_encoder(bb, h0)

            with torch.no_grad():
                ref = eager_t()
            compiled = None
            def _alarm(signum, frame):
                raise TimeoutError("torch.compile timed out (600s)")

            old_handler = signal.signal(signal.SIGALRM, _alarm)
            try:
                def raw_fn(h):
                    return packed_fast_forward_ctx(bb, params, ctx, h)
                tc = torch.compile(raw_fn, fullgraph=False)
                signal.alarm(600)
                with torch.no_grad():
                    out_c = tc(h0)
                    torch.cuda.synchronize()
                    d = max((a - b).abs().max().item()
                            for a, b in zip(ref, out_c))
                signal.alarm(0)
                compiled = tc
                details[mod]["compile_diff"] = d
                details[mod]["compile_status"] = (
                    "ok" if d <= 1e-4 else f"diff_fail:{d}")
            except Exception as e:
                signal.alarm(0)
                details[mod]["compile_status"] = (
                    f"error:{type(e).__name__}: {e}")
                details[mod]["compile_diff"] = None
                print(f"{mod} compile failed: {type(e).__name__}: {e}")
            finally:
                signal.signal(signal.SIGALRM, old_handler)

            arms = [("frozen_transformer_only", frozen_t),
                    ("fast_hybrid_eager_transformer_only", eager_t)]
            if compiled is not None:
                def compiled_t():
                    with torch.no_grad():
                        return compiled(h0)
                arms.append(("fast_hybrid_compiled_transformer_only",
                             compiled_t))
            t_sum, blks = time_blocks(
                arms, device, args.warmup, args.iters, args.blocks,
                log_fn=print, log_prefix=f"[compile {mod}] ")
            for name, s in t_sum.items():
                ratios = [p95(b["samples_s"][name]) /
                          p95(b["samples_s"]["frozen_transformer_only"])
                          for b in blks]
                rows.append({
                    "run_id": run_id, "modality": mod, "variant": name,
                    "p50_ms": s["p50_ms_median_of_blocks"],
                    "p95_ms": s["p95_ms_median_of_blocks"],
                    "p95_ratio_vs_frozen_transformer":
                        p50(ratios),
                    "p95_ratio_std": float(np.std(ratios, ddof=1))
                    if len(ratios) > 1 else 0.0,
                    "compile_diff": details[mod].get("compile_diff"),
                    "compile_status": details[mod].get("compile_status",
                                                       "n/a"),
                })
            del params, bb, model, ctx, w
        csv_path = os.path.join(out_dir, "compile_eval.csv")
        fields = list(rows[0].keys()) if rows else ["run_id"]
        with open(csv_path, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=fields)
            wr.writeheader()
            wr.writerows(rows)
        with open(os.path.join(out_dir, "compile_eval.json"), "w") as fh:
            json.dump({"run_id": run_id, "config": cfg, "status": status,
                       "details": details, "rows": rows}, fh, indent=2)
        duration = time.time() - t_start
        append_results(run_id, status, cfg,
                       {"details": details,
                        "rows": {f"{r['modality']}_{r['variant']}":
                                 {"p95_ms": r["p95_ms"],
                                  "p95_ratio": r["p95_ratio_vs_frozen_transformer"]}
                                 for r in rows}},
                       [0], device_name, duration,
                       "G1b torch.compile evaluation (fast zero-fork)")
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
