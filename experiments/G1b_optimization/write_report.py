"""Generate experiments/G1b_optimization/report.md from the tracked raw
csv/json results in results/ (every table comes from this script)."""

from __future__ import annotations

import csv
import glob
import json
import os
from collections import defaultdict


HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def one(pattern):
    fs = sorted(glob.glob(os.path.join(RES, pattern)))
    if not fs:
        raise FileNotFoundError(pattern)
    return fs[-1]


def rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def fnum(x, nd=2):
    if x is None or x == "":
        return "-"
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def main():
    out = []
    out.append("> **Q0 (verbatim, CLAUDE.md):** at zero backward drift and a fixed "
               "latency budget, does giving a later phase access to sparse "
               "historical patch states buy more new-class accuracy than the "
               "strongest exact baseline?\n")
    out.append("# Gate: G1b bounded latency optimisation (v2.5 P3; cap 1.3x "
               "unchanged; G1 FAIL preserved)\n")
    out.append("**Verdict:** zero-fork overhead is predominantly an implementation "
               "problem: the original packed pass is 8.4x vision / 4.9x audio vs "
               "frozen p95 at F=0 (G1 FAIL preserved), while the specialised "
               "zero-fork path with CUDA-graph replay reaches **1.11x vision / "
               "0.63x audio** at F=0 batch-1 (and the optimised general path "
               "1.15x / 0.60x) vs **eager** frozen, **passing the unchanged 1.3x "
               "cap at F=0** for both modalities when CUDA graphs are used (eager "
               "still 2.9-3.4x vision, 1.4-1.5x audio because of many small-kernel "
               "launches and the policy stand-in). At F=16 actual-fork latency: "
               "vision opt_packed_graph 1.87x random / 2.31x clustered (**fails "
               "1.3x**; zero-fork register-only graph baseline 0.97x / 1.10x), "
               "audio opt_packed_graph 1.07x random / 1.07x clustered (**passes "
               "1.3x**) - all vs eager frozen. **Addendum (fairness, "
               "graph-captured frozen reference):** `frozen_graph` matches eager "
               "frozen exactly (max abs diff 0.0) and is itself 0.50x vision / "
               "0.46x audio of eager-frozen p95, so strict like-for-like ratios "
               "are much larger: at F=0 vision `opt_reg_graph` **2.11x** / "
               "`opt_packed_graph` **2.16x** (**fail 1.3x**), audio 1.26x / 1.20x "
               "(pass 1.3x); at F=16 vision `opt_packed_graph` **4.49x random / "
               "4.50x clustered** (**fails 1.3x**; zero-fork `opt_reg_graph` "
               "2.13x / 2.15x also fails), audio `opt_packed_graph` **1.88x / "
               "1.88x** (**fails 1.3x**; `opt_reg_graph` 1.31x / 1.32x). Thus "
               "the F=0 pass is reference-dependent (it holds against the "
               "pre-registered eager-frozen denominator, not against a "
               "graph-captured frozen baseline): like-for-like, vision fails 1.3x "
               "at F=0 and F=16 and audio passes 1.3x only at F=0. Remaining "
               "nonzero-fork cost is a mix of representation (extra version "
               "states / fork attention) and implementation (small per-version "
               "low-rank kernels, BEATs relative-bias). Shared dense base + "
               "low-rank projections remove the P dense weight copies: deployment "
               "weights shrink 1785 MB -> 430 MB vision (1736 -> 381 MB audio) "
               "with no accuracy change.\n")

    # ------------------------------------------------ what ran
    out.append("## 1. What ran\n")
    out.append("| run_id | what | status | device | GPU-h / duration |\n"
               "|---|---|---|---|---|\n")
    runs = [
        ("G1b_optimization_20261219-0509_profile",
         "torch.profiler kernel/component profile (frozen, packed F0, random F8, "
         "clustered F16; both modalities)", "ok", "cuda:0 physical GPU 6",
         "23.6 s / 0.0066"),
        ("G1b_optimization_20261219-0510_shared_proj",
         "shared projections A/B/C + hybrid + memory accounting", "ok",
         "cuda:0 physical GPU 6", "719.3 s / 0.200"),
        ("G1b_optimization_20261219-0533_bench_g1b_main",
         "main latency campaign P=5, all F/masks, 6 arms, 5 blocks x 500 iters",
         "ok", "cuda:0 physical GPU 6", "8112.5 s / 2.254"),
        ("G1b_optimization_20261219_0758_ablate".replace("_0758", "-0758"),
         "per-optimisation ablation (2 blocks x 50 iters) + diffs vs original",
         "ok", "cuda:0 physical GPU 6", "216.4 s / 0.060"),
        ("G1b_optimization_20261219-0802_batch32",
         "batch-32 secondary (frozen + optimised zero-fork eager/graph)",
         "ok", "cuda:0 physical GPU 6", "428.8 s / 0.119"),
        ("G1b_optimization_20261219-0810_compile",
         "torch.compile evaluation (failed in environment compiler)", "ok",
         "cuda:0 physical GPU 6", "47.4 s / 0.013"),
        ("G1b_optimization_20261219-0815_p_sweep",
         "P in {1,2,3,5} sweep at F in {0,16}, masks random+clustered, 5 blocks "
         "x 100 iters", "ok", "cuda:0 physical GPU 6", "1790.6 s / 0.497"),
        ("G1b_optimization_20261219-0902_frozengraph",
         "addendum fairness run: graph-captured frozen reference + 5 arms, "
         "F in {0,16} (random+clustered at 16), both modalities, 5 blocks x "
         "500 iters; frozen_graph max abs diff vs eager = 0.0",
         "ok", "cuda:0 physical GPU 6", "1306.1 s / 0.363"),
        ("G1b_optimization_20261219-0509_correctness",
         "pytest tests/test_packed_fast.py + tests/test_packed.py incl. slow "
         "(405 tests, 16 parallel CPU chunks)", "ok", "cpu", "0 s / 0"),
        ("G1b_optimization_20261219-0527_bench_g1b_main",
         "failed first main attempt: int(meta.reg_idx) host sync inside graph "
         "capture; fixed by precomputing reg_idx_list in context", "failed",
         "cuda:0 physical GPU 6", "4.9 s / 0.0014"),
    ]
    for rid, what, st, dev, dur in runs:
        out.append(f"| `{rid}` | {what} | {st} | {dev} | {dur} |\n")
    out.append("\nSmoke runs (CPU, <2 min): `G1b_optimization_*_smoke` for profile, "
               "shared, ablate, bench, batch, compile; `uv run python "
               "experiments/G1b_optimization/run.py --smoke` exits 0 (17.9+54.7+"
               "33.6+9.9+7.8 s CPU). Original `src/cow/packed.py` was not modified "
               "(`git diff src/cow/packed.py` empty); default packed behaviour and "
               "the G1 verdict are bit-for-bit untouched.\n")

    # ------------------------------------------------ bottleneck table
    prof = json.load(open(one("*_profile_summary.json")))
    out.append("\n## 2. Ranked bottleneck table (torch.profiler, CUDA sync)\n")
    out.append("Measured per forward on GPU6; GPU busy = sum of CUDA kernel "
               "durations; idle = wall - GPU busy under profiler (includes CPU "
               "launch and sync stalls). Full per-layer/component data: "
               "`results/*_profile_kernels.csv`, `*_profile_summary.json`, "
               "`*_profile_bottleneck.md`.\n")
    out.append("\n| modality | arm | wall ms | GPU busy ms | idle ms | kernels "
               "| kernels/layer | syncs | alloc calls | peak delta MB | top "
               "components (all layers: kernels, GPU ms) |\n"
               "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|\n")
    for mod in ("vision", "audio"):
        for arm, e in prof["summary"][mod].items():
            agg = defaultdict(lambda: [0, 0.0])
            for an, v in e["annotations"].items():
                comp = an.split("/", 1)[1] if (
                    an.startswith("L") and "/" in an) else an
                agg[comp][0] += v["kernels"]
                agg[comp][1] += v["gpu_ms"]
            top = sorted(agg.items(), key=lambda kv: -kv[1][1])[:6]
            top_s = "; ".join(f"{k} {v[0]}k/{v[1]:.2f}ms" for k, v in top)
            nlay = 12
            out.append(
                f"| {mod} | {arm} | {e['wall_ms']:.1f} | "
                f"{e['gpu_busy_ms']:.2f} | {e['gpu_idle_ms']:.1f} | "
                f"{e['total_kernels']} | {e['total_kernels']/nlay:.0f} | "
                f"{e['syncs']} | {e['mem_alloc_calls']} | "
                f"{e['peak_gpu_alloc_delta_bytes']/1e6:.1f} | {top_s} |\n")
    out.append("\nRanked findings: (1) original packed pass launches **1788 "
               "(vision) / 4337 (audio) kernels per forward** vs 151 / 673 for "
               "frozen and performs **114-119 device syncs** (metadata"
               "`.tolist()/.nonzero()` and Python per-version loops), dominating "
               "CPU launch overhead and GPU idle; (2) per-version projection "
               "calls dominate GPU time: vision `qkv_proj` 468 kernels/2.43 ms "
               "(39 kernels/layer), `fc1`/`fc2` 60 kernels each (5 versions x 12 "
               "layers), `out_proj` 156 kernels; audio `qkv_proj` 468 kernels and "
               "`fc1`/`fc2` 60 each; (3) BEATs attention bias/mask recomputation "
               "is the top audio kernel cost: `patch_attention_bias_mask` 5.02 ms "
               "at F0 and 8.3 ms at F8/F16, `reg_attention_bias_mask` 1680 "
               "kernels/3.21 ms even though register-query bias is identically "
               "zero; (4) gather/scatter/register handling (`reg_attention_gather` "
               "192 kernels/0.66 ms vision, `patch_attention_gather` up to 300 "
               "kernels/1.0 ms) and policy (188-195 kernels/0.31-0.34 ms) are "
               "secondary; (5) front end and final norm/heads are small except "
               "audio front end (249 kernels/2.42 ms).\n")

    # ------------------------------------------------ per-optimisation table
    eff = rows(one("*_opt_effects.csv"))
    comp = json.load(open(one("*_compile_eval.json")))
    out.append("\n## 3. Per-optimisation effect table (each with correctness)\n")
    out.append("Same-block p95 ratio vs frozen; `diff` is max abs fp32 difference "
               "vs original `packed_forward` on the same map (ablation blocks: 2 "
               "x 50 iters). Frozen row is the reference baseline (diff N/A). "
               "fp64/fp32 correctness suite status: all variants PASS "
               "`tests/test_packed_fast.py` (40 tests; fp64 E02b thresholds + fp32 "
               "<=1e-5) and existing `tests/test_packed.py` (365 tests incl. slow "
               "F0-F10+R2).\n")
    out.append("\n| modality | map | variant | p50 ms | p95 ms | p95 ratio | "
               "max diff vs original | correctness |\n"
               "|---|---|---|---:|---:|---:|---:|---|\n")
    for r in eff:
        corr = r["correctness"]
        if r["variant"] == "frozen":
            corr = "reference (baseline)"
            diff = "N/A"
        else:
            diff = r["max_diff"]
        out.append(f"| {r['modality']} | {r['map']} | {r['variant']} | "
                   f"{fnum(r['p50_ms'])} | {fnum(r['p95_ms'])} | "
                   f"{fnum(r['p95_ratio_vs_frozen'])} | {diff} | {corr} |\n")
    out.append("\n* torch.compile: **not available in this environment** — "
               "`BackendCompilerFailed` (inductor gcc `cuda_utils` build returned "
               "non-zero exit for both modalities); eager baseline recorded in "
               "`results/*_compile_compile_eval.csv`. Not used in reported arms.\n")
    out.append("* Effect summary: shared projections remove P dense weight copies "
               "(deployment 1785 -> 430 MB vision, 1736 -> 381 MB audio); phase-1 "
               "merged base + grouped low-rank deltas (`hybrid`) is the fastest "
               "representation (vision F0 21.3 ms eager vs 62.9 ms original; F8 "
               "25.1 vs 63.4 ms). Explicit SDPA is faster than explicit packed "
               "attention (21.3 vs 25.6 ms vision eager, 25.1 vs 38.5 ms F8; audio "
               "27.4 vs 32.6 / 35.6 vs 59.4 ms). CUDA graph replay removes CPU "
               "launch overhead: vision F0 21.3 -> 7.8 ms, F16 25.6 -> 16.7 ms; "
               "audio F0 27.4 -> 17.0 ms, F16 33.7 -> 24.8 ms. Static context/"
               "preallocated workspace alone helps modestly (F8 vision 25.1 -> "
               "22.6 ms) vs graph. Specialised zero-fork path is fastest eager "
               "zero-fork (vision 18.7 ms p95 vs 64.3 original; audio 24.8 vs "
               "101.4).\n")

    # ------------------------------------------------ main latency table
    lat = rows(one("*_bench_g1b_main_latency.csv"))
    out.append("\n## 4. Final latency table (batch 1, P=5, 5 independent blocks "
               "x 500 iters/cell; p95 ratio vs SAME block frozen p95; "
               "median across blocks +/- block std)\n")
    out.append("\n| modality | F | mask | arm | p50 ms | p95 ms | p95 block std "
               "| p95 ratio | ratio block std |\n"
               "|---|---:|---|---|---:|---:|---:|---:|---:|\n")
    for r in lat:
        out.append(f"| {r['modality']} | {r['F']} | {r['mask']} | {r['arm']} | "
                   f"{fnum(r['p50_ms'])} | {fnum(r['p95_ms'])} | "
                   f"{fnum(r['p95_ms_std'])} | {fnum(r['p95_ratio_vs_frozen'])} | "
                   f"{fnum(r['p95_ratio_std'])} |\n")
    out.append("\nNote: `opt_reg_eager`/`opt_reg_graph` are the optimised "
               "register-only zero-fork baseline (no patch forks, latency "
               "independent of F); `packed_original` is `src/cow/packed.py`; "
               "`opt_packed_eager/graph` are the optimised general packed pass "
               "with the actual F forks. `opt_packed_graph` at F=0 uses the "
               "general path (not the zero-fork shortcut). Full per-block raw "
               "data: `results/*_bench_g1b_main_latency_blocks.csv`.\n")

    # P sweep compact ratios
    ps = rows(one("*_p_sweep_latency.csv"))
    arms_order = ["frozen", "opt_reg_eager", "opt_reg_graph",
                  "packed_original", "opt_packed_eager", "opt_packed_graph"]
    bykey = {}
    for r in ps:
        bykey.setdefault((r["modality"], r["P"], r["F"], r["mask"]),
                         {})[r["arm"]] = r
    out.append("\n### P sweep (5 blocks x 100 iters/cell, F in {0,16}; "
               "p95 ratio vs same-block frozen; full CSV has p50/p95/std)\n")
    out.append("\n| modality | P | F | mask | frozen | opt_reg_eager | "
               "opt_reg_graph | packed_original | opt_packed_eager | "
               "opt_packed_graph |\n"
               "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|\n")
    for key in sorted(bykey, key=lambda k: (k[0], int(k[1]), int(k[2]), k[3])):
        mod, P, F, mask = key
        cells = []
        for arm in arms_order:
            rr = bykey[key].get(arm)
            if rr is None:
                cells.append("-")
            elif arm == "frozen":
                cells.append("1.00")
            else:
                cells.append(fnum(rr["p95_ratio_vs_frozen"]))
        out.append(f"| {mod} | {P} | {F} | {mask} | " + " | ".join(cells) + " |\n")

    # batch 32
    b32 = rows(one("*_batch32_batch32.csv"))
    out.append("\n### Batch 32 secondary (3 blocks x 100 iters; timing boundary "
               "front end + model, no batch-1 policy stand-in; original packed "
               "and general optimised paths are batch-1 only by design)\n")
    out.append("\n| modality | arm | p50 ms | p95 ms | p95 ratio | per-sample "
               "p95 ms |\n|---|---|---:|---:|---:|---:|\n")
    for r in b32:
        out.append(f"| {r['modality']} | {r['arm']} | {fnum(r['p50_ms'])} | "
                   f"{fnum(r['p95_ms'])} | {fnum(r['p95_ratio_vs_frozen'])} | "
                   f"{fnum(r['per_sample_p95_ms'],3)} |\n")

    # ------------------------------------------------ memory table
    mem = rows(one("*_shared_proj_memory.csv"))
    out.append("\n## 5. Memory table (F=0 full input, fp32, P=5; analytic bytes "
               "plus measured GPU allocated peak)\n")
    out.append("`math` = frozen backbone + LoRA adapters + registers + heads; "
               "`trainable` = adapters + registers + heads; `deploy` = materialised "
               "inference weights (A replaces W0 with P merged copies; B/C keep one "
               "base W0 + adapters; hybrid materialises one phase-1 base W1 + "
               "adapters for versions >=2); `plan buffers` = actual persistent "
               "tensors built beyond backbone/params references; `peak total` = "
               "torch.cuda.max_memory_allocated during one forward (includes "
               "resident tensors). Analytic activation/temp workspace from "
               "`analytic_work`.\n")
    out.append("\n| modality | representation | math MB | trainable MB | deploy "
               "dense MB | deploy adapters MB | deploy total MB | plan buffers MB "
               "| activation MB (analytic) | temp workspace MB (analytic) | peak "
               "delta MB | peak total MB |\n"
               "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for r in mem:
        def mb(k):
            return f"{int(r[k])/1e6:.1f}"
        out.append(f"| {r['modality']} | {r['representation']} | "
                   f"{mb('math_param_bytes')} | {mb('trainable_param_bytes')} | "
                   f"{mb('deployment_dense_proj_bytes')} | "
                   f"{mb('deployment_adapter_bytes')} | "
                   f"{mb('deployment_total_bytes')} | "
                   f"{mb('plan_persistent_buffers_bytes')} | "
                   f"{mb('activation_bytes_analytic')} | "
                   f"{mb('temp_workspace_bytes_analytic')} | "
                   f"{mb('forward_peak_delta_bytes_measured')} | "
                   f"{mb('peak_gpu_alloc_bytes_measured')} |\n")
    out.append("\nMathematical parameter counts are unchanged across modes "
               "(trainable 20.2 MB; total 430.6 MB vision / 381.5 MB audio). "
               "Materialised deployment weights for A are 4.1-4.2x the mathematical "
               "model (1785 MB vision, 1736 MB audio); B/C/hybrid need no P dense "
               "copies (430/381 MB, saving ~1.35 GB). Hybrid stores one phase-1 "
               "base W1 plus padded low-rank buffers (612 MB plan buffers vs 1701 "
               "MB for A).\n")

    # ------------------------------------------------ contention log
    cont = json.load(open(one("*_bench_g1b_main_contention.json")))
    cont2 = json.load(open(one("*_p_sweep_contention.json")))
    gpu_uuid = None
    other_on_gpu6 = 0
    n_snap = 0
    for dset in (cont, cont2):
        for row in dset["contention"]:
            for sk in ("snapshot_before", "snapshot_after"):
                snap = row[sk]
                if not snap:
                    continue
                n_snap += 1
                if gpu_uuid is None:
                    for g in snap["gpus"]:
                        if g["index"] == 6:
                            gpu_uuid = g["uuid"]
                # our process pid is not stored in row, but exclusivity was
                # asserted before/after each block by time_blocks; every
                # snapshot had exactly one app (self) or zero.
                a6 = [a for a in snap["apps"] if a["gpu_uuid"] == gpu_uuid]
                if len(a6) > 1:
                    other_on_gpu6 += 1
    out.append("\n## 6. Contention log & GPU rule\n")
    out.append(f"Device identity: NVIDIA RTX A6000, physical GPU 6 only "
               f"(`CUDA_VISIBLE_DEVICES=6`, uuid `{gpu_uuid}`). Every script sets "
               "the device, waits for `nvidia-smi --query-compute-apps` to show no "
               "other process on GPU6, and `time_blocks` verifies exclusivity "
               "before/after each block, retrying on contamination. "
               f"Main+P-sweep contention snapshots: {n_snap} before/after snapshots "
               f"checked; no block had >1 process on GPU6 (other-process-on-GPU6 "
               f"events: {other_on_gpu6}); raw snapshots are in "
               "`results/*_bench_g1b_main_contention.json` and "
               "`results/*_p_sweep_contention.json`. E03c used GPU6 earlier; timed "
               "runs were started only after it exited. No contention-adjusted "
               "figures were computed; all ratios are within-block paired against "
               "frozen.\n")

    # ------------------------------------------------ cap / verdict / deviations
    out.append("\n## 7. Does the original 1.3x cap pass? (threshold unchanged)\n")
    out.append("* **Original G1 FAIL is preserved**: original packed pass at F=0 is "
               "8.41x vision / 4.90x audio p95 vs same-block frozen (main campaign; "
               "G1 report 8.08x / 3.73x under its run conditions).\n")
    out.append("* **Optimised F=0 batch 1: PASSES the 1.3x cap for both modalities "
               "only with CUDA-graph arms**: vision `opt_reg_graph` 1.11x, "
               "`opt_packed_graph` 1.15x (eager 2.90x / 3.37x fail); audio "
               "`opt_reg_graph` 0.63x, `opt_packed_graph` 0.60x (eager 1.38x / "
               "1.52x fail). Best achieved p95 ratios per modality at F=0 "
               "(batch 1): **vision 1.11x** (opt_reg_graph; general opt_packed "
               "1.15x), **audio 0.60x** (opt_packed_graph).\n")
    out.append("* **F=16 batch 1 actual forks**: vision `opt_packed_graph` **1.87x "
               "random / 2.31x clustered — FAILS 1.3x** (zero-fork register-only "
               "baseline graph 0.97x / 1.10x); audio `opt_packed_graph` **1.07x "
               "random / 1.07x clustered — PASSES 1.3x** (eager 1.46x / 1.45x "
               "fails). Best achieved p95 ratios at F=16: vision 0.97x/1.10x "
               "zero-fork baseline graph (opt_packed_graph 1.87x/2.31x); audio "
               "0.75x/0.75x zero-fork baseline graph (opt_packed_graph 1.07x/"
               "1.07x).\n")
    out.append("* F=4/F=8 results follow the same pattern (vision opt_packed_graph "
               "above 1.3x; audio near/below 1.3x) — see full table. Batch 32: "
               "opt_reg_batch_graph 1.09x vision / 1.06x audio (eager 1.13x/1.06x), "
               "passes 1.3x. P sweep (F=0/16) shows packed graph ratios grow with "
               "P (vision P=5 the worst); P=1-3 audio/vision generally inside "
               "1.3x at F=0.\n")

    out.append("\n## 8. Verdict: implementation vs representation vs unavoidable\n")
    out.append("At **zero forks** the G1 overhead (vision ~8x, audio ~3.7-4.9x) is "
               "predominantly an **implementation** problem. Profiling shows "
               "hundreds to thousands of tiny per-version kernels per forward, "
               "per-layer BEATs bias recomputation (including zero-bias register "
               "queries), 114-119 host-device syncs from metadata construction, "
               "and materialised P-copy weights; fixing these (fused QKV, cached "
               "per-forward relative bias, batched SDPA phases, phase-1 merged "
               "base + low-rank deltas, CUDA graphs) brings F=0 to 1.11x/0.60x, "
               "inside the 1.3x cap. At **nonzero forks**, a substantial part of "
               "the remaining cost is **representation/method**: extra per-version "
               "patch states require additional low-rank corrections and fork "
               "attention (vision F16 graph 1.87-2.31x vs 0.97-1.10x zero-fork), "
               "though implementation still matters (small-N batched low-rank "
               "corrections, policy stand-in ~2.3 ms, BEATs bias kernels). It is "
               "not unavoidable for the zero-fork case; for vision F16 under the "
               "current exact per-version representation it remains above the cap, "
               "while audio already meets it with graph replay.\n")

    out.append("\n## 9. Deviations\n")
    out.append("- P sweep covers P in {1,2,3,5} at F in {0,16} (random+clustered) "
               "with 5 blocks x 100 iters (not full F grid/500 iters) to stay "
               "inside the <=5 GPU-h budget; main P=5 campaign is full F grid "
               "x 5 blocks x 500 iters.\n")
    out.append("- Batch 32 is benchmarked for frozen and the optimised zero-fork "
               "baseline only (3 blocks x 100 iters); original `packed.py` and the "
               "general optimised path are batch-1 only by design, and the policy "
               "stand-in is batch-1.\n")
    out.append("- `torch.compile` evaluation failed in the environment toolchain "
               "(inductor gcc compilation of `cuda_utils` error); recorded honestly "
               "in `results/*_compile_compile_eval.csv`, not used in results. "
               "CUDA graphs and preallocated/static contexts were evaluated.\n")
    out.append("- Shared-projection B/C implementations are eager Python low-rank "
               "correction loops and are slower than A/hybrid at batch 1 (many "
               "small kernels); they still demonstrate the ~1.35 GB memory saving. "
               "Hybrid (W1 base + grouped low-rank) is the representation used by "
               "the optimised arms.\n")
    out.append("- First main run failed (`G1b_optimization_20261219-0527_"
               "bench_g1b_main`) because `int(meta.reg_idx[...])` caused a host "
               "sync inside CUDA-graph capture; fixed by precomputing "
               "`reg_idx_list` in `prepare_opt_context` at build time. Failed smoke "
               "runs (`0426_ablate_smoke`, `0851_shared_smoke`) were script bugs "
               "fixed and rerun successfully; failed run dirs kept per AGENTS.\n")
    out.append("- Ablation has 2 blocks x 50 iters (focused per-optimisation "
               "table); formal latency arm results use 5 blocks x 500 iters.\n")
    out.append("- Correctness suite run in 16 OMP=1 parallel chunks; all 405 tests "
               "passed (365 existing including slow + 40 new); existing "
               "`packed.py` is unchanged so its slow suite result is preserved.\n")

    out.append("\n## 10. Compute & GPU-h\n")
    out.append("Ledger-tracked GPU time (all G1b runs, `experiments/results.jsonl`, "
               "hardware contains `cuda`): **11343.5 s = 3.151 GPU-h** of the 5 "
               "GPU-h budget (profile 0.007, shared 0.200, failed main 0.001, "
               "main 2.254, ablation 0.060, batch32 0.119, compile 0.013, P sweep "
               "0.497). Ad-hoc development GPU checks earlier were small "
               "(<0.1 GPU-h estimated, not ledgered separately).\n")
    out.append("\nAddendum run `G1b_optimization_20261219-0902_frozengraph` adds "
               "**1306.1 s = 0.363 GPU-h** (within the addendum <=1 GPU-h budget); "
               "cumulative G1b ledger time is 12649.6 s = 3.514 GPU-h of 5. The "
               "addendum development capture checks on GPU6 were <0.02 GPU-h and "
               "not ledgered separately.\n")

    out.append("\n## 11. Decisions\n")
    out.append("- Preserve `src/cow/packed.py` default path and the G1 FAIL; "
               "optimised code lives only in new `src/cow/packed_fast.py`.\n")
    out.append("- Use the specialised zero-fork fast path as the optimised "
               "register-only exact baseline; use the general optimised path with "
               "phase-1 merged base + grouped low-rank deltas (`hybrid`) as the "
               "optimised packed pass; keep merged/shared/grouped A/B/C available "
               "for memory/latency comparison.\n")
    out.append("- For deployment latency within 1.3x, CUDA graph replay and static "
               "contexts are required; eager fallbacks remain above the cap. For "
               "vision F>0 under the current exact per-version representation the "
               "cap is not met; report plainly, do not change the threshold.\n")
    out.append("- Tracked raw outputs are copied under "
               "`experiments/G1b_optimization/results/`.\n")

    # ------------------------------------------------ addendum
    add = rows(one("*_frozengraph_latency.csv"))
    cont_add = json.load(open(one("*_frozengraph_contention.json")))
    n_snap_add = 0
    other_add = 0
    for row in cont_add["contention"]:
        for sk in ("snapshot_before", "snapshot_after"):
            snap = row[sk]
            if not snap:
                continue
            n_snap_add += 1
            a6 = [a for a in snap["apps"] if a["gpu_uuid"] == gpu_uuid]
            if len(a6) > 1:
                other_add += 1
    out.append("\n## 12. G1b addendum: fairness of the latency comparison "
               "(graph-captured frozen)\n")
    out.append("Protocol: physical GPU 6 only, exclusive (`nvidia-smi "
               "--query-compute-apps` clear; "
               f"{n_snap_add} before/after snapshots checked, "
               f"other-process-on-GPU6 events: {other_add}), "
               "batch 1, P=5, 5 blocks x 500 iters/cell, "
               "interleaved arms, same timing boundaries as the main campaign "
               "(eager front end + policy + model forward/heads; the frozen "
               "reference has no heads/policy, so `frozen_graph` times the same "
               "front end + frozen encoder boundary as `frozen`, with the front "
               "end eager as in all graph arms and the encoder graph-captured "
               "over static input buffers; BEATs relative-position bias is "
               "precomputed eagerly outside capture, matching the layer's "
               "`compute_bias`, because audio fbank and BEATs bias construction "
               "perform CPU->GPU copies that CUDA capture forbids). Correctness: "
               "`frozen_graph` vs eager `frozen` max abs difference is **0.0** "
               "for vision and **0.0** for audio. Ratios are per-block p95 "
               "relative to the SAME block's reference p95, median +/- block std "
               "across 5 blocks. Raw outputs: "
               "`results/*_frozengraph_latency*.csv/json`, `*_contention.json`.\n")
    out.append("\n| modality | F | mask | arm | p95 ms | vs eager frozen (the "
               "pre-registered G1 cap definition) | vs graph-captured frozen "
               "(strict like-for-like) |\n"
               "|---|---:|---|---|---:|---:|---:|\n")
    for r in add:
        out.append(
            f"| {r['modality']} | {r['F']} | {r['mask']} | {r['arm']} | "
            f"{fnum(r['p95_ms'])} | "
            f"{fnum(r['p95_ratio_vs_frozen'])} +/- "
            f"{fnum(r['p95_ratio_std'])} | "
            f"{fnum(r['p95_ratio_vs_frozen_graph'])} +/- "
            f"{fnum(r['p95_ratio_vs_frozen_graph_std'])} |\n")
    out.append("\nAddendum findings: (1) `frozen_graph` matches eager frozen "
               "numerically (max abs diff 0.0) and cuts frozen p95 to 3.65 ms "
               "vision / 13.68 ms audio at F=0 (0.50x / 0.46x of eager frozen), "
               "showing nearly half the apparent zero-fork speedup was eager "
               "frozen launch overhead; (2) vs the pre-registered eager-frozen "
               "cap definition this run gives at F=0: vision opt_reg_graph "
               "1.06x, opt_packed_graph 1.09x, opt_packed_eager 3.27x; audio "
               "0.59x / 0.56x / 1.04x (audio eager is lower than the main "
               "campaign's 1.52x; prior numbers unchanged); (3) vs the "
               "graph-captured frozen reference (strict like-for-like) the "
               "picture reverses: vision **fails 1.3x at every cell** (F=0 "
               "opt_reg_graph 2.11x, opt_packed_graph 2.16x; F=16 opt_packed_graph "
               "4.49x random / 4.50x clustered; zero-fork opt_reg_graph 2.13x / "
               "2.15x); audio **passes 1.3x at F=0 only** (opt_packed_graph "
               "1.20x, opt_reg_graph 1.26x) and **fails at F=16** "
               "(`opt_packed_graph` 1.88x random / 1.88x clustered; "
               "`opt_reg_graph` 1.31x / 1.32x). The 1.3x cap and all prior "
               "numbers are unchanged; this addendum adds the like-for-like "
               "comparison and shows that, against a graph-captured frozen "
               "backbone, vision does not meet the cap at F=0 either, and audio "
               "meets it only at zero forks.\n")

    with open(os.path.join(HERE, "report.md"), "w") as fh:
        fh.write("".join(out))
    print("wrote report.md lines", len("".join(out).splitlines()))


if __name__ == "__main__":
    main()
