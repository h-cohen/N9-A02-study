> **Q0 (verbatim, CLAUDE.md):** at zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?
# Gate: G1b bounded latency optimisation (v2.5 P3; cap 1.3x unchanged; G1 FAIL preserved)
**Verdict:** zero-fork overhead is predominantly an implementation problem: the original packed pass is 8.4x vision / 4.9x audio vs frozen p95 at F=0 (G1 FAIL preserved), while the specialised zero-fork path with CUDA-graph replay reaches **1.11x vision / 0.63x audio** at F=0 batch-1 (and the optimised general path 1.15x / 0.60x) vs **eager** frozen, **passing the unchanged 1.3x cap at F=0** for both modalities when CUDA graphs are used (eager still 2.9-3.4x vision, 1.4-1.5x audio because of many small-kernel launches and the policy stand-in). At F=16 actual-fork latency: vision opt_packed_graph 1.87x random / 2.31x clustered (**fails 1.3x**; zero-fork register-only graph baseline 0.97x / 1.10x), audio opt_packed_graph 1.07x random / 1.07x clustered (**passes 1.3x**) - all vs eager frozen. **Addendum (fairness, graph-captured frozen reference):** `frozen_graph` matches eager frozen exactly (max abs diff 0.0) and is itself 0.50x vision / 0.46x audio of eager-frozen p95, so strict like-for-like ratios are much larger: at F=0 vision `opt_reg_graph` **2.11x** / `opt_packed_graph` **2.16x** (**fail 1.3x**), audio 1.26x / 1.20x (pass 1.3x); at F=16 vision `opt_packed_graph` **4.49x random / 4.50x clustered** (**fails 1.3x**; zero-fork `opt_reg_graph` 2.13x / 2.15x also fails), audio `opt_packed_graph` **1.88x / 1.88x** (**fails 1.3x**; `opt_reg_graph` 1.31x / 1.32x). Thus the F=0 pass is reference-dependent (it holds against the pre-registered eager-frozen denominator, not against a graph-captured frozen baseline): like-for-like, vision fails 1.3x at F=0 and F=16 and audio passes 1.3x only at F=0. Remaining nonzero-fork cost is a mix of representation (extra version states / fork attention) and implementation (small per-version low-rank kernels, BEATs relative-bias). Shared dense base + low-rank projections remove the P dense weight copies: deployment weights shrink 1785 MB -> 430 MB vision (1736 -> 381 MB audio) with no accuracy change.
## 1. What ran
| run_id | what | status | device | GPU-h / duration |
|---|---|---|---|---|
| `G1b_optimization_20261219-0509_profile` | torch.profiler kernel/component profile (frozen, packed F0, random F8, clustered F16; both modalities) | ok | cuda:0 physical GPU 6 | 23.6 s / 0.0066 |
| `G1b_optimization_20261219-0510_shared_proj` | shared projections A/B/C + hybrid + memory accounting | ok | cuda:0 physical GPU 6 | 719.3 s / 0.200 |
| `G1b_optimization_20261219-0533_bench_g1b_main` | main latency campaign P=5, all F/masks, 6 arms, 5 blocks x 500 iters | ok | cuda:0 physical GPU 6 | 8112.5 s / 2.254 |
| `G1b_optimization_20261219-0758_ablate` | per-optimisation ablation (2 blocks x 50 iters) + diffs vs original | ok | cuda:0 physical GPU 6 | 216.4 s / 0.060 |
| `G1b_optimization_20261219-0802_batch32` | batch-32 secondary (frozen + optimised zero-fork eager/graph) | ok | cuda:0 physical GPU 6 | 428.8 s / 0.119 |
| `G1b_optimization_20261219-0810_compile` | torch.compile evaluation (failed in environment compiler) | ok | cuda:0 physical GPU 6 | 47.4 s / 0.013 |
| `G1b_optimization_20261219-0815_p_sweep` | P in {1,2,3,5} sweep at F in {0,16}, masks random+clustered, 5 blocks x 100 iters | ok | cuda:0 physical GPU 6 | 1790.6 s / 0.497 |
| `G1b_optimization_20261219-0902_frozengraph` | addendum fairness run: graph-captured frozen reference + 5 arms, F in {0,16} (random+clustered at 16), both modalities, 5 blocks x 500 iters; frozen_graph max abs diff vs eager = 0.0 | ok | cuda:0 physical GPU 6 | 1306.1 s / 0.363 |
| `G1b_optimization_20261219-0509_correctness` | pytest tests/test_packed_fast.py + tests/test_packed.py incl. slow (405 tests, 16 parallel CPU chunks) | ok | cpu | 0 s / 0 |
| `G1b_optimization_20261219-0527_bench_g1b_main` | failed first main attempt: int(meta.reg_idx) host sync inside graph capture; fixed by precomputing reg_idx_list in context | failed | cuda:0 physical GPU 6 | 4.9 s / 0.0014 |

Smoke runs (CPU, <2 min): `G1b_optimization_*_smoke` for profile, shared, ablate, bench, batch, compile; `uv run python experiments/G1b_optimization/run.py --smoke` exits 0 (17.9+54.7+33.6+9.9+7.8 s CPU). Original `src/cow/packed.py` was not modified (`git diff src/cow/packed.py` empty); default packed behaviour and the G1 verdict are bit-for-bit untouched.

## 2. Ranked bottleneck table (torch.profiler, CUDA sync)
Measured per forward on GPU6; GPU busy = sum of CUDA kernel durations; idle = wall - GPU busy under profiler (includes CPU launch and sync stalls). Full per-layer/component data: `results/*_profile_kernels.csv`, `*_profile_summary.json`, `*_profile_bottleneck.md`.

| modality | arm | wall ms | GPU busy ms | idle ms | kernels | kernels/layer | syncs | alloc calls | peak delta MB | top components (all layers: kernels, GPU ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| vision | frozen | 46.6 | 3.61 | 42.9 | 151 | 13 | 2 | 223 | 7.7 | frozen_layer 144k/3.53ms; front_end 5k/0.07ms; final_norm 2k/0.01ms |
| vision | packed_zero_fork | 167.3 | 9.85 | 157.4 | 1788 | 149 | 114 | 952 | 14.1 | qkv_proj 468k/2.43ms; fc1 60k/1.82ms; fc2 60k/1.70ms; out_proj 156k/0.83ms; reg_attention_gather 192k/0.66ms; patch_attention_out 24k/0.38ms |
| vision | packed_random_F8 | 175.3 | 11.48 | 163.8 | 1807 | 151 | 115 | 1153 | 15.0 | qkv_proj 324k/2.71ms; fc1 60k/2.09ms; fc2 108k/2.08ms; patch_attention_gather 300k/1.00ms; out_proj 108k/0.92ms; patch_attention_out 120k/0.67ms |
| vision | packed_clustered_F16 | 195.6 | 13.07 | 182.5 | 1855 | 155 | 115 | 1153 | 17.1 | qkv_proj 324k/2.64ms; fc1 108k/2.20ms; fc2 108k/2.16ms; patch_attention_out 120k/1.74ms; patch_attention_gather 300k/1.02ms; out_proj 108k/0.89ms |
| audio | frozen | 43.7 | 13.59 | 30.1 | 673 | 56 | 7 | 257 | 59.9 | frozen_layers 422k/11.15ms; front_end 249k/2.42ms; unattributed 2k/0.01ms |
| audio | packed_zero_fork | 297.4 | 27.01 | 270.3 | 4337 | 361 | 118 | 1597 | 67.5 | patch_attention_bias_mask 420k/5.02ms; qkv_proj 468k/3.21ms; reg_attention_bias_mask 1680k/3.21ms; fc2 60k/2.58ms; fc1 60k/2.50ms; front_end 249k/2.44ms |
| audio | packed_random_F8 | 304.2 | 29.15 | 275.1 | 4356 | 363 | 119 | 1798 | 67.9 | patch_attention_bias_mask 2100k/8.31ms; qkv_proj 324k/3.54ms; patch_attention_scores 360k/2.95ms; fc2 108k/2.94ms; fc1 60k/2.79ms; front_end 249k/2.38ms |
| audio | packed_clustered_F16 | 304.2 | 32.11 | 272.1 | 4404 | 367 | 119 | 1798 | 68.3 | patch_attention_bias_mask 2100k/8.36ms; patch_attention_out 120k/3.80ms; qkv_proj 324k/3.45ms; patch_attention_scores 360k/3.17ms; fc2 108k/3.00ms; fc1 108k/2.90ms |

Ranked findings: (1) original packed pass launches **1788 (vision) / 4337 (audio) kernels per forward** vs 151 / 673 for frozen and performs **114-119 device syncs** (metadata`.tolist()/.nonzero()` and Python per-version loops), dominating CPU launch overhead and GPU idle; (2) per-version projection calls dominate GPU time: vision `qkv_proj` 468 kernels/2.43 ms (39 kernels/layer), `fc1`/`fc2` 60 kernels each (5 versions x 12 layers), `out_proj` 156 kernels; audio `qkv_proj` 468 kernels and `fc1`/`fc2` 60 each; (3) BEATs attention bias/mask recomputation is the top audio kernel cost: `patch_attention_bias_mask` 5.02 ms at F0 and 8.3 ms at F8/F16, `reg_attention_bias_mask` 1680 kernels/3.21 ms even though register-query bias is identically zero; (4) gather/scatter/register handling (`reg_attention_gather` 192 kernels/0.66 ms vision, `patch_attention_gather` up to 300 kernels/1.0 ms) and policy (188-195 kernels/0.31-0.34 ms) are secondary; (5) front end and final norm/heads are small except audio front end (249 kernels/2.42 ms).

## 3. Per-optimisation effect table (each with correctness)
Same-block p95 ratio vs frozen; `diff` is max abs fp32 difference vs original `packed_forward` on the same map (ablation blocks: 2 x 50 iters). Frozen row is the reference baseline (diff N/A). fp64/fp32 correctness suite status: all variants PASS `tests/test_packed_fast.py` (40 tests; fp64 E02b thresholds + fp32 <=1e-5) and existing `tests/test_packed.py` (365 tests incl. slow F0-F10+R2).

| modality | map | variant | p50 ms | p95 ms | p95 ratio | max diff vs original | correctness |
|---|---|---|---:|---:|---:|---:|---|
| vision | F0 | frozen | 7.46 | 7.92 | 1.00 | N/A | reference (baseline) |
| vision | F0 | orig_packed | 62.86 | 64.25 | 8.11 | 0.0 | PASS |
| vision | F0 | fast_merged | 17.82 | 18.71 | 2.37 | 2.175569534301758e-06 | PASS |
| vision | F0 | fast_shared | 129.61 | 131.44 | 16.64 | 1.5497207641601562e-06 | PASS |
| vision | F0 | fast_grouped | 51.82 | 53.65 | 6.77 | 1.8924474716186523e-06 | PASS |
| vision | F0 | fast_hybrid_eager | 21.34 | 23.07 | 2.91 | 1.9371509552001953e-06 | PASS |
| vision | F0 | fast_hybrid_nosdpa | 25.63 | 27.10 | 3.42 | 9.238719940185547e-07 | PASS |
| vision | F0 | opt_hybrid_F0_eager | 25.22 | 26.68 | 3.37 | 1.9371509552001953e-06 | PASS |
| vision | F0 | fast_hybrid_graph | 7.83 | 8.34 | 1.05 | 1.9371509552001953e-06 | PASS |
| vision | F0 | opt_hybrid_ctx_prealloc | 21.77 | 24.09 | 3.04 | 1.9371509552001953e-06 | PASS |
| vision | F0 | opt_hybrid_graph | 8.04 | 8.34 | 1.05 | 1.9371509552001953e-06 | PASS |
| vision | F8_random | frozen | 7.52 | 8.04 | 1.00 | N/A | reference (baseline) |
| vision | F8_random | orig_packed | 63.42 | 65.16 | 8.63 | 0.0 | PASS |
| vision | F8_random | opt_merged | 33.86 | 35.05 | 4.63 | 1.6838312149047852e-06 | PASS |
| vision | F8_random | opt_shared | 129.24 | 133.79 | 17.44 | 1.519918441772461e-06 | PASS |
| vision | F8_random | opt_grouped | 55.26 | 57.58 | 7.52 | 1.6093254089355469e-06 | PASS |
| vision | F8_random | opt_hybrid_eager | 25.11 | 26.51 | 3.42 | 1.9073486328125e-06 | PASS |
| vision | F8_random | opt_hybrid_nosdpa | 38.52 | 40.10 | 5.36 | 9.238719940185547e-07 | PASS |
| vision | F8_random | opt_hybrid_ctx_prealloc | 22.58 | 23.59 | 3.14 | 1.9073486328125e-06 | PASS |
| vision | F8_random | opt_hybrid_graph | 16.60 | 17.05 | 2.26 | 1.9073486328125e-06 | PASS |
| audio | F0 | frozen | 21.49 | 25.34 | 1.00 | N/A | reference (baseline) |
| audio | F0 | orig_packed | 99.16 | 101.41 | 4.37 | 0.0 | PASS |
| audio | F0 | fast_merged | 23.74 | 24.79 | 1.07 | 8.195638656616211e-08 | PASS |
| audio | F0 | fast_shared | 134.80 | 139.37 | 5.94 | 1.0803341865539551e-07 | PASS |
| audio | F0 | fast_grouped | 57.93 | 61.10 | 2.65 | 1.043081283569336e-07 | PASS |
| audio | F0 | fast_hybrid_eager | 27.38 | 28.38 | 1.23 | 8.568167686462402e-08 | PASS |
| audio | F0 | fast_hybrid_nosdpa | 32.56 | 33.60 | 1.45 | 5.21540641784668e-08 | PASS |
| audio | F0 | opt_hybrid_F0_eager | 31.35 | 32.56 | 1.39 | 7.82310962677002e-08 | PASS |
| audio | F0 | fast_hybrid_graph | 17.01 | 17.69 | 0.77 | 8.568167686462402e-08 | PASS |
| audio | F0 | opt_hybrid_ctx_prealloc | 27.42 | 29.10 | 1.25 | 7.82310962677002e-08 | PASS |
| audio | F0 | opt_hybrid_graph | 15.85 | 16.29 | 0.70 | 7.82310962677002e-08 | PASS |
| audio | F8_random | frozen | 19.95 | 24.33 | 1.00 | N/A | reference (baseline) |
| audio | F8_random | orig_packed | 99.72 | 103.81 | 4.48 | 0.0 | PASS |
| audio | F8_random | opt_merged | 44.20 | 46.72 | 1.96 | 9.313225746154785e-08 | PASS |
| audio | F8_random | opt_shared | 140.12 | 142.74 | 6.19 | 9.313225746154785e-08 | PASS |
| audio | F8_random | opt_grouped | 65.84 | 67.85 | 2.92 | 1.2665987014770508e-07 | PASS |
| audio | F8_random | opt_hybrid_eager | 35.55 | 37.41 | 1.60 | 8.195638656616211e-08 | PASS |
| audio | F8_random | opt_hybrid_nosdpa | 59.44 | 61.82 | 2.62 | 6.332993507385254e-08 | PASS |
| audio | F8_random | opt_hybrid_ctx_prealloc | 31.48 | 34.48 | 1.42 | 8.195638656616211e-08 | PASS |
| audio | F8_random | opt_hybrid_graph | 24.98 | 25.94 | 1.11 | 8.195638656616211e-08 | PASS |

* torch.compile: **not available in this environment** — `BackendCompilerFailed` (inductor gcc `cuda_utils` build returned non-zero exit for both modalities); eager baseline recorded in `results/*_compile_compile_eval.csv`. Not used in reported arms.
* Effect summary: shared projections remove P dense weight copies (deployment 1785 -> 430 MB vision, 1736 -> 381 MB audio); phase-1 merged base + grouped low-rank deltas (`hybrid`) is the fastest representation (vision F0 21.3 ms eager vs 62.9 ms original; F8 25.1 vs 63.4 ms). Explicit SDPA is faster than explicit packed attention (21.3 vs 25.6 ms vision eager, 25.1 vs 38.5 ms F8; audio 27.4 vs 32.6 / 35.6 vs 59.4 ms). CUDA graph replay removes CPU launch overhead: vision F0 21.3 -> 7.8 ms, F16 25.6 -> 16.7 ms; audio F0 27.4 -> 17.0 ms, F16 33.7 -> 24.8 ms. Static context/preallocated workspace alone helps modestly (F8 vision 25.1 -> 22.6 ms) vs graph. Specialised zero-fork path is fastest eager zero-fork (vision 18.7 ms p95 vs 64.3 original; audio 24.8 vs 101.4).

## 4. Final latency table (batch 1, P=5, 5 independent blocks x 500 iters/cell; p95 ratio vs SAME block frozen p95; median across blocks +/- block std)

| modality | F | mask | arm | p50 ms | p95 ms | p95 block std | p95 ratio | ratio block std |
|---|---:|---|---|---:|---:|---:|---:|---:|
| vision | 0 | f0 | frozen | 6.91 | 7.12 | 0.26 | 1.00 | 0.00 |
| vision | 0 | f0 | opt_reg_eager | 20.40 | 20.71 | 0.60 | 2.90 | 0.02 |
| vision | 0 | f0 | opt_reg_graph | 7.77 | 7.95 | 0.05 | 1.11 | 0.03 |
| vision | 0 | f0 | packed_original | 59.46 | 60.03 | 1.74 | 8.41 | 0.06 |
| vision | 0 | f0 | opt_packed_eager | 23.14 | 23.58 | 0.84 | 3.30 | 0.02 |
| vision | 0 | f0 | opt_packed_graph | 7.99 | 8.18 | 0.09 | 1.15 | 0.03 |
| vision | 4 | random | frozen | 6.92 | 7.13 | 0.65 | 1.00 | 0.00 |
| vision | 4 | random | opt_reg_eager | 20.59 | 20.93 | 1.46 | 2.94 | 0.06 |
| vision | 4 | random | opt_reg_graph | 7.74 | 7.93 | 0.42 | 1.10 | 0.04 |
| vision | 4 | random | packed_original | 60.52 | 60.97 | 4.04 | 8.55 | 0.19 |
| vision | 4 | random | opt_packed_eager | 23.86 | 24.25 | 1.77 | 3.40 | 0.05 |
| vision | 4 | random | opt_packed_graph | 15.53 | 15.70 | 0.43 | 2.20 | 0.12 |
| vision | 4 | clustered | frozen | 6.95 | 7.78 | 2.39 | 1.00 | 0.00 |
| vision | 4 | clustered | opt_reg_eager | 20.58 | 22.57 | 6.21 | 2.90 | 0.11 |
| vision | 4 | clustered | opt_reg_graph | 7.76 | 8.15 | 1.11 | 1.05 | 0.12 |
| vision | 4 | clustered | packed_original | 60.86 | 66.52 | 16.93 | 8.55 | 0.40 |
| vision | 4 | clustered | opt_packed_eager | 24.01 | 26.30 | 6.70 | 3.38 | 0.13 |
| vision | 4 | clustered | opt_packed_graph | 15.54 | 15.95 | 1.29 | 2.05 | 0.31 |
| vision | 8 | random | frozen | 7.97 | 9.57 | 2.36 | 1.00 | 0.00 |
| vision | 8 | random | opt_reg_eager | 22.86 | 25.94 | 6.69 | 2.78 | 0.06 |
| vision | 8 | random | opt_reg_graph | 8.15 | 9.03 | 1.19 | 0.94 | 0.09 |
| vision | 8 | random | packed_original | 67.29 | 74.32 | 19.69 | 7.88 | 0.17 |
| vision | 8 | random | opt_packed_eager | 26.83 | 29.95 | 7.88 | 3.24 | 0.08 |
| vision | 8 | random | opt_packed_graph | 16.41 | 17.54 | 1.26 | 1.83 | 0.25 |
| vision | 8 | clustered | frozen | 7.72 | 8.42 | 1.72 | 1.00 | 0.00 |
| vision | 8 | clustered | opt_reg_eager | 22.30 | 23.65 | 4.90 | 2.80 | 0.06 |
| vision | 8 | clustered | opt_reg_graph | 8.06 | 8.78 | 0.72 | 1.01 | 0.09 |
| vision | 8 | clustered | packed_original | 65.72 | 68.35 | 13.97 | 8.10 | 0.14 |
| vision | 8 | clustered | opt_packed_eager | 26.03 | 27.63 | 5.45 | 3.23 | 0.07 |
| vision | 8 | clustered | opt_packed_graph | 16.29 | 16.96 | 0.96 | 1.98 | 0.20 |
| vision | 16 | random | frozen | 7.48 | 9.18 | 2.02 | 1.00 | 0.00 |
| vision | 16 | random | opt_reg_eager | 22.12 | 25.16 | 6.64 | 2.89 | 0.16 |
| vision | 16 | random | opt_reg_graph | 7.99 | 8.94 | 0.77 | 0.97 | 0.12 |
| vision | 16 | random | packed_original | 65.36 | 74.81 | 19.80 | 8.56 | 0.42 |
| vision | 16 | random | opt_packed_eager | 25.62 | 29.18 | 7.21 | 3.40 | 0.16 |
| vision | 16 | random | opt_packed_graph | 16.72 | 17.83 | 0.88 | 1.87 | 0.30 |
| vision | 16 | clustered | frozen | 6.93 | 7.22 | 0.07 | 1.00 | 0.00 |
| vision | 16 | clustered | opt_reg_eager | 20.52 | 21.01 | 0.19 | 2.91 | 0.02 |
| vision | 16 | clustered | opt_reg_graph | 7.77 | 7.97 | 0.01 | 1.10 | 0.01 |
| vision | 16 | clustered | packed_original | 61.18 | 62.01 | 0.71 | 8.58 | 0.04 |
| vision | 16 | clustered | opt_packed_eager | 23.98 | 24.48 | 0.27 | 3.39 | 0.02 |
| vision | 16 | clustered | opt_packed_graph | 16.49 | 16.69 | 0.03 | 2.31 | 0.02 |
| audio | 0 | f0 | frozen | 21.55 | 31.87 | 1.73 | 1.00 | 0.00 |
| audio | 0 | f0 | opt_reg_eager | 28.32 | 44.00 | 2.59 | 1.38 | 0.02 |
| audio | 0 | f0 | opt_reg_graph | 17.31 | 20.02 | 0.58 | 0.63 | 0.03 |
| audio | 0 | f0 | packed_original | 101.68 | 156.17 | 8.72 | 4.90 | 0.05 |
| audio | 0 | f0 | opt_packed_eager | 31.63 | 47.46 | 2.90 | 1.52 | 0.04 |
| audio | 0 | f0 | opt_packed_graph | 16.24 | 18.98 | 0.52 | 0.60 | 0.02 |
| audio | 4 | random | frozen | 22.89 | 32.14 | 1.83 | 1.00 | 0.00 |
| audio | 4 | random | opt_reg_eager | 29.80 | 44.16 | 3.85 | 1.37 | 0.04 |
| audio | 4 | random | opt_reg_graph | 17.99 | 20.67 | 0.67 | 0.64 | 0.02 |
| audio | 4 | random | packed_original | 106.01 | 155.03 | 6.88 | 4.73 | 0.16 |
| audio | 4 | random | opt_packed_eager | 38.35 | 55.80 | 3.00 | 1.71 | 0.02 |
| audio | 4 | random | opt_packed_graph | 25.28 | 27.97 | 0.69 | 0.88 | 0.03 |
| audio | 4 | clustered | frozen | 21.04 | 30.75 | 10.99 | 1.00 | 0.00 |
| audio | 4 | clustered | opt_reg_eager | 28.58 | 42.01 | 16.57 | 1.37 | 0.08 |
| audio | 4 | clustered | opt_reg_graph | 17.79 | 20.09 | 2.99 | 0.65 | 0.14 |
| audio | 4 | clustered | packed_original | 101.81 | 147.60 | 64.55 | 4.80 | 0.36 |
| audio | 4 | clustered | opt_packed_eager | 36.87 | 51.96 | 20.67 | 1.71 | 0.10 |
| audio | 4 | clustered | opt_packed_graph | 25.02 | 27.35 | 2.97 | 0.89 | 0.22 |
| audio | 8 | random | frozen | 21.62 | 29.38 | 9.40 | 1.00 | 0.00 |
| audio | 8 | random | opt_reg_eager | 28.30 | 39.93 | 13.43 | 1.36 | 0.04 |
| audio | 8 | random | opt_reg_graph | 17.65 | 19.80 | 2.90 | 0.67 | 0.14 |
| audio | 8 | random | packed_original | 101.45 | 133.67 | 49.41 | 4.81 | 0.18 |
| audio | 8 | random | opt_packed_eager | 36.37 | 48.28 | 16.23 | 1.71 | 0.04 |
| audio | 8 | random | opt_packed_graph | 24.96 | 27.19 | 2.77 | 0.93 | 0.22 |
| audio | 8 | clustered | frozen | 22.34 | 23.78 | 4.75 | 1.00 | 0.00 |
| audio | 8 | clustered | opt_reg_eager | 26.45 | 28.49 | 8.14 | 1.20 | 0.09 |
| audio | 8 | clustered | opt_reg_graph | 17.40 | 17.82 | 1.31 | 0.75 | 0.07 |
| audio | 8 | clustered | packed_original | 95.58 | 102.85 | 28.78 | 4.33 | 0.34 |
| audio | 8 | clustered | opt_packed_eager | 34.22 | 37.17 | 10.01 | 1.56 | 0.09 |
| audio | 8 | clustered | opt_packed_graph | 24.69 | 25.14 | 1.35 | 1.06 | 0.12 |
| audio | 16 | random | frozen | 21.82 | 23.47 | 0.17 | 1.00 | 0.00 |
| audio | 16 | random | opt_reg_eager | 26.08 | 26.61 | 0.05 | 1.13 | 0.01 |
| audio | 16 | random | opt_reg_graph | 17.31 | 17.70 | 0.02 | 0.75 | 0.01 |
| audio | 16 | random | packed_original | 94.75 | 95.97 | 0.29 | 4.09 | 0.02 |
| audio | 16 | random | opt_packed_eager | 33.73 | 34.41 | 0.07 | 1.46 | 0.01 |
| audio | 16 | random | opt_packed_graph | 24.80 | 25.12 | 0.05 | 1.07 | 0.01 |
| audio | 16 | clustered | frozen | 20.57 | 23.48 | 1.18 | 1.00 | 0.00 |
| audio | 16 | clustered | opt_reg_eager | 25.90 | 26.52 | 0.09 | 1.12 | 0.07 |
| audio | 16 | clustered | opt_reg_graph | 17.22 | 17.61 | 0.08 | 0.75 | 0.04 |
| audio | 16 | clustered | packed_original | 93.96 | 95.17 | 0.12 | 4.05 | 0.23 |
| audio | 16 | clustered | opt_packed_eager | 33.60 | 34.11 | 0.07 | 1.45 | 0.08 |
| audio | 16 | clustered | opt_packed_graph | 24.77 | 25.09 | 0.08 | 1.07 | 0.06 |
| audio | 32 | random | frozen | 19.82 | 20.93 | 0.12 | 1.00 | 0.00 |
| audio | 32 | random | opt_reg_eager | 26.23 | 26.81 | 0.08 | 1.28 | 0.01 |
| audio | 32 | random | opt_reg_graph | 17.37 | 17.75 | 0.04 | 0.85 | 0.01 |
| audio | 32 | random | packed_original | 94.61 | 96.01 | 0.43 | 4.58 | 0.02 |
| audio | 32 | random | opt_packed_eager | 33.85 | 34.45 | 0.11 | 1.65 | 0.01 |
| audio | 32 | random | opt_packed_graph | 25.73 | 26.08 | 0.06 | 1.25 | 0.01 |
| audio | 32 | clustered | frozen | 20.13 | 20.92 | 0.39 | 1.00 | 0.00 |
| audio | 32 | clustered | opt_reg_eager | 26.06 | 26.71 | 1.07 | 1.28 | 0.03 |
| audio | 32 | clustered | opt_reg_graph | 17.36 | 17.74 | 0.18 | 0.84 | 0.01 |
| audio | 32 | clustered | packed_original | 94.17 | 95.66 | 3.41 | 4.58 | 0.08 |
| audio | 32 | clustered | opt_packed_eager | 33.65 | 34.33 | 1.40 | 1.64 | 0.04 |
| audio | 32 | clustered | opt_packed_graph | 25.74 | 26.09 | 0.30 | 1.24 | 0.01 |

Note: `opt_reg_eager`/`opt_reg_graph` are the optimised register-only zero-fork baseline (no patch forks, latency independent of F); `packed_original` is `src/cow/packed.py`; `opt_packed_eager/graph` are the optimised general packed pass with the actual F forks. `opt_packed_graph` at F=0 uses the general path (not the zero-fork shortcut). Full per-block raw data: `results/*_bench_g1b_main_latency_blocks.csv`.

### P sweep (5 blocks x 100 iters/cell, F in {0,16}; p95 ratio vs same-block frozen; full CSV has p50/p95/std)

| modality | P | F | mask | frozen | opt_reg_eager | opt_reg_graph | packed_original | opt_packed_eager | opt_packed_graph |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| audio | 1 | 0 | f0 | 1.00 | 0.70 | 0.65 | 1.16 | 0.69 | 0.58 |
| audio | 1 | 16 | clustered | 1.00 | 0.73 | 0.66 | 1.21 | 0.72 | 0.60 |
| audio | 1 | 16 | random | 1.00 | 0.72 | 0.67 | 1.20 | 0.72 | 0.60 |
| audio | 2 | 0 | f0 | 1.00 | 1.18 | 0.74 | 2.05 | 1.26 | 0.66 |
| audio | 2 | 16 | clustered | 1.00 | 1.19 | 0.76 | 2.08 | 1.42 | 0.75 |
| audio | 2 | 16 | random | 1.00 | 1.18 | 0.76 | 2.07 | 1.41 | 0.74 |
| audio | 3 | 0 | f0 | 1.00 | 1.24 | 0.79 | 2.98 | 1.34 | 0.71 |
| audio | 3 | 16 | clustered | 1.00 | 1.23 | 0.79 | 2.97 | 1.52 | 1.14 |
| audio | 3 | 16 | random | 1.00 | 1.23 | 0.78 | 2.97 | 1.51 | 1.11 |
| audio | 5 | 0 | f0 | 1.00 | 1.28 | 0.84 | 4.65 | 1.45 | 0.79 |
| audio | 5 | 16 | clustered | 1.00 | 1.32 | 0.88 | 4.75 | 1.69 | 1.25 |
| audio | 5 | 16 | random | 1.00 | 1.33 | 0.89 | 4.80 | 1.72 | 1.26 |
| vision | 1 | 0 | f0 | 1.00 | 0.99 | 0.52 | 2.05 | 1.14 | 0.53 |
| vision | 1 | 16 | clustered | 1.00 | 1.00 | 0.51 | 2.04 | 1.15 | 0.52 |
| vision | 1 | 16 | random | 1.00 | 1.01 | 0.53 | 1.97 | 1.16 | 0.54 |
| vision | 2 | 0 | f0 | 1.00 | 2.56 | 0.77 | 3.68 | 2.76 | 0.78 |
| vision | 2 | 16 | clustered | 1.00 | 2.55 | 0.77 | 3.74 | 2.78 | 0.85 |
| vision | 2 | 16 | random | 1.00 | 2.50 | 0.76 | 3.64 | 2.72 | 0.84 |
| vision | 3 | 0 | f0 | 1.00 | 2.62 | 0.85 | 5.22 | 2.90 | 0.86 |
| vision | 3 | 16 | clustered | 1.00 | 2.65 | 0.82 | 5.18 | 2.96 | 1.84 |
| vision | 3 | 16 | random | 1.00 | 2.49 | 0.78 | 4.94 | 2.93 | 1.74 |
| vision | 5 | 0 | f0 | 1.00 | 2.86 | 1.06 | 8.57 | 3.30 | 1.09 |
| vision | 5 | 16 | clustered | 1.00 | 2.85 | 1.02 | 8.37 | 3.32 | 2.07 |
| vision | 5 | 16 | random | 1.00 | 2.85 | 1.00 | 8.40 | 3.22 | 2.04 |

### Batch 32 secondary (3 blocks x 100 iters; timing boundary front end + model, no batch-1 policy stand-in; original packed and general optimised paths are batch-1 only by design)

| modality | arm | p50 ms | p95 ms | p95 ratio | per-sample p95 ms |
|---|---|---:|---:|---:|---:|
| vision | frozen | 76.09 | 76.66 | 1.00 | 2.396 |
| vision | opt_reg_batch_eager | 85.66 | 86.40 | 1.13 | 2.700 |
| vision | opt_reg_batch_graph | 82.74 | 83.12 | 1.09 | 2.598 |
| audio | frozen | 321.18 | 323.87 | 1.00 | 10.121 |
| audio | opt_reg_batch_eager | 341.81 | 343.78 | 1.06 | 10.743 |
| audio | opt_reg_batch_graph | 340.40 | 342.70 | 1.06 | 10.709 |

## 5. Memory table (F=0 full input, fp32, P=5; analytic bytes plus measured GPU allocated peak)
`math` = frozen backbone + LoRA adapters + registers + heads; `trainable` = adapters + registers + heads; `deploy` = materialised inference weights (A replaces W0 with P merged copies; B/C keep one base W0 + adapters; hybrid materialises one phase-1 base W1 + adapters for versions >=2); `plan buffers` = actual persistent tensors built beyond backbone/params references; `peak total` = torch.cuda.max_memory_allocated during one forward (includes resident tensors). Analytic activation/temp workspace from `analytic_work`.

| modality | representation | math MB | trainable MB | deploy dense MB | deploy adapters MB | deploy total MB | plan buffers MB | activation MB (analytic) | temp workspace MB (analytic) | peak delta MB | peak total MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vision | frozen | 410.4 | 0.0 | 339.7 | 0.0 | 410.4 | 0.0 | 4.9 | 0.0 | 7.6 | 4806.5 |
| vision | A_original | 430.6 | 20.2 | 1698.7 | 0.0 | 1785.1 | 1698.8 | 8.0 | 3.1 | 12.2 | 6509.8 |
| vision | A_merged | 430.6 | 20.2 | 1698.7 | 0.0 | 1785.1 | 1801.4 | 8.0 | 3.1 | 15.3 | 6628.2 |
| vision | B_shared | 430.6 | 20.2 | 339.7 | 4.4 | 430.6 | 102.7 | 8.0 | 3.1 | 15.3 | 4917.0 |
| vision | C_grouped | 430.6 | 20.2 | 339.7 | 4.4 | 430.6 | 102.7 | 8.0 | 3.1 | 15.3 | 4917.0 |
| vision | hybrid | 430.6 | 20.2 | 339.7 | 3.5 | 429.7 | 612.3 | 8.0 | 3.1 | 15.3 | 5430.2 |
| audio | frozen | 361.2 | 0.0 | 339.7 | 0.0 | 361.2 | 0.0 | 19.4 | 0.0 | 57.3 | 4830.4 |
| audio | A_original | 381.5 | 20.2 | 1698.7 | 0.0 | 1736.0 | 1698.7 | 27.2 | 15.0 | 61.3 | 6533.1 |
| audio | A_merged | 381.5 | 20.2 | 1698.7 | 0.0 | 1736.0 | 1801.4 | 27.2 | 15.0 | 78.1 | 6665.2 |
| audio | B_shared | 381.5 | 20.2 | 339.7 | 4.4 | 381.5 | 102.7 | 27.2 | 15.0 | 76.4 | 4952.3 |
| audio | C_grouped | 381.5 | 20.2 | 339.7 | 4.4 | 381.5 | 102.7 | 27.2 | 15.0 | 76.4 | 4952.3 |
| audio | hybrid | 381.5 | 20.2 | 339.7 | 3.5 | 380.6 | 612.3 | 27.2 | 15.0 | 76.6 | 5463.2 |

Mathematical parameter counts are unchanged across modes (trainable 20.2 MB; total 430.6 MB vision / 381.5 MB audio). Materialised deployment weights for A are 4.1-4.2x the mathematical model (1785 MB vision, 1736 MB audio); B/C/hybrid need no P dense copies (430/381 MB, saving ~1.35 GB). Hybrid stores one phase-1 base W1 plus padded low-rank buffers (612 MB plan buffers vs 1701 MB for A).

## 6. Contention log & GPU rule
Device identity: NVIDIA RTX A6000, physical GPU 6 only (`CUDA_VISIBLE_DEVICES=6`, uuid `GPU-a78e4560-7557-16bc-018c-c174435a9bd9`). Every script sets the device, waits for `nvidia-smi --query-compute-apps` to show no other process on GPU6, and `time_blocks` verifies exclusivity before/after each block, retrying on contamination. Main+P-sweep contention snapshots: 400 before/after snapshots checked; no block had >1 process on GPU6 (other-process-on-GPU6 events: 0); raw snapshots are in `results/*_bench_g1b_main_contention.json` and `results/*_p_sweep_contention.json`. E03c used GPU6 earlier; timed runs were started only after it exited. No contention-adjusted figures were computed; all ratios are within-block paired against frozen.

## 7. Does the original 1.3x cap pass? (threshold unchanged)
* **Original G1 FAIL is preserved**: original packed pass at F=0 is 8.41x vision / 4.90x audio p95 vs same-block frozen (main campaign; G1 report 8.08x / 3.73x under its run conditions).
* **Optimised F=0 batch 1: PASSES the 1.3x cap for both modalities only with CUDA-graph arms**: vision `opt_reg_graph` 1.11x, `opt_packed_graph` 1.15x (eager 2.90x / 3.37x fail); audio `opt_reg_graph` 0.63x, `opt_packed_graph` 0.60x (eager 1.38x / 1.52x fail). Best achieved p95 ratios per modality at F=0 (batch 1): **vision 1.11x** (opt_reg_graph; general opt_packed 1.15x), **audio 0.60x** (opt_packed_graph).
* **F=16 batch 1 actual forks**: vision `opt_packed_graph` **1.87x random / 2.31x clustered — FAILS 1.3x** (zero-fork register-only baseline graph 0.97x / 1.10x); audio `opt_packed_graph` **1.07x random / 1.07x clustered — PASSES 1.3x** (eager 1.46x / 1.45x fails). Best achieved p95 ratios at F=16: vision 0.97x/1.10x zero-fork baseline graph (opt_packed_graph 1.87x/2.31x); audio 0.75x/0.75x zero-fork baseline graph (opt_packed_graph 1.07x/1.07x).
* F=4/F=8 results follow the same pattern (vision opt_packed_graph above 1.3x; audio near/below 1.3x) — see full table. Batch 32: opt_reg_batch_graph 1.09x vision / 1.06x audio (eager 1.13x/1.06x), passes 1.3x. P sweep (F=0/16) shows packed graph ratios grow with P (vision P=5 the worst); P=1-3 audio/vision generally inside 1.3x at F=0.

## 8. Verdict: implementation vs representation vs unavoidable
At **zero forks** the G1 overhead (vision ~8x, audio ~3.7-4.9x) is predominantly an **implementation** problem. Profiling shows hundreds to thousands of tiny per-version kernels per forward, per-layer BEATs bias recomputation (including zero-bias register queries), 114-119 host-device syncs from metadata construction, and materialised P-copy weights; fixing these (fused QKV, cached per-forward relative bias, batched SDPA phases, phase-1 merged base + low-rank deltas, CUDA graphs) brings F=0 to 1.11x/0.60x, inside the 1.3x cap. At **nonzero forks**, a substantial part of the remaining cost is **representation/method**: extra per-version patch states require additional low-rank corrections and fork attention (vision F16 graph 1.87-2.31x vs 0.97-1.10x zero-fork), though implementation still matters (small-N batched low-rank corrections, policy stand-in ~2.3 ms, BEATs bias kernels). It is not unavoidable for the zero-fork case; for vision F16 under the current exact per-version representation it remains above the cap, while audio already meets it with graph replay.

## 9. Deviations
- P sweep covers P in {1,2,3,5} at F in {0,16} (random+clustered) with 5 blocks x 100 iters (not full F grid/500 iters) to stay inside the <=5 GPU-h budget; main P=5 campaign is full F grid x 5 blocks x 500 iters.
- Batch 32 is benchmarked for frozen and the optimised zero-fork baseline only (3 blocks x 100 iters); original `packed.py` and the general optimised path are batch-1 only by design, and the policy stand-in is batch-1.
- `torch.compile` evaluation failed in the environment toolchain (inductor gcc compilation of `cuda_utils` error); recorded honestly in `results/*_compile_compile_eval.csv`, not used in results. CUDA graphs and preallocated/static contexts were evaluated.
- Shared-projection B/C implementations are eager Python low-rank correction loops and are slower than A/hybrid at batch 1 (many small kernels); they still demonstrate the ~1.35 GB memory saving. Hybrid (W1 base + grouped low-rank) is the representation used by the optimised arms.
- First main run failed (`G1b_optimization_20261219-0527_bench_g1b_main`) because `int(meta.reg_idx[...])` caused a host sync inside CUDA-graph capture; fixed by precomputing `reg_idx_list` in `prepare_opt_context` at build time. Failed smoke runs (`0426_ablate_smoke`, `0851_shared_smoke`) were script bugs fixed and rerun successfully; failed run dirs kept per AGENTS.
- Ablation has 2 blocks x 50 iters (focused per-optimisation table); formal latency arm results use 5 blocks x 500 iters.
- Correctness suite run in 16 OMP=1 parallel chunks; all 405 tests passed (365 existing including slow + 40 new); existing `packed.py` is unchanged so its slow suite result is preserved.

## 10. Compute & GPU-h
Ledger-tracked GPU time (all G1b runs, `experiments/results.jsonl`, hardware contains `cuda`): **11343.5 s = 3.151 GPU-h** of the 5 GPU-h budget (profile 0.007, shared 0.200, failed main 0.001, main 2.254, ablation 0.060, batch32 0.119, compile 0.013, P sweep 0.497). Ad-hoc development GPU checks earlier were small (<0.1 GPU-h estimated, not ledgered separately).

Addendum run `G1b_optimization_20261219-0902_frozengraph` adds **1306.1 s = 0.363 GPU-h** (within the addendum <=1 GPU-h budget); cumulative G1b ledger time is 12649.6 s = 3.514 GPU-h of 5. The addendum development capture checks on GPU6 were <0.02 GPU-h and not ledgered separately.

## 11. Decisions
- Preserve `src/cow/packed.py` default path and the G1 FAIL; optimised code lives only in new `src/cow/packed_fast.py`.
- Use the specialised zero-fork fast path as the optimised register-only exact baseline; use the general optimised path with phase-1 merged base + grouped low-rank deltas (`hybrid`) as the optimised packed pass; keep merged/shared/grouped A/B/C available for memory/latency comparison.
- For deployment latency within 1.3x, CUDA graph replay and static contexts are required; eager fallbacks remain above the cap. For vision F>0 under the current exact per-version representation the cap is not met; report plainly, do not change the threshold.
- Tracked raw outputs are copied under `experiments/G1b_optimization/results/`.

## 12. G1b addendum: fairness of the latency comparison (graph-captured frozen)
Protocol: physical GPU 6 only, exclusive (`nvidia-smi --query-compute-apps` clear; 60 before/after snapshots checked, other-process-on-GPU6 events: 0), batch 1, P=5, 5 blocks x 500 iters/cell, interleaved arms, same timing boundaries as the main campaign (eager front end + policy + model forward/heads; the frozen reference has no heads/policy, so `frozen_graph` times the same front end + frozen encoder boundary as `frozen`, with the front end eager as in all graph arms and the encoder graph-captured over static input buffers; BEATs relative-position bias is precomputed eagerly outside capture, matching the layer's `compute_bias`, because audio fbank and BEATs bias construction perform CPU->GPU copies that CUDA capture forbids). Correctness: `frozen_graph` vs eager `frozen` max abs difference is **0.0** for vision and **0.0** for audio. Ratios are per-block p95 relative to the SAME block's reference p95, median +/- block std across 5 blocks. Raw outputs: `results/*_frozengraph_latency*.csv/json`, `*_contention.json`.

| modality | F | mask | arm | p95 ms | vs eager frozen (the pre-registered G1 cap definition) | vs graph-captured frozen (strict like-for-like) |
|---|---:|---|---|---:|---:|---:|
| vision | 0 | f0 | frozen | 7.16 | 1.00 +/- 0.00 | 1.98 +/- 0.02 |
| vision | 0 | f0 | frozen_graph | 3.65 | 0.50 +/- 0.01 | 1.00 +/- 0.00 |
| vision | 0 | f0 | opt_reg_graph | 7.65 | 1.06 +/- 0.01 | 2.11 +/- 0.02 |
| vision | 0 | f0 | opt_packed_graph | 7.84 | 1.09 +/- 0.01 | 2.16 +/- 0.03 |
| vision | 0 | f0 | opt_packed_eager | 23.52 | 3.27 +/- 0.01 | 6.52 +/- 0.07 |
| vision | 16 | random | frozen | 7.10 | 1.00 +/- 0.00 | 1.95 +/- 0.02 |
| vision | 16 | random | frozen_graph | 3.64 | 0.51 +/- 0.00 | 1.00 +/- 0.00 |
| vision | 16 | random | opt_reg_graph | 7.76 | 1.09 +/- 0.01 | 2.13 +/- 0.01 |
| vision | 16 | random | opt_packed_graph | 16.33 | 2.30 +/- 0.02 | 4.49 +/- 0.02 |
| vision | 16 | random | opt_packed_eager | 24.23 | 3.41 +/- 0.02 | 6.65 +/- 0.10 |
| vision | 16 | clustered | frozen | 7.08 | 1.00 +/- 0.00 | 1.96 +/- 0.03 |
| vision | 16 | clustered | frozen_graph | 3.62 | 0.51 +/- 0.01 | 1.00 +/- 0.00 |
| vision | 16 | clustered | opt_reg_graph | 7.78 | 1.10 +/- 0.01 | 2.15 +/- 0.02 |
| vision | 16 | clustered | opt_packed_graph | 16.37 | 2.31 +/- 0.04 | 4.50 +/- 0.05 |
| vision | 16 | clustered | opt_packed_eager | 24.11 | 3.43 +/- 0.03 | 6.73 +/- 0.13 |
| audio | 0 | f0 | frozen | 29.72 | 1.00 +/- 0.00 | 2.17 +/- 0.13 |
| audio | 0 | f0 | frozen_graph | 13.68 | 0.46 +/- 0.03 | 1.00 +/- 0.00 |
| audio | 0 | f0 | opt_reg_graph | 17.26 | 0.59 +/- 0.04 | 1.26 +/- 0.01 |
| audio | 0 | f0 | opt_packed_graph | 16.29 | 0.56 +/- 0.04 | 1.20 +/- 0.02 |
| audio | 0 | f0 | opt_packed_eager | 30.51 | 1.04 +/- 0.07 | 2.23 +/- 0.07 |
| audio | 16 | random | frozen | 28.84 | 1.00 +/- 0.00 | 2.11 +/- 0.28 |
| audio | 16 | random | frozen_graph | 13.56 | 0.47 +/- 0.06 | 1.00 +/- 0.00 |
| audio | 16 | random | opt_reg_graph | 17.81 | 0.61 +/- 0.08 | 1.31 +/- 0.01 |
| audio | 16 | random | opt_packed_graph | 25.45 | 0.89 +/- 0.11 | 1.88 +/- 0.01 |
| audio | 16 | random | opt_packed_eager | 35.42 | 1.22 +/- 0.16 | 2.61 +/- 0.05 |
| audio | 16 | clustered | frozen | 34.06 | 1.00 +/- 0.00 | 2.52 +/- 0.35 |
| audio | 16 | clustered | frozen_graph | 13.53 | 0.40 +/- 0.05 | 1.00 +/- 0.00 |
| audio | 16 | clustered | opt_reg_graph | 17.91 | 0.53 +/- 0.06 | 1.32 +/- 0.01 |
| audio | 16 | clustered | opt_packed_graph | 25.46 | 0.75 +/- 0.09 | 1.88 +/- 0.01 |
| audio | 16 | clustered | opt_packed_eager | 36.17 | 1.07 +/- 0.12 | 2.67 +/- 0.08 |

Addendum findings: (1) `frozen_graph` matches eager frozen numerically (max abs diff 0.0) and cuts frozen p95 to 3.65 ms vision / 13.68 ms audio at F=0 (0.50x / 0.46x of eager frozen), showing nearly half the apparent zero-fork speedup was eager frozen launch overhead; (2) vs the pre-registered eager-frozen cap definition this run gives at F=0: vision opt_reg_graph 1.06x, opt_packed_graph 1.09x, opt_packed_eager 3.27x; audio 0.59x / 0.56x / 1.04x (audio eager is lower than the main campaign's 1.52x; prior numbers unchanged); (3) vs the graph-captured frozen reference (strict like-for-like) the picture reverses: vision **fails 1.3x at every cell** (F=0 opt_reg_graph 2.11x, opt_packed_graph 2.16x; F=16 opt_packed_graph 4.49x random / 4.50x clustered; zero-fork opt_reg_graph 2.13x / 2.15x); audio **passes 1.3x at F=0 only** (opt_packed_graph 1.20x, opt_reg_graph 1.26x) and **fails at F=16** (`opt_packed_graph` 1.88x random / 1.88x clustered; `opt_reg_graph` 1.31x / 1.32x). The 1.3x cap and all prior numbers are unchanged; this addendum adds the like-for-like comparison and shows that, against a graph-captured frozen backbone, vision does not meet the cap at F=0 either, and audio meets it only at zero forks.
