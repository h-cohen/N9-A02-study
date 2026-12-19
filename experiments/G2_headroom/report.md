> **Q0 (verbatim):** "At zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?"

# Gate G2 — adaptation headroom and architectural value (v2.5 P4-P6; dev only, one seed screen)

**Status:** G2 screen complete; 19 valid Stage B runs (vision 10, audio 9); one seed (seed 0) = cost/failure screen only; **no publication claim**. The INVALID_CONFIG duplicate vision B6 fixed-F16 run `G2_headroom_20261219-0924_stageB_q2_02_visionB6_fixedF16_s0` is excluded from all tables/figures and retained in the ledger. All dev scores are from `/data/hadar/n9-cow/results/G2/<run_id>_dev_scores.npz` (sha256 verified against each `eval_<run_id>.json`); the post-hoc matched-epoch last-epoch scores are from `<run_id>_dev_scores_last.npz` (sha256 in `eval_<run_id>_last.json`). **Correction:** the original B7 rows used an asymmetric best-epoch selection window (B7 excluded warm-up epochs; all other arms selected over all epochs), so the original B7 rows are marked † and are selection artefacts; see Problems and corrections.

## 0. Uncertainty method and dependence unit

- **vision**: 12039 dev observations, 12039 unique sources; unit = COCO dev image_id (one source per image/clip, 12039 source levels). S1 found giant source components only for the E01 composite diagnostic families (old/new/background sources reused across families); the G2 phase-2 dev sets are ordinary single-image/single-clip splits with unique item_ids and no cross-item source reuse. We therefore use the S1 multiway/pigeonhole source-level Bayesian bootstrap (`cow.stats.iter_pigeonhole_weights`, Exp(1) weights) with one source per observation (equivalently a source-aware example-level Bayesian bootstrap); paired arms use identical weight draws; AP is recomputed inside each of 2000 replicates; 95% CIs are 2.5/97.5 percentiles; seed 0.
- **audio**: 4170 dev observations, 4170 unique sources; unit = FSD50K dev clip filename (one source per image/clip, 4170 source levels). S1 found giant source components only for the E01 composite diagnostic families (old/new/background sources reused across families); the G2 phase-2 dev sets are ordinary single-image/single-clip splits with unique item_ids and no cross-item source reuse. We therefore use the S1 multiway/pigeonhole source-level Bayesian bootstrap (`cow.stats.iter_pigeonhole_weights`, Exp(1) weights) with one source per observation (equivalently a source-aware example-level Bayesian bootstrap); paired arms use identical weight draws; AP is recomputed inside each of 2000 replicates; 95% CIs are 2.5/97.5 percentiles; seed 0.
- If images/clips had shared source IDs, the same S1 multiway method would assign one factor weight per shared source ID (product weight); the unique item_ids observed here rule out item-level sharing within the available dev metadata.

## 1. Complete per-arm tables

Point mAP/AP are recomputed from the saved per-example logits; for vision B0 the npz recompute is 6.4e-7 below `metrics.json` `best_dev_map` (eval JSON reproduction within 1e-4); all other arms match to <3e-6. CIs are S1 source-bootstrap 95% CIs. Historical metrics: ALL arms (B0-B8) use `eval_<run_id>.json` `history_metrics` on the fixed `default_rng(0)` 500-input subset (fp32, autocast off), computed as the phase-1 logits of the deployed arm model vs the intact phase-1 `plain_forward`. No pre-fix `metrics.json` history rows remain; non-CoW arms (B0, B1, B3, B4) were re-evaluated under the fixed history path (see Problems).

**Selection protocol:** ALL arms (B0-B8) select on best new-class dev mAP over ALL epochs, **except original B7 runs**, which excluded their warm-up epochs from best-epoch selection (asymmetric; all other arms had no warm-up exclusion). Original B7 rows are therefore marked † and labelled selection artefacts; the matched-epoch post-hoc last-epoch comparison is reported in §2. Late epochs overfit (logit overconfidence; BCE ~0.7 at the last epoch for both B6 and B7 vision).

### Vision — accuracy and historical retention

| variant | new mAP % [95% CI] | new BCE | Brier (class-balanced) | Brier (mean) | hist mAP % | drift mean | drift max | pred agreement | noise-floor equality | realised forks mean | additional live states |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 65.15 [62.49, 67.85] | 0.413 | 0.0983 | 0.0621 | 77.45 | 2.93e-06 | 4.39e-05 | 1.0000 | 1.0000 | 0.000 | 0.000 |
| B1 | 67.85 [65.32, 70.68] | 0.188 | 0.0999 | 0.0526 | 77.45 | 2.93e-06 | 4.39e-05 | 1.0000 | 1.0000 | 0.000 | 1.000 |
| B2 | 70.59 [68.02, 73.35] | 0.193 | 0.0973 | 0.0529 | 77.45 | 4.44e-06 | 1.14e-04 | 1.0000 | 1.0000 | 0.000 | 1.000 |
| B3 | 70.73 [68.16, 73.76] | 0.186 | 0.0960 | 0.0518 | 77.45 | 2.93e-06 | 4.39e-05 | 1.0000 | 1.0000 | 0.000 | 17.000 |
| B4 | 70.34 [67.77, 73.14] | 0.195 | 0.0983 | 0.0533 | 77.45 | 4.45e-06 | 1.20e-04 | 1.0000 | 1.0000 | 16.000 | 17.000 |
| B6 F16 | 70.18 [67.67, 72.98] | 0.193 | 0.0980 | 0.0530 | 77.45 | 4.45e-06 | 1.20e-04 | 1.0000 | 1.0000 | 16.000 | 17.000 |
| B6 F8 | 70.31 [67.79, 73.07] | 0.193 | 0.0977 | 0.0530 | 77.45 | 4.39e-06 | 7.44e-05 | 1.0000 | 1.0000 | 8.000 | 9.000 |
| B6 sched | 70.42 [67.88, 73.19] | 0.191 | 0.0975 | 0.0527 | 77.45 | 4.45e-06 | 1.20e-04 | 1.0000 | 1.0000 | 16.000 | 17.000 |
| B7 † | 67.57 [65.54, 70.31] | 0.695 | 0.1030 | 0.0634 | 77.45 | 4.45e-06 | 1.20e-04 | 1.0000 | 1.0000 | 15.793 | 16.793 |
| B8 | 65.42 [63.05, 68.34] | 0.211 | 0.0906 | 0.0528 | 77.45 | 4.40e-06 | 1.03e-04 | 1.0000 | 1.0000 | 196.000 | 0.000 |

### Vision — cost, memory, latency and compute

| variant | trainable params (with / without policy) | deployment parameter bytes (fp32) | peak memory | FLOPs (GFLOPs) | functional p95 ms (ratio vs frozen) | G1b optimised CoW ratio vs eager frozen | G1b optimised CoW ratio vs graph-captured frozen | training GPU-h | policy-target GPU-h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 1,971,210 / 1,971,210 | 450,695,700 | 0 (CPU fallback; not measured on GPU) | 34.89 | 116.86 (0.37x) | — (non-CoW; not applicable) | — (non-CoW; not applicable) | 0.0000 | 0.0000 |
| B1 | 1,971,978 / 1,971,978 | 450,698,772 | 4,049,352,704 B (4.049 GB) | 35.07 | 31.10 (1.56x) | — (non-CoW; not applicable) | — (non-CoW; not applicable) | 0.3887 | 0.0000 |
| B2 | 2,193,162 / 2,193,162 | 451,583,508 | 4,057,333,760 B (4.057 GB) | 35.07 | 43.98 (2.56x) | 1.06x | 2.11x | 0.4411 | 0.0000 |
| B3 | 2,340,618 / 2,340,618 | 452,173,332 | 4,096,243,200 B (4.096 GB) | 35.53 | 51.67 (2.97x) | none (no packed/optimised implementation; no deployment latency claim) | none (no packed/optimised implementation; no deployment latency claim) | 0.5688 | 0.0000 |
| B4 | 2,193,162 / 2,193,162 | 451,583,508 | 4,500,114,432 B (4.500 GB) | 37.92 | 75.20 (3.91x) | none (no packed/optimised implementation; no deployment latency claim) | none (no packed/optimised implementation; no deployment latency claim) | 0.7330 | 0.0000 |
| B6 F16 | 2,193,162 / 2,193,162 | 451,583,508 | 4,482,232,832 B (4.482 GB) | 37.91 | 79.87 (4.09x) | 2.30x | 4.49x | 0.8316 | 0.0000 |
| B6 F8 | 2,193,162 / 2,193,162 | 451,583,508 | 4,349,960,192 B (4.350 GB) | 36.49 | 87.32 (4.69x) | 1.83x | not measured (addendum F=0/16 only) | 0.7897 | 0.0000 |
| B6 sched | 2,193,162 / 2,193,162 | 451,583,508 | 4,482,120,192 B (4.482 GB) | 37.91 | 74.37 (4.05x) | 2.30x | 4.49x | 0.7431 | 0.0000 |
| B7 † | 2,390,027 / 2,193,162 (policy 196,865) | 452,370,968 | 4,678,884,352 B (4.679 GB) | 37.87 | 204.92 (8.05x) | 2.30x (proxy, F16 random) | 4.49x (proxy, F16 random) | 0.9262 | 0.0111 |
| B8 | 2,193,162 / 2,193,162 | 451,583,508 | 5,357,249,536 B (5.357 GB) | 34.89 | 18.98 (0.84x) | none (no packed/optimised implementation; no deployment latency claim) | none (no packed/optimised implementation; no deployment latency claim) | 0.4064 | 0.0000 |

- B2 G1b attribution: G1b addendum F=0 opt_reg_graph (both references; addendum eager ratio 1.06, graph-captured frozen ratio 2.11; main-campaign F=0 opt_reg_graph eager ratio 1.11 in a separate run); mechanism proxy (G1b fixture/policy stand-in, not a G2 checkpoint deployment timing)
- B3 G1b: no packed/optimised implementation; not measured; no deployment latency claim.
- B4 G1b: no packed/optimised implementation; not measured; no deployment latency claim.
- B6 F16 G1b attribution: G1b addendum F=16 random opt_packed_graph (both references; eager 2.30, graph-captured frozen 4.49; main-campaign F=16 random opt_packed_graph eager ratio 1.87 in a separate run); mechanism proxy, not a G2 checkpoint deployment timing
- B6 F8 G1b attribution: G1b main-campaign F=8 random opt_packed_graph vs eager frozen (1.83); addendum graph-captured frozen reference was only measured at F=0/F=16, so no graph-frozen ratio at F=8; mechanism proxy, not a G2 checkpoint deployment timing
- B6 sched G1b attribution: G1b addendum F=16 random opt_packed_graph (both references; eager 2.30, graph-captured frozen 4.49; main-campaign F=16 random opt_packed_graph eager ratio 1.87 in a separate run); mechanism proxy, not a G2 checkpoint deployment timing
- B7 G1b attribution: PROXY ONLY: G1b addendum F=16 random opt_packed_graph (eager 2.30, graph-captured frozen 4.49); G1b has no learned allocation policy/masks and does not measure G2 B7; do not treat as B7 deployment latency
- B8 G1b: no packed/optimised implementation; not measured; no deployment latency claim.
- FLOPs convention (from metrics.json): forward multiply-adds x2; attention included; base n+1 states with M_1; phase-2 Q query states x K keys; memory K/V projected; B8 is a single pass over n+1 states with M_2 (`total_states_per_layer=n+1`, `additional_live_states_per_layer=0`), hence its 0 additional states is a counting convention, not zero adaptation (196 realised private forks). Exact FLOPs/bytes in `per_arm_metrics.csv`.
- Functional-forward p95 is the G2 training/eval batched functional forward with mask/policy routing timed against a same-block frozen reference; it is **not** deployment/packed latency. G1b ratios are mechanism-level optimised-path benchmarks (G1b fixture + policy stand-in, P=5), not timings of the trained G2 checkpoints; eager and graph-captured frozen references are kept separate and never mixed.

### Audio — accuracy and historical retention

| variant | new mAP % [95% CI] | new BCE | Brier (class-balanced) | Brier (mean) | hist mAP % | drift mean | drift max | pred agreement | noise-floor equality | realised forks mean | additional live states |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 42.10 [36.13, 49.90] | 0.258 | 0.0998 | 0.0746 | 53.67 | 9.52e-06 | 2.02e-04 | 1.0000 | 1.0000 | 0.000 | 0.000 |
| B1 | 34.30 [28.75, 41.86] | 0.278 | 0.1153 | 0.0825 | 53.67 | 9.52e-06 | 2.02e-04 | 1.0000 | 1.0000 | 0.000 | 1.000 |
| B2 | 39.13 [33.29, 46.52] | 0.289 | 0.1117 | 0.0851 | 53.67 | 1.04e-05 | 9.54e-05 | 1.0000 | 1.0000 | 0.000 | 1.000 |
| B3 | 39.45 [33.60, 46.68] | 0.314 | 0.1030 | 0.0872 | 53.67 | 9.52e-06 | 2.02e-04 | 1.0000 | 1.0000 | 0.000 | 17.000 |
| B4 | 38.95 [32.89, 46.33] | 0.290 | 0.1119 | 0.0853 | 53.67 | 1.06e-05 | 1.03e-04 | 1.0000 | 1.0000 | 16.000 | 17.000 |
| B6 F16 | 39.13 [33.15, 46.56] | 0.289 | 0.1119 | 0.0850 | 53.67 | 1.06e-05 | 1.03e-04 | 1.0000 | 1.0000 | 16.000 | 17.000 |
| B6 sched | 39.06 [33.12, 46.50] | 0.288 | 0.1118 | 0.0849 | 53.67 | 1.06e-05 | 1.03e-04 | 1.0000 | 1.0000 | 16.000 | 17.000 |
| B7 † | 38.72 [32.90, 45.89] | 0.474 | 0.1088 | 0.1173 | 53.67 | 1.06e-05 | 1.03e-04 | 1.0000 | 1.0000 | 16.000 | 17.000 |
| B8 | 34.70 [28.99, 42.27] | 0.275 | 0.1150 | 0.0820 | 53.67 | 1.08e-05 | 1.14e-04 | 1.0000 | 1.0000 | 496.000 | 0.000 |

### Audio — cost, memory, latency and compute

| variant | trainable params (with / without policy) | deployment parameter bytes (fp32) | peak memory | FLOPs (GFLOPs) | functional p95 ms (ratio vs frozen) | G1b optimised CoW ratio vs eager frozen | G1b optimised CoW ratio vs graph-captured frozen | training GPU-h | policy-target GPU-h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 985,605 / 985,605 | 389,731,916 | 0 (CPU fallback; not measured on GPU) | 93.53 | 240.10 (0.75x) | — (non-CoW; not applicable) | — (non-CoW; not applicable) | 0.0000 | 0.0000 |
| B1 | 986,373 / 986,373 | 389,734,988 | 19,909,328,896 B (19.909 GB) | 93.72 | 47.13 (1.82x) | — (non-CoW; not applicable) | — (non-CoW; not applicable) | 0.5767 | 0.0000 |
| B2 | 1,207,557 / 1,207,557 | 390,619,724 | 19,917,309,952 B (19.917 GB) | 93.72 | 60.12 (2.33x) | 0.59x | 1.26x | 0.5388 | 0.0000 |
| B3 | 1,355,013 / 1,355,013 | 391,209,548 | 19,918,787,584 B (19.919 GB) | 94.17 | 72.96 (2.75x) | none (no packed/optimised implementation; no deployment latency claim) | none (no packed/optimised implementation; no deployment latency claim) | 0.5435 | 0.0000 |
| B4 | 1,207,557 / 1,207,557 | 390,619,724 | 21,312,329,216 B (21.312 GB) | 96.74 | 91.77 (3.65x) | none (no packed/optimised implementation; no deployment latency claim) | none (no packed/optimised implementation; no deployment latency claim) | 0.5860 | 0.0000 |
| B6 F16 | 1,207,557 / 1,207,557 | 390,619,724 | 20,679,878,144 B (20.680 GB) | 96.73 | 107.31 (4.28x) | 0.89x | 1.88x | 0.6198 | 0.0000 |
| B6 sched | 1,207,557 / 1,207,557 | 390,619,724 | 21,271,761,920 B (21.272 GB) | 96.73 | 111.27 (3.28x) | 0.89x | 1.88x | 0.6320 | 0.0000 |
| B7 † | 1,404,422 / 1,207,557 (policy 196,865) | 391,407,184 | 21,609,897,984 B (21.610 GB) | 96.73 | 107.17 (4.02x) | 0.89x (proxy, F16 random) | 1.88x (proxy, F16 random) | 0.6401 | 0.0044 |
| B8 | 1,207,557 / 1,207,557 | 390,619,724 | 17,176,586,240 B (17.177 GB) | 93.53 | 28.50 (0.76x) | none (no packed/optimised implementation; no deployment latency claim) | none (no packed/optimised implementation; no deployment latency claim) | 0.3386 | 0.0000 |

- B2 G1b attribution: G1b addendum F=0 opt_reg_graph (both references; addendum eager ratio 0.59, graph-captured frozen ratio 1.26; main-campaign F=0 opt_reg_graph eager ratio 0.63 in a separate run); mechanism proxy (G1b fixture/policy stand-in, not a G2 checkpoint deployment timing)
- B3 G1b: no packed/optimised implementation; not measured; no deployment latency claim.
- B4 G1b: no packed/optimised implementation; not measured; no deployment latency claim.
- B6 F16 G1b attribution: G1b addendum F=16 random opt_packed_graph (both references; eager 0.89, graph-captured frozen 1.88; main-campaign F=16 random opt_packed_graph eager ratio 1.07 in a separate run); mechanism proxy, not a G2 checkpoint deployment timing
- B6 sched G1b attribution: G1b addendum F=16 random opt_packed_graph (both references; eager 0.89, graph-captured frozen 1.88; main-campaign F=16 random opt_packed_graph eager ratio 1.07 in a separate run); mechanism proxy, not a G2 checkpoint deployment timing
- B7 G1b attribution: PROXY ONLY: G1b addendum F=16 random opt_packed_graph (eager 0.89, graph-captured frozen 1.88); G1b has no learned allocation policy/masks and does not measure G2 B7; do not treat as B7 deployment latency
- B8 G1b: no packed/optimised implementation; not measured; no deployment latency claim.
- FLOPs convention (from metrics.json): forward multiply-adds x2; attention included; base n+1 states with M_1; phase-2 Q query states x K keys; memory K/V projected; B8 is a single pass over n+1 states with M_2 (`total_states_per_layer=n+1`, `additional_live_states_per_layer=0`), hence its 0 additional states is a counting convention, not zero adaptation (196 realised private forks). Exact FLOPs/bytes in `per_arm_metrics.csv`.
- Functional-forward p95 is the G2 training/eval batched functional forward with mask/policy routing timed against a same-block frozen reference; it is **not** deployment/packed latency. G1b ratios are mechanism-level optimised-path benchmarks (G1b fixture + policy stand-in, P=5), not timings of the trained G2 checkpoints; eager and graph-captured frozen references are kept separate and never mixed.

Per-class AP for all 19 runs is in `per_class_ap.csv` (supplementary); all per-arm numbers including exact bytes/FLOPs and full run IDs are in `per_arm_metrics.csv`; full run_ids for the variant labels are also in the ledger table below. B7 `policy-target GPU-h` = full-run `policy_target_wall_s/3600` (charged to B7; the separate Stage A target-timing runs 42.5 s/18.0 s are also counted in the Stage A ledger).

## 2. Paired bootstrap differences (identical examples, seed 0, 2000 replicates)

All entries are mAP percentage-point differences `A - B` with 95% paired source-bootstrap CIs (same Exp(1) weights for both arms, AP recomputed in every replicate). The v2.5 screening rows are prioritisation only: sparse CoW >= +2 pt (strong pending replication), 0.5-2 pt (continue to historical-transfer pilot), < 0.5 pt (weak sparse adaptation); B8 headroom; protected memory/appended copies matching CoW; learned vs random selection. The original B7-B6 rows (marked †) are selection artefacts from the asymmetric best-epoch selection window; their numbers remain visible but are not allocation effects. The post-hoc matched-epoch comparison (`post_hoc`, `selection-matched`) is reported separately for each stream.

### Vision — pre-registered paired comparisons

| A - B | point diff (pp) | 95% CI (pp) | v2.5 screening row / classification |
|---|---:|---:|---|
| B6 F16 - B2 | -0.41 | [-0.87, -0.09] | Sparse CoW < +0.5 pt: weak sparse adaptation (keep inexpensive transfer diagnostic); CI excludes 0 (negative, magnitude still < +0.5 pt) |
| B6 F8 - B2 | -0.28 | [-0.70, -0.06] | Sparse CoW < +0.5 pt: weak sparse adaptation (keep inexpensive transfer diagnostic); CI excludes 0 (negative, magnitude still < +0.5 pt) |
| B6 sched - B2 | -0.17 | [-0.60, +0.07] | Sparse CoW < +0.5 pt: weak sparse adaptation (keep inexpensive transfer diagnostic); CI includes 0 |
| B6 F16 - B1 | +2.34 | [+1.38, +3.28] | B6 vs B1 (register-only, not the strong zero-fork LoRA control): magnitude >= +2 pt; gain is shared with B2 vs B1 (LoRA/register adaptation), not evidence for sparse forks |
| B6 F8 - B1 | +2.47 | [+1.58, +3.38] | B6 vs B1 (register-only, not the strong zero-fork LoRA control): magnitude >= +2 pt; gain is shared with B2 vs B1 (LoRA/register adaptation), not evidence for sparse forks |
| B6 sched - B1 | +2.58 | [+1.71, +3.50] | B6 vs B1 (register-only, not the strong zero-fork LoRA control): magnitude >= +2 pt; gain is shared with B2 vs B1 (LoRA/register adaptation), not evidence for sparse forks |
| B2 - B1 | +2.75 | [+1.81, +3.66] | Readout/adaptation contrast (B2-B1); magnitude >= +2 pt (not a sparse-CoW row) |
| B2 - B0 | +5.45 | [+3.82, +7.24] | Readout/adaptation contrast (B2-B0); magnitude >= +2 pt (not a sparse-CoW row) |
| B1 - B0 | +2.70 | [+0.97, +4.70] | Readout/adaptation contrast (B1-B0); magnitude >= +2 pt (not a sparse-CoW row) |
| B8 - B2 | -5.18 | [-7.13, -3.32] | B8 headroom check: full private adaptation (practical reference, not upper bound) does not add positive headroom over zero-fork LoRA (B8-B2 = -5.18 pp, 95% CI [-7.13, -3.32]) |
| B3 - B2 | +0.14 | [-0.94, +1.25] | Protected memory B3 vs B2 (not matched live states; matched-states screen is B3 vs B6_F16 and B4 vs B6_F16) |
| B3 - B6 F16 | +0.55 | [-0.54, +1.76] | Protected memory/appended copies matching CoW: architectural advantage unestablished (CoW - comparator = -0.55 pp, 95% CI [-1.76, +0.54]; CoW not >= comparator with CI excluding 0) |
| B4 - B6 F16 | +0.16 | [-0.07, +0.46] | Protected memory/appended copies matching CoW: architectural advantage unestablished (CoW - comparator = -0.16 pp, 95% CI [-0.46, +0.07]; CoW not >= comparator with CI excluding 0) |
| B7 † - B6 F16 | -2.61 | [-4.72, -0.70] | Selection artefact: asymmetric best-epoch selection (original B7 excluded warm-up epochs; not an allocation effect; matched-epoch comparison is post_hoc/selection-matched; original diff -2.61 pp, 95% CI [-4.72, -0.70]) |
| B7 † - B6 sched | -2.85 | [-4.98, -0.90] | Selection artefact: asymmetric best-epoch selection (original B7 excluded warm-up epochs; not an allocation effect; matched-epoch comparison is post_hoc/selection-matched; original diff -2.85 pp, 95% CI [-4.98, -0.90]) |

### Vision — POST-HOC matched-epoch comparison (`post_hoc`, `selection-matched`)

| A - B | B7 last mAP % | B6 last mAP % | last BCE (B7 / B6) | point diff (pp) | 95% CI (pp) | label / classification |
|---|---:|---:|---:|---:|---:|---|
| B7 (last) - B6 F16 (last) | 67.57 [65.54, 70.31] | 67.76 [65.53, 70.43] | 0.695 / 0.715 | -0.19 | [-1.33, +0.53] | post_hoc; selection-matched; statistically indistinguishable from random at matched epochs; learned selection fails to beat random: report selector failure independently (learned - random = -0.19 pp, 95% CI [-1.33, +0.53]) |

- Both arms are evaluated at their last epoch (`last.pt`): B7 with its learned policy masks, B6 fixed-F16 with process-stable random eval masks; paired bootstrap uses the same 2000 source-bootstrap weight draws as the main table (AP recomputed inside every replicate). B7_last vs B6_last is selection-matched because both arms are scored at the same final epoch rather than through asymmetric best-epoch selection. Late epochs overfit (logit overconfidence; vision BCE ~0.7 at the last epoch for both B6 and B7).

### Vision — supporting headroom contrasts (descriptive, post hoc)

| A - B | point diff (pp) | 95% CI (pp) |
|---|---:|---:|
| B8 - B0 | +0.27 | [-1.96, +2.67] |
| B8 - B1 | -2.43 | [-4.11, -0.86] |
| B4 - B2 | -0.25 | [-0.63, +0.05] |

### Audio — pre-registered paired comparisons

| A - B | point diff (pp) | 95% CI (pp) | v2.5 screening row / classification |
|---|---:|---:|---|
| B6 F16 - B2 | +0.00 | [-0.24, +0.22] | Sparse CoW < +0.5 pt: weak sparse adaptation (keep inexpensive transfer diagnostic); CI includes 0 |
| B6 sched - B2 | -0.07 | [-0.28, +0.09] | Sparse CoW < +0.5 pt: weak sparse adaptation (keep inexpensive transfer diagnostic); CI includes 0 |
| B6 F16 - B1 | +4.83 | [+2.92, +6.54] | B6 vs B1 (register-only, not the strong zero-fork LoRA control): magnitude >= +2 pt; gain is shared with B2 vs B1 (LoRA/register adaptation), not evidence for sparse forks |
| B6 sched - B1 | +4.75 | [+2.87, +6.54] | B6 vs B1 (register-only, not the strong zero-fork LoRA control): magnitude >= +2 pt; gain is shared with B2 vs B1 (LoRA/register adaptation), not evidence for sparse forks |
| B2 - B1 | +4.82 | [+2.95, +6.58] | Readout/adaptation contrast (B2-B1); magnitude >= +2 pt (not a sparse-CoW row) |
| B2 - B0 | -2.97 | [-7.09, +0.77] | Readout/adaptation contrast (B2-B0); magnitude < +0.5 pt (not a sparse-CoW row) |
| B1 - B0 | -7.79 | [-12.11, -3.75] | Readout/adaptation contrast (B1-B0); magnitude < +0.5 pt (not a sparse-CoW row); audio B0 > B1: register-only hurts readout (negative diff for B1-B0) |
| B8 - B2 | -4.43 | [-6.14, -2.54] | B8 headroom check: full private adaptation (practical reference, not upper bound) does not add positive headroom over zero-fork LoRA (B8-B2 = -4.43 pp, 95% CI [-6.14, -2.54]) |
| B3 - B2 | +0.32 | [-1.83, +2.37] | Protected memory B3 vs B2 (not matched live states; matched-states screen is B3 vs B6_F16 and B4 vs B6_F16) |
| B3 - B6 F16 | +0.32 | [-1.83, +2.43] | Protected memory/appended copies matching CoW: architectural advantage unestablished (CoW - comparator = -0.32 pp, 95% CI [-2.43, +1.83]; CoW not >= comparator with CI excluding 0) |
| B4 - B6 F16 | -0.18 | [-0.68, +0.23] | Protected memory/appended copies matching CoW: architectural advantage unestablished (CoW - comparator = +0.18 pp, 95% CI [-0.23, +0.68]; CoW not >= comparator with CI excluding 0) |
| B7 † - B6 F16 | -0.41 | [-3.07, +2.18] | Selection artefact: asymmetric best-epoch selection (original B7 excluded warm-up epochs; not an allocation effect; matched-epoch comparison is post_hoc/selection-matched; original diff -0.41 pp, 95% CI [-3.07, +2.18]) |
| B7 † - B6 sched | -0.33 | [-2.92, +2.15] | Selection artefact: asymmetric best-epoch selection (original B7 excluded warm-up epochs; not an allocation effect; matched-epoch comparison is post_hoc/selection-matched; original diff -0.33 pp, 95% CI [-2.92, +2.15]) |
No audio fixed-F8 run was trained (audio has fixed-F16 and schedule; schedule includes F=32 as a mechanism point, selection eval at F=16).

### Audio — POST-HOC matched-epoch comparison (`post_hoc`, `selection-matched`)

| A - B | B7 last mAP % | B6 last mAP % | last BCE (B7 / B6) | point diff (pp) | 95% CI (pp) | label / classification |
|---|---:|---:|---:|---:|---:|---|
| B7 (last) - B6 F16 (last) | 38.23 [32.40, 45.08] | 38.19 [32.41, 45.06] | 0.431 / 0.433 | +0.03 | [-0.22, +0.38] | post_hoc; selection-matched; statistically indistinguishable from random at matched epochs; learned selection fails to beat random: report selector failure independently (learned - random = +0.03 pp, 95% CI [-0.22, +0.38]) |

- Both arms are evaluated at their last epoch (`last.pt`): B7 with its learned policy masks, B6 fixed-F16 with process-stable random eval masks; paired bootstrap uses the same 2000 source-bootstrap weight draws as the main table (AP recomputed inside every replicate). B7_last vs B6_last is selection-matched because both arms are scored at the same final epoch rather than through asymmetric best-epoch selection. Late epochs overfit (logit overconfidence; vision BCE ~0.7 at the last epoch for both B6 and B7).

### Audio — supporting headroom contrasts (descriptive, post hoc)

| A - B | point diff (pp) | 95% CI (pp) |
|---|---:|---:|
| B8 - B0 | -7.40 | [-11.74, -3.27] |
| B8 - B1 | +0.39 | [-0.22, +1.09] |
| B4 - B2 | -0.18 | [-0.71, +0.29] |

## 3. Interpretation (blunt; one seed = screen only, no publication claim)

### Does sparse adaptation improve acquisition?
- **vision**: sparse CoW vs B2 (strong zero-fork register+LoRA): B6_F16-B2 -0.41 pp [-0.87, -0.09]; B6_F8-B2 -0.28 pp [-0.70, -0.06]; B6_sched-B2 -0.17 pp [-0.60, +0.07]. vs B1 (register only): B6_F16-B1 +2.34 pp [+1.38, +3.28]; B6_F8-B1 +2.47 pp [+1.58, +3.38]; B6_sched-B1 +2.58 pp [+1.71, +3.50]. B2-B1 = +2.75 pp [+1.81, +3.66]. So sparse forks beat register-only B1 by the same margin that zero-fork LoRA B2 already achieves; against B2 the sparse point estimates are negative/zero and all fall in the **< +0.5 pt weak sparse adaptation** row. No evidence that sparse forks improve acquisition over strong zero-fork LoRA.
- **audio**: sparse CoW vs B2 (strong zero-fork register+LoRA): B6_F16-B2 +0.00 pp [-0.24, +0.22]; B6_sched-B2 -0.07 pp [-0.28, +0.09]. vs B1 (register only): B6_F16-B1 +4.83 pp [+2.92, +6.54]; B6_sched-B1 +4.75 pp [+2.87, +6.54]. B2-B1 = +4.82 pp [+2.95, +6.58]. So sparse forks beat register-only B1 by the same margin that zero-fork LoRA B2 already achieves; against B2 the sparse point estimates are negative/zero and all fall in the **< +0.5 pt weak sparse adaptation** row. No evidence that sparse forks improve acquisition over strong zero-fork LoRA.

### Do sparse forks beat protected memory (B3) or appended patches (B4)?
- **vision**: B3-B2 +0.14 pp [-0.94, +1.25]. At matched additional live states (17/layer): CoW F16 - B3 = -0.55 pp [-1.76, +0.54]; CoW F16 - B4 = -0.16 pp [-0.46, +0.07]. B3 trainable params are +6.7% vs B6 F16 (accepted <=15% tolerance). All CIs include 0; CoW is not >= comparator with CI excluding 0, so the **protected memory/appended copies matching CoW → architectural advantage unestablished** row applies. B3 has slightly higher point mAP than CoW in both streams, but the differences are small and uncertain.
- **audio**: B3-B2 +0.32 pp [-1.83, +2.37]. At matched additional live states (17/layer): CoW F16 - B3 = -0.32 pp [-2.43, +1.83]; CoW F16 - B4 = +0.18 pp [-0.23, +0.68]. B3 trainable params are +12.2% vs B6 F16 (accepted <=15% tolerance). All CIs include 0; CoW is not >= comparator with CI excluding 0, so the **protected memory/appended copies matching CoW → architectural advantage unestablished** row applies. B3 has slightly higher point mAP than CoW in both streams, but the differences are small and uncertain.

### Is learned allocation better than random?
- **vision**: original (asymmetric best-epoch) B7-B6 fixed-F16 -2.61 pp [-4.72, -0.70]; B7-B6 schedule -2.85 pp [-4.98, -0.90] — **selection artefact** (B7 excluded warm-up epochs from best-epoch selection while B6/all other arms selected over all epochs; these numbers are kept visible but withdrawn as an allocation effect). Matched last-epoch post-hoc comparison (`post_hoc`, `selection-matched`): B7(last) - B6 fixed-F16(last) = -0.19 pp [-1.33, +0.53] (B7 67.57% vs B6 67.76%). Learned allocation is **statistically indistinguishable from random placement at matched epochs**, and the policy is inert: on the same checkpoint, learned-policy vs paired-random vs zero-fork masks give the same mAP/BCE, and policy fit R² is 1.8% vision / 0.8% audio (`b7_diagnosis.md`). Per the v2.5 table row 'learned selection fails to beat random: report selector failure independently'; it does not rescue the architectural claim. Realised forks B7 15.793 vs B6 16.000 (|diff|=0.207 fork). B7 policy parameters 196,865; recorded exact-proxy target correlation 0.021 (single small sample, no tuning). Late epochs overfit (logit overconfidence; BCE ~0.7 at the last epoch for both B6 and B7 vision; audio last-epoch BCE ~0.43).
- **audio**: original (asymmetric best-epoch) B7-B6 fixed-F16 -0.41 pp [-3.07, +2.18]; B7-B6 schedule -0.33 pp [-2.92, +2.15] — **selection artefact** (B7 excluded warm-up epochs from best-epoch selection while B6/all other arms selected over all epochs; these numbers are kept visible but withdrawn as an allocation effect). Matched last-epoch post-hoc comparison (`post_hoc`, `selection-matched`): B7(last) - B6 fixed-F16(last) = +0.03 pp [-0.22, +0.38] (B7 38.23% vs B6 38.19%). Learned allocation is **statistically indistinguishable from random placement at matched epochs**, and the policy is inert: on the same checkpoint, learned-policy vs paired-random vs zero-fork masks give the same mAP/BCE, and policy fit R² is 1.8% vision / 0.8% audio (`b7_diagnosis.md`). Per the v2.5 table row 'learned selection fails to beat random: report selector failure independently'; it does not rescue the architectural claim. Realised forks B7 16.000 vs B6 16.000 (|diff|=0.000 fork). B7 policy parameters 196,865; recorded exact-proxy target correlation 0.320 (single small sample, no tuning). Late epochs overfit (logit overconfidence; BCE ~0.7 at the last epoch for both B6 and B7 vision; audio last-epoch BCE ~0.43).

### Is there adaptation headroom in vision and audio (B8, B2 vs B0/B1)?
- **vision**: B2-B0 = +5.45 pp [+3.82, +7.24]; B2-B1 = +2.75 pp [+1.81, +3.66]; B1-B0 = +2.70 pp [+0.97, +4.70]. B8 (full private adaptation, practical reference not upper bound) - B2 = -5.18 pp [-7.13, -3.32]; B8-B0 = +0.27 pp [-1.96, +2.67]; B8-B1 = -2.43 pp [-4.11, -0.86]. Vision has a clear adaptation gain from register+LoRA (B2 > B0/B1), but full private adaptation B8 gives no positive headroom over B2 and is only ~marginal over frozen B0; B8 is not an upper bound, yet it shows no extra acquisition headroom being left on the table by B2.
- **audio**: B0 > B1: B1-B0 = -7.79 pp [-12.11, -3.75] (register-only **hurts readout** relative to the frozen pooled head; report this readout effect separately from adaptation). B2-B1 = +4.82 pp [+2.95, +6.58] (LoRA recovers part of the register loss) but B2-B0 = -2.97 pp [-7.09, +0.77] (point estimate still below frozen pooled; CI includes 0). B8-B2 = -4.43 pp [-6.14, -2.54]; B8-B0 = -7.40 pp [-11.74, -3.27]; B8-B1 = +0.39 pp [-0.22, +1.09]. Audio shows no positive adaptation headroom over the frozen pooled readout; readout choice dominates, adaptation over B1 does not reach B0, and sparse forks add nothing over B2.

**Bottom line (negative results stated plainly):** one seed only, screen not agreement: sparse CoW forks do not improve new-class acquisition over the strong zero-fork register+LoRA baseline B2 in vision or audio; they match protected memory/appended patches (no architectural advantage established); learned allocation is statistically indistinguishable from random placement at matched epochs and the policy is inert (original B7 gap was a selection artefact; learned selection fails to beat random — report selector failure independently); full private adaptation B8 is not better than B2 (and in audio is worse than B0); vision adaptation helps mainly through LoRA/register (B2 > B0), while audio's frozen pooled head beats register-only B1. **No publication claim from this single-seed screen.**

## 4. Figures

### fig1_acquisition_vs_realised_additional_states.png

![fig1_acquisition_vs_realised_additional_states.png](figures/fig1_acquisition_vs_realised_additional_states.png)

Acquisition (new mAP % with 95% CI) vs additional live states/layer (state-count convention; coincident points offset slightly for visibility; B8=0 additional states by single-pass convention, 196 realised private forks).

### fig2_acquisition_vs_functional_p95_latency.png

![fig2_acquisition_vs_functional_p95_latency.png](figures/fig2_acquisition_vs_functional_p95_latency.png)

Acquisition vs G2 functional-forward batch-1 p95 latency (log ms; NOT deployment latency). Open markers separately mark G1b optimised CoW mechanism points (addendum F0/F16; main-campaign F8; B7 random-F16 proxy only).

### fig3_acquisition_vs_deployment_memory.png

![fig3_acquisition_vs_deployment_memory.png](figures/fig3_acquisition_vs_deployment_memory.png)

Acquisition vs total deployment parameter bytes (MB) and peak training memory (GB); B0 peak memory was not measured on GPU (CPU fallback).

### fig4_frozen_vs_packed_latency_decomposition.png

![fig4_frozen_vs_packed_latency_decomposition.png](figures/fig4_frozen_vs_packed_latency_decomposition.png)

G1 packed F=0 component timers (G1 bench_g1.json) and G1b torch.profiler wall/GPU-busy/idle decomposition with kernel counts (profile_summary.json).

### fig5_historical_prediction_drift.png

![fig5_historical_prediction_drift.png](figures/fig5_historical_prediction_drift.png)

Historical phase-1 logit drift (mean and max abs) across arms on log scale; all arms evaluated in fp32 on the fixed default_rng(0) 500-input subset; noise-floor tolerance 1e-3 shown (vision P=1 plain-vs-versioned fp32 floor 4.3e-5).

### fig6_incremental_cost_vs_fork_count.png

![fig6_incremental_cost_vs_fork_count.png](figures/fig6_incremental_cost_vs_fork_count.png)

G1b incremental p95 ratio vs fork count F (P=5 main campaign) and vs number of phases P (p_sweep F=0/16), eager-frozen reference, with 1.3x cap line.

### fig7_historical_exposure_vs_transfer_headroom.png

![fig7_historical_exposure_vs_transfer_headroom.png](figures/fig7_historical_exposure_vs_transfer_headroom.png)

G3 structural historical exposure (left; H1 actual read fraction, 5% low-exposure threshold) vs G2 acquisition-gap proxies for potential transfer headroom (right; 95% CIs). G3 training was not run; no simulated data.

All figure data sources and the script commit/sha256 are in `figures/manifest.json`; the script is `experiments/G2_headroom/analyze.py`.

## 5. Compute ledger and 40 GPU-h guard

### G2 per-run GPU-h (from `experiments/results.jsonl` records)

| run_id | stage | status | hardware | GPU-h | wall s / note |
|---|---|---|---|---:|---|
| `G2_headroom_20261219-0406_retention_vision` | Stage A | ok | cuda | 0.000000 | 0.0 s |
| `G2_headroom_20261219-0411_timing_vision` | Stage A | ok | cuda | 0.010306 | 37.1 s |
| `G2_headroom_20261219-0414_timing_audio` | Stage A | ok | cuda | 0.045417 | 163.5 s |
| `G2_headroom_20261219-0421_retention_vision` | Stage A | ok | cuda | 0.088861 | 319.9 s |
| `G2_headroom_20261219-0431_retention_audio` | Stage A | failed | cuda | 0.148306 | 533.9 s |
| `G2_headroom_20261219-0531_b7targets_vision` | Stage A | ok | cuda | 0.011806 | 42.5 s |
| `G2_headroom_20261219-0532_b7targets_audio` | Stage A | ok | cuda | 0.005000 | 18.0 s |
| `G2_headroom_20261219-0748_stageB_q1_01_visionB0_s0` | Stage B | failed | cuda | 0.030583 | 110.1 s; failed: RuntimeError: indices should be either on cpu or on the same d |
| `G2_headroom_20261219-0752_stageB_q1_01b_visionB0_cpu_s0` | Stage B | ok | cpu | 0.000000 | 2067.5 s (CPU fallback; 0 GPU-h) |
| `G2_headroom_20261219-0748_stageB_q2_01_visionB6_sched_s0` | Stage B | failed | cuda | 0.797167 | 2869.8 s; failed: HistoryMetricsError: RuntimeError: expected scalar type BFloat |
| `G2_headroom_20261219-0821_stageB_q1_02_visionB1_s0` | Stage B | ok | cuda | 0.388722 | 1399.4 s |
| `G2_headroom_20261219-0845_stageB_q1_03_visionB2_s0` | Stage B | ok | cuda | 0.441111 | 1588.0 s |
| `G2_headroom_20261219-0839_stageB_q2_01b_visionB6_sched_s0` | Stage B | ok | cuda | 0.743083 | 2675.1 s |
| `G2_headroom_20261219-0911_stageB_q1_04_visionB8_s0` | Stage B | ok | cuda | 0.406444 | 1463.2 s |
| `G2_headroom_20261219-0936_stageB_q1_05_visionB3_s0` | Stage B | ok | cuda | 0.568778 | 2047.6 s |
| `G2_headroom_20261219-1010_stageB_q1_06_audioB0_s0` | Stage B | failed | cuda | 0.023667 | 85.2 s; failed: RuntimeError: indices should be either on cpu or on the same d |
| `G2_headroom_20261219-0924_stageB_q2_02_visionB6_fixedF16_s0` | Stage B | ok | cuda | 0.811194 | 2920.3 s; INVALID_CONFIG duplicate (scores sha same as B6 schedule); excluded from tables/figures |
| `G2_headroom_20261219-1014_stageB_q1_07_audioB1_s0` | Stage B | ok | cuda | 0.576722 | 2076.2 s |
| `G2_headroom_20261219-1014_stageB_q2_02b_visionB6_fixedF16_s0` | Stage B | ok | cuda | 0.831583 | 2993.7 s |
| `G2_headroom_20261219-1014_stageB_q1_06b_audioB0_cpu_s0` | Stage B | ok | cpu | 0.000000 | 3428.7 s (CPU fallback; 0 GPU-h) |
| `G2_headroom_20261219-1049_stageB_q1_08_audioB2_s0` | Stage B | ok | cuda | 0.538806 | 1939.7 s |
| `G2_headroom_20261219-1121_stageB_q1_09_audioB8_s0` | Stage B | ok | cuda | 0.338556 | 1218.8 s |
| `G2_headroom_20261219-1104_stageB_q2_03_visionB6_fixedF8_s0` | Stage B | ok | cuda | 0.789722 | 2843.0 s |
| `G2_headroom_20261219-1142_stageB_q1_10_audioB3_s0` | Stage B | ok | cuda | 0.543500 | 1956.6 s |
| `G2_headroom_20261219-1152_stageB_q2_04_visionB4_fixedF16_s0` | Stage B | ok | cuda | 0.732972 | 2638.7 s |
| `G2_headroom_20261219-1255_stageB_r2_g4_01_audioB6_sched_s0` | Stage B | ok | cuda | 0.632000 | 2275.2 s |
| `G2_headroom_20261219-1255_stageB_r2_g0_01_visionB7_s0` | Stage B | ok | cuda | 0.926167 | 3334.2 s |
| `G2_headroom_20261219-1333_stageB_r2_g4_02_audioB6_fixedF16_s0` | Stage B | ok | cuda | 0.619806 | 2231.3 s |
| `G2_headroom_20261219-1404_stageB_r2_g0_02_audioB7_s0` | Stage B | ok | cuda | 0.640056 | 2304.2 s |
| `G2_headroom_20261219-1443_stageB_r2_g0_03_audioB4_s0` | Stage B | ok | cuda | 0.585972 | 2109.5 s |
| 40 other Stage A CPU smoke/small runs | Stage A | mixed | cpu | 0.000000 | 1298.9 s wall total; 0 GPU-h |
| **Stage A GPU subtotal** | | | | **0.309694** | includes failed retention_audio 0.1483 + B7 target timing 0.0168 |
| **Stage B GPU subtotal** | | | | **11.966611** | includes failed pre-resume attempts and INVALID_CONFIG duplicate 0.8112 |
| **G2 total GPU-h** | | | | **12.276306** | Stage A + Stage B |

Failed/invalid runs excluded from arm tables but retained in the ledger: `G2_headroom_20261219-0924_stageB_q2_02_visionB6_fixedF16_s0` (INVALID_CONFIG duplicate vision B6 fixed-F16, 0.811194 GPU-h, same dev-scores sha256 as the valid B6 schedule config; excluded); failed pre-resume vision B0 (`...-0748_stageB_q1_01_visionB0_s0`, 0.0306), vision B6 schedule (`...-0748_stageB_q2_01_visionB6_sched_s0`, 0.7972), audio B0 (`...-1010_stageB_q1_06_audioB0_s0`, 0.0237); Stage A retention_audio failed threshold on versioned fp32 (0.1483, packed bitwise accepted by decision); CPU fallback B0 vision/audio (0 GPU-h; 2067.5/3428.7 s wall). Earlier failed CPU smoke runs (`...-0347_visionB0_s0_smoke`, `...-0351_visionB7_s0_smoke`) are in the ledger CSV with 0 GPU-h.

### Cumulative ledger vs 40 GPU-h guard

| component | GPU-h (computed / nominal) | source / note |
|---|---:|---|
| G1 (E02b packed) | 0.343389 computed; nominal 0.40 | results.jsonl E02b CUDA records (main campaign 0.330972); brief/G1 report nominal ~0.40 |
| G1b optimisation | 3.513778 | results.jsonl G1b CUDA records (matches 3.514 report) |
| G2 Stage A timing/smokes | 0.309694 | results.jsonl G2 Stage A CUDA records |
| G2 Stage B | 11.966611 | results.jsonl G2 Stage B CUDA records (matches 11.97 report) |
| G3 prep timing | 0.000000 ledger; nominal ~0.1 | 6 G3 GPU timing records have duration_sec=0.0 in results.jsonl; G3_prep report nominal ~0.1 |
| **Cumulative guard (G1 nominal 0.40 + G1b + G2 + G3 nominal 0.1)** | **16.290083** | 40 GPU-h limit; remaining 23.709917 GPU-h |
| Cumulative using results.jsonl-only G1 (0.3434) and G3 ledger 0.0000 | 16.133472 | strict ledger-only lower bound; remaining 23.866528 GPU-h |
| E03c snapshot validation (reported separately) | 0.796250 | not part of the G1/G2 40 GPU-h guard; full run 2866.5 s |

## Problems and corrections

- **2026-12-19 — B7 selection-protocol asymmetry (correction; analysis only, no retraining).** *Cause:* the orchestrator introduced an asymmetry by accepting review finding 8 for B7 only: B7's warm-up epochs were excluded from best-epoch selection (`src/cow/train/phase2.py:965-969`, `:854-856`, `:1095`), while B6 and all other arms selected over all epochs; B7 warm-up dev evaluation also used an unfitted policy mask. B7 fixed-F16 was thereby scored at a late overconfident epoch (vision epoch 14) while B6 selected its early best epoch (vision epoch 0). The originally reported B7-B6 = -2.61 pp (vision) / -0.41 pp (audio) are selection artefacts, not allocation effects; the statement 'learned allocation loses to random (-2.6 pp)' is withdrawn (original numbers kept visible above, labelled selection artefact). *Correction:* post-hoc matched last-epoch comparison (`post_hoc`, `selection-matched`) from `last.pt` dev scores (`*_dev_scores_last.npz` + sha256): vision B7 67.57% vs B6 67.76% = -0.19 pp [-1.33, +0.53]; audio B7 38.23% vs B6 38.19% = +0.03 pp [-0.22, +0.38]. Learned allocation is statistically indistinguishable from random placement at matched epochs and the policy is inert (policy vs paired-random vs zero-fork masks give the same mAP/BCE; policy fit R² 1.8% vision / 0.8% audio; `b7_diagnosis.md`), per the v2.5 table row 'learned selection fails to beat random: report selector failure independently'. Late epochs overfit (logit overconfidence; vision BCE ~0.7 at the last epoch for both B6 and B7). ALL arms select on best dev mAP over all epochs except original B7 (excluded warm-up). Future runs use symmetric `--select-window {all,main_only}` default `all` for every arm including B7; B7 warm-up dev evaluation uses the fixed random eval mask so warm-up epochs are comparable; existing per-arm behaviour is reproducible via `main_only` for B7. No retraining.

## 6. Problems, deviations and caveats

1. **Historical-retention re-measurement (non-CoW arms):** the pre-fix non-CoW history rows (vision/audio B1 and B3, vision B4; recorded 0.75 drift, equality 0 from the mixed bf16/fp32 history block) are superseded. Vision and audio checkpoints for B0, B1, B3 and B4 were re-evaluated under the fixed history path (fp32, autocast off, fixed `default_rng(0)` 500-input subset, deployed-model phase-1 logits vs intact `plain_forward`). All eight rows have prediction agreement 1.0 and noise-floor equality (tol 1e-3) 1.0, with drift mean <=1.06e-5; drift max is vision B0/B1/B3 4.39e-5 and B4 1.20e-4, audio B0/B1/B3 2.02e-4 and B4 1.03e-4. Vision B0/B1/B3 max exceeds the single-input P=1 plain-vs-versioned fp32 floor (4.29e-5) by 2.2%, and B4 by 2.8x. Diagnosis on the same fixed 500 inputs (`history_noncoh_diagnosis.json`, same batched history protocol): the versioned P=1 old-reader floor is 1.14e-4 vision / 9.54e-5 audio; B4 fork vs no-fork is 1.20e-4 vs 1.14e-4 vision and 1.03e-4 vs 9.54e-5 audio, and perturbing all adapter/private parameters leaves B4 old-reader logits bitwise identical (max diff 0.0), so old queries/keys do not read private keys. B0 (no adapter read path) and B3 (memory tokens only in the phase-2 key set) reproduce the base-path fp32 op-order difference; audio base-path 2.02e-4 is identical across B0/B1/B3 and independent of adapter/memory/LoRA. Residual drift is fp32 implementation/reduction-order noise (consistent with Stage A versioned fp32 <=1.8e-4, fp64 <=7.8e-7), not a read-map effect; B3/B4 retention does not fail.
2. **Historical macro-mAP subsets aligned:** all 19 valid arms now use the fixed `default_rng(0)` 500-input subset in `eval_<run_id>.json`; previous non-CoW first-500 `metrics.json` values are superseded, so history mAP is directly comparable across arms (vision 77.45%, audio 53.67%).
3. **B0 CPU fallback / peak memory:** both B0 valid runs ran on CPU after GPU indexing bugs (wall 2067.5 s vision, 3428.7 s audio, 0 GPU-h); `peak_memory_bytes=0` means not measured on GPU, not zero memory. B0 eval/npz recompute differs from metrics.json by 6.4e-7 mAP (within the 1e-4 reproduction check).
4. **Stage A retention decision:** packed path is bitwise on audio and at the fp32 P=1 noise floor on vision; the versioned fp32 path differs by up to 1.77e-4 for B8 (fp64 <=7.8e-7), which triggered the `failed` status in the Stage A retention_audio record; accepted by stageB_decisions.md, no read-rule violation.
5. **B3 capacity:** m=16 matched additional live states 17/layer to B6 F16; trainable params are +6.7% vision / +12.2% audio vs B6 F16 (accepted <=15% tolerance).
6. **B4 implementation:** appended patches at same positions; registry `cow=False`; no packed/optimised implementation, no deployment latency claim. B3/B8 likewise have no packed/optimised implementation in G1b.
7. **B5:** equivalence check only (not trained twice); Stage A max |B6-B5| = 1.19e-6 vision / 1.04e-7 audio. No B5 row in arm tables.
8. **B7 targets:** policy-target cost is charged to B7 (run `policy_target_wall_s` reported; Stage A measured planned-subset targets 42.5 s/0.0118 GPU-h vision and 18.0 s/0.0050 GPU-h audio). Exact-vs-proxy target correlation is low and variable (Stage A 0.115 vision/0.080 audio; full-run metrics 0.021 vision/0.320 audio; small sample, no tuning). Original B7 best-epoch selection was asymmetric; the original B7-B6 gap is a selection artefact and at matched last epochs learned allocation is statistically indistinguishable from random placement with an inert policy (see Problems and corrections).
9. **G1b latency attribution:** G1b ratios are optimised-path mechanism benchmarks (phase-1+adapter fixture, policy stand-in, P=5) with eager-frozen and graph-captured frozen references kept separate; addendum `frozen_graph` is 0.50x vision/0.46x audio eager frozen, so like-for-like ratios are larger and vision fails 1.3x at F=0/F=16; audio passes only at F=0. Addendum only measured F=0/16; vision B6 F8 has eager reference only. B7 learned masks/policy are not in G1b (random F=16 proxy only). No deployment latency is claimed for B3/B4/B8 or for any trained G2 checkpoint.
10. **G3 exposure/timing:** G3 training was not run; exposure JSONs are structural pre-outcome prefix properties (vision F2=16/32: 8.16%/16.33%; audio F2=16/32: 3.23% (low-exposure flag, below 5%)/6.45%). G3 timing records have duration_sec=0.0 in results.jsonl, so the ~0.1 GPU-h in the guard table is the G3_prep report nominal.
11. **S1 dependence:** G2 dev items are unique images/clips, so the S1 multiway bootstrap with one source per observation reduces to an example-level Bayesian bootstrap; no shared-source IDs exist in the G2 dev inputs. CIs are dev sampling uncertainty only (one seed, one class order; no seed/cross-order uncertainty).

