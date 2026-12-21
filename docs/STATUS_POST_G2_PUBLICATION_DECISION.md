> **Q0 (verbatim):** "At zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?"

# STATUS POST-G2 — publication decision (2026-12-19, protocol v2.5)
Hard stop for the research lead. No test split was opened. No G3 training. No full multi-phase study. Phase-1 was not retuned. All numbers are DEV, ONE SEED for G2 (screen only: no publication claim). Commits: `pre-v2.5` tag (`5cb539c`), v2.5 spec `8853a38`, final `07f96fc` on origin/main.

## First page — the 14 questions

1. **Is genuine historical snapshot retention established?** **Yes, for the mathematics and for deployment-precision noise; not claimed bitwise in fp32.** E03c (`E03c_snapshot_validation_20261219-0400_full`, 3 seeds x 2 modalities, trained phase-1 checkpoints, real dev inputs): a genuine fork-only extension (A vs D) differs from the intact model by <= 7.9e-14 in fp64 (192/192 fixture cells pass, tolerance 1e-6) and by <= 9.0e-5 (reference) / 1.1e-4 (packed) in fp32 over 1,452 grid cells, all within the measured fp32 noise floor; 0 violations. Packed audio is bitwise identical to the intact model. The D1 `fork_only` variant was a **read-removal map** (old readers lose their base keys), not a fork-only extension; the "read-map effect" explanation was correct but the variant was mislabelled. Limit: the grid ran on a 16-input core subset per cell (primary cell on all 500 inputs); the all-dev extension was skipped (> 10 GPU-h projected).
2. **Best measured latency after optimisation?** G1b (`G1b_optimization_20261219-0533_bench_g1b_main`, `...-0902_frozengraph`, GPU 6, 5 blocks x 500 iters): zero forks, batch 1, CUDA-graph replay: vision **1.06-1.11x**, audio **0.56-0.63x** of the *eager* frozen reference; **2.11x (vision) and 1.20-1.26x (audio)** of a *graph-captured* frozen reference (like-for-like). With 16 actual forks: vision 1.87-2.30x eager / 4.49x graph-frozen; audio 1.07x eager / 1.88x graph-frozen.
3. **Does the original G1 cap pass?** **G1 as run: FAIL, permanently** (vision ~8.1x, audio ~3.7x at zero forks). After optimisation against the pre-registered eager-frozen definition: passes at zero forks (both modalities, needs CUDA graphs; eager execution still 2.9-3.4x vision, 1.4-1.5x audio), fails vision with forks. Against the strict like-for-like reference: fails in vision at zero forks and with forks; audio passes only at zero forks. **The cap is not convincingly met.** Memory: shared-projection deployment weights 430 MB vs 1,785 MB (vision) per-version merged copies.
4. **Does sparse adaptation improve acquisition?** **No (vision, audio), on this one-seed screen.** CoW-F with 16/8 random forks (B6) vs the zero-fork register+LoRA control (B2): vision -0.41 pp [-0.87, -0.09] (F16), -0.28 [-0.70, -0.06] (F8), -0.17 [-0.60, +0.07] (schedule); audio +0.00 [-0.24, +0.22] (F16). Screening row: **< 0.5 pp = weak sparse adaptation**.
5. **Does it beat register-only?** The gain of B6 over register-only (B1, vision +2.3 to +2.6 pp) is entirely the LoRA/register adaptation: B2 - B1 = +2.75 [+1.81, +3.66]. Sparse forks add nothing beyond B2. Audio: B1 is worse than the frozen pooled head (B1 - B0 = -7.79 [-12.11, -3.75]), a readout effect.
6. **Does it beat protected learned memory?** **No evidence.** Vision B3 - B6(F16) = +0.55 [-0.54, +1.76]; audio +0.32 [-1.83, +2.43]. B3 (Sandler et al. protected memory tokens, matched live states, +6.7%/+12.2% trainable params) is at least as good as CoW.
7. **Does it beat appended patch tokens?** **No evidence.** B4 - B6(F16): vision +0.16 [-0.07, +0.46], audio -0.18 [-0.68, +0.23]. The one-version-per-position rule shows no accuracy advantage.
8. **Learned allocation vs random?** **Indistinguishable (selector inert).** Initially reported as -2.6 pp, which was a **selection-protocol artefact I introduced** (B7 alone had warm-up epochs excluded from best-epoch selection). Selection-matched, post hoc: vision B7 - B6 = -0.19 pp [-1.33, +0.53]; audio +0.03 [-0.22, +0.38]. Policy, random and zero-fork masks give the same mAP/BCE; the policy fits its targets with R^2 1.8% (vision) / 0.8% (audio); exact-vs-proxy target correlation 0.02-0.32 (weak). Reported separately as a selector failure.
9. **Adaptation headroom in vision?** **Limited.** LoRA+register at zero forks gains +5.45 pp over a frozen pooled head (B2 - B0 [+3.82, +7.24]); full private adaptation (B8) is **worse** than B2 (-5.18 [-7.13, -3.32]) and no better than B0 (+0.27 [-1.96, +2.67]). No evidence that additional patch computation beyond B2 helps in this stream/recipe (B8 is a practical reference, not an upper bound; its recipe was matched, not tuned).
10. **Adaptation headroom in audio?** **No.** All adaptation arms are at or below the frozen pooled head: B2 - B0 = -2.97 [-7.09, +0.77]; B8 - B0 = -7.40 [-11.74, -3.27]. Consistent with the flat phase-1 audio result.
11. **Supported claims (dev, descriptive):** C1 exact retention (E03c, fixtures, packed==reference); C2 full attention leaks (0.68 audio / 0.18 vision mean |dlogit|) while the read rule gives 0; C9 oracle ownership recovers 43% (audio) / 57% (vision) of physical loss and location matters (location statistic positive; corrected CIs in S1); zero-fork CoW-F ("register + LoRA with exact retention", B2) works and its latency can be brought near frozen with CUDA graphs. Negative findings supported: sparse forks add nothing over B2; B3/B4 match CoW; learned allocation inert; O-fit unusable.
12. **Completely untested:** C3 confirmation (3 seeds, 2 class orders), C4 at multiple budgets, C6 historical forward transfer (G3), C7 computational substitution, C10 generality (class order, exposure, budget), the counterfactual historical-knowledge control, and every competitor beyond B0-B8 (IT-d, LST-w, isolated tails, L3A/ALMA analytic heads, replay/joint references). Exposure for G3 is adequate in vision (8.2% at F2=16) and low in audio (3.2% at F2=16; 6.5% at F2=32).
13. **GPU-h for the decisive G3 pilot:** **~4.2 (compute-only) to ~4.8 (planning) GPU-h** for H0-H5, vision, one seed, 15 epochs (`experiments/G3_prep/cost_estimate.md`). Follow-ons: F3 sweep 23.8-26, 3 seeds 12.4-14.4, second order ~4.2-4.8, audio ~2.7-3.6, counterfactual ~9-14. Guard used: ~16.3 of 40 (remaining ~23.7); the decisive pilot fits, the full sweep/replication do not without a new decision.
14. **Strongest remaining objection:** "Your own G2 shows that sparse private patch states add nothing over a zero-fork register+LoRA, and that protected memory tokens and appended patches do just as well; what remains is a method whose accuracy equals a simple exact baseline and whose latency does not meet the cap against a like-for-like reference. The proposed benefit (historical transfer) is untested, and with 8% exposure in two phases it may be too small to matter." Secondary objections: one seed; the exact baselines IT-d, LST-w, analytic heads (L3A/ALMA) are not implemented, so "strongest exact baseline" cannot be addressed; B8 below B2 hints the recipe may under-serve higher-capacity adaptation (not tuned per arm).

## Recommendation: **CONDITIONAL ADVANCE**
Weak sparse adaptation (screen row < 0.5 pp), no architectural advantage over protected memory/appended patches, and no deployment advantage under a like-for-like latency reference. The one hypothesis that remains meaningful and cheap is **historical forward transfer** (Q1-Q3), which two phases cannot refute. Advance **only** the G3 decisive pilot (~4.2-4.8 GPU-h). Pre-declared stop rule: if H1 and H3 do not exceed H0 with a CI excluding 0, **and** H3 does not beat H4/H5, then STOP the CoW line (simpler exact alternatives dominate; position-specific versioning has no demonstrated value). If you do not want to fund G3, the evidence already supports STOP.

## What was done (experiment IDs, commits)
| Item | Result | Where |
|---|---|---|
| P0 archive | tag `pre-v2.5`; E03b CSV change = duplicate seed-2 d0r (2.27 GPU-h) + re-aggregates, bit-identical; authoritative aggregates unchanged | `5cb539c`, RESEARCH.md |
| P1 E03c | 0 violations; D1 `fork_only` = read-removal map | `experiments/E03c_snapshot_validation/report.md` |
| P2 S1 | family-source graph is one giant component (audio 100%); old cluster bootstrap coverage 0.34 vs multiway 0.92 (nominal 0.95); CIs 1.7-4.3x wider; 7/250 D0 CI rows lose significance (audio restriction cost rows), vision D0, location statistic, D1 and S2 conclusions hold | `experiments/S1_stat_audit/report.md` |
| P3 G1b | see Q2/Q3 | `experiments/G1b_optimization/report.md` |
| P4-P6 G2 | 19 valid runs; B7 correction | `experiments/G2_headroom/report.md`, `b7_diagnosis.md` |
| P7 G3 prep | H0-H5 implemented, no training | `experiments/G3_prep/` |
| Baselines | registry | `docs/BASELINE_REGISTRY.md` |

## Compute ledger (GPU-h)
G1 0.40 + G1b 3.514 + G2 12.276 (Stage A 0.310, Stage B 11.967) + G3 prep ~0.1 = **~16.3 of 40**. Separate: E03 58.9 (ledger), E03b ~7.0 + 2.27 duplicate, E03c 0.80, S1 0 (CPU). Wasted in G2: 0.80 (history-bug failed first B6) + 0.81 (invalid duplicate B6) = ~1.6.

## Deviations, failures, limitations (all reported)
- G2 selection asymmetry (B7 only) was my error; corrected post hoc; selection now symmetric via `--select-window all` for G3. B7 was never retrained.
- B0 fails on GPU (CPU/CUDA index) — ran on CPU; history-block bf16 bug fixed after costing 1.6 GPU-h; no training numerics changed.
- Review rounds: G2 Stage A review R1 (9 findings fixed), R2 (4 minor fixed, 2 documented); third round not run (two-round rule).
- G1b: `torch.compile` failed in the environment toolchain; main-run vs addendum ratios differ (F16 vision 1.87x vs 2.30x eager) and both are reported; G1b arms are mechanism benchmarks with a stand-in policy, not timings of the trained G2 checkpoints; B3/B4/B8 have no packed implementation (no deployment latency claim).
- G2 per-class AP, per-example scores and checkpoint sha256 are archived (`stageB_runs.md`, `/data/hadar/n9-cow/results/G2/`).
- Baseline registry source-reading claims come from the worker (web search was cancelled for it; arXiv HTML reads were reported) and are not independently verified by me.
- Not done / known: the vision test background-host IDs are still unrecorded (manifest guard written, fix steps documented, not executed because they need test content); official BEATs checkpoint not verified (research lead); `diag.py` writes huge per-input arrays into results.jsonl lines 120/122/123.
- BEATs and ViT latency use a stand-in policy (3 ms) — the trained policy does not exist.

## Decisions needed from you
1. Fund G3 (decisive pilot ~4.2-4.8 GPU-h) under the stated stop rule — yes / no.
2. Whether to implement the missing exact baselines (IT-d, LST-w, L3A/ALMA analytic heads) before any superiority claim; the registry lists the work.
3. Whether the latency claim is retired from the headline (like-for-like cap not met) or pursued with fork-state compression research (vision with forks).
4. Whether to repeat G2 on 3 seeds / second class order (est. ~25 GPU-h; not authorised) or stop because the screen is flat.

---
## ADDENDUM 2026-12-20 — G3 decisive pilot result (research lead said "yes, go" to funding it)
**Pre-registered stop rule: STOP.** Details: `experiments/G3_prep/pilot_report.md`. Vision, one seed, dev only, prefix = G2 fixed-F=16 CoW-F checkpoint, F3=0, 5.45 GPU-h on GPU 4.
- New-class dev mAP: H0 68.51, H1 68.47, H2 68.58, H3 68.59, H4 68.63, H5 68.50 (each CI about +-2.1 pp).
- H1 − H0 = −0.04 pp [−0.88, +0.78]; H3 − H0 = +0.08 [−0.73, +0.91]; H3 − H4 = −0.04 [−0.18, +0.10]; H3 − H5 = +0.09 [−0.71, +0.91]. All CIs include 0.
- The learned selector collapsed to base reads (realised exposure 7e-5 of eligible positions), so H3 ≈ H0 and the H4/H5 controls matched that ~0 exposure; H1 (forced 8.2% historical reads) is the informative arm and shows no transfer. Negative-transfer: history better at 2,418 vs base better at 3,028 of 8,000 positions, mean loss change +4.7e-5.
- Retention: phase-1 and phase-2 logits unchanged on the packed fp32 path (0.0 drift, agreement 1.0); a separate bf16 deployed-path check reads 0.75 in every arm including H0, a bf16-vs-fp32 quantisation artefact, not forgetting.
- Caveats: one seed, one prefix (8.2% exposure), phase-3 learning peaks in epoch 0-1 for all arms; F2=32 prefix (16.3% exposure) and audio not run.
**Updated recommendation: STOP** for the CoW line as framed (the CONDITIONAL ADVANCE condition was tested and failed). Total guard use ~21.7 of 40 GPU-h.
