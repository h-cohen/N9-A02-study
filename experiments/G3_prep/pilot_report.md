> **Q0 (verbatim, CLAUDE.md):** at zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?

# Gate: G3 decisive historical-transfer pilot (v2.5 P7, research-lead approved 2026-12-20)

**Pre-registered stop rule (verbatim):** CONTINUE only if (H1 or H3 > H0 with 95% CI excluding 0) OR (H3 > H4 and H3 > H5 with CI excluding 0); otherwise STOP.
**VERDICT: STOP** (condition 1 false, condition 2 false). Vision, one seed, dev only, no test split. No tuning after seeing results.

## 1. What ran
Common prefix: G2 vision phase-2 CoW-F fixed-F=16 `G2_headroom_20261219-1014_stageB_q2_02b_visionB6_fixedF16_s0/best.pt`, sha256 `c308e7d728d2c13e157e143f0fa6a04e4f146501caf815ec7660ea256940edbf`. Eligibility file (defined from the common reference before outcomes): sha256 `e27c5155...71bf`. Phase 3: F3=0 (no new patch states), 15 epochs, seed 0, selection by new-class dev mAP over ALL epochs (`--select-window all`) for every arm, identical register/head/adapter capacity and schedule. Hardware: physical GPU 4 only (user-approved: the only idle GPU), sequential.
| arm | run_id | new-class dev mAP | best epoch | GPU-h |
|---|---|---:|---:|---:|
| H0 base fallback | G3_prep_20261220-0201_pilot_visionH0_s0 | 68.51 | 0 | 0.909 |
| H1 fixed latest | ...-0257_pilot_visionH1_s0 | 68.47 | 1 | 0.901 |
| H2 global selection | ...-0351_pilot_visionH2_s0 | 68.58 | 1 | 0.928 |
| H3 adaptive per-position | ...-0105_pilot_visionH3_s0 | 68.59 | 1 | 0.927 |
| H4 shuffled (count-matched) | ...-0448_pilot_visionH4_s0 | 68.63 | 1 | 0.921 |
| H5 random (exposure-matched) | ...-0544_pilot_visionH5_s0 | 68.50 | 0 | 0.861 |
Total 5.446 GPU-h (brief budget 6). Each arm's 95% CI is about ±2.1 pp (S1 source bootstrap, image-id units, AP recomputed in 2000 replicates, seed 0).

## 2. Paired comparisons (percentage points, identical dev images)
| comparison | diff | 95% CI |
|---|---:|---|
| H1 − H0 (fixed latest vs base) | −0.04 | [−0.88, +0.78] |
| H2 − H0 | +0.07 | [−0.76, +0.91] |
| H3 − H0 (adaptive vs base) | +0.08 | [−0.73, +0.91] |
| H3 − H1 | +0.12 | [−0.08, +0.33] |
| H3 − H2 | +0.01 | [−0.14, +0.14] |
| H3 − H4 (vs shuffled) | −0.04 | [−0.18, +0.10] |
| H3 − H5 (vs random) | +0.09 | [−0.71, +0.91] |
| H1 − H4 | −0.16 | [−0.36, +0.03] |
All CIs include zero; the largest point effect is 0.16 pp. Full table: `pilot_analysis/analysis_g3.json`.

## 3. Exposure (eligibility from the common reference)
- Eligible positions 192,624 (8.16% of positions carry an intermediate (phase-2) version; meets the 5% convention). Overwritten old fork positions 0%. Multiple-alternative fraction = eligible fraction (one intermediate version).
- Realised reads of an intermediate version: H1 100% of eligible (8.16% of all positions); H0 and H2 0%; **H3 7.3e-5 of eligible (5.9e-6 of all positions)**, and H4/H5 were matched to that count. So the learned selector collapsed to "read base": H3 ≈ H0, and H4/H5 (matched to H3's exposure) ≈ H0 as well. The H3 vs H4/H5 comparison therefore cannot probe location effects: exposure ~0. H1 is the informative arm (forced 8.2% historical reads).
- H4/H5 dev exposure is derived from H3's dev-time counts (stated asymmetry: they are controls).

## 4. Negative-transfer analysis (8,000 sampled eligible positions, other routes fixed)
For the fixed-latest arm H1: history better than base at 2,418 positions, base better at 3,028, equal (within tolerance) at 2,554; mean change in new-class loss when switching to history +4.7e-5 (history marginally worse, effect negligible; histogram in `analysis_g3_negative_transfer_hist.csv`). Other arms are similar (H2/H3/H4: 2,3xx vs 3,1xx). Harmful transfer is slightly more frequent than helpful transfer, but the magnitudes are tiny (|Δloss| < 1e-3 at ~85% of positions).

## 5. Secondary route-swap (evaluation-only; NOT a trained arm)
Re-evaluating each trained checkpoint under forced base vs forced latest reads: H1 68.52 vs 68.47; H3 68.59 vs 68.56 (differences ≤ 0.05 pp in all six checkpoints). Consistent with no usable signal in the intermediate states.

## 6. Retention
Phase-1 and phase-2 logits unchanged through the packed fp32 path in all six arms: max abs 0.0, prediction agreement 1.0. The additional "deployed batched/bf16 path" check reports max abs 0.75, agreement 0.9999 for phase-1 in ALL six arms, including H0 (which reads base only, so it is mathematically the intact model); it is the bf16 output quantisation of large logits compared against the fp32 intact reference, not forgetting (phase-2 deployed retention is exactly 0.0). Recorded as a measurement-protocol caveat: a bf16-vs-bf16 comparison would be the right deployed check.

## 7. Interpretation (what is and is not shown)
- **Not supported:** historical forward transfer (C6), selective historical transfer (Q3). H1 and H3 do not beat H0; H3 does not beat the shuffled/random controls; the selector learns to ignore history.
- **Not refuted in general, but here is the case:** this pilot used one seed, one prefix (F2=16, 8.2% exposure), and phase-3 learning that peaks in the first one or two epochs for every arm (all arms ~68.5); the selector's collapse is itself evidence that reading the intermediate state is mildly unhelpful. The F2=32 mechanism prefix (16.3% exposure) and audio (3.2%/6.5% exposure) were not run. The phase-2 prefix itself carried no accuracy gain over a zero-fork LoRA (G2), so its forked states may be nearly equal to what the base path computes with the same adapter; that likely limits what historical reads can transfer.
- Per the pre-registered rule the recommendation becomes STOP for the CoW line (position-specific versioning shows no accuracy, architecture or transfer advantage in this program).

## 8. Compute and deviations
G3 pilot 5.446 GPU-h; guard (G1 0.40 + G1b 3.514 + G2 12.276 + G3 timing ~0.1 + G3 pilot 5.446) ~ 21.7 of 40. The ops worker exited at its OpenCode usage limit after launching the detached driver; the queue completed, the analysis was run by the orchestrator (`analyze_g3.py --runs ...`). G3 code review: CHANGES_REQUIRED (2 major, 7 minor), all fixed before the run, no third round.
