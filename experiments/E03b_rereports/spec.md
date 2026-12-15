# E03b_rereports — D1/D0 re-reports on existing E03 data (spec v2.4.1 §R1.3–R1.5, §S2)

## Decision and claim
- Decision: whether the E03 leakage/loss-decomposition diagnostics support the mechanism story under the corrected reporting (identical examples, one common baseline, oracle-count and shape-matched controls), before G1/G2 spend.
- Hypothesis: none new. All results are descriptive / exploratory re-reports. Recovery ratios (58% vision, 26% audio at seed 0; 56.6%/42.9% 3-seed) are DESCRIPTIVE.
- Why smallest: reuses E03 phase-1 checkpoints and dev inputs; no training.

## Data
- Dev split only (G0 row 1, `experiments/G0_integrity/report.md`). **No test split is opened or scored.**
- Same 6,080 audio / 21,703 vision dev inputs and the same fixed 500-input subset as E03 D1(ii); same 3 phase-1 seeds (A checkpoints; B for frozen).

## Method
### R1.3 D1 re-report (new `diag.py --which d1r`)
On IDENTICAL examples, per input, one common baseline = the intact old logits (phase-1 model, no perturbation, no restriction):
1. intact old logits;
2. restricted-map logits before the perturbation (read map restricted as in D0 "d"/"c" construction, no LoRA delta);
3. restricted-map logits after the perturbation (random phase-2 LoRA on claimed patches, E03 D1 calibration);
4. fork-only logits (old queries reading only forked/claimed patches' new states, no base reads).
Report per stream/seed: claim fractions, perturbation norms (relative block-output change actually realized), old Brier and AP (class-balanced Brier as in D0, AP macro over base classes), per-class logit scales (mean/std of |logit| per class), sample counts. Statements kept separate: (a) fixed-map invariance (2 vs 3 equal bitwise under the read rule), (b) equality to the intact model (1 vs 2; nonzero when a restriction removes evidence). Repeat with the trained phase-1 adapters (A) as the perturbation source in addition to the random LoRA.
### R1.4 D0 re-report (extend `d0.py`)
Raw a, b, c, d per seed and stratum (already available; export a clean table). Add two mask types next to orc/ofit/random:
- `rand_oc`: random mask with the ORACLE count on each input;
- `shape`: translated (and, as fallback when no valid translation exists, permuted) contiguous mask matched to the oracle mask on coverage count and valid support.
Keep `ofit` and its count control. Location statistic: paired, source-clustered c(random_oc) − c(orc) on the same inputs (family/source-clustered bootstrap, 2,000 resamples, seed 0; stratum CIs resample only the stratum's families). Evidence loss (b−a) reported separately.
### R1.5 O-fit stream access (read-only audit, no new runs)
State for O-fit and every baseline the stream-access regime (which phases' data each can see); check the O-fit negative pool and repeated sample IDs for older/future-input exposure (G0 report notes 11 audio clips + 1 vision image repeated across pos/neg pools). No other O-fit work.
### S2 audio separable-vs-overlapping reversal (existing predictions; CPU)
Covariates: energy ratio and effective SNR; old-class confidence on the isolated clip; duration and temporal overlap; spectral similarity vs BEATs-representation similarity. Fit physical loss on covariates with old-class identity as a (fixed or random) effect; source-clustered CIs. Must not delay G1.

## Settings
- Seeds: 0,1,2 (as E03). Bootstrap 2,000, seed 0. GPUs: idle only, leave one idle. Budget: report GPU-h separately from E03's 58.9 GPU-h.

## Criteria
- Sanity: restricted-map-before == restricted-map-after bitwise under the read rule; D0 identity (M=all: b=a, c=d) holds for the new masks; new masks match oracle count / coverage exactly (assert). Existing orc/ofit/random numbers reproduce E03 aggregate to 1e-6 (same seeds).
- No pass/fail threshold; all outputs exploratory/descriptive.

## Implementation contract
- Allowed files: `src/cow/diag/*`, `experiments/E03b_rereports/**`, `tests/`. Do not edit E03 run dirs, `report.md` of E03, or old results.jsonl lines.
- Expected artifacts: `experiments/E03b_rereports/{report.md, d1r_table.csv, d0r_table.csv, secondary/, ofit_access.md}` and runs under `experiments/E03b_rereports/runs/`.
