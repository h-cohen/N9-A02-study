# S2 — Audio separable-vs-overlapping physical-loss reversal (exploratory)

Training-free, CPU-only analysis of **existing** E03 D0 audio dev predictions
(3 seeds: `E03_phase1_diag_20261214-2042_d0`, `...-2220_d0`, `...-2252_d0`;
6,080 dev pairs = 3,040 old + 3,040 old-absent, 3,040 families). No test split
was opened or scored. All results are descriptive/exploratory; no causal or
confirmatory claim and no tuning on test.

Script: `experiments/E03b_rereports/secondary/analysis.py`; tables:
`secondary/tables/` (covariates, stratum summary, pair similarity, model
summary, coefficient tables, manifest). Run: 0 GPU-h.

## 1. Outcome and gap reproduced

For each seed and stratum we took the exact per-pair additive contribution to
the D0 class-balanced Brier change (`d - a`), using the same per-class
positive/negative pool denominators as `cow.train.metrics` and normalizing by
the stratum pair count (3,040 in both strata) so that the stratum mean equals
the reported stratum physical loss. Averaged over the 3 seeds:

| Stratum | n pairs | Seed 0 | Seed 1 | Seed 2 | 3-seed mean |
|---|---:|---:|---:|---:|---:|
| separable | 3,040 | 0.035216 | 0.036586 | 0.038370 | **0.036724** |
| overlapping | 3,040 | 0.016433 | 0.009801 | 0.014667 | **0.013633** |

Raw gap (separable − overlapping) = **0.023091**, family/source-clustered
bootstrap 95% CI [0.015569, 0.030756] (2,000 resamples, seed 0, clusters =
D0 group `o_source|n_source`, 3,038 clusters). The stratum means match the E03
report values (0.036724 vs 0.013633) to 1e-10 in the script assertion.

## 2. Covariates

Per audio dev family/pair (all from dev-only E01 metadata/renders; no test):

| Covariate | Definition / source |
|---|---|
| `energy_ratio_db` | `10*log10(sum(n)/sum(o))` from E01 `patches.npz` isolated linear-mel patch energies (`bg,o,n`) |
| `effective_snr_db` | `10*log10(sum(n)/(sum(o)+sum(bg)))` from the same patch energies (new vs old+background in mixture) |
| `old_conf` | sigmoid of stored D0 `a` logit on old-class index, averaged over 3 seeds. **`a` variant used:** D0 condition `a` on the old pair (`u='10'`, old+background, new absent); the absent pair's `a` (`u='00'`, background only) is not used for this covariate |
| `old_duration_s`, `new_duration_s` | durations of isolated o/n event supports from the dev render members (`member_10 - member_00`, `member_01 - member_00`; threshold 1e-6 of peak, 16 kHz) |
| `overlap_s`, `overlap_frac` | intersection of those o/n supports (seconds) and intersection / old duration |
| `spectral_sim` | E01 `pairs.json` class-average log-mel spectral cosine for the class pair (the same quantity used to define separable/overlapping quartiles) |
| `beats_sim` | cosine of class-mean frozen-BEATs final encoder representations (mean over patch tokens, 10 s center-crop/zero-pad inputs), computed on CPU for up to 8 distinct dev clips per class (34 classes; cached in `tables/beats_class_reps.npz`) |
| `pair_is_absent` | 1 for the old-absent D0 pair (`y='01'`), 0 for old pair (`y='11'`) |

Because old and absent pairs of a family share the same E01 render, the
family-level render covariates (energy/SNR, durations/overlap, similarities)
are attached to both pair rows and `pair_is_absent` is included as a control;
`old_conf` is the family's isolated-old-clip confidence. `pair_similarity.csv`
reports spectral and BEATs similarity per class pair and the available dev-clip
counts per class (up to 8 used for BEATs means).

## 3. Regression and explained gap

Model: OLS of per-pair outcome on `stratum_sep` (separable=1) plus covariates
and/or old-class fixed effects (29 old-class levels, 28 dummies). CIs are the
source-clustered bootstrap (2,000 resamples, seed 0) of adjusted stratum gap,
explained gap `raw_gap - adjusted_gap`, and explained percentage
`100*explained/raw_gap`.

| Model | Adjusted stratum gap | Explained | Explained % [95% CI] |
|---|---:|---:|---:|
| stratum only | 0.023091 | 0.000000 | 0.0% [−0.0, 0.0] |
| **old-class FE** | 0.030329 | −0.007238 | **−31.3% [−63.0, −1.1]** |
| `energy_ratio_db` alone | 0.021130 | 0.001961 | 8.5% [4.3, 14.7] |
| `energy_ratio_db` + FE | 0.028805 | −0.005714 | −24.7% [−55.8, 6.4] |
| `effective_snr_db` alone | 0.023531 | −0.000440 | −1.9% [−5.3, 0.3] |
| `effective_snr_db` + FE | 0.033432 | −0.010340 | −44.8% [−79.5, −15.2] |
| `old_conf` alone | 0.020970 | 0.002121 | 9.2% [−10.1, 24.1] |
| `old_conf` + FE | 0.033270 | −0.010179 | −44.1% [−84.9, −14.7] |
| `old_duration_s` alone | 0.022495 | 0.000596 | 2.6% [0.5, 5.9] |
| `old_duration_s` + FE | 0.030232 | −0.007141 | −30.9% [−63.1, −0.9] |
| `new_duration_s` alone | 0.020927 | 0.002164 | 9.4% [3.4, 18.5] |
| `new_duration_s` + FE | 0.028977 | −0.005886 | −25.5% [−57.0, 8.3] |
| `overlap_s` alone | 0.021092 | 0.001999 | 8.7% [3.5, 17.1] |
| `overlap_s` + FE | 0.029095 | −0.006004 | −26.0% [−57.0, 6.5] |
| `overlap_frac` alone | 0.022181 | 0.000910 | 3.9% [−0.2, 9.6] |
| `overlap_frac` + FE | 0.029519 | −0.006428 | −27.8% [−59.3, 5.3] |
| `spectral_sim` alone | 0.005041 | 0.018050 | **78.2% [14.2, 155.8]** |
| `spectral_sim` + FE | 0.066540 | −0.043449 | −188.2% [−353.0, −31.3] |
| `beats_sim` alone | 0.021021 | 0.002070 | 9.0% [−9.7, 28.7] |
| `beats_sim` + FE | 0.013592 | 0.009499 | 41.1% [−6.4, 95.8] |
| `pair_is_absent` alone | 0.023091 | 0.000000 | 0.0% [−0.0, 0.0] |
| all covariates | −0.023177 | 0.046268 | 200.4% [139.7, 296.5] |
| all covariates + FE | 0.054666 | −0.031575 | −136.7% [−275.7, −14.5] |

Key readings (exploratory):
- **Old-class identity fixed effect increases the stratum gap** rather than
  explaining it: adjusted gap 0.030329, explained −31.3% [−63.0, −1.1]. The
  class-balanced stratum pools also differ in defined classes (19 in
  overlapping vs 29 in separable; `stratum_summary.csv`), and old-class
  composition is not the source of the reversal.
- **Spectral similarity alone absorbs 78.2% [14.2, 155.8]**, but this is
  largely mechanical: separable vs overlapping is defined by the upper/lower
  quartiles of that same class-average log-mel cosine (E01 spec / `pairs.json`).
  It is not an independent mechanistic explanation. Adjusting for old-class FE
  flips it negative (−188%), consistent with strong between/within-class
  collinearity and class-specific stratum composition.
- **Frozen-BEATs representation similarity**, an independent similarity measure,
  explains 9.0% [−9.7, 28.7] alone and 41.1% [−6.4, 95.8] with old-class FE;
  both CIs include 0.
- Energy ratio explains 8.5% [4.3, 14.7] alone; effective SNR ~0%; old-class
  confidence 9.2% with CI crossing 0; duration/overlap covariates each explain
  roughly 0–9% alone and become negative with old-class FE.
- The all-covariate model over-adjusts (200% alone; −137% with FE) with wide CIs
  and is not interpreted as an additive decomposition.

## 4. Limitations and what was not computed

- All estimates are observational/exploratory on the existing dev diagnostic
  data; covariates are correlated and some (spectral similarity) are tied to
  the stratum definition. No test data opened; no tuning.
- A **random-effect old-class model (statsmodels MixedLM) was not run**:
  `statsmodels` is not installed and was not added as a dependency (avoiding a
  heavy dependency); the fixed-effect version is reported.
- BEATs similarity uses up to 8 distinct dev clips per class (CPU cost ~2 min
  for 34 classes); not all dev clips were encoded. Representations are
  mean-pooled final encoder features.
- Render covariates are family-level and therefore shared by the old and
  old-absent pair rows; absent pairs have no old source in their mixture, so
  their old-source energy/overlap covariates describe the family render rather
  than the absent input itself. `pair_is_absent` is included as a control.
- Bootstrap clusters are the D0 source-pair group `o_source|n_source`
  (3,038 clusters); family reuse of individual sources is not clustered
  separately.
