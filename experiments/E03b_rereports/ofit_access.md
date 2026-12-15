# R1.5 — Stream-access audit of O-fit and baselines (read-only)

Spec: `experiments/E03b_rereports/spec.md` §R1.5; `docs/SPEC_N9-A02_v2.4.md` §R3-D.
Audit of existing code/records only; no runs, no GPU, no test content opened.
"Fit time" = parameters/statistics estimated offline; "test time" = what a single
evaluation input is allowed to read. Data split facts (train/dev/test disjointness)
are from `experiments/G0_integrity/report.md` §1–§5.

## 1. O-fit (`E03_phase1_diag_20261211-1947_ofit`)

Code: `experiments/E03_phase1_diag/diag.py:140-179`; scorer
`src/cow/diag/ofit.py:61-79`; loader guard `src/cow/train/data.py:30-51`.

| Stage | Audio | Vision |
|---|---|---|
| Fit time | Positive GMM: inc1 (phase-2/future) **train** stems, `diag.py:146,151`; negative GMM: label-agnostic sample of **all** FSD50K `split=="train"` clips, `diag.py:149-152` (from `dev.csv` filtered to train; never `eval.csv`) | Positive GMM: inc1 **train-split** images, `diag.py:157,182-194`; negative GMM: **all** `streams.vision.splits["train"]` images, `diag.py:160,162` |
| Inputs seen | 512 positive + 512 negative train inputs sampled with `rng=0` per stream; 200,000 patches/pool (audio uses first 404 of 512 sampled inputs; vision all 512), `diag.py:151-170`; recorded in `...-1947_ofit/metrics.json` | same, 100,352 patches/pool |
| Test time | Current input's layer-0 patches only (`test`/dev/D0 pair `y` or `u`), scored against the two frozen GMMs (`src/cow/diag/ofit.py:68-79`; used in `diag.py:763-785,801-815`). No labels, no stored old-phase inputs. | same |

**Older / future-phase exposure:** O-fit's fit-time data includes **future-phase
(inc1, phase-2) train inputs** in its positive pool and in its negative pool
(the negative pool is label-agnostic all-train, so it contains both base/older-phase
train clips and future inc1 train clips), and **older/base-phase train inputs**
in the negative pool. It sees **no dev or test inputs** at fit time (G0 report
§3, §5; `...-1947_ofit` run record and `ids/ofit_fit_pools.csv.gz`). It does see
future-phase *training* data at fit time, which a strict phase-causal deployable
selector would not have before phase 2; at test time it reads only the current
input, not any historical example.

**Repeated IDs (G0 §5):** the final `...-1947_ofit` run samples 512 unique
positive and 512 unique negative inputs per modality, but **11 audio clip IDs
and 1 vision image (231534) appear in both pools** (G0 report §5; verified in
`ids/ofit_fit_pools.csv.gz`, 22 audio rows / 2 vision rows with
`in_both_pos_and_neg=1`). Because every positive-pool ID is an inc1 train clip,
those repeated IDs are **future-phase (inc1) train clips contributing to both
the positive and negative GMMs**; the other negative-pool IDs are older/base
and other train clips. No dev/test IDs appear in either pool.

## 2. CoW-F

There is **no phase-2 CoW-F trainer/allocator implementation** in the repo; E03
contains phase-1 checkpoints and the generic versioned/read-rule primitives:
actions and read rule `src/cow/maps.py:1-77`, versioned packed forward
`src/cow/versioned.py:1-71,176-260`, reference restricted/phase-causal forwards
`src/cow/refs.py:230-270,273-310`, and phase-1 models
`src/cow/train/model.py:35-70`. Stream-access regime (spec-level and what the
code primitives allow):
- **Fit time:** phase-1 trains on phase-1 base **train** items only
  (`experiments/E03_phase1_diag/train.py:173-202`; `src/cow/train/data.py:100-119,180-190`);
  checkpoint selected on dev base mAP (`src/cow/train/trainer.py:279-289`).
  Spec: CoW-F is exact and exemplar-free, uses **no historical data**
  (`docs/SPEC_N9-A02_v2.4.md:459,732`).
- **Test time:** current input only; historical states/readouts are computed
  from the current input through frozen earlier versions and the read rule
  `rho_r(k)=max{s in V_k:s<=r}` (`src/cow/maps.py:8-10,49-60`;
  `src/cow/versioned.py:9-12,28-71`), not from stored old inputs. D1(ii) exercises
  the CoW read rule with phase-2 claims (`src/cow/diag/d1.py:1-11`;
  `src/cow/diag/common.py:349-357`), yielding exact zero old logit change.
  No O-fit/old-class training data is read at test time.

## 3. Full attention (LSL-like, D1(i))

- **Fit time:** phase-1 A model trained on phase-1 base **train** items only
  (`train.py:173-202`; `src/cow/train/trainer.py:279-289`); no phase-2 training
  data. D1 itself adds a **random** phase-2 LoRA (not trained) with its scale
  calibrated on 64 dev inputs (`src/cow/diag/d1.py:1-11,32-35`), and O-fit claim
  masks come from the O-fit GMM fitted on train inputs (above).
- **Test time:** current dev input only; all states attend densely to all
  states and old queries read phase-2-adapted states (`src/cow/diag/common.py:70-105,132-160`);
  D1(i) runs on all D0 dev inputs, D1(ii) on a fixed 500-input dev subset
  (`src/cow/diag/d1.py:8-11,35,130-200`; `diag.py:801-815`). No stored old inputs; no
  test inputs. It therefore has access to the current input's adapted states
  (the LSL-like leak), not to any replay buffer.

## 4. Frozen B

- **Fit time:** `Phase1FrozenModel` = frozen backbone + pooled per-class head
  (`src/cow/train/model.py:73-87,203-224`), trained on phase-1 base **train**
  items only (`train.py:173-202`; `trainer.py:279-289`, best-dev checkpoint).
  It does not use O-fit, old-phase replay or future-phase inputs.
- **Test time:** current input only, via mean-pooled frozen backbone features
  (`src/cow/train/model.py:108-120,203-224`); D0 Variant B reports only
  `a,d,d-a` on dev pairs (`src/cow/diag/d0.py:292-312`; `diag.py:763-785`).
  No dev/test inputs at fit time, no historical/future data at test time.

## 5. Other §R3-D competitors

Spec §R3-D (`docs/SPEC_N9-A02_v2.4.md:965`) also names *trained protected task
memories; appended patches with the same embeddings and projections; IT-d;
LST-w; L3A/ALMA-style analytic heads*. **None has an implementation in the code
base** (grep over `src/`, `experiments/`, `tests/`: only spec/report mentions;
`L3A` occurs only as the COCO class-order tag at `src/cow/data/coco.py:3,34`).
Their stream-access regimes are therefore not inspectable in code; no claim is
made beyond the spec text. E02 reference helpers (`src/cow/refs.py:230-310`) and
the E03 diagnostics are not implementations of those baselines.

## 6. Summary

| Entity | Fit-time data phases | Test-time inputs |
|---|---|---|
| O-fit | phase-2 inc1 train (positive & negative pool) + older/all phase-1 train (negative pool); 11 audio + 1 vision IDs in both pools | current input's layer-0 patches; no labels/memory |
| CoW-F (primitives only) | phase-1 base train (checkpoint); no historical data (spec) | current input + frozen earlier-phase read rule; no replay |
| Full attention LSL-like (D1) | phase-1 base train checkpoint + O-fit (phase-2 train) claim model; random phase-2 LoRA | current dev input, dense attention over adapted states; no replay |
| Frozen B | phase-1 base train only | current input, frozen pooled features |
| IT-d / LST-w / protected memories / appended patches / L3A / ALMA | not implemented in code | not implemented in code |
