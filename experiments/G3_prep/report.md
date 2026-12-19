# G3_prep report — v2.5 P7: decisive historical-transfer pilot (implement + cost only)

**Q0 (verbatim):** "At zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?"

Status: **implementation + tests + CPU tiny smoke + exposure on the available
phase-2 prefix structure + cost estimate only. No G3 training was launched.**

## Implementation status

- `src/cow/arms/history.py` — phase-3 arms **H0-H5** (`H_ARM_IDS`): base
  fallback (H0), fixed latest (H1), global learned scalar gate (H2), adaptive
  per-position small MLP selector on pre-branch patch+3x3-neighbourhood
  features trained end-to-end with a straight-through binary decision (H3),
  shuffled selection preserving per-input reference counts among eligible
  positions (H4), random selection at matched realised exposure rate (H5).
  Common eligibility/version map/read-map construction from the phase-2
  prefix (before outcomes), batched phase-3 forward with frozen phase-1/2
  states computed without autograd graph, cumulative shared-adapter
  `M_3 = W0 + Delta_1 + Delta_2 + Delta_3`, P=3 packed reference/retention
  helper, exposure summary, negative-transfer matched-assignment diagnostic.
  Straight-through was chosen over the v2.4 paired-target scheme: it needs no
  extra target-generation pass (no extra GPU-h), uses only current-phase
  labels, and has no old labels/O-fit; documented in the module docstring.
- `src/cow/train/phase3.py` — phase-3 trainer on top of phase 2: loads the
  common G2 phase-2 prefix checkpoint, freezes `Delta_2/r_2/H_2`, trains only
  `r_3/H_3/Delta_3` (plus H2/H3 selector), F3=0 (no new forks), same data
  (inc2 current-phase labels only), schedule, optimiser and seed across arms,
  new-class dev mAP selection, saves `best.pt` (sha256), packed retention
  check for **phase-1 AND phase-2** logits, exposure report
  (eligible/intermediate/actual/multiple-alternatives/overwritten old forks/
  per-class/by composition/low-exposure), negative-transfer counts, H3
  reference-count writer for H4/H5, and clearly labelled fixed-checkpoint
  route-swap secondary evaluation.
- `experiments/G3_prep/run.py` — `--smoke` (tiny CPU fixture, synthetic tiny
  model), `--exposure-only`, `--time` (few-batch GPU timing), `--reference`
  for H4/H5, results.jsonl appends. Real-data training path is implemented but
  blocked from execution in G3_prep (`real G3 training is NOT authorised`).
- `tests/test_phase3.py` — 7 fast tests: batched phase-3 == packed P=3 fp64
  for ViT and BEATs (incl. diagnostic fork route), phase-1/2 prefix logits
  match independent P=1 versioned/B6 phase-2 and are unchanged by a phase-3
  step, H0-H5 read/control rules and H2/H3 selector gradients, exposure fields,
  negative-transfer categories, tiny trainer smoke (retention, exposure,
  reference, route-swap, checkpoint).
- No additive changes to shared files were needed. `experiments/results.jsonl`
  has one record per run below.

## Tests and smoke

- `uv run --env-file .env pytest -q tests/test_phase3.py tests/test_phase2.py`
  → **25 passed** (7 new + 18 existing), ~3 s. Full suite was **not** run.
- CPU tiny-model smoke of every arm H0-H5 (1 epoch, 16/12 synthetic tokens,
  batch 4, tiny backbone, G2-style smoke prefix fixture): all `status=ok`.
  Final-code run IDs: `G3_prep_20261219-1043_final_smoke_H0`,
  `..._H1`, `..._H2`, `..._H3`, `..._H4`, `..._H5`.
  Retention phase-1 and phase-2 packed max abs diff = **0.0** for every arm
  in smoke; H3 reference file written and consumed by H4/H5. Smoke exposure
  is illustrative only (tiny untrained model; H0 0%, H1 100% of eligible,
  H3/H4 ~1.4% of positions, H5 matched rate; low-exposure flag works).
- Real-prefix timing (GPU 6 only, idle check before both runs):
  `G3_prep_20261219-1039_timing_vision` (~0.20 s/train batch, ~0.13 s/eval
  batch; H1 F3=16 0.32 s/batch) and
  `G3_prep_20261219-1040_timing_audio` (~0.52 s/train batch, ~0.44 s/eval
  batch; F3=16 0.66 s/batch). See `cost_estimate.md`.

## Exposure on the phase-2 prefix (structural, pre-outcome)

Prefix structure: COCO vision dev 12,039 items, n=196 tokens; F2=16 masks
fixed from `eval_mask(seed=0, item_key, 196, F2)` (independent of checkpoint
weights). Files: `exposure_prefix_vision_f216.json`,
`exposure_prefix_vision_f232.json`, `exposure_prefix_audio_f216.json`,
`exposure_prefix_audio_f232.json`; run IDs
`G3_prep_20261219-1041_exposure_prefix_vision_f216` / `..._f232`,
`G3_prep_20261219-1042_exposure_prefix_audio_f216` / `..._f232`.

| stream / F2 | dev inputs | mean eligible/input | eligible & intermediate fraction | H1 actual read fraction (all positions) | multiple alternatives | overwritten old forks | low-exposure (<5%) |
|---|---:|---:|---:|---:|---:|---:|---|
| vision F2=16 | 12,039 | 16.0 | 8.163% | 8.163% | 8.163% | 0.0% | **No** (qualifies) |
| vision F2=32 | 12,039 | 32.0 | 16.327% | 16.327% | 16.327% | 0.0% | No |
| audio F2=16 | 4,170 | 16.0 | 3.226% | 3.226% | 3.226% | 0.0% | **Yes** (needs F2=32) |
| audio F2=32 | 4,170 | 32.0 | 6.452% | 6.452% | 6.452% | 0.0% | No |

- H0 base fallback has 0% realised historical reads (flagged low-exposure);
  H1 structural realised read fraction equals the eligible fraction above.
  Per-class exposure is uniform (identical eligible fraction 8.163% for all 10
  vision inc2 classes and 3.226% for all 5 audio inc2 classes at F2=16).
  Exposure by composition type (phase-3 label count) is also uniform:
  vision zero/single/multi = 10,062 / 1,644 / 333 inputs, all 8.163% eligible
  at F2=16; audio 3,916 / 253 / 1, all 3.226%.
- Note: the fixed-F=16 G2 B6 run `...-1014_stageB_q2_02b_...` was still
  running when this prep ran; its `best.pt` did not exist. The default prefix
  resolver prefers it when present and otherwise used the completed
  0924 F=16 B6 checkpoint for timing (structure/exposure do not depend on
  checkpoint weights). Negative-transfer and per-arm realised exposure are
  implemented and exercised in the tiny smoke; they require trained G3 arms
  (not run here).

## Cost estimate summary (details in `cost_estimate.md`)

| experiment | compute-only GPU-h | planning GPU-h |
|---|---:|---:|
| **Decisive pilot** (vision H0-H5, 1 seed, 15 ep, F2=16, F3=0) | **4.15** | **~4.8** |
| F3 in {0,2,4,8,16} x H0-H5, vision, 1 seed | 23.78 | ~26 |
| 3 seeds (decisive pilot) | 12.44 | ~14.4 |
| Second class order (decisive pilot) | 4.15 | ~4.8 |
| Audio H0-H5 (1 seed, 20 ep, F2=16; F2=32 needs low-exposure fallback) | 2.72 | ~3.6 |
| v2.4 non-inferiority adaptive F=4 vs base-F=8 / latest-F=8 (1 seed) | 2.41 | ~2.8 |
| Counterfactual historical-knowledge control (design-only estimate) | ~9-12 | ~10-14 |

Guard: G1/G2 combined 40 GPU-h; used ~0.4 + 3.5 + G2 up to ~9 ≈ **12.9**,
remaining ≤27.1 GPU-h (update with actual G2 spend; G2 audio queue still
running). Decisive pilot alone fits numerically, but the full sweep/replication
does not; **G3 training needs a new research-lead decision**.

## Readiness verdict and open decisions

**Ready to hand off; G3 training not authorised and not run.** Implementation,
fast tests, all six CPU tiny smokes, structural exposure and timing/cost
estimate are complete. Open decisions for the research lead:

1. Authorise the decisive pilot (~4.8 GPU-h planning) and G3 budget; decide
   whether the 40 GPU-h guard is extended or G3 gets a new cap.
2. Choose/confirm the common phase-2 prefix checkpoint for science (the
   in-progress G2 fixed-F=16 B6 run when complete vs the completed F=16 run).
3. Accept H3 straight-through training (no target pass) vs require paired
   targets; accept H4/H5 reference counts from the trained H3 run.
4. Audio exposure: choose F2=32 mechanism prefix (6.45%) instead of F2=16
   (3.23%, flagged low), with its extra ~25-35% cost; vision F2=16 qualifies.
5. Confirm cumulative shared-adapter convention as primary (v2.4 §R) and
   whether the own-adapter-only repeat/counterfactual control is in scope now
   or deferred to G5.
6. Whether to build the phase-3 vision training cache before any full run
   (loader-inclusive timing) and include route-swap/negative-transfer compute
   in the approved budget.
