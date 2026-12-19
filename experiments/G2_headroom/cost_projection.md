# G2_headroom — Stage A cost projection (v2.5 P4-P6)

> **Q0 (verbatim):** "At zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?"

Status: Stage A only (implementation, tests, smoke, retention check, one-epoch
timings). **No full training has been run.** Stop here for approval.

## What exists

- `src/cow/train/phase2.py` — phase-2 trainer: arm registry dispatch, 40/60
  warm-up/main schedule (B7), current-phase labels only, new-class dev mAP
  selection, new-class metrics, historical metrics, parameter/state/FLOPs
  counters, checkpoint save (`$N9_CKPT/G2/<run_id>/best.pt` + `last.pt`) with
  sha256, deterministic seeds.
- `src/cow/arms/` — `phase2_model.py` (batched phase-2 forward: B1-B4, B6, B7,
  B8; exact producer-rule base K/V; B5 packed/versioned equivalence path),
  `policy.py` (B7 first-order proxy + exact single-patch targets, policy fit),
  `masks.py` (blake2b process-stable paired masks), `registry.py` (arms B0-B8,
  stream defaults).
- `src/cow/train/phase2_data.py` — phase-2 stream items (inc1 labels only;
  test split never opened; guards inherited from `train/data.py`).
- `experiments/G2_headroom/{run.py,retention_check.py,timing.py,prepare_caches.py}`
  and this file.
- `tests/test_phase2.py` — 18 fast tests (forward == versioned fp64 on synthetic
  ViT and BEATs, B5 packed/versioned equivalence, base path == intact P=1,
  stable/paired masks, policy non-positive budget rule, policy features,
  metrics, phase-2 label restriction, no-drift historical metrics for
  B2/B6/B7/B8, B7 warm-up epoch exclusion, FLOPs/state counters with B8
  single-pass convention, policy-param split).
- Sandler et al. 2022 read first: arXiv:2203.15243, CVPR 2022, §2.2/Table 1;
  B3 implements task-specific memory tokens appended at every layer as
  keys/values, not propagated, not attended by memory, old queries protected.

## Tests and smoke status

- `uv run --env-file .env pytest -q` (all tests): PASS.
- `--smoke` for every arm B0-B8 on both COCO vision and FSD50K audio
  (CPU, 16 train / 16 dev, 1 epoch, batch 4): all `status=ok`; B5 runs only the
  numerical equivalence check (`max|B6-B5| = 1.19e-6` vision, `1.04e-7` audio;
  no second training). Each smoke run finishes well under 2 min (audio B7 ~48 s
  after evaluating all registry eval_F). Audio smoke dev mAP is `nan` on the
  16-item tiny dev subset (no class has both pools); this is explicit:
  `best_fallback_last=true` is recorded in the run metrics and checkpoint
  extra, and checkpoints/metrics still save.

## Retention check (STOP-flag for decision)

500 fixed dev inputs (`default_rng(0).choice(N,500)`, seed 0), phase-1 intact
logits = `plain_forward(..., p=1)`; deployed phase-1 logits via the P=2 packed
and versioned paths with the arm's phase-2 parameters from the smoke
checkpoints (Stage A; full-run checkpoints will be rechecked in Stage B).
Run IDs: `G2_headroom_20261219-0421_retention_vision`,
`G2_headroom_20261219-0431_retention_audio`.

Historical "prediction-equality rate" is reported as two separate quantities:
`hist_pred_agreement` = fraction of `(input, class)` cells whose thresholded
prediction (`logit > 0`) agrees with the intact phase-1 model (plus
`hist_pred_topk_agreement` = fraction of inputs whose top-k set agrees,
top-1 default), and `hist_equality_rate_noisefloor` = fraction of inputs whose
logits agree within the measured noise floor (**1e-3** for fp32 deployed paths,
**1e-9** for fp64). The old strict `<=1e-5` rate (packed bitwise / <=1e-5 in
the Stage A JSON/table below) is kept only as a diagnostic.

| stream | arm | packed max abs | packed bitwise / <=1e-5 rate (diagnostic) | versioned max abs | versioned bitwise / <=1e-5 rate (diagnostic) |
|---|---|---:|---|---:|---|
| vision | B2 | 4.29e-5 | 0.000 / 0.374 | 4.29e-5 | 0.000 / 0.374 |
| vision | B5 | 4.29e-5 | 0.000 / 0.374 | 6.29e-5 | 0.000 / 0.406 |
| vision | B6 | 4.29e-5 | 0.000 / 0.374 | 6.29e-5 | 0.000 / 0.406 |
| vision | B7 | 4.29e-5 | 0.000 / 0.374 | 6.29e-5 | 0.000 / 0.406 |
| vision | B8 | 4.29e-5 | 0.000 / 0.374 | 5.72e-5 | 0.000 / 0.384 |
| audio | B2 | 0.0 | 1.000 / 1.000 | 0.0 | 1.000 / 1.000 |
| audio | B5 | 0.0 | 1.000 / 1.000 | 4.96e-5 | 0.000 / 0.008 |
| audio | B6 | 0.0 | 1.000 / 1.000 | 4.96e-5 | 0.000 / 0.008 |
| audio | B7 | 0.0 | 1.000 / 1.000 | 4.96e-5 | 0.000 / 0.008 |
| audio | B8 | 0.0 | 1.000 / 1.000 | 1.77e-4 | 0.000 / 0.004 |

- Vision: the intact phase-1 `plain_forward` vs `versioned P=1` fp32 noise
  floor is max 4.29e-5 / mean 3.24e-6 / bitwise 0.0 / strict <=1e-5 0.374
  (diagnostic) — exactly the packed path's max; the packed path is thus at
  the op-order noise floor, i.e. equality at the fp32 1e-3 noise-floor
  tolerance for all inputs.
- Audio: packed is **bitwise identical (0.0)** for every arm. The versioned
  dense-mask path differs by up to 1.77e-4 for B8 in fp32 (softmax reduction
  over masked-out version-2 states; the packed path gathers visible keys only
  and stays bitwise equal). An fp64 spot check (B8, 8 audio inputs, versioned
  P=2 vs P=1) gives max 7.77e-7 on one input and ~2e-14 on the others.
- The audio record `status=failed` reflects the script's 1e-4 fp32 threshold
  being exceeded by the versioned B8 cell only; **no read-rule/retention
  violation is observed** (packed bitwise, fp64 equality). Decision requested:
  accept packed as the primary path and report the versioned fp32 reduction
  noise, or tighten `versioned.py`/change the reference tolerance (shared-file
  change needs approval).

## Timing protocol

- GPU: physical **GPU 0 only** (idle before launch; `nvidia-smi` showed no
  other compute process on GPU 0; GPU 6 never used). RTX A6000, bf16 autocast
  for transformer ops, fp32 front end and heads, deterministic kernels.
- Run IDs: `G2_headroom_20261219-0411_timing_vision`,
  `G2_headroom_20261219-0414_timing_audio`; B6 fixed-F=16 timing in
  `timing_b6_f16.json`.
- These are functional-forward timings (batched implementation), NOT
  deployment latency. Packed/deployment batch-1 timing for the arms is done
  later with the G1b optimised path.
- Measured on real phase-2 caches (vision `vision_p2_train`: 21,934 train /
  12,039 dev; audio: 1,195 train / 4,170 dev), batch 32, 3 warm-up + 12 timed
  training batches and 6 timed dev-evaluation batches (selection F=16),
  averaged; extrapolated to full steps/epoch and full dev for vision 15 /
  audio 20 epochs. Vision `steps/epoch=686`, dev `377`; audio `38` / `131`.
- B0 separates the one-time frozen pooled-feature pass (train + dev, measured
  separately, fp32) from head-only epochs.
- B6 training epochs use the specified random-action schedule (F sampled from
  `{0,1,2,4,8,16}` vision / `{0,1,2,4,8,16,32}` audio); the fixed-F=16
  training step is reported separately as the matched-state operating point.
- B7 total includes **measured** planned 20% target generation (see below):
  proxy stream over 4,387 vision / 239 audio inputs + 16 exact inputs x 32
  patches + 10-epoch policy fit, measured once on GPU 0 on the real planned
  subset (no extrapolation); measured exact-proxy correlation 0.115 vision /
  0.080 audio (correlation caveat in Run metrics: proxy uses
  `full_adapt_forward` B8 path, exact uses the CoW path; no tuning).

## Per-arm timings (seconds) and projected GPU-h per run

### Vision (15 epochs; 8 planned training runs = B0-B4, B6, B7, B8; B5 aliases B6)

| arm | train s/batch | eval s/batch | train epoch s | eval epoch s | extra once | projected GPU-h/run |
|---|---:|---:|---:|---:|---|---:|
| B0 | 0.0026 | 0.0005 | 1.8 | 0.2 | feature pass 96.0 s | 0.035 |
| B1 | 0.1061 | 0.0476 | 72.8 | 18.0 | — | 0.378 |
| B2 | 0.1285 | 0.0490 | 88.2 | 18.5 | — | 0.444 |
| B3 | 0.1412 | 0.0555 | 96.9 | 20.9 | — | 0.491 |
| B4 | 0.1957 | 0.0772 | 134.3 | 29.1 | — | 0.681 |
| B6 (schedule) | 0.2135 | 0.0856 | 146.5 | 32.3 | — | 0.745 |
| B7 (+targets) | 0.3163 | 0.0951 | 217.0 | 35.8 | targets measured 42.5 s (0.0118 GPU-h) | 1.065 |
| B8 | 0.1124 | 0.0463 | 77.1 | 17.5 | — | 0.394 |
| **vision total** | | | | | | **4.232** |

B6 at fixed F=16: train 0.3828 s/batch (std 0.055) -> 262.6 s/epoch, run total
1.229 GPU-h (vs 0.745 on the random schedule).

### Audio (20 epochs; minimum arms B0, B1, B2, B6, B8)

| arm | train s/batch | eval s/batch | train epoch s | eval epoch s | extra once | projected GPU-h/run |
|---|---:|---:|---:|---:|---|---:|
| B0 | 0.0026 | 0.0004 | 0.1 | 0.1 | feature pass 81.7 s | 0.024 |
| B1 | 1.0042 | 0.3911 | 38.2 | 51.2 | — | 0.497 |
| B2 | 1.0543 | 0.3797 | 40.1 | 49.7 | — | 0.499 |
| B6 (schedule) | 1.1725 | 0.4222 | 44.6 | 55.3 | — | 0.555 |
| B8 | 0.6136 | 0.2436 | 23.3 | 31.9 | — | 0.307 |
| **audio minimum total** | | | | | | **1.881** |
| B3 (optional) | 1.0653 | 0.3859 | 40.5 | 50.5 | — | 0.506 |
| B4 (optional) | 1.1781 | 0.3893 | 44.8 | 51.0 | — | 0.532 |
| B7 (optional, +targets) | 1.1803 | 0.4193 | 44.9 | 54.9 | targets measured 18.0 s (0.0050 GPU-h) | 0.560 |
| **audio all arms total** | | | | | | **3.478** |

B6 at fixed F=16: train 1.4395 s/batch (std 0.121) -> 54.7 s/epoch, run total
0.611 GPU-h (vs 0.555 schedule).

### B7 target-generation and routing cost (measured on the real planned subset)

Measured once on physical GPU 0 (idle; RTX A6000, bf16 autocast) with
`experiments/G2_headroom/measure_b7_targets.py`; results in
`b7_targets_measured.json` and `experiments/results.jsonl`:

| stream | run_id | inputs | patches | proxy s | exact s | fit s | wall s | GPU-h (measured) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| vision | G2_headroom_20261219-0531_b7targets_vision | 4,387 | 859,852 | 21.4 | 2.1 | 20.1 | 42.5 | 0.01182 |
| audio | G2_headroom_20261219-0532_b7targets_audio | 239 | 118,544 | 14.3 | 6.9 | 3.6 | 18.0 | 0.00501 |

- These are **measured** planned-subset policy-target GPU-h (not
  extrapolated; the earlier Stage A projection of 145.8 s vision / 18.8 s
  audio is superseded for vision).
- Vision routing (policy MLP + top-k masks) 8.9 ms/batch, main 60% epochs
  (9x686) ≈ 0.015 GPU-h, included in the B7 training-step timing; audio
  routing 11.8 ms/batch, main 12x38 batches ≈ 0.0015 GPU-h.
- B7 target exact subset: 16 inputs x 32 single-patch flips; proxies elsewhere,
  flagged (`exact_flags`), no old labels/O-fit. Measured exact-proxy
  correlation 0.115 vision / 0.080 audio: proxy uses `full_adapt_forward` (B8
  path), exact uses the CoW path; caveat stored in run metrics
  (`exact_proxy_corr_caveat`), no tuning.

## Projection vs the 40 GPU-h guard

| plan | GPU-h |
|---|---:|
| vision planned (8 runs) | 4.232 |
| audio minimum (5 runs) | 1.881 |
| **minimal total (vision + audio minimum)** | **6.113** |
| audio optional B3+B4+B7 | 1.598 |
| **total with all audio arms** | **7.711** |

Guard: combined G1/G2 = 40 GPU-h. Used so far: G1 ≈ 0.4 GPU-h; G1b share
capped at ≤5 GPU-h. Worst-case remaining ≈ 40 − 5 − 0.4 = **34.6 GPU-h**
(if G1b has not spent its full share, more remains). The minimal plan is 6.11
GPU-h (≈18% of remaining worst-case budget; ≈15% of 40); with all audio arms
7.71 GPU-h (≈22% of remaining). Even using fixed-F=16 B6 training for both
streams adds only ~0.54 GPU-h. Extra final dev evaluations at F=8/16/32
(beyond the per-epoch selection F=16) add <0.1 GPU-h. **Guard is not tight.**

## Prioritised order if budget is cut further

1. Vision B0, B1, B2, B6 (F=16; also report F=8), B8 — separation of readout,
   register, zero-fork LoRA, sparse forks and full adaptation (2.00 GPU-h).
2. Audio minimum B0, B1, B2, B6 (F=8,16,32), B8 (1.88 GPU-h).
3. Vision B7 (learned allocation + targets) and B3/B4 matched-state arms
   (1.77 GPU-h).
4. Optional audio B3/B4/B7 (1.60 GPU-h).
5. B5 evaluation aliases B6 (no training; equivalence check only).

## Notes / open issues needing a decision

1. **Retention fp32 reference-path discrepancy** (audio versioned B8
   1.77e-4 vs packed 0.0; fp64 spot check ≤7.8e-7): accept packed as primary
   with versioned rounding documented, or approve a shared-file fix.
2. **B3 matched capacity**: m=16 memory tokens/layer gives extra live states
   per layer = 17 = B6 at F=16 (register + 16 forks). Extra memory parameters
   147,456 raise total trainable params over B6 by +6.72% (vision) and +12.21%
   (audio); stated tolerance **≤15%** (head size differs by class count).
3. **Audio training budget includes 32** (`{0,1,2,4,8,16,32}`, per v2.3 Q1 for
   the F=32 history mechanism point) while vision uses `{0,...,16}`; confirm.
4. **B0 features**: pooled mean of final phase-1 Variant-A patch states
   (M_1 + r_1 attention), not the phase-1 Variant-B checkpoint. Audio Variant-B
   checkpoint is unused in G2 because all arms share the Variant-A checkpoint.
5. **B7 policy details**: 3x3 neighbourhood includes the center (edge-aware),
   exact targets are 16 inputs x 32 single-patch flips (others proxy, flagged);
   policy decode uses stored target mean/std.
6. **Dev selection**: new-class dev mAP at selection F=16 (or the fixed F for
   `--fixed-F` runs; `--fixed-F` also sets the selection F);
   B7 warm-up epochs are excluded from best-epoch selection;
   `final_eval_by_F` reports all registry eval_F values from the same
   checkpoint; cross-arm comparisons use the common F=16 evaluation. Old dev
   labels are used only for final reporting (historical metrics), never for
   selection.
7. **FLOPs / latency fields**: FLOPs count forward multiply-adds as 2,
   attention included; B8 is a single pass over n+1 states with M_2 (no
   double count), so B8 state fields follow that convention:
   `total_states_per_layer = n+1`, `additional_live_states_per_layer = 0`
   (the frozen base pass is replaced, not augmented). Latency is reported as
   `functional_forward_*` batch-1 p95 including mask/policy routing with a
   same-block frozen reference; it is NOT deployment/packed latency (deferred
   to the later G1b optimised path).
8. **B7 policy params**: `trainable_params` includes the policy MLP;
   `trainable_params_without_policy` excludes it and is used for
   matched-capacity comparisons.
