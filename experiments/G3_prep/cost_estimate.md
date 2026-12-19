# G3_prep — cost estimate (v2.5 §7; NO G3 training authorised)

**Q0 (verbatim):** "At zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?"

Status: implementation + measured few-batch timing + projection only. **No G3 training was launched.**

## Timing method and hardware

- Physical **GPU 6 only** (`CUDA_VISIBLE_DEVICES=6`), checked with `nvidia-smi`
  immediately before both timing runs: GPU 6 `0%` utilization, `4 MiB` used,
  no compute process on GPU 6's UUID (`GPU-a78e4560-...`). No other GPU used.
- Run IDs: `G3_prep_20261219-1039_timing_vision`,
  `G3_prep_20261219-1040_timing_audio`
  (JSON: `timing_vision.json`, `timing_audio.json`).
- Real backbones (ViT-B/16, BEATs iter3+), real phase-1 E03 checkpoints and a
  real G2 phase-2 B6 prefix adapter: vision used the completed
  `G2_headroom_20261219-0924_stageB_q2_02_visionB6_fixedF16_s0/best.pt`
  (the fixed-F=16 run `...-1014_stageB_q2_02b_...` was still running and its
  `best.pt` did not exist); audio used
  `G2_headroom_20261219-0526_reviewfix_audioB6_smoke/best.pt` **for timing
  only** (same architecture; not a scientific checkpoint). The phase-2 prefix
  does not change the measured phase-3 compute structure (F2=16 eligible
  positions per input).
- Protocol per arm: **preloaded** 64 real phase-3 train inputs, batch 32
  (2 batches; 1 warm-up + 3 timed), full phase-3 trainer step
  (front end outside the timed region, phase-3 forward -> BCE -> backward ->
  AdamW step, bf16 autocast on transformer ops), synchronised; plus 2 timed
  eval-forward batches (no grad). `H1_F3_16` is a diagnostic timing of the
  phase-3 fork path (`fork3_mask`, F3=16), not a training arm.
- **Excluded from the measured seconds/batch:** data-loader/IO (vision
  phase-3 cache does not exist yet; audio crop/resample in main process and
  audio DataLoader wait are excluded), one-off end-of-run diagnostics
  (route-swap re-eval, retention packed subset, negative-transfer subset, H3
  reference-count pass), and any target-generation cost (none: H3 uses
  straight-through end-to-end training, no target-generation pass).
- Step counts for real phase-3 inc2 data (batch 32):
  vision train 17,991 -> 563 steps/epoch, dev 12,039 -> 377;
  audio train 1,425 -> 45 steps/epoch, dev 4,170 -> 131.
  Epochs: vision 15, audio 20 (same as G2 stream defaults).

### Measured seconds per batch (batch 32; preloaded inputs, no loader)

| arm | vision train s/b | vision eval s/b | audio train s/b | audio eval s/b |
|---|---:|---:|---:|---:|
| H0 | 0.2057 | 0.1357 | 0.5220 | 0.4410 |
| H1 | 0.1984 | 0.1327 | 0.5219 | 0.4486 |
| H2 | 0.1984 | 0.1321 | 0.5226 | 0.4436 |
| H3 | 0.1991 | 0.1354 | 0.5284 | 0.4452 |
| H4 | 0.1975 | 0.1314 | 0.5254 | 0.4468 |
| H5 | 0.1999 | 0.1335 | 0.5176 | 0.4384 |
| H1_F3=16 (diagnostic) | 0.3235 | — | 0.6612 | — |

Fork-cost slope from the diagnostic F3=16 timing (linear additive use for
projection): vision `(0.3235-0.2084)/16 = 0.00719 s/fork/batch`;
audio `(0.6612-0.5219)/16 = 0.00870 s/fork/batch`.

## Projected GPU-hours

Compute-only projections use the measured timings above multiplied by the
planned train+dev steps and epochs (no loader/IO, no diagnostics). "Planning"
adds a loader/IO + one-off diagnostic allowance: for vision the observed G2 B6
full run was 0.811 GPU-h vs 0.745 GPU-h G2-timing projection (~+9%); we apply
the same ~9% and add ~0.25 GPU-h for route-swap/retention/exposure/negative-
transfer/H3 reference per 6-arm block. For audio, G2 timing B6 total was
0.555 GPU-h vs our compute-only ~0.45 GPU-h/arm (~+23%); we apply ~+25% and
add ~0.2 GPU-h per 6-arm block. These allowances are stated explicitly rather
than silently baking loader cost into the measured numbers.

| experiment | arms / settings | seeds | epochs | compute-only GPU-h | planning GPU-h |
|---|---|---:|---:|---:|---:|
| **Decisive pilot** (vision, F2=16, F3=0) | H0-H5 | 1 | 15 | **4.15** (H0 0.68, H1 0.70, H2 0.70, H3 0.69, H4 0.68, H5 0.69) | **~4.8** |
| Follow-on: F3 sweep vision | H0-H5 x F3 in {0,2,4,8,16} | 1 | 15 | **23.78** (per F3: 4.15, 4.35, 4.55, 4.96, 5.77) | **~26** |
| 3 seeds (decisive pilot only) | H0-H5 x 3 | 3 | 15 | 12.44 | ~14.4 |
| 3 seeds of full F3 sweep | H0-H5 x 5 F3 x 3 | 3 | 15 | 71.3 | ~78 |
| Second class order (decisive pilot) | H0-H5 | 1 | 15 | 4.15 (same cost; exact order not timed) | ~4.8 |
| Audio decisive (F2=16, F3=0) | H0-H5 | 1 | 20 | **2.72** (per arm 0.45-0.46) | **~3.6** |
| Audio F3 sweep (optional) | H0-H5 x 5 F3 | 1 | 20 | 13.96 | ~17.5 |
| v2.4 non-inferiority (vision, 1 seed) | adaptive F3=4 (H3) vs base-only F3=8 (H0) and fixed-latest F3=8 (H1) | 1 | 15 | **2.41** (0.76 + 0.82 + 0.83) | ~2.8 |
| v2.4 non-inferiority (3 seeds) | same 3 arms x 3 | 3 | 15 | 7.23 | ~8.5 |
| Counterfactual historical-knowledge control (design only; see `counterfactual_design.md`) | producers A-D + phase-3 key arms + own-adapter-only repeat | 1 | 15 | ~9-12 | ~10-14 |

Notes:
- **Audio exposure caveat:** the common phase-2 prefix at F2=16 has only 3.23%
  eligible positions on 496 tokens (below the original 5% convention); v2.4
  specifies a mechanism prefix F2=32 (6.45%). F2=32 adds 16 more phase-2
  producer states; using the measured per-fork slope as an order-of-magnitude
  estimate, audio H0-H5 cost rises by ~25-35% (not separately measured).
  Vision F2=16 is 8.16% (qualifies, ≥5%); F2=32 is 16.33%.
- F3 sweep projections are additive estimates from the F3=0 measure plus the
  measured F3=16 slope; no G3 training run was performed to validate at each
  F3.
- Vision phase-3 train data currently has no precomputed memmap cache; a
  one-off CPU cache build is needed for loader-inclusive timings (CPU work,
  not GPU-h; not timed here).
- The counterfactual control assumes each phase-2 producer training costs
  ~0.8 GPU-h vision (G2 fixed-F16 B6 full run ~0.81 GPU-h observed) and each
  phase-3 arm ~0.7 GPU-h compute-only.

## Guard and authorisation

- Combined G1/G2 guard: **40 GPU-h**; used so far ≈ G1 0.4 + G1b 3.5 + G2 up
  to ~9 = **~12.9 GPU-h**, leaving **≤27.1 GPU-h** (ops' G2 queue was still
  running; update with actual spend).
- The decisive pilot (~4.8 GPU-h planning) alone would fit under the remaining
  guard, but the full F3 sweep (~26 GPU-h) plus any replication exceeds it.
- **G3 training is NOT authorised** (v2.5 §2, §7). A new research-lead
  decision is required before launching the decisive pilot or any follow-on.
