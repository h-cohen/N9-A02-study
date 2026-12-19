> **Q0 (verbatim):** "At zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?"

# B7 (learned allocation) diagnosis — post-hoc dev evaluation

Scope: eval only on the full dev sets; no retraining, no tuning on dev for the headline.
Run ids (best.pt/last.pt under `/data/hadar/n9-cow/ckpt/G2/<run_id>/`):
- `V-B7`: `G2_headroom_20261219-1255_stageB_r2_g0_01_visionB7_s0` (best.pt = last.pt, epoch index 14)
- `V-B6`: `G2_headroom_20261219-1014_stageB_q2_02b_visionB6_fixedF16_s0` (best.pt epoch index 0; last.pt epoch 14)
- `A-B7`: `G2_headroom_20261219-1404_stageB_r2_g0_02_audioB7_s0` (best.pt epoch index 8; last.pt epoch 19)
- `A-B6`: `G2_headroom_20261219-1333_stageB_r2_g4_02_audioB6_fixedF16_s0` (best.pt epoch index 2; last.pt epoch 19)

Outputs: `experiments/G2_headroom/b7_diagnosis.py` (reproducible eval script) and
`experiments/G2_headroom/b7_diagnosis.json` (all per-condition metrics, logits stats,
calibration diagnostics, policy histograms/position rates/score stats). Full log:
`experiments/G2_headroom/runs/G2_headroom_20261219-9999_diag_b7baseline/log.txt`.
Eval command: `CUDA_VISIBLE_DEVICES=3 uv run --env-file .env python experiments/G2_headroom/b7_diagnosis.py --device cuda`.

## Conclusion (which hypothesis holds)

**H-b (evaluation/selection artefact) holds; H-a (bad policy positions) and H-c (training instability) do not.**

1. **Reproduced reported numbers exactly.** `V-B7` best under learned-policy masks F=16:
   mAP **0.675701**, BCE **0.695372** (recorded 0.6757010097 / 0.6953723211).
   `A-B7` best under learned-policy masks F=16: mAP **0.387229**, BCE **0.474059**
   (recorded 0.3872293011 / 0.4740585480). So the eval path is reproducible.
2. **Policy masks are not harmful (H-a false).** Changing the masks on the *same* checkpoint
   barely moves mAP/BCE, and B6 does not degrade under B7 policy masks:
   - Vision `V-B7` best/last (epoch 14): policy F16 **67.57 / 0.695**; paired random F16
     **67.65 / 0.694**; zero forks **67.66 / 0.696**.
   - Audio `A-B7` best (epoch 8): policy F16 **38.72 / 0.474**; paired random F16
     **38.85 / 0.475**; zero forks **38.63 / 0.475**.
   - `V-B6` best under B7 policy masks **70.26 / 0.193** vs its own random F16
     **70.18 / 0.193** (zero forks 70.42 / 0.193).
   - `A-B6` best under B7 policy masks **39.07 / 0.287** vs random F16 **39.13 / 0.289**
     (zero forks 39.13 / 0.289).
   The +0.08 pp vision / -0.06 pp audio change from applying B7's policy masks to B6 is
   noise, not degradation. Policy decode (stored mean/std), top-k mask construction
   (`M.policy_mask`), tie-breaking and ordering: **no bug found**; masks are boolean
   `[B,196]`/`[B,496]`, no duplicates, reproduced numbers match.
3. **The reported B7−B6 gap is the asymmetric warm-up best-epoch selection (H-b).**
   `src/cow/train/phase2.py:965-969` sets `warmup_epochs=round(0.4*epochs)` only for B7
   and 0 for every other arm; `_epoch_selectable` (`phase2.py:854-856`, called at
   `phase2.py:1095`) excludes `epoch < warmup_epochs` only for B7. Consequently:
   - Vision: B6 fixed selects epoch index 0 (dev mAP 0.7018); B7 can only select epochs
     6–14 and takes epoch 14 (0.6757). The recorded per-epoch curve shows the gap is the
     epoch, not the arm: at epoch 14 B6 last.pt gives **67.76** mAP / 0.715 BCE vs B7
     **67.57** / 0.695 (matched-epoch diff **-0.19 pp**, BCE slightly better for B7).
     B7's own recorded epoch-0 dev mAP is 0.7046 (ties B6-sched 0.7042, B6-fixed 0.7018).
   - Audio: B6 fixed selects epoch index 2 (dev mAP 0.3913); B7 can only select epochs
     8–19 and takes epoch 8 (0.3872). At matched epoch 8, B7 best = 0.38723 vs B6
     recorded epoch-8 dev mAP 0.38735 (**-0.01 pp**); at matched epoch 19 (`last.pt`,
     both arms) B7 policy 0.38226 vs B6 random 0.38191 (**+0.04 pp**).
   - Matched-epoch corrected comparison: **vision B7−B6 = -0.19 pp** (was reported
     -2.61 pp); **audio B7−B6 ≈ -0.01 to +0.04 pp** (was reported -0.41 pp).
     "Learned allocation loses to random" is **not supported**; the reported loss is the
     selection-rule asymmetry.
4. **BCE 0.695 / 0.474 is late-epoch logit overconfidence/class-offset, not policy
   or a constant bias toward 0.5 (H-b; part of selection effect).**
   `V-B7` best/last epoch 14 has logit mean **-22.41**, std **15.66**, per-class mean
   logits -29.7 to +0.03, vs `V-B6` best epoch 0 logit mean -6.32, std 4.12. But
   `V-B6` **last epoch 14** has logit mean **-21.88**, std 15.32, BCE **0.7147** —
   almost identical to B7. Audio `A-B7` epoch 8 logit mean -5.32, std 5.13 (BCE 0.474)
   vs `A-B6` epoch 2 mean -3.94, std 3.28 (BCE 0.289); `A-B6` last epoch 19 has mean
   -6.67, std 5.81, BCE 0.4328. Fitting a per-class bias on the first 500 dev inputs
   and evaluating on the remaining dev inputs (11539 vision / 3670 audio) cuts BCE:
   vision B7 0.6954 -> **0.1793** (B7 random 0.1789; B6 best raw 0.1927 -> bias-cal
   0.0520); audio B7 0.4741 -> **0.0778** (B7 random 0.0689; B6 best raw 0.2886 ->
   bias-cal 0.0735). Temperature fit on
   the same excluded 500: T=6.36 vision (BCE 0.1871), T=2.61 audio (BCE 0.3307).
   AP/mAP are unchanged by class bias; mean logit/scale, not the policy masks, explains
   BCE. (Diagnostics only; no dev-tuned headline.)
5. **No training instability (H-c false).** Per-epoch train loss and dev mAP curves of
   B7 vs B6 are near-identical in both streams. Vision losses fall monotonically
   0.125 -> 5.2e-5 (max epoch-to-epoch increase B7 ~0, B6 +1.1e-5); audio both go
   0.4805 -> 0.0068 then the same small uptick to 0.0090 at epoch 20 across B7, B6 and
   B2 (identical). Dev mAP dips early and plateaus ~0.676 vision / ~0.381 audio for
   both arms; no post-warm-up spike.
6. **The policy itself is weak and positionally biased, but not enough to matter.**
   Policy fit MSE: vision 1.0019 -> 0.9823 (R² ~1.8%); audio 1.0047 -> 0.9968 (R² ~0.8%);
   exact-vs-proxy target corr 0.0209 vision / 0.320 audio.

## Policy mask geometry and score statistics (full dev)

| quantity | Vision (`V-B7`, 12039 inputs, 14×14, F=16) | Audio (`A-B7`, 4170 inputs, 62×8, F=16) |
|---|---:|---:|
| selected/input mean [min,max] | 15.793 [0,16] | 16.000 [16,16] |
| unique masks / modal mask share | 12039/12039 (100%), 8.3e-5 | 4158/4170 (99.71%), 1.2e-3 |
| selection rate per position min–max (uniform) | 0.0194–0.3796 (0.0816) | 0.0048–0.1849 (0.0323) |
| position-rate std / entropy vs uniform | 0.0545 / 0.967 | 0.0311 / 0.942 |
| top positions (row,col) rate | (13,8) .380, (13,7) .329, (6,12) .308, (7,12) .287 | (7,0) .185, (6,0) .181, (8,0) .168, (3,0) .168 |
| mean nearest-neighbour dist (paired random) | **1.622** (2.063) | **1.924** (3.406) |
| pairwise Jaccard mean (sample 512) | 0.0655 (random ≈0.043) | 0.0403 (random ≈0.016) |
| decoded score mean / std | -2.28e-6 / 6.56e-6 | 7.98e-7 / 5.04e-6 |
| decoded score min / max | -1.10e-3 / 1.50e-4 | -5.47e-5 / 4.25e-5 |
| fraction scores > 0 | 0.2245 | 0.7370 |
| between-position / total score variance | 0.064 | 0.038 |

Interpretation: masks are not identical across inputs (essentially every input has a
unique mask), and scores are mostly input-dependent (93.6% vision / 96.2% audio variance
is within-position across inputs), but selection is spatially clustered (NN distance
~15–40% below random) and strongly biased toward a few positions: vision bottom-right
patch (13,8) is selected in 38% of inputs (uniform 8.2%), row 13 is 2× uniform; audio
frequency column 0 is 4× uniform (col-0 mean rate 0.078 vs 0.018–0.032 other columns)
and early time rows. Because the training objective explains <2% of target variance,
this spatial bias is essentially the policy's only signal; it nevertheless leaves mAP
and BCE at the same checkpoint within ±0.13 pp / 0.002 of paired random masks and zero
forks.

## Per-epoch curves (recorded metrics.json)

- Vision (15 epochs, warm-up = 6 for B7): `V-B7` dev mAP [0.7046, 0.6747, 0.6833,
  0.6568, 0.6648, 0.6595, 0.6699, 0.6714, 0.6725, 0.6749, 0.6755, 0.6756, 0.6755,
  0.6756, 0.6757]; `V-B6` fixed [0.7018, 0.6740, 0.6848, 0.6618, 0.6668, 0.6718,
  0.6716, 0.6763, 0.6758, 0.6759, 0.6769, 0.6771, 0.6775, 0.6775, 0.6776].
  Train losses are numerically almost identical. B6 fixed selects epoch 0 (best
  0.7018); B7 cannot select warm-up epochs and selects epoch 14 (0.6757).
- Audio (20 epochs, warm-up = 8 for B7): `A-B7` [0.1587, 0.3415, 0.3908, 0.3838,
  0.3894, 0.3903, 0.3841, 0.3779, 0.3872, 0.3711, 0.3773, 0.3817, 0.3851, 0.3799,
  0.3808, 0.3807, 0.3821, 0.3816, 0.3811, 0.3823]; `A-B6` fixed [0.1603, 0.3399,
  0.3913, 0.3853, 0.3891, 0.3881, 0.3835, 0.3767, 0.3874, 0.3766, 0.3763, 0.3827,
  0.3854, 0.3809, 0.3814, 0.3817, 0.3823, 0.3808, 0.3813, 0.3819].
  B6 selects epoch 2 (0.3913); B7 cannot select epochs 0–7 and selects epoch 8
  (0.3872). At epoch 8, B6's recorded dev mAP is 0.3874 — the same as B7 epoch 8.

## Bug found and proposed fix (no retrain done)

Bug A (hit that drives the reported comparison): **asymmetric B7 warm-up exclusion from
best-epoch selection** at `src/cow/train/phase2.py:965-969` and `:854-856` (used at
`:1095`). `warmup_epochs` is nonzero only for B7, so B6 selects early epochs (epoch 0
vision / epoch 2 audio) while B7 is barred from epochs <6 / <8. Proposed fix: apply the
same selection window to all arms (or report matched-epoch checkpoints, as done here).
Cost: code change ~2 lines, 0 GPU-h if re-scoring/re-evaluating from existing `last.pt`
/matched-epoch checkpoints. If the official B6 post-warm-up best checkpoint is wanted
(audio B6's post-warm-up best is epoch 8, not saved as best.pt/last.pt), one B6 audio
rerun to save epoch 8 costs ~0.62 GPU-h (the B6 audio full run was 0.6198 GPU-h); B6
vision's post-warm-up best is epoch 14 = `last.pt`, already saved.

Bug B (secondary, cosmetically affects warm-up dev curves only): during B7 warm-up,
dev evaluation uses the **untrained policy** top-16 masks instead of the training
random-action masks: `evaluate_dev` always computes `pscores` for `arm=="B7"`
(`src/cow/train/phase2.py:552-558`) and `_batch_masks` non-train uses
`M.policy_mask` whenever `policy_scores is not None` (`:326-332`), while training
warm-up uses `M.random_action_mask` (`:336-340`). Fix: gate `pscores` / policy mask on
"policy fitted" (and use `random_action_mask` with the epoch for warm-up eval). Cost:
0 GPU-h; it does not change B7's selected best.pt/last.pt (warm-up epochs are excluded
from selection), only the recorded warm-up dev_mAP values (including the epoch-0/2
entries above).

No retraining was performed. No bug was found in policy decode (`decoded_policy_scores`),
the stored policy mean/std, `policy_mask` top-k construction, or mask ordering.
