# E03_phase1_diag — Phase-1 checkpoints + training-free diagnostics D0, D1

Source: `docs/SPEC_N9-A04.md` §3.2 (phase 1), §5.2 (D0), §5.3 (D1), §10 item 4, Z defaults (amendment v2.1). Ends in a HARD STOP for the research lead.

## Decision and claim
- Decision this informs: (1) whether Stage 2 proceeds as specified, and with what expectations for T5 and the claim/fork mechanism (D0 calibrates how much of the old-class loss on compositions is evidence loss vs. interference); (2) that one-way reads are needed (D1: full attention leaks into old logits, the CoW read rule gives exactly 0); (3) the phase-1 checkpoints that every later stage builds on.
- Hypothesis (no gate, §5.2): on compositions, old-class loss is dominated by interference (c−b) for overlapping pairs and by evidence loss (b−a) for heavy occlusion; D1(i) > 0 and D1(ii) = 0 exactly.
- Claim it can support: "composition interference is X% of physical loss" and "full attention leaks Y logits; the CoW read rule leaks 0", per modality, with seed CIs.
- Smallest experiment: the spec's 2 variants × 3 seeds × 2 streams; diagnostics are training-free on top.

## Data
- Audio: FSD50K stream from E01 (`experiments/E01_compositions/streams.json`, run E01_compositions_20261211-1107_partA). Phase 1 = the 30 base classes; train = phase-1 clip list (12,839 train clips, labels restricted to base classes); dev = dev split restricted the same way. Input 10 s at 16 kHz (resample once from 44.1 kHz; a cached 16 kHz copy under `$N9_DATA/derived/E03/` is allowed; record the resampler).
- Vision: COCO B40-C10 from E01, phase 1 = 40 base classes (L3A order); train/dev from E01 splits; transform exactly as recorded in E01 (shorter side 224, center crop).
- D0/D1 inputs: E01 part B **dev** families only (run E01_compositions_20261211-1125_partB): audio factorial renders (76 pairs × 40 dev families) and vision dev composites (all occlusion bins + old-absent).
- Leakage controls: test split is NOT read by anything in E03 (no test metric). Checkpoint selection on dev mAP only.

## Method
### Phase-1 training (per stream, per seed 0,1,2)
- Variant A (CoW phase 1): frozen backbone + Δ_1 LoRA rank 16 in all blocks (attention projections and MLP), register r_1, per-class 2-layer heads (dim → 256 → 1) on the register output (register head mode, as in E02). Init as in E02 (`src/cow/params.py`).
- Variant B (frozen): frozen backbone, no LoRA, no register; per-class 2-layer heads on mean-pooled final patch states (pool head mode). Features may be cached once and reused across seeds.
- Loss: BCE on base-class labels. AdamW: LoRA lr 1e-4, heads (and register) lr 1e-3; weight decay 1e-2; cosine schedule with 1-epoch warm-up; batch 32 (Z defaults). Epochs: audio 30, vision 20. Checkpoint = epoch with best dev mAP (macro over base classes).
- Precision: bf16 autocast for training; BEATs front end (fbank) in fp32.
- Record per run: dev mAP per epoch, best epoch, wall time per epoch, peak GPU memory.

### O-fit (needed by D0, D1)
- LSL at layer 0 (§4.4): diagonal GMM, K=16, on **inc1** patch embeddings (output of the patch embedding / front end, before the first block; same features as the policy's pre-branch features) from inc1 train inputs, against a negative diagonal GMM, K=16, on patch embeddings of a label-agnostic random sample of train inputs (unlabeled in-domain). Score a_j = σ(log p+ − log p−). Fit with sklearn, seed 0, ≤200k patches per GMM; record sample sizes.
- O-fit claim set on input y: patches with a_j > 0.5 (density ratio > 0, as LSL-0).

### D0 (§5.2), on each Variant-A checkpoint (and Variant B where defined)
- Pairs (u, y): audio — u = member (1,0) (o + background), y = member (1,1); plus the old-absent pair u = (0,0), y = (0,1). Vision — u = host image, y = composite; old-absent composites give negatives.
- Visible set M = all patches minus the claim set on y (claim set from O-orc, O-fit, or a random mask with the same count as O-fit, seeded). Replay the same M on u and y.
- Conditions (phase-1 model, old = base classes): a = (u, all), b = (u, M), c = (y, M), d = (y, all). "Restricted to M" = invisible patches removed from attention for every query (the E02 restricted reference path; registers always visible).
- Loss: class-balanced Brier over base classes on defined pools (classes with ≥1 positive and ≥1 negative among the evaluated inputs): per class, mean of positive-pool Brier and negative-pool Brier, then mean over classes.
- Report: evidence loss b−a; interference c−b; restriction cost c−d; interaction (c−d)−(b−a); physical loss d−a. Per modality × mask type (O-orc, O-fit, random) × overlap stratum (audio: overlapping vs. separable pairs; vision: pair overlap class and occlusion bin 0 / 1–30 / 30–60%). Mean over seeds with 95% CI from a bootstrap that resamples families grouped by both source roles (o-source and n-source / host and donor), 2,000 resamples, seed 0.
- Variant B: report a, d, d−a only (no restriction in the frozen pooled variant is needed beyond the same masking; if trivial to compute, report all five).

### D1 (§5.3), on each Variant-A checkpoint
- Random phase-2 LoRA (rank 16, all blocks) applied to O-fit-claimed patches of y; scale the norm so the mean relative block-output change on those patches is 10% (calibrate on 64 dev inputs, then fix). 5 draws (seeds 0–4).
- (i) full attention: old (phase-1) queries may read the adapted states (LSL-like). (ii) CoW read rule via the E02 versioned pass with those patches claimed by phase 2. Metric: old-logit change vs. the unadapted phase-1 model, mean |Δlogit| and max |Δlogit| over base classes; inputs = all D0 dev inputs (y members).
- Pass condition (sanity, not a gate): (ii) is exactly 0 (bitwise) on every input.

## Settings
- Fixed: everything above. No hyperparameter search in E03.
- Seeds: 0, 1, 2 (training); diagnostic seeds as stated.
- Compute: GPUs per AGENTS.md (idle GPUs only, always ≥1 idle left). Runs are independent; run as many in parallel as idle GPUs allow. Estimated ~30 GPU-hours for training (12 runs, Variant B cheap with cached features) + a few GPU-hours of diagnostics. If projected total > 60 GPU-hours, stop and report. (Amended 2026-12-11 after R2: projection 60.4 h upper bound on contended GPUs; guard = stop if measured usage exceeds 75 GPU-h.)

## Criteria
- Sanity: smoke (1 epoch on 256 inputs, both streams, both variants; D0/D1 on 32 families) < 10 min; loss decreases; dev mAP of Variant A ≥ Variant B on every seed (report, do not stop, if violated); D1(ii) exactly 0; D0 identity: with M = all patches, b = a and c = d exactly.
- Expected ranges (informational): audio base dev mAP 0.5–0.85; vision base dev mAP 0.6–0.9.
- Success: 12 checkpoints with dev mAP; D0 table complete for both modalities and 3 masks; D1 table with (ii) = 0.
- Failure / stop: any read of the test split; D1(ii) ≠ 0; D0 identity check fails; a training run diverges (NaN) twice; a seed's dev mAP below the frozen variant by > 5 points.

## Implementation contract
- Allowed files: `src/cow/train/**`, `src/cow/diag/**` (new), `tests/test_train.py`, `tests/test_diag.py`, `experiments/E03_phase1_diag/**`. Read-only use of `src/cow/{backbones,versioned,refs,params,maps,loaders}.py` and `src/cow/data/**`; if one of them needs a change, stop and report what and why (they are gated by E02 fixtures).
- Commands: `uv run --env-file .env python experiments/E03_phase1_diag/train.py --stream {audio,vision} --variant {A,B} --seed S [--smoke]`; `.../diag.py --which {ofit,d0,d1} [--smoke]`.
- Expected artifacts: checkpoints at `$N9_CKPT/E03/<run_id>/` (best + last); `experiments/E03_phase1_diag/runs/<run_id>/{config.json,log.txt,metrics.json}`; `experiments/E03_phase1_diag/d0_table.csv`, `d1_table.csv`, `report.md` (starts with Q0); one results.jsonl line per run_id.
