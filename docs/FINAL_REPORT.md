> **Q0 (verbatim, CLAUDE.md):** "At zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?"

# N9-A02 Copy-on-write token states (CoW): complete findings and status report for reviewers

Date: 2026-12-21 (closure section added 2026-12-23). **Study closed by the research lead; final repository state is tag `study-closed`.** Other tags: `e03-final`, `pre-v2.5`, `v2.5-post-g2`. Protocol: spec v2.4.1 (v2.3 frozen for provenance) amended by v2.5 (prospective; `docs/SPEC_N9-A02_v2.5.md`).

**Scope of evidence.** Everything below is from the **development** split. The test split was never opened or scored by any experiment. The G2 and G3 experiments are **single-seed screens** (seed 0) on **one class order**, so none of them supports a publication claim in either direction without replication. Where a number has a confidence interval, the interval is a 95% bootstrap interval; where the interval came from a method that I later found inadequate, both are given.

---

## 0. Executive summary (one page)

**What the method is.** CoW gives each phase's new computation a *copy-on-write* version of a patch's token state. A later reader reads, at each position, the latest producer version that is no later than itself, so earlier phases keep reading only the states they were trained on. The intended properties are (i) zero backward drift (old predictions provably unchanged), (ii) sparse new computation (a few "forked" positions), (iii) a fixed inference-latency budget, and (iv) possible reuse of historical states by later phases.

**What is established (dev, descriptive or exact):**
1. *Exact retention holds* for a genuine fork-only extension on trained checkpoints and real inputs: fp64 difference ≤ 7.9e-14 over 192/192 fixture cells; fp32 within the measured noise floor over 1,452 grid cells; 0 violations (E03c).
2. *Full attention over adapted states leaks old information*, while the CoW read rule gives exactly 0.0 change (D1: mean |Δlogit| 0.68 audio, 0.18 vision vs exactly 0).
3. *Oracle ownership masks recover a large share of the physical loss* (43% audio, 57% vision), and *where* the mask is placed matters beyond how many patches it contains (D0/D0r). A deployable signal for that location (O-fit) is no better than random.
4. *The repository's confidence intervals were too narrow*: the source graph is one giant component, the old cluster bootstrap covered 34% in a synthetic check, and 7 of 250 D0 intervals lose significance under a corrected multiway bootstrap (S1).

**What is not supported (the headline question's positive answer):**
1. *Sparse private patch states add nothing over a zero-fork register+LoRA control* (G2, vision B6−B2 = −0.41 pp [−0.87, −0.09]; audio 0.00 pp [−0.24, +0.22]).
2. *Protected learned memory tokens (B3) and appended patch copies (B4) match CoW* (differences not significant; B3 point estimate is higher).
3. *Learned allocation is indistinguishable from random placement* (matched-epoch −0.19 pp [−1.33, +0.53] vision; +0.03 pp [−0.22, +0.38] audio); the policy is inert.
4. *Full private adaptation (B8) is worse than the zero-fork control* in both modalities; there is no demonstrated adaptation headroom beyond B2.
5. *Audio adaptation never beats a frozen pooled head* (all adaptation arms at or below B0).
6. *Historical forward transfer was not found* (G3 pilot, pre-registered STOP rule fired): H1−H0 = −0.04 pp [−0.88, +0.78]; the learned selector collapsed to base reads.
7. *The latency budget is not convincingly met.* The original packed pass is ~8.1× (vision) and ~3.7× (audio) of the frozen backbone (cap 1.3×). Bounded optimisation with CUDA graphs reaches ~1.06× / ~0.6× against an *eager* frozen reference at zero forks, but 2.1× / 1.2× against a like-for-like *graph-captured* frozen reference, and 4.5× / 1.9× with 16 forks.

**Recommendation to reviewers: STOP the CoW line as framed** unless a reviewer judges the single-seed, single-prefix screens too thin to decide (Section 11 lists what would change that judgment and the cost). Salvageable smaller contributions are listed in Section 12.

---

## 1. Questions, claims and decision structure

### 1.1 Questions
- **Q0** (verbatim above), with deployment threshold *batch-1 p95 ≤ 1.3× the frozen backbone*.
- **Q1** historical computation reuse; **Q2** computational substitution; **Q3** selective historical transfer; **Q4** architectural value (position-specific versioning vs protected memory, independent sparse adaptation, appended patches); **Q5** generality (modality, class order, exposure, budget, seed). Q1–Q5 were added prospectively in v2.5 and do not replace Q0.

### 1.2 Candidate claims and their status (`docs/PUBLICATION_CLAIMS.md`)
| # | Claim | Status |
|---|---|---|
| C1 | Exact historical retention | **Supported** (E03c, fixtures, packed == reference) |
| C2 | Full attention leaks, read rule does not | **Supported** (D1; perturbation was synthetic random LoRA, not trained later adapters) |
| C3 | Sparse adaptation improves acquisition over strong zero-fork controls | **Failed screen** (<0.5 pp row), single seed |
| C4 | Position-specific versioning beats protected memory / appended patches | **No evidence** (B3, B4 match) |
| C5 | Learned allocation beats random | **No evidence** (inert selector) |
| C6 | Historical states give forward transfer | **Failed pilot** (stop rule fired), single seed, one prefix |
| C7 | Historical reads reduce new computation | **Untested** (G3 gate not passed) |
| C8 | Deployable within the 1.3× latency cap | **Failed as run (G1)**; optimised result is reference-dependent (G1b) |
| C9 | Oracle ownership recovers physical loss; location matters | **Supported** (dev, descriptive) |
| C10 | Generality (modality/order/exposure/budget/seed) | **Untested** beyond two modalities at phase 1–3 on one order |

### 1.3 Why this is a hard-stop report
The pre-registered gates were followed: G0 (integrity) → G1 (latency, failed, then bounded optimisation) → G2 (headroom screen) → G3 pilot (stop rule). The research lead lifted the G1 hard stop (v2.5), approved G2, G3 implementation, and then funded the G3 pilot. Every stop condition that fired has been reported rather than worked around.

---

## 2. Setup and data

- **Backbones.** Vision: ViT-B/16 (timm `vit_base_patch16_224.augreg_in21k`), 196 tokens. Audio: BEATs iter3+ (HF mirror `lpepino/beats_ckpts@5b53b04`, sha256 `d43cbfad…8d34`; **identity with the official OneDrive file is unverified**; the research lead was to download it), 496 tokens at 10 s.
- **Streams.** Vision: COCO B40-C10, class order L3A VOC-first (primary; the alphabetical second order was *not* run). Audio: FSD50K top-50 eligible leaf classes ("A-gen"), 10 s fixed inputs. Compositions for diagnostics (D0/D1) are synthetic composites built in E01 (audio: 3,040 dev families × renders; vision: 6,840 dev families / 21,703 dev rows).
- **Phase-1 models.** Variant A (LoRA + register) and Variant B (frozen backbone), 3 seeds each, per modality. Final best dev mAP (mean ± std over seeds):

| Stream | Variant A | Variant B |
|---|---:|---:|
| Vision | 0.7952 ± 0.0008 | 0.7013 ± 0.0009 |
| Audio | 0.5239 ± 0.0067 | 0.5258 ± 0.0017 |

  Vision adaptation helps by about 9 points; **audio adaptation is flat** (A − B = −0.002; A below B on seeds 0 and 2). The research lead accepted this and ruled out a phase-1 recipe probe on the same dev data.
- **Splits.** Train/dev/test are source-ID-disjoint (G0: zero cross-split overlap in every recorded role; see Section 5). FSD50K train/val share 926 uploaders (reported limitation; may make dev-based tuning optimistic).
- **Hardware.** Shared machine with 8× RTX A6000 (46 GB); all timing numbers are from shared GPUs (contention logged; see Section 6).

---

## 3. Phase-1 diagnostics (E03): what the data says before any phase-2 training

### 3.1 D1 — does full attention leak old information? (3 seeds, dev)
| Stream (n inputs) | Full attention, mean \|Δlogit\| [95% CI] | max | CoW read rule |
|---|---|---|---|
| Audio (6,080) | 0.680 [0.673, 0.687] | 3.07 | **0.0 exactly (bitwise)** |
| Vision (21,703) | 0.183 [0.182, 0.184] | 0.92 | **0.0 exactly (bitwise)** |

The read-rule arm was checked on 500 fixed inputs × 5 random later-adapter draws × 3 seeds. The perturbation is a **random** phase-2 LoRA calibrated to a 10% block-output change, not a trained later adapter. The full-attention intervals above are the original family-clustered ones; under the corrected multiway bootstrap (Section 5.3) they are 2.4–4.3× wider but remain far from zero.

### 3.2 D0 — loss decomposition (3 seeds, dev, all pairs)
Quantities: a = intact; b = evidence removed by the mask; c = restricted with mask; d = physical (patches removed). Evidence loss b−a, interference c−b, restriction cost c−d, physical loss d−a. (Brier-based; class-balanced.)

| Stream | Physical loss d−a | Oracle restriction cost c−d | Oracle recovers |
|---|---:|---:|---:|
| Audio | 0.0317 [0.0276, 0.0357] | −0.0136 [−0.0164, −0.0110] | 43% |
| Vision | 0.0418 [0.0401, 0.0434] | −0.0236 [−0.0249, −0.0224] | 57% |

Restriction cost by mask (negative = the mask helps old-class loss), 3-seed means, E03b d0r:

| Stream | oracle | O-fit | random (O-fit count) | random (oracle count) | shape-matched (oracle count) |
|---|---:|---:|---:|---:|---:|
| Audio | −0.0136 | −0.0006 (CI crosses 0) | −0.0035 | −0.0008 | +0.0017 |
| Vision | −0.0236 | **+0.0577** | +0.0523 | +0.0070 | +0.0079 |

Readings:
- The *location* of the oracle mask matters: the paired statistic c(random-oracle-count) − c(oracle) is positive overall in both streams (audio 0.0128, vision 0.0307; corrected CIs audio [0.0073, 0.0194], vision [0.0281, 0.0334]) and in every vision stratum; in audio it is positive for separable pairs and not significant for overlapping pairs.
- A contiguous mask of the oracle count does about as badly as random in vision (+0.0079 vs +0.0070), so the oracle's advantage is location, not contiguity. (In vision 33% of pairs had no valid translation and used a permuted fallback; documented.)
- **O-fit** (the deployable ownership signal) is *worse than random in vision* and indistinguishable from zero in audio. It is a diagnostic only; CoW-FC (the claims track) was deferred and is not evaluated.
- Descriptive recovery ratios depend on dev-pair strata (audio separable 45%, overlapping ~11%; vision 49–61% across occlusion strata).

### 3.3 Audio separable-vs-overlapping reversal (S2, exploratory)
Separable pairs lose more than overlapping ones: raw gap 0.0231 [0.0156, 0.0308] (original CI), **corrected multiway CI [0.0041, 0.0426]**, positive either way. Old-class fixed effects do not explain it (they *increase* it, −31%); spectral similarity absorbs most of it but the strata are defined from that same similarity (circular); frozen-BEATs similarity explains 9% [−10, 29]. No mixed-effects model was run; observational only.

---

## 4. Exact retention (E03c): is the key property actually true?

**Why this was needed.** The E03b D1 re-report showed a variant called `fork_only` that differs from the intact model (mean |Δlogit| 7.5 audio / 3.0 vision). It had been described as "a read-map effect". I did not accept that without an audit.

**Audit result.** In the D1 code, the `fork_only` mask makes version-1 (old) queries read **only** version-2/forked keys plus their own register, removing the base patch keys. That is a different model (a *read-removal map*), not a fork-only extension, which would keep old readers reading all version-≤1 states and merely add version-2 states for later readers. It is now labelled B′ (`read_removal`) permanently. Historical outputs were not edited.

**E03c (`E03c_snapshot_validation_20261219-0400_full`, 0.80 GPU-h).** Conditions: A intact historical model; B restricted read graph; C restricted after later-adapter perturbation; D genuine fork-only extension of A (reference `versioned.py` and deployable `packed.py`). Grid: phases 1/2/5, zero/random/clustered forks up to the maximum budget, synthetic later parameters at multiple scales plus a "trained adapter reused as later delta", forced-base/forced-latest/random later reads, both modalities, 3 seeds.

| Check | Result |
|---|---|
| fp64 fixture, A vs D | 192/192 cells pass; max reference 7.9e-14; packed 0; tolerance 1e-6 |
| fp32 deployment, 1,452 rows | max \|Δlogit\| 9.0e-5 (reference), 1.1e-4 (packed), within the measured fp32 noise floor (0.5–0.62e-3); **0 violations** |
| Primary cell (P=5, random F=16, scale 1.0, forced latest, 500 inputs) | audio: packed bitwise identical to intact; reference ≤ 5.0e-5; vision: reference ≤ 9.0e-5, packed ≤ 1.1e-4 (GPU rounding); ΔAP ≤ 1.3e-6, ΔBrier ≤ 2.7e-8 |
| Determinism | A and D repeats bitwise reproducible; TF32 off, deterministic kernels on |

**Limits.** The grid ran on a pre-registered 16-input core subset per cell (primary cell on all 500 inputs); extending to all dev inputs was projected at >10 GPU-h and skipped. Later-phase adapters in the grid are synthetic (labelled); trained later adapters were later exercised by G2 (every CoW arm's phase-1 logits drift ≤ 1.2e-4, prediction agreement 1.0) and G3 (phase-1 and phase-2 logits: 0.0 drift on the packed fp32 path). In fp32 the reference path is *not* bitwise equal to the plain forward (op-order noise); bitwise equality holds in packed audio and in fp64 to 1e-13.

---

## 5. Statistical and data-integrity audits

### 5.1 G0 integrity audit (row 1 of the pre-registered outcome table)
D1 and every other diagnostic used dev data only. No test ID entered training, checkpoint selection, O-fit or fitting. Across 42 (role-pair × split-pair) checks there is zero cross-split source overlap in every *recorded* role (old, new, background, donor, overhang). Caveats: the vision *test* background-host IDs (`old_absent` host) are blank in the manifest (cross-split overlap is impossible by construction but unverified per ID); the D1(ii) 500-subset ids per draw are proven identical across seeds but not stored per draw; O-fit's fit pools contain 11 audio clips and 1 image in both positive and negative sets (train data only).

### 5.2 O-fit stream access (R1.5)
O-fit fits on **future-phase (phase-2) training data** (and its negative pool also contains older-phase train data); a strictly phase-causal selector would not have that before phase 2. It uses no dev or test inputs and reads only the current input at test time. The spec-named exact baselines (protected task memories, appended patches, IT-d, LST-w, L3A/ALMA-style analytic heads) were not implemented at that time; B3/B4 were implemented in G2; **IT-d, LST-w and the analytic heads remain unimplemented**.

### 5.3 Dependence-aware uncertainty (S1)
- **Problem.** Sources (recordings, donors, backgrounds, hosts) recur across composition families. The family-source graph is **one giant component** (audio 100% of 3,040 families; vision 99.88% of 6,840 families after identity merging into 9 components). Resampling by any single role cluster is therefore invalid.
- **Method.** Multiway pigeonhole/Bayesian bootstrap: independent Exp(1) weights per distinct source ID, observation weight = product over its role source IDs; AP and class-balanced Brier recomputed inside every replicate (2,000, seed 0).
- **Validation.** Synthetic coverage simulation at nominal 95%: the old cluster bootstrap covered **0.34**, the multiway method **0.92**.
- **Effect.** Corrected CIs are wider (median width ratio 2.2× D0 audio, 1.7× D0 vision, 4.3× D1-E03 audio, 2.4× D1-E03 vision). **7 of 250 interval rows change zero-crossing**, all in audio D0 (random/rand_oc/shape restriction cost overall; orc interference in overlapping pairs; shape restriction cost in overlapping pairs; ofit/random restriction cost in separable pairs). Vision D0, the location statistic, S2 and the D1 conclusions do not change. Original intervals are kept alongside the corrected ones.
- **Applied to G2/G3.** Phase-2/3 dev sets are plain single-image or single-clip splits (12,039 images, 4,170 clips, one unique source each), so the source bootstrap reduces to a unit-level paired bootstrap; this is stated in each report.

### 5.4 Phase-causal data access (all new arms)
All G2 arms (B0–B8) and G3 arms (H0–H5): no old labelled examples in new-phase training, no future-phase examples, no test examples, no old-label validation feedback (model selection on new-class dev mAP only). Naturally co-labelled current-phase inputs are not replay. O-fit is excluded from primary training. Old labels enter only the *post-selection* historical-metric reporting.

---

## 6. Latency: G1 (as pre-registered) and G1b (bounded optimisation)

### 6.1 G1 — packed inference, original protocol (`E02b_packed_20261217-1530_bench_g1`)
Correctness: the packed pass equals the reference pass on F0–F10 and on reader-specific (R2) tests (mutation-checked; reviewed). Timing: batch 1, 500 timed iterations, 50 warmup, same-block frozen reference, commit `6adbad9`, shared GPU 6, 0.33 GPU-h.

| p95 ratio to same-block frozen | F=0 | F=4 | F=8 | F=16 | F=32 (audio only) |
|---|---:|---:|---:|---:|---:|
| Vision packed (random mask) | 8.08× | 8.28× | 8.43× | 8.45× | — |
| Audio packed (random mask) | 3.73× | 3.45× | 3.78× | 3.81× | 3.78× |

(The G1b report quotes the same original packed pass as 8.4× vision / 4.9× audio at F=0; that comes from its own re-measurement block, whereas the table above is the E02b benchmark. Both fail the cap by a wide margin; the exact ratio depends on the block and on GPU contention.)

**Verdict: the zero-fork arm misses the 1.3× cap in both modalities.** This outcome is preserved permanently. Fixed-cost profile at F=0: layers dominate (vision 56 of 63 ms; audio 90 of 99 ms); policy stand-in ~3 ms; pack metadata ~1.8 ms. Adding forks costs little (0→16 forks: +0.4 ratio points vision, +0.1 audio).

### 6.2 G1b — what the overhead is (`G1b_optimization_*`, 3.51 of the 5 GPU-h allowance)
- **Kernel-level profile** (`torch.profiler`): the original packed pass launches ~12× the kernels of the frozen model and synchronises ~57× more (vision 1,788 kernels / 114 syncs vs frozen 151 / 2; audio 4,337 / 118 vs 673 / 7). Wall time is dominated by launch overhead and host synchronisation (GPU-busy 9.9 ms of 167 ms under the profiler for vision). The overhead is **predominantly an implementation problem at F=0**; the non-zero-fork cost is a mix of extra states/attention (representation) and small per-version low-rank kernels (implementation).
- **Optimisations** (mathematically identical forward; correctness suite of 405 tests re-run; fp64 within tolerance, graph replay bitwise): specialised zero-fork path, shared-projection LoRA (dense base + low-rank corrections), preallocated workspaces, CUDA graph capture. `torch.compile` failed in this environment's toolchain.
- **Memory.** Per-version merged weights materialise P dense copies (vision 1,785 MB; audio 1,736 MB) versus 430 / 381 MB with shared projections (frozen 410 / 361 MB); trainable (mathematical) parameters 20.2 MB; peak GPU total 6.5 GB vs 4.9–5.4 GB.
- **Latency after optimisation** (batch 1, 5 blocks × 500 iterations, interleaved):

| Setting | vs *eager* frozen (pre-registered definition) | vs *graph-captured* frozen (like-for-like) |
|---|---|---|
| Zero forks, optimised register-only (CUDA graph) | vision 1.06–1.11×, audio 0.56–0.63× | vision 2.11×, audio 1.20–1.26× |
| 16 forks, optimised packed (CUDA graph) | vision 1.87× (main) / 2.30× (addendum), audio 1.07× | vision 4.49×, audio 1.88× |
| Eager (no graphs), zero forks | vision 2.9–3.4×, audio 1.4–1.5× | — |
| Batch 32, optimised zero-fork graph | vision 1.09×, audio 1.06× | — |

  Graph capture itself makes the frozen model 2× (vision) / 2.2× (audio) faster, so ratios below 1 against an eager frozen reference mean "faster than an uncaptured frozen model", not "faster than the frozen model". I added the graph-captured reference after noticing this; it is the strict like-for-like comparison.
- **Verdict.** The original cap definition (eager frozen) passes at zero forks with CUDA graphs and fails with forks in vision. Against a like-for-like reference it fails in vision at zero forks and with forks; audio passes only at zero forks. **The 1.3× cap is not convincingly met**, and the claim "fixed latency budget" is not supported in vision.
- **Caveats on all latency numbers:** shared GPU (contention logged; common-mode effects cancel in same-block ratios); the policy is a 49,601-parameter *stand-in* (~3 ms); G1b arms are benchmarks on the G1 fixture with the stand-in, not timings of trained G2 checkpoints; B3, B4 and B8 have no packed/optimised implementation, so no deployment latency is claimed for them; the main and addendum runs differ in the 16-fork vision ratio (1.87× vs 2.30×) and both are reported.

---

## 7. G2 — adaptation headroom and architectural value (vision and audio, one seed, dev)

### 7.1 Design
Phase 1 = E03 Variant-A checkpoint (seed 0), phase 2 = first increment (COCO: 10 new classes; FSD50K: the corresponding audio increment). All arms share checkpoint, data, augmentation, schedule (vision 15 / audio 20 epochs), optimiser, LoRA rank/placement, register and head design, initialisation, seed, and model selection (best new-class dev mAP; old labels never used for selection).

| Arm | Description |
|---|---|
| B0 | Frozen pooled head on frozen phase-1 features |
| B1 | Register only (frozen projections + learned register + head) |
| B2 | Register + LoRA, **zero forks** (strong control) |
| B3 | Protected learned memory tokens (Sandler et al., CVPR 2022, §2.2; matched at 16 memory tokens/layer ⇒ 17 extra live states; +6.7% / +12.2% trainable params vs B6) |
| B4 | Appended patch copies at the same positions as CoW (private keys appended, base key kept) |
| B5 | Independent sparse replacement; at phase 2 equal to B6 with the fixed-latest rule — equivalence verified numerically (≤1.2e-6 vision / 1.0e-7 audio), not trained twice |
| B6 | CoW-F random allocation: random-F schedule, and fixed F=16 / F=8 (vision), fixed F=16 (audio) |
| B7 | CoW-F learned allocation (policy trained on exact+proxy new-loss improvement targets; no claims, no O-fit, no old-label feedback; target generation charged to compute) |
| B8 | Full private adaptation of all patch states (practical reference, **not** an upper bound) |

### 7.2 Results (new-class dev macro mAP %, 95% source-bootstrap CI; one seed)
| Arm | Vision | Audio |
|---|---:|---:|
| B0 frozen pooled head | 65.15 [62.49, 67.85] | **42.10** [36.13, 49.90] |
| B1 register only | 67.85 [65.32, 70.68] | 34.30 [28.75, 41.86] |
| B2 register + LoRA, zero forks | 70.59 [68.02, 73.35] | 39.13 [33.29, 46.52] |
| B3 protected memory | **70.73** [68.16, 73.76] | 39.45 [33.60, 46.68] |
| B4 appended copies | 70.34 [67.77, 73.14] | 38.95 [32.89, 46.33] |
| B6 fixed F=16 | 70.18 [67.67, 72.98] | 39.13 [33.15, 46.56] |
| B6 fixed F=8 | 70.31 [67.79, 73.07] | — |
| B6 random schedule | 70.42 [67.88, 73.19] | 39.06 [33.12, 46.50] |
| B7 learned allocation† | 67.57 [65.54, 70.31] | 38.72 [32.90, 45.89] |
| B8 full private adaptation | 65.42 [63.05, 68.34] | 34.70 [28.99, 42.27] |

† B7 rows used an *asymmetric selection window* (see 7.4); the corrected comparison is in 7.3. Per-class AP, Brier, BCE and cost are in `experiments/G2_headroom/per_arm_metrics.csv` and `per_class_ap.csv`.

### 7.3 Paired comparisons on identical examples (percentage points; AP recomputed in each replicate)
| Comparison | Vision diff [95% CI] | Audio diff [95% CI] | Screen row |
|---|---|---|---|
| B6 (F=16) − B2 (sparse vs zero-fork LoRA) | **−0.41** [−0.87, −0.09] | +0.00 [−0.24, +0.22] | < 0.5 pp: weak sparse adaptation |
| B6 (F=8) − B2 | −0.28 [−0.70, −0.06] | — | < 0.5 pp |
| B6 (schedule) − B2 | −0.17 [−0.60, +0.07] | −0.07 [−0.28, +0.09] | < 0.5 pp |
| B2 − B1 (LoRA over register only) | +2.75 [+1.81, +3.66] | +4.82 [+2.95, +6.58] | adaptation effect |
| B1 − B0 (register over frozen head) | +2.70 [+0.97, +4.70] | **−7.79** [−12.11, −3.75] | readout effect |
| B2 − B0 | +5.45 [+3.82, +7.24] | −2.97 [−7.09, +0.77] | headroom reference |
| B8 − B2 (full vs zero-fork) | **−5.18** [−7.13, −3.32] | −4.43 [−6.14, −2.54] | no headroom |
| B8 − B0 | +0.27 [−1.96, +2.67] | −7.40 [−11.74, −3.27] | |
| B3 − B6(F=16) (protected memory vs CoW) | +0.55 [−0.54, +1.76] | +0.32 [−1.83, +2.43] | CoW advantage unestablished |
| B4 − B6(F=16) (appended vs CoW) | +0.16 [−0.07, +0.46] | −0.18 [−0.68, +0.23] | CoW advantage unestablished |
| B7 − B6 (F=16), **selection-matched, post hoc** | −0.19 [−1.33, +0.53] | +0.03 [−0.22, +0.38] | selector inert |

Reading: (a) the accuracy gain over simple readouts comes from LoRA and register adaptation, which B2 already provides with zero forks and exact retention; (b) forks do not add to it; (c) the protected-memory and appended-patch baselines are at least as good; (d) in audio, adaptation never beats the frozen pooled head, and the register alone hurts (a readout/adaptation confound the phase-1 result could not separate); (e) full private adaptation is *worse* than B2 under this matched recipe, so no headroom is demonstrated — the recipe was matched, not tuned per arm, so this could reflect an under-tuned high-capacity arm.

### 7.4 A correction I made (and own)
The first G2 analysis reported "learned allocation loses to random by 2.6 pp" (vision). That was a **selection-protocol artefact I introduced**: when a code review suggested excluding warm-up epochs from best-epoch selection (finding 8), I applied it to B7 only. B7 was then scored at a late, overconfident epoch (vision epoch 14, new-class BCE 0.695) while B6 used its best, early epoch. The diagnosis (`experiments/G2_headroom/b7_diagnosis.md`) showed: policy masks, random masks and zero-fork masks give the same mAP and BCE for the B7 checkpoint; the policy fits its targets with R² 1.8% (vision) / 0.8% (audio); exact-vs-proxy target correlation is weak (0.02–0.32). The statement was withdrawn; the matched-epoch comparison (both at last epoch) is labelled *post hoc*; `--select-window all` is now the symmetric default. B7 was **not retrained**. A cleaner re-run of B6/B7 with identical pre-declared selection would cost ~1.7 GPU-h.

### 7.5 Retention in G2
For every CoW arm (B2, B6, B7, B8) historical logits (phase-1 head) vs the intact model on a fixed 500-input subset: max drift 7e-5–1.2e-4 (fp32 noise floor), prediction agreement 1.0. Non-CoW arms B1, B3, B4 were measured the same way after an earlier measurement artefact (0.75 drift) was traced to a bf16/fp32 mix in the metric code; they retain at the noise floor (B4: perturbing all adapter/private parameters leaves old-reader logits bitwise identical). So B3 and B4 are *demonstrated* exact-retention baselines, not assumed.

### 7.6 Deployment cost (vision; full table in `experiments/G2_headroom/report.md`)
| Arm | Trainable params | FLOPs (G) | Peak memory (GB) | Functional-forward p95 ratio (not deployment) | Train GPU-h |
|---|---:|---:|---:|---:|---:|
| B1 | 1.97 M | 35.07 | 4.05 | 1.56× | 0.39 |
| B2 | 2.19 M | 35.07 | 4.06 | 2.56× | 0.44 |
| B3 | 2.34 M | 35.53 | 4.10 | 2.97× | 0.57 |
| B4 | 2.19 M | 37.92 | 4.50 | 3.91× | 0.73 |
| B6 F=16 | 2.19 M | 37.91 | 4.48 | 4.09× | 0.83 |
| B7 | 2.39 M (policy 0.20 M) | 37.87 | 4.68 | 8.05× | 0.93 (+0.012 target) |
| B8 | 2.19 M | 34.89 | 5.36 | 0.84× | 0.41 |
FLOPs convention: multiply-adds ×2, attention included; B8's "0 additional states" is a counting convention for a single pass over n+1 states, not zero adaptation. Functional-forward ratios are from the training/eval batched forward and **must not be read as deployment latency**; the G1b optimised ratios apply only to the CoW mechanism on a fixture.

---

## 8. G3 — decisive historical-transfer pilot (`G3_prep_20261220-*`, vision, one seed, 5.45 GPU-h)

**Question (Q1/Q3).** Starting from the *same* trained phase-2 prefix (CoW-F with F2=16), does a phase-3 learner that creates **no new patch states (F3=0)** gain new-class accuracy by reading the phase-2 producer's state at positions that have an intermediate version, and does *choosing* where to read help?

**Arms (all independently trained, identical capacity/schedule/data/seed):** H0 always base (phase-1) reads; H1 always latest; H2 one global read convention per input; H3 learned per-position selector; H4 count-matched random subset among eligible positions; H5 random at exposure matched per batch. Eligibility was fixed from the common reference before outcomes (8.16% of positions, 192,624 eligible positions; overwritten old fork positions 0%).

**Pre-registered stop rule:** CONTINUE only if (H1 or H3 > H0, 95% CI excluding 0) OR (H3 > H4 and H3 > H5, CI excluding 0); otherwise STOP. **Verdict: STOP.**

| Arm | New-class dev mAP % | Best epoch |
|---|---:|---:|
| H0 | 68.51 | 0 |
| H1 | 68.47 | 1 |
| H2 | 68.58 | 1 |
| H3 | 68.59 | 1 |
| H4 | 68.63 | 1 |
| H5 | 68.50 | 0 |
Each arm's CI is ≈ ±2.1 pp. Paired (pp): H1−H0 −0.04 [−0.88, +0.78]; H3−H0 +0.08 [−0.73, +0.91]; H3−H4 −0.04 [−0.18, +0.10]; H3−H5 +0.09 [−0.71, +0.91]; H3−H1 +0.12 [−0.08, +0.33]; H1−H4 −0.16 [−0.36, +0.03].

Supporting observations: the learned selector **collapsed to base reads** (realised exposure 7.3e-5 of eligible positions), so H3 ≈ H0 and the H4/H5 controls, matched to that exposure, ≈ H0; H1 (forced 8.2% historical reads) is the informative arm. At 8,000 sampled eligible positions with other routes fixed, history is better at 2,418 and base is better at 3,028 (mean change in new-class loss +4.7e-5, i.e. negligible and slightly harmful). Evaluation-only route swaps on each trained checkpoint change mAP by ≤ 0.05 pp. Phase-1 and phase-2 logits are unchanged on the packed fp32 path (0.0 drift); a separate bf16 batched-path comparison reads 0.75 in every arm including H0 (which reads base only), a bf16-vs-fp32 quantisation artefact.

**What this does and does not show.** It does not support historical forward transfer or selective transfer here. It does not refute it in general: one seed, one prefix (8.2% exposure), phase-3 learning peaks in epoch 0–1 for all arms, the F2=32 mechanism prefix (16.3% exposure) and audio (3.2% / 6.5% exposure at F2=16 / 32) were not run, and the phase-2 prefix itself carried no accuracy gain over a zero-fork LoRA (G2), which may limit what its states can transfer.

---

## 9. Threats to validity and known weaknesses (all of them)

1. **Single seed, single class order** for G2 and G3; intervals reflect input sampling, not training-seed or class-order variance. The v2.5 confirmation matrix (≥3 seeds, ≥2 orders, source-aware resampling, per-transition acquisition) was never run.
2. **Missing "strongest exact baseline".** IT-d, LST-w, isolated tails, L3A/ALMA-style analytic heads, replay and offline-joint references are not implemented (`docs/BASELINE_REGISTRY.md` lists the work). Q0 cannot be answered positively or negatively against the strongest baseline; the program only shows CoW does not beat B2/B3/B4.
3. **Recipe not tuned per arm.** Arms share one recipe (v2.3 §7.2 called for 8 configurations per method). B8's deficit and B7's weak policy may be recipe-limited. The B7 policy targets are weakly predictable (R² 1–2%), so a better policy is conceivable but untested.
4. **Phase-1 audio is flat**, so audio is a weak testbed for adaptation; the register hurts audio even relative to a frozen head.
5. **Diagnostics use synthetic compositions and synthetic perturbations** (random LoRA at a calibrated scale); D0/D1 are not acquisition results.
6. **Latency numbers are indicative**: shared GPUs, a stand-in policy, fixture-level benchmarks for optimised paths, and (for CUDA graphs) static shapes at fixed fork budgets. Reference choice (eager vs graph-captured frozen) changes the cap verdict at zero forks.
7. **Correctness subsampling.** E03c's full grid used a 16-input core per cell; deployment-precision retention is shown at the fp32 noise floor, not bitwise (except packed audio).
8. **Data caveats:** FSD50K train/val share uploaders; vision test background-host IDs unrecorded (manifest guard written, remediation steps documented but not executed because they require test content); BEATs checkpoint identity with the official file unverified.
9. **Process errors and corrections (the audit trail):** (a) early E03 audio-A runs recorded "dev mAP 1.0" because evaluation iterated the train clips; those runs are marked invalid and excluded; (b) the first aggregate had per-stratum CIs equal to the overall CI, then a second fix missed multi-stratum families — fixed and re-run; (c) a duplicate E03b seed-2 run (2.27 GPU-h) ran unnoticed (bit-identical to the original, so it doubles as a determinism check); (d) the first G1 smoke ran on CPU silently after a CUDA device bug (fixed, scripts now fail loudly); (e) G2 lost ~1.6 GPU-h to a GPU-only history-metric bug and a duplicate B6 run; (f) the B7 selection asymmetry above; (g) review rounds: G2 Stage A R1 (9 findings) fixed, R2 (4 minor + 2 documented), no third round per the two-round rule; G3 pilot R1 (2 major + 7 minor) fixed before launch. None of these changed a conclusion except (f), which was corrected.
10. **Unverified by me:** the baseline registry's statements that primary papers were read (the worker's web search was cancelled; it reported arXiv HTML reads); the per-class tables beyond spot checks; the figure files beyond their data manifest.
11. **Housekeeping debt:** `diag.py` still writes very large per-input arrays into `experiments/results.jsonl` lines 120/122/123 (not fixed); G3 timing records have `duration_sec=0`, so the ledger undercounts ~0.1 GPU-h.

---

## 10. Compute ledger and reproducibility

| Item | GPU-h | Notes |
|---|---:|---|
| E03 (phase 1, D0/D1) | 58.9 | ledger; 57.1 queue figure and 50.7 snapshot also recorded; tracked separately from the G1/G2 guard |
| E03b re-reports | ~7.0 + 2.27 duplicate | |
| E03c | 0.80 | separate |
| G1 | 0.40 | counts toward the 40 GPU-h G1/G2 guard |
| G1b | 3.51 | allowance 5 |
| G2 | 12.28 | Stage A 0.31 + Stage B 11.97; ~1.6 wasted |
| G3 prep timing | ~0.1 | |
| G3 pilot | 5.45 | brief budget 6 |
| **G1/G2/G3 total against the guard** | **~21.7 of 40** | |

**Reproducibility.** Every run has a record in `experiments/results.jsonl` with `run_id` and commit; checkpoints and per-example dev scores live under `/data/hadar/n9-cow/` with sha256 in the run tables (`experiments/G2_headroom/stageB_runs.md`, `experiments/G3_prep/pilot_queue_state.json`). Analyses are committed scripts: `experiments/G2_headroom/analyze.py`, `experiments/G3_prep/analyze_g3.py`, `experiments/S1_stat_audit/run.py`, `experiments/E03c_snapshot_validation/run.py`, `experiments/G1b_optimization/run.py`. Seeds are fixed (0); bootstrap seed 0, 2,000 replicates. The G1/G1b tracked result copies are in `experiments/E02b_packed/results/` and `experiments/G1b_optimization/results/`.

**Report map**
| Topic | Path |
|---|---|
| Final handoff (earlier) | `docs/STATUS_POST_G2_PUBLICATION_DECISION.md` (with the G3 addendum) |
| Phase-1/D0/D1 | `experiments/E03_phase1_diag/report.md` |
| Integrity | `experiments/G0_integrity/report.md` |
| Re-reports, O-fit access, S2 | `experiments/E03b_rereports/report.md`, `ofit_access.md`, `secondary/report.md` |
| Statistics and data access | `experiments/S1_stat_audit/report.md`, `data_access.md` |
| Snapshot retention | `experiments/E03c_snapshot_validation/report.md` |
| Latency | `experiments/E02b_packed/report.md`, `experiments/G1b_optimization/report.md` |
| Headroom screen | `experiments/G2_headroom/report.md`, `b7_diagnosis.md`, `cost_projection.md`, `figures/` |
| G3 | `experiments/G3_prep/pilot_report.md`, `report.md`, `cost_estimate.md`, `counterfactual_design.md` |
| Claims, baselines, protocol | `docs/PUBLICATION_CLAIMS.md`, `docs/BASELINE_REGISTRY.md`, `docs/PROTOCOL_CHANGES.md`, `docs/SPEC_N9-A02_v2.5.md` |

---

## 11. Decision options for reviewers

| Option | What it commits | Evidence for | Evidence against | Cost |
|---|---|---|---|---|
| **A. STOP the CoW line** (recommended) | Archive; no further expenditure on versioning | Sparse forks add nothing over B2; B3/B4 match; selector inert; no transfer; latency cap not like-for-like met | Single seed/order; missing exact baselines; recipe not tuned per arm | 0 |
| **B. One more mechanism test, then decide** | G3 on the F2=32 prefix (16.3% exposure), vision, one seed | The 8.2% exposure may be too small to see an effect; exposure is the pre-declared weakness | The F2=16 prefix already showed no accuracy benefit from forks; stop rule applies to whichever prefix | ~4.8 GPU-h |
| **C. Replication to turn screens into evidence** | 3 seeds + second class order for G2 B2/B3/B4/B6 (and G3 if B is run) | The only way to make a negative result publishable as a negative result | ~25 GPU-h; unlikely to reverse sign given the CIs | ~25 GPU-h |
| **D. Fund the missing exact baselines** | Implement IT-d, LST-w, L3A/ALMA heads; tune all arms with equal budget | Required to claim or refute superiority over the *strongest* exact baseline | Engineering-heavy; only meaningful if the line continues | engineering + tuning budget (unestimated) |
| **E. Pivot to a smaller paper** | Exact-retention register+LoRA (B2) + D0/D1 diagnostics + E03c validation + S1 statistics | These results are solid and reproducible | Weak novelty relative to a method paper; the zero-fork method is a simple LoRA+register | small |
| **F. Pursue latency** | Fork-state compression for vision | Optimised F=0 path is within 1.1× of an eager frozen model | Forks gave no accuracy benefit, so there is no accuracy to buy with the latency | engineering |

Pre-declared criteria the reviewers can hold me to: if B is run and H1 or H3 > H0 with a 95% CI excluding 0, or H3 > H4 and H3 > H5 with CIs excluding 0, then CONTINUE; otherwise STOP.

## 12. What is publishable from what exists
1. **A negative result with unusually careful controls**: sparse copy-on-write adaptation does not beat a zero-fork register+LoRA, a protected-memory baseline, or appended private patches, in two modalities, with demonstrated exact retention for all of them, a measured allocation-policy failure, and a pre-registered historical-transfer null. Needs replication seeds to be solid.
2. **Diagnostics and methodology**: the D0 loss decomposition with location-controlled masks, the D1 read-removal vs fork-only audit, E03c snapshot validation, and the source-dependence-aware multiway bootstrap with a coverage simulation (useful beyond this project).
3. **An engineering note** on the packed implementation and CUDA-graph latency (with the eager-vs-graph reference caveat).

## 13. Questions I would put to the reviewers
1. Is a single-seed negative screen with these interval widths (CIs around ±2.5 pp per arm; paired CIs around ±0.5–1 pp) sufficient to stop, or should replication be funded first?
2. Which reference defines "frozen backbone latency": eager (as registered) or graph-captured (like-for-like)? The answer changes the G1/G1b verdict.
3. Is the matched recipe acceptable for B8 and B7, or must each arm get the v2.3 equal-budget tuning before any negative conclusion?
4. If the line stops, which of the Section 12 outputs, if any, should be written up?

---

## 14. Closure (research-lead decision, 2026-12-21)

**Decision.** The study is closed as a negative result. The pre-registered G3 stop rule fired and no further experiments are authorised. Of the four open decisions (F2=32 mechanism test, missing exact baselines, 3-seed/second-order replication, latency headline) none was funded; they remain documented in section 11 for anyone reopening the line.

**Final headline (all development split, single seed, single class order, no test access).** Exact retention holds (E03c, 0 violations). Sparse copy-on-write forks add nothing over a zero-fork register+LoRA control (vision B6−B2 −0.41 pp [−0.87, −0.09]; audio 0.00 pp [−0.24, +0.22]); protected memory tokens (B3) and appended patch copies (B4) match CoW; learned allocation is indistinguishable from random; the historical-transfer pilot found none (H1−H0 −0.04 pp [−0.88, +0.78]); the 1.3x latency cap is met only against an eager frozen reference at zero forks. Answer to Q0: not supported in this program.

**Repository state at closure.** `main` at the `study-closed` tag. Tracked: `src/cow/` and `tests/`, per-experiment specs, reports, scripts and small result tables, `experiments/results.jsonl` (one record per run), `docs/` (specs v2.3-v2.5, protocol changes, claims matrix, baseline registry, this report, the post-G2 handoff), `README.md`, `STATE.md`, `EXPERIMENTS.md`, `RESEARCH.md`. Untracked and local: run outputs under `experiments/*/runs/` (gitignored), data and checkpoints under `/data/hadar/n9-cow/` (checkpoint and score hashes are recorded in the run tables).

**Cleanup performed at closure.** Removed from git: raw run logs, queue state files and pid files, worker briefs, smoke and tiny-fixture files, superseded status reports (`reports/`) and the `PAPER.md` placeholder; all remain in git history before `study-closed`. Local-only logs, caches and smoke runs were deleted. Code changes were limited to safe lint fixes (unused imports and f-strings, 32 files).

**Verification status of the closed code.** Test files run to completion on CPU and passing: aggregate_fast, backbones (3 skipped), cache (all skipped without CUDA), data, diag_r, phase2, phase3, stats, versioned. Six files (diag, e03c, fixtures, packed, packed_fast, train) hit a 550 s timeout under parallel CPU load with no failure observed in the partial output; they were not run to completion after the lint fixes (they ran fully earlier in the study, on GPU where applicable). Every module imports and compiles. The benchmark scripts under `experiments/G1b_optimization` and `experiments/E02b_packed` contain lint-level undefined names and were left unchanged because the committed results were produced by them.

**Open items that were never closed.** Vision test background-host IDs are unrecorded in the manifest (guard written, remediation not executed); BEATs checkpoint identity with the official file is unverified; `diag.py` writes very large per-input arrays into `results.jsonl` lines 120/122/123; the baseline registry's primary-source reading claims were not independently verified; the strongest exact baselines (IT-d, LST-w, L3A/ALMA heads) were never implemented.
