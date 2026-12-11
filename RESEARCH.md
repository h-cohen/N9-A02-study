# RESEARCH
<!-- Top: framing, changes rarely. Bottom: decisions log, append-only. -->
Source of truth for every definition, number and endpoint: `docs/SPEC_N9-A04.md` (v2.3, frozen for the pilot). This file only summarizes it.

## Problem and motivation
Exemplar-free continual learners give each input token **one history** (isolation or local updates such as LSL gates, routing or null-space projection). On compositional inputs (sound mixtures, multi-object images) one patch can carry evidence an old phase needs and content a new phase must adapt, so a single history forces a per-patch trade-off that attention then spreads.

## Research question
Run-sheet (Q0): at zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?

## Method (spec §1–3)
CoW: per-patch version chains. A per-phase input-level policy chooses reuse / fork / claim per patch. Each phase reads the newest version at or before it. Primary method **CoW-F** (fork-only: exact, exemplar-free, no calibration). Secondary **CoW-FC** (with claims, optional conformal calibration).

## Theory (spec §2; PROOF TASKs)
T1 exact snapshot retention · T2 cost grows with forks (per-phase slope F vs n; Z4) · T3 optimal allocation under separability · T4 first-order bridge to null-space methods · T5 claim/fork asymmetry.

## Hypotheses (pre-registered; spec §6.6, §7.3, P1, P6, Q1, Q3)
- Stage 2, CoW-F (P1/Q2): attainable 2x2-group gain exceeds m_new in at least one modality, and the selector beats exact-random at matched realized forks (paired CI excludes 0). Falsified if gain <= margin in both modalities.
- H3a (architecture, Q3): CoW-F (even with random forks) beats the strongest exact baseline (IT-d, LST-w) on new-class mAP at matched p95 latency and zero drift.
- H7-mech / H7-front (Q1): latest-read beats base-fallback at the history budget (audio F=32, vision F=16), and at the H3a frontier config where realized exposure is >= 5%.
- Central claim (P6 as restated in Q1): H3a and H7-front, in both audio and vision.

## Scope / non-goals
No extra modality or theory section before the pilot (P6). Stage 3 only on the research lead's instruction.

## Data, compute and constraints
FSD50K (A-gen: 30 base + 4x5), COCO B40-C10 (V-coco); A-fg only after VERIFY (DECISION POINT). Backbones: BEATs iter3+ AS2M; ViT-B/16 IN-21k AugReg. 8x A6000. Stage-2 projection over 5 GPU-days triggers a DECISION POINT.

## Evaluation protocol
Spec §7.1 endpoints, §8 statistics: 3 seeds, paired comparisons, 2000-sample bootstrap grouped by source ID; tune on dev, test once.

## Risks / alternative explanations
Spec §9: separability may fail; label-free old value protects old false positives; policy targets are expensive; vision occlusion erases evidence; BEATs is familiar with FSD50K's ontology; calibration needs old data; router cost is linear in P.

## Key literature
See the spec §12 and the P5/Z6 positioning. The copy-on-write / versioned-representation novelty search is still owed (it does not block Stage 0–1).

## Decisions log
<!-- YYYY-MM-DD | decision | alternatives rejected | evidence (run_ids/spec) | implication -->
2026-12-10 | Adopt N9-A04 spec v2.3 (frozen) as the project spec, stored at docs/SPEC_N9-A04.md | N9-A02/A03 specs (superseded) | user handoff | All work follows the spec; §11 defaults still need confirmation before training
2026-12-10 | The spec's `results/` paths map to `experiments/<exp_id>/` (e.g. results/verify.md -> experiments/E00_setup/verify.md) | separate results/ dir | repo layout rule | ops agent permissions stay unchanged
2026-12-10 | FSD50K inputs fixed at 10 s (n=496): pad shorter clips with the padding mask; longer clips get a random 10 s crop in train and non-overlapping 10 s windows with max-pooled clip scores at eval. PROVISIONAL, needs user confirmation before E03 | variable-length n (breaks the P2 table and latency comparability) | E00 review round 1 (spec §4.1 "≈62×8 tokens per 10 s") | P2 table and latency are measured per 10 s input
2026-12-10 | BEATs: the T1 "input" is the output of the encoder layer_norm after pos_conv (backbone.py:119). pos_conv runs once per input on the original token layout; relative bias is gathered from original-index differences | treating BEATs as having no front end | E00 verify.md + review (bias reuse bitwise-equal at n=496) | E02 versioned pass starts after that point; F7 checks the bias gather
2026-12-10 | ViT versioned pass drops CLS; each phase register r_p takes its role (initialized from cls_token+pos_embed[0]). Registers get no positional term; in BEATs, pairs involving a register get relative bias 0. PROVISIONAL (spec silent) | CLS as an ordinary position (breaks F3 unless always forked); CLS fixed to version 1 (phase-p readers see the unadapted CLS) | spec §1.2, Z5, F3 | keeps F3 exact; confirm with user before E03
2026-12-10 | Adapter mode (§11 cumulative vs own) implemented behind a config flag in E02; not chosen yet | choosing before user confirms | §11 | E02 is not blocked by the freeze
2026-12-10 | DECISION POINTS resolved by Claude at the user's request: (a) COCO B40-C10 primary order = L3A VOC-first (scut-zx/L3A@1067bbd coco_loader.py:14-32); second class order (§8) = alphabetical (MULTI-LANE@5ee982c) | alphabetical as primary | E00 verify.md B40-C10 section | E01 vision unblocked; report which convention each cited baseline uses
2026-12-10 | (b) A-fg excluded (§11 rule: no licensed + strongly labelled + isolated-call source); fallback only if §9 backbone-familiarity risk materializes on A-gen | xeno-canto + curation; BirdCLEF (NC licence, clip-level labels) | E00 verify.md item 6 | audio = A-gen only
2026-12-10 | (c) Provisional choices confirmed: FSD50K fixed 10 s inputs (n=496); ViT drops CLS, registers take its role, registers carry no positional term / zero BEATs bias | — | entries above | no longer provisional
2026-12-10 | (d) §11 defaults frozen as proposed: adapter_mode=cumulative; vision backbone ViT-B/16 IN-21k AugReg (timm vit_base_patch16_224.augreg_in21k); margins delta_new=2 mAP, old-only tolerance 1 pt, selector minimum effect 0.01 Brier; latency cap p95 <= 1.3x frozen backbone at batch size 1; calibration off (CoW-F primary; on only for CoW-FC+cal) | own-adapter mode; DINOv2 ViT-B/14 | spec §11 | E03 may start once E02 passes review and E01 exists
2026-12-10 | (e) BEATs checkpoint = HF mirror lpepino/beats_ckpts@5b53b04 (sha256 d43cbfad…8d34); identity with the official OneDrive file unverified (needs a signed-in browser download) | blocking on the official file | E00 verify.md provenance section | note it in the paper's reproducibility section until verified
2026-12-10 | E02 equality fixtures pass/fail in float64 at the spec tolerances; fp32 reported alongside | fp32 only (ViT noise floor ~1e-6, i.e. at the tolerance) | E02 review round 1 | fixtures test the math, not rounding; spec tolerances unchanged
2026-12-11 | E01 gap-filling (spec §4.2–4.3 silent; decided by Claude at the user's delegation): audio stem = clip whose labels minus ancestors of c are exactly {c}; A-gen classes = top-50 eligible leaf classes by train stem count (≥30 train / 10 dev / 10 test stems), seed-0 random order into 30+4×5; backgrounds = FSD50K clips ≥10 s with labels disjoint from the stream classes, their ancestors and their descendants; splits = FSD50K dev-train/dev-val/eval and COCO train2017 hashed 90/10 / val2017; audio pairs by log-mel cosine on train stems, vision pairs by mask-touch co-occurrence; "stationary" = frame-RMS CV ≤ median over inc1 classes | external background corpora (licensing, domain shift); hand-picked classes (selection bias) | experiments/E01_compositions/spec.md | all fixed before any model score
2026-12-11 | FSD50K: keep the official dev train/val split. Source-recording (Freesound ID) disjointness holds (0 overlap), as do dev/eval uploaders (0); train/val share 926 uploaders (13,937 train / 2,379 val clips), which is reported as a limitation (it may make dev-based tuning optimistic; test is unaffected) | uploader-disjoint re-split (breaks comparability with FSD50K literature) | E01_compositions_20261211-0104_partA | spec §4.3 rule ("by source recording") satisfied
2026-12-11 | Vision pair quartiles: separable = score ≤ q25 (ties included; never-co-occurring pairs score 0) -> 90 separable / 81 overlapping. Audio unchanged (38/38) | strict < q25 (selects 0 pairs) | E01 part A pairs.json | composites are synthetic, so co-occurrence in real images is not required
2026-12-11 | E01 part A rebuilt before any model score (review R1): (a) hierarchy = AudioSet ontology pinned to a fixed commit, keeping only the parent->child edges that FSD50K's ground truth actually smears (at least 99% of the child's dev+eval clips carry the parent); edges FSD50K smears that the ontology lacks are added under the same 99% rule; the leaf count is checked against the FSD50K README (144) -> stems, eligibility and the seed-0 phase order are regenerated; (b) audio pair spectra use exactly the BEATs input representation (x2^15 scaling, kaldi fbank 128 mel, BEATs normalization constants), averaged over frames, then over the class's train stems; (c) the stem rule is literally "labels − ancestors(c) = {c}" | unpinned AudioSet master (contradicts FSD50K labels); [-1,1] log-mel (not what the model sees) | E01 part A review R1 | the A-gen stream and audio pairs change; vision unaffected; part B was stopped and restarts on the new artifacts
- 2026-12-11 — E02 R2 APPROVE-WITH-NOTES. BEATs fp64 residual (~1e-9) traced to the vendored GELU casting to fp32 (one fc1 activation at layer 6 rounds differently); benign (same deterministic function). Decision: fp64 fixture runs override GELU to be dtype-preserving on both paths (vendored file untouched); production unchanged. F10 register re-draw must match the init distribution (ViT 0.60 as run was inflated; ~0.10 matched).
- 2026-12-11 — E01 part A R2 APPROVE-WITH-NOTES. Leaf count 145 vs FSD50K README 144 (Fire, Wood: unsmeared edges; both ineligible) — recorded, no effect on the 50-class stream.
- 2026-12-11 — E01 part B: source reuse across families. The first full part B (E01_compositions_20261211-1115_partB) skipped ALL 76 audio pairs, Subway overhang and 32 vision pair-splits because it required >=40 (30) DISTINCT stems/donors per split. The spec does not require distinctness: eligibility needs only 10 dev/10 test stems, and §4.3 bootstrap "groups by both source roles", which presumes shared sources. Decision: families may reuse sources. Each family is a distinct (o-source, n-source) combination; sources are drawn by balanced round-robin over a seeded shuffle of the pool (usage counts differ by <=1); backgrounds likewise. "Pool too small" now means fewer distinct combinations than families, or an empty pool. Same rule for overhang (30 families) and vision donors/hosts. Report the distinct sources per role per pair (= effective bootstrap groups). Run 1115_partB superseded.
- 2026-12-11 — F8 latency (smoke preview, E02_fixtures_20261211-1157_smoke, GPU 6, 3 iters): frozen p95 BEATs 29.5 ms, ViT 16.1 ms; current versioned pass is 36-150x frozen. F8's bar is the exact count only, so E02 can pass, but the present implementation is a reference-style pass (cost even at F=0), not a deployable one. Decision: E02 closes on the CPU equality run; a packed single-pass inference implementation (all states in one sequence, block mask from the version map, per-token phase-indexed LoRA) becomes a required engineering item (E02b) before any frontier/latency claim (E04, H2, H3). Not needed for E03 (phase 1 + D0/D1). Expected after packing: ratio roughly tracking the state-count ratio (~1.1-1.3x at F<=32).
