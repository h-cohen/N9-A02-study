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
