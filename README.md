# N9-A04 · Copy-on-write token states (CoW)

**Theory-guided, exemplar-free continual learning on compositional inputs, in audio and vision.**

> **Status (2026-12-11): Stage 0–1, infrastructure and verification. No model has been trained and no result about the method exists yet.** Every number below is an infrastructure or data fact, traced to a `run_id` in `experiments/results.jsonl` or to a verification report.

---

## Executive summary

**The problem.** Continual learners that avoid replay protect old outputs either by isolation (a frozen backbone, isolated tails, side networks) or by local updates (support gates, routing, null-space projection). Either way, every input token has **one history**: one hidden state that all phases read. Compositional inputs break this. A sound clip superposes sources and an image holds several objects, so one patch can carry evidence an old phase relies on *and* content a new phase must adapt to. A single history forces a trade-off at that patch, and attention spreads it to the rest of the input.

**The idea.** **Copy-on-write token states.** Each patch carries a short *version chain* through a frozen pretrained transformer. When a new phase arrives, a learned, label-free, input-level policy picks one of three actions per patch:
- **reuse**: read the newest existing version, unadapted;
- **fork**: add a version for the new phase and keep the old ones;
- **claim**: replace the old versions.

Every phase reads exactly one version per position, the newest one at or before it.

**Why it should work (theory).**
- Forks never change what earlier phases compute: **exact retention, at any depth, attention included** (T1).
- Cost grows with the number of forks, not the number of phases (T2).
- Under separability the optimal allocation forks where min(new need, α · old value) is largest, and gating is the zero-fork special case (T3).
- There is a first-order bridge to null-space methods (T4), and a claim/fork asymmetry: claims need calibration, forks need none (T5).

The primary method, **CoW-F (fork-only)**, therefore retains old outputs exactly, with **no stored data and no calibration**.

**The question this project answers** (pre-registered run-sheet question):
> *At zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?*

**The planned evidence.**
1. Exactness fixtures that check the theory in code.
2. Two-phase tests of the theory: per-patch exhaustive enumeration, the separability test, selector vs. random at matched budget.
3. Multi-phase streams in **audio (FSD50K, BEATs)** and **vision (COCO B40-C10, ViT-B/16)**, comparing CoW-F against isolated tails and ladder side-tuning on the accuracy–latency frontier, plus an intermediate-history ablation that isolates the mechanism.

**Where we are.**
- Backbones verified and datasets on disk.
- The versioned forward pass is implemented, and its exactness fixtures pass a first round. A review found test gaps and one pooling-head bug, now being fixed.
- The class streams and controlled compositions are being built.

The next milestone is the phase-1 checkpoints and the training-free diagnostics (D0/D1), followed by a stop for review by the research lead.

---

## 1. Method in one page

Full definitions: [`docs/SPEC_N9-A04.md`](docs/SPEC_N9-A04.md) §1–3. It is frozen at v2.3; read amendments §Z, §P and §Q at its end first, because they override the earlier sections.

- **Setting.** A frozen backbone W0 with L blocks and n patch tokens. There are phases p = 1..P, each with its own class set, and the old labels are absent later. No data from earlier phases is stored.
- **Per-phase parameters.** A LoRA adapter Δ_p (rank 16, on attention and MLP), one register token r_p, per-class heads H_p (d→256→1 each) and a policy π_p.
- **Per-version model.** M_p = W0 + Σ_{s≤p} Δ_s, the cumulative form (frozen at §11).
- **Read rule.** Phase r reads position k at version ρ_r(k) = max{s ∈ V_k : s ≤ r}; if no such version exists, the position is invisible to r.
  - Every state (k, s) is computed with M_s. Its keys and values are computed once by the producing version and read unchanged by every reader.
  - Each phase attends to its own register only. No position is counted twice in a query, and every state keeps its original position index.
- **Special cases**, each checked by a fixture:
  - all-reuse is the frozen phase-1 model;
  - no forks is phase-causal owner routing (gating);
  - fork-everywhere is P independent passes;
  - the two-phase budgeted case is STT (N9-A03).
- **Policy.** A 2-layer MLP on pre-attention patch features predicts the new need n̂ and the old value v̂. CoW-F forks the top-F patches with positive predicted value and reuses the rest.
- **Variants.**
  - **CoW-F**: fork-only, exact and exemplar-free; the primary method.
  - **CoW-FC**: adds claims, with optional conformal calibration on a small old-only buffer, which makes it not exemplar-free.

### Theory (PROOF TASKs; each has a fixture)
| | Statement | Status |
|---|---|---|
| T1 | Exact snapshot retention for every past phase, through any depth and attention | provable; fixtures F1, F5, F6 |
| T2 | State count n + Σ forks − (versions removed by claims) + P; slope F per phase vs n for duplication | provable; fixture F8 |
| T3 | Optimal fork allocation under separability; gating = zero-fork case | provable given the assumption, which is tested in §6.2 |
| T4 | First-order fork gain over in-place null-space steps | secondary proposition |
| T5 | Claims are capped by distinguishability and need calibration; forks need none | elementary |

---

## 2. Experimental plan (gated)

| Stage | Experiment | Decides | Status |
|---|---|---|---|
| 0 | **E00_setup**: environment, backbones, VERIFY items, data | whether the read rule fits the backbones; token counts for the exposure table | **done** (review pass-with-notes) |
| 0 | **E01_compositions**: streams, splits, class pairs, controlled audio mixtures and image composites | fixes the data before any model score | part A rebuilding after review; part B pending |
| 1 | **E02_fixtures**: versioned forward pass, F0–F10 | gate: no training beyond phase 1 until all pass | round-1 fixes in progress |
| 1 | **E03_phase1_diag**: phase-1 checkpoints (2 variants × 3 seeds × 2 streams), D0 interference vs. evidence loss, D1 attention leakage, GPU-day projection | expectations for claims; compute go/no-go (stop if Stage 2 projects above 5 GPU-days) | planned → **stop for research lead** |
| 2 | **E04_stage2**: two-phase tests (enumeration, separability, selector vs. random, null-space bridge, leakage) | CoW-F advance (P1/Q2) and CoW-FC advance (§6.6), independently | planned → **stop for research lead** |
| 3 | **E05_stage3**: multi-phase streams; H7 intermediate-history ablation, then the CoW-F frontier (H3a/H3c), CoW-FC (H3b), baselines, second class order | the paper's main results | only on instruction |

**Pre-registered central claim** (spec P6, restated in Q1): at fixed p95 latency and zero backward drift, CoW-F acquires new classes better than the strongest exact baseline (**H3a**). In addition, part of that advantage disappears when intermediate reads are replaced by base-only reads at the same operating point (**H7-front**), and this holds in both audio and vision. The architecture value (CoW-F with random forks), the selector value (selector vs. random) and the practical value are reported as separate results (Q3).

**Statistics** (§8): 3 seeds; paired comparisons; 2,000-sample bootstrap grouped by source recording or image ID; budgets, α and margins chosen on dev; test evaluated **once**.

---

## 3. Data, backbones and fixed choices

| | Audio (A-gen) | Vision (V-coco) |
|---|---|---|
| Dataset | FSD50K (Zenodo 4060432; MD5 verified; dev 40,966 / eval 10,231 clips; 200 classes) | COCO 2017 (118,287 train / 5,000 val, verified) |
| Stream | 30 base classes + 4 × 5, the top-50 eligible leaf classes, seed-0 order (being regenerated, see the decisions log) | B40-C10, L3A VOC-first order (`scut-zx/L3A@1067bbd`); alphabetical (MULTI-LANE) as the second order |
| Splits | FSD50K dev-train / dev-val / eval (recording-disjoint; train/val share 926 uploaders, a stated limitation) | train2017 split 90/10 by sha1 of the image ID (106,248 / 12,039); val2017 is test |
| Backbone | BEATs iter3+ AS2M (HF mirror `lpepino/beats_ckpts@5b53b04`, sha256 `d43cbfad…8d34`; identity with the official file not yet verified) | ViT-B/16 ImageNet-21k AugReg (timm `vit_base_patch16_224.augreg_in21k`) |
| Tokens | n = 496 per 10 s input; inputs fixed at 10 s | n = 196 at 224; CLS dropped, registers take its role |

**Verified backbone facts** (`experiments/E00_setup/verify.md`, two review rounds):
- **BEATs front end.** BEATs has a cross-token convolutional positional front end (`pos_conv`, kernel 128) before the first attention. The T1 "input" is therefore defined as the encoder layer-norm output after it, and that front end runs once per input in the original token order.
- **BEATs relative bias.** BEATs' gated relative-position bias is indexed by position differences. Gathered from original indices, it reproduces the model's bias bitwise, so the read rule reuses it unchanged.

**Frozen §11 defaults.**
- Cumulative adapters.
- Margins: 2 mAP points for new classes, 1 point for old-only inputs, 0.01 Brier for the selector.
- Latency cap: p95 ≤ 1.3× the frozen backbone at batch size 1.
- Calibration off.
- The fine-grained audio stream (A-fg) is excluded: no licensed, strongly labelled source with isolated calls.

All decisions, with alternatives and evidence, are in [`RESEARCH.md`](RESEARCH.md) (decisions log).

---

## 4. Current evidence (infrastructure only)

| run_id | What it shows |
|---|---|
| `E00_setup_20261210-2122_download_*`, `E00_setup_20261210-2350_extract_fsd50k` | Data downloaded and checksummed; FSD50K counts as published |
| `E02_fixtures_20261210-2338_full` | First full fixture run: F0–F9 within tolerance on both backbones; F5 old logits bitwise identical in 10/10 re-randomizations of later phases; F8 state count exact. **Superseded**: review round 1 found a pooling-head read-set bug (register heads unaffected), an F6 that did not build a separate snapshot model, and F8 latency unimplemented. A fixed run in float64 is in progress |
| `E01_compositions_20261211-0104_partA` | First stream/pair build. **Superseded** for audio (hierarchy and log-mel scaling corrected); the vision order, split and pairs were confirmed by review |

The review also found that deliberately injecting read-rule or K/V-rule violations moves the F1/F3 fixtures by at least 3.8e-3, so the fixtures detect such violations.

---

## 5. Repository

```
docs/SPEC_N9-A04.md          frozen project spec (v2.3); the source of truth
README.md                    this file
STATE.md                     current phase, next action, blockers (resume point)
RESEARCH.md                  framing + append-only decisions log
EXPERIMENTS.md               experiment registry (status, run_ids, key result)
PAPER.md                     claims-to-evidence ledger (paper phase)
experiments/<exp_id>/        spec.md, entrypoints, small artifacts; runs/ gitignored
experiments/results.jsonl    run ledger, one JSON line per run
src/cow/                     backbones (vendored BEATs, MIT), version maps, versioned pass,
                             independent references, fixtures; src/cow/data/ streams and compositions
tests/                       backbone, versioned-pass, fixture and data tests
scripts/                     delegation helper, dataset downloads
```

Large artifacts live outside the repo under `$N9_ROOT` (datasets, checkpoints, caches); see `AGENTS.md`.

### Reproduce
```bash
uv sync
cp .env.example .env   # set HF_TOKEN, HF_HOME and the N9_* paths (see AGENTS.md); never commit .env
bash scripts/download_fsd50k.sh && bash scripts/download_coco.sh
uv run --env-file .env pytest -q
uv run --env-file .env python experiments/E02_fixtures/run.py --smoke --fixtures all
uv run --env-file .env python experiments/E01_compositions/build.py --part A
```

### Working method
Claude acts as PI/orchestrator (framing, decisions, interpretation). Cheaper OpenCode workers implement (`implement`), review independently (`review`) and run jobs (`ops`); see `CLAUDE.md` and `AGENTS.md`. Every experiment passes spec → implement → independent review (max 2 rounds) → run → interpret. Every number traces to a `run_id`.

## 6. Known risks (spec §9)
- Separability may fail, in which case T3 is a heuristic.
- The label-free old value can protect old-model false positives.
- Policy targets are expensive.
- Occlusion erases visual evidence that forks cannot recover.
- BEATs was pretrained on AudioSet, which shares FSD50K's ontology.
- Calibration needs old data.
- Router cost is linear in P.

The FSD50K train/val uploader overlap may make dev-based tuning slightly optimistic; the test set is unaffected.

## 7. Positioning
CoW builds on LSL-style support-local updates, which give a single history. It relates to null-space and orthogonal-subspace continual learning (GPM, O-LoRA), isolated tails and side networks, and per-layer reuse-or-add adapter choices. The lead contribution: *a later phase can read different historical versions at different positions of the same input, while every earlier head keeps its original read path exactly.* Priority for this combination is **not yet established**: a targeted copy-on-write / versioned-representation novelty search is still owed (spec P5/Z6).
