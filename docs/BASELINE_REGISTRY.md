# BASELINE_REGISTRY — required baselines for N9-A02 (v2.5 §8)

Status: working registry (2026-12-19). Doc only; no implementation or result changes.
Governing text: `docs/SPEC_N9-A02_v2.5.md` §5–§8, `docs/SPEC_N9-A02_v2.4.md` §R3-B/D
and `docs/SPEC_N9-A02_v2.3.md` §3.2, §7.1–§7.3, Z1–Z6.

## Source access and conventions

- **Primary sources read on 2026-12-19** (arXiv abstract/HTML method sections):
  Sandler et al. CVPR 2022 (arXiv:2203.15243v2); Sung et al. NeurIPS 2022
  (arXiv:2206.06522v2); Zhang et al. CVPR 2025 / ICML 2025, L3A
  (arXiv:2506.00816v1); Luo et al. 2026, ALMA (arXiv:2609.29777v1, preprint);
  McDonnell et al. NeurIPS 2023, RanPAC (arXiv:2307.02251v3); Saha et al.
  ICLR 2021, GPM (arXiv:2103.09762v1); Rolnick et al. NeurIPS 2019, ER
  (arXiv:1811.11682v2); Zhang et al. ECCV 2020, Side-Tuning (arXiv:1912.13503v4).
  No required paper was inaccessible. L3A's v1 arXiv metadata says ICML 2025;
  the official repo title says ICML 2025. ALMA is a 2026 arXiv preprint.
- **Spec-defined baselines:** B0–B8, IT-d, LST-w (our continual instantiation),
  Replay (500-input ER) and Joint are defined by the frozen spec, not by a single
  paper. Where a published lineage exists it is named; no paper is invented for
  them.
- **Exact-retention eligibility** is YES only when past-phase outputs are
  preserved *by construction* (frozen earlier readers/weights/read rule) or
  *demonstrated* on the stated check set. Empirical "almost unchanged" or
  low logit drift is **NO**.
- **Access regime:** "old data" means storing or re-presenting old-phase inputs
  (raw or replay buffer); "old labels" means old-phase ground-truth labels in
  later-phase training or validation decisions. Pseudo-labels produced by an old
  model from current inputs are old-model predictions, not old labels, but are
  flagged. Sufficient statistics that retain information derived from old data
  or labels (e.g. Gram/autocorrelation matrices, class-prototype sums) are
  flagged; they are not raw replays but are not exemplar-free in the strict
  raw-data sense. This follows `experiments/S1_stat_audit/data_access.md`.
- **Tuning allowance:** v2.3 §7.2 fixes **8 configurations per method**, using
  the same random-search procedure. The G2 pilot currently uses fixed default
  configurations per arm (no 8-config search yet); therefore no result is a
  tuned competitive comparison.
- **Costs:** G2 cost numbers below are Stage A projections from
  `experiments/G2_headroom/cost_projection.md` (vision 15 epochs, audio 20
  epochs), not full-run GPU-h; measured B7 target costs are from
  `experiments/G2_headroom/b7_targets_measured.json` / `results.jsonl`.
  Deployment cost is reported structurally (additional live states, parameters,
  FLOPs, routing) and must be measured independently (state count != FLOPs !=
  memory != latency; v2.5 §5).
- **Placement rule:** approximate-retention methods are listed only in §3 and
  are **never** on the exact-retention frontier (§2).

## 1. Quick status summary

| ID | Baseline / category | Exact retention | Old data | Old labels | In this repo / G2 |
|---|---|---:|---:|---:|---|
| B0 | Frozen features + head (frozen pooled probe) | YES | NO | NO | implemented; G2 vision done |
| FZ | Frozen backbone + per-phase heads | YES | NO | NO | B0 is its single-phase instantiation; not separately run |
| B1 | Register-only (frozen projections) | YES | NO | NO | implemented; G2 vision done |
| B2 | Register + LoRA, zero forks (CoW-F F=0) | YES | NO | NO | implemented; G2 vision done |
| B3 | Protected task-specific learnable memory tokens (Sandler et al.) | YES (masked) | NO | NO | implemented; G2 vision+audio done; retention verified at fp32 noise floor (`experiments/G2_headroom/history_noncoh_diagnosis.json`) |
| B4 | Appended input-conditioned patch copies | YES | NO | NO | implemented; G2 vision+audio done; retention verified at fp32 noise floor (`experiments/G2_headroom/history_noncoh_diagnosis.json`) |
| B5 | Independent sparse private adaptation | YES | NO | NO | equivalence path only; not retrained |
| B6 | Random allocation under CoW (SA-k placement) | YES | NO | NO | implemented; G2 vision B6 sched + fixed F16 done |
| B7 | Learned allocation under CoW | YES | NO | NO | implemented + smoke + targets measured; full run pending |
| B8 | Full independent phase-specific adaptation | YES (old model preserved) | NO | NO | implemented; G2 vision done |
| IT-d | Isolated tails, depth d ∈ {2,4,8,all} | YES | NO | NO | **not implemented** |
| LST-w | Ladder side-tuning, width d/8,d/4,d/2 | YES | NO | NO | **not implemented** |
| RanPAC | Frozen backbone + analytic class-prototype head | NO | NO (stats) | YES (stats) | **not implemented** |
| L3A | Multi-label analytic CL (ICML 2025) | NO | NO (R matrix) | NO (pseudo-labels) | **not implemented** |
| ALMA | Multi-label audio analytic CL (2026) | NO | NO (A/C stats) | NO (pseudo-labels) | **not implemented** |
| B-NS | GPM-style null-space single-history adapter | NO | NO (bases) | NO | **not implemented** (spec §6.4/§7.2) |
| Replay | ER, 500-input buffer (reference) | NO | YES | YES | **not implemented** |
| Joint | Offline joint training, all labels (upper bound) | NO | YES | YES | **not implemented** |

§2 gives the exact-retention frontier. §3 lists approximate-retention
competitors (not frontier-eligible). §4 lists replay and joint references
separately. §5 records G2 coverage and gaps.

## 2. Exact-retention frontier (YES by construction or demonstrated)

For every YES row below, retention must still be verified on the full-run
checkpoint (Stage A smoke checks passed; Stage B full-run checks are recorded by
the ops queue). "Exact" means past-phase logits/predictions are unchanged on
every input; it does not mean new classes have zero error.

### B0 — Frozen features + head (frozen pooled probe)
- **Publication/source:** Spec-defined G2 arm (v2.5 §5; v2.3 §7.2 head-only/FZ
  head bar). No single paper; head-only/frozen-feature transfer baseline is
  standard (cf. Sandler et al. 2022 head-only baseline).
- **Official implementation:** Ours: `src/cow/arms/phase2_model.py`
  (`phase1_pooled_features`), `src/cow/train/phase2.py` (mode `pooled`); commit
  6bed7e6 plus current working tree.
- **Differences from our implementation:** G2 uses mean-pooled final phase-1
  patch states (with r1 attention) and a per-class 2-layer MLP head (d→256→1,
  GELU); the general FZ/B0 baseline may use a linear probe or per-phase head.
  No backbone or register adaptation.
- **Old data / old labels:** NO / NO (phase-2 train current labels only).
- **Exact retention:** **YES** by construction: phase-1 model and parameters
  are frozen; phase-2 head reads frozen features; old phase-1 head/features are
  untouched.
- **Adaptation capacity:** trainable phase-2 head only (per-class 2-layer MLP);
  feature extraction frozen. State count adds no per-layer live states.
- **Tuning allowance:** 8 configurations, same random search (v2.3 §7.2); G2
  uses fixed default.
- **Training cost:** G2 Stage A projection: 0.035 GPU-h vision (15 epochs),
  0.024 GPU-h audio (20 epochs), plus one frozen-feature pass (96.0 s vision /
  81.7 s audio measured once). Head-only epochs are tiny.
- **Deployment cost:** frozen backbone pass + head; no extra token states,
  registers or routing; latency ≈ frozen backbone + head. Measured functional
  forward fields are emitted per run; deployment latency awaits G1b path.
- **Status:** implemented in `src/cow/arms` and `src/cow/train`; G2 vision run
  `G2_headroom_20261219-0752_stageB_q1_01b_visionB0_cpu_s0` ok; audio G2
  B0 retry in progress at time of writing.

### FZ — Frozen backbone + per-phase heads
- **Publication/source:** Spec-defined bar (v2.3 §7.2 "FZ: frozen backbone +
  per-phase heads"; v2.4 §R3-B analytic-head reference). No single paper.
- **Official implementation:** No separate FZ module; B0/B1 are the G2
  single-increment instantiations. A per-phase-head version follows the same
  frozen phase-1 backbone.
- **Differences from our implementation:** Spec FZ keeps frozen backbone
  features and adds a head per phase; in G2 phase 2 this reduces to B0 (pooled
  head) or B1 (register + head). Old heads must be frozen and kept separate for
  exactness.
- **Old data / old labels:** NO / NO.
- **Exact retention:** **YES** by construction if old heads use the unchanged
  frozen backbone/features and are not updated; if old heads are jointly
  refit (e.g. RanPAC update), eligibility becomes NO (see §3).
- **Adaptation capacity:** per-phase trainable head only; frozen backbone.
- **Tuning allowance:** 8 configurations, same random search.
- **Training cost:** same order as B0 (feature pass + head training).
- **Deployment cost:** frozen backbone + stored per-phase heads (size grows
  linearly in number of heads/classes); no per-token state growth.
- **Status:** B0/B1 implement this category for one phase; no separate FZ run.

### B1 — Register-only (frozen projections)
- **Publication/source:** Spec-defined G2 arm (v2.5 §5; v2.3 §7.2
  register-only model). Related concept: Sandler et al. 2022 class-token
  fine-tuning/head-only, but our register-only variant freezes patch projections
  and old model.
- **Official implementation:** Ours: `src/cow/arms/phase2_model.py`
  (`phase2_forward`, mode `zero`), `phase2.py`, registry `B1`.
- **Differences from our implementation:** one learned phase-2 register r2
  (initialised like a ViT register, no positional term; BEATs relative bias 0)
  is the only readout query; phase-2 reader attends base patch K/V (producer
  rule) plus its own register; no LoRA, no memory, no forks. Unlike Sandler
  class-token fine-tuning, old queries/features are not modified and old
  phase-1 register/head are preserved.
- **Old data / old labels:** NO / NO.
- **Exact retention:** **YES** by construction: base patch states are produced
  with M1; r2 is read only by phase-2 head; phase-1 model/register/head are
  frozen.
- **Adaptation capacity:** trainable phase-2 register (d params) + phase-2 head
  (per-class 2-layer MLP); no projection adaptation. Adds one register live
  state per layer.
- **Tuning allowance:** 8 configurations, same random search; G2 fixed default.
- **Training cost:** G2 Stage A projection: 0.378 GPU-h vision, 0.497 GPU-h
  audio (frozen projector forward + register/head training).
- **Deployment cost:** frozen backbone pass + one extra register token per
  layer; +1 live state/layer; extra attention key/query for r2; no extra patch
  states. Latency/FLOPs measured per arm; deployment path deferred.
- **Status:** implemented; G2 vision run
  `G2_headroom_20261219-0821_stageB_q1_02_visionB1_s0` ok; audio G2 B1 running
  at time of writing.

### B2 — Register + LoRA, zero forks (CoW-F F=0)
- **Publication/source:** Spec-defined G2 critical strong zero-fork control
  (v2.5 §5; CoW-F at F=0; v2.3 §1–§3).
- **Official implementation:** Ours: `src/cow/arms/phase2_model.py`
  (`phase2_forward`, mode `zero`, `use_lora=True`), `phase2.py`; legacy
  versioned/packed paths in `src/cow/versioned.py`, `src/cow/packed.py`.
- **Differences from our implementation:** phase-2 adds rank-16 LoRA Δ2 on the
  same projection-key placement as phase 1 (q,k,v,out,fc1,fc2), register r2 and
  head H2; cumulative reader weight M2 = W0+Δ1+Δ2 is used only for phase-2
  queries; base patch K/V are computed once with M1 (producer rule); zero
  forks means every position has one version. Old queries read M1 and r1 only.
- **Old data / old labels:** NO / NO.
- **Exact retention:** **YES** by construction (CoW read rule at F=0; phase-1
  model/head/register frozen). Retention checks include B2.
- **Adaptation capacity:** register r2 + rank-16 LoRA Δ2 + head H2; no private
  patch states; no memory; one additional live state per layer (register).
- **Tuning allowance:** 8 configurations, same random search; G2 fixed default.
- **Training cost:** G2 Stage A projection: 0.444 GPU-h vision, 0.499 GPU-h
  audio.
- **Deployment cost:** frozen base pass + one register state + low-rank Δ2
  projections; no fork keys; shared projection implementation (G1b) can avoid
  dense weight copies; measured lazily per G2 fields.
- **Status:** implemented; G2 vision run
  `G2_headroom_20261219-0845_stageB_q1_03_visionB2_s0` ok; audio G2 B2 pending.

### B3 — Protected task-specific learnable memory tokens (Sandler et al., CVPR 2022)
- **Publication/source:** Sandler, Zhmoginov, Vladymyrov, Jackson,
  "Fine-tuning Image Transformers using Learnable Memory", CVPR 2022,
  arXiv:2203.15243v2. Read abstract and §2/§2.2/Table 1: m learnable embedding
  vectors appended at the input of each transformer layer, memory tokens do not
  attend and are not propagated, and attention masking prevents old inputs/class
  tokens from attending to new memory tokens (old outputs preserved by
  construction; new task tokens may attend to old ones).
- **Official implementation:** No official code link in the paper/arXiv page
  (none found); we implement our own faithful masked-extension variant.
- **Differences from our implementation:** B3 has m=16 memory tokens per layer
  (matched-capacity: extra live states per layer = 1 register + m = 17 = B6 at
  F=16; paper typically uses 5–10, up to 20; B3 adds +6.72% vision / +12.21%
  audio trainable params over B6, accepted ≤15% in Stage B decisions). B3 also
  adds phase-2 rank-16 LoRA Δ2 and phase-2 register r2; phase-2 register (not
  patch queries) attends base K/V + r2 + memory K/V at each layer; memory tokens
  are shared as K/V for all phase-2 queries (register query only here), are not
  propagated, and old queries never see them. Sandler also fine-tunes a
  task-specific class token and head under full patch attention; our registers
  replace CLS and old model is frozen.
- **Old data / old labels:** NO / NO (memory tokens are learned parameters, not
  stored old inputs; no old labels). Current-phase training only.
- **Exact retention:** **YES** for the attention-masked extension, by
  construction: old phase-1 model and old queries cannot read memory tokens or
  r2. Full-run G2 vision+audio retention verified at the fp32 noise floor
  (`experiments/G2_headroom/history_noncoh_diagnosis.json`: prediction agreement
  1.0, noise-floor equality 1.0, residual drift is fp32 op-order noise).
  **NO** for the paper's full-attention memory variant (old hidden states
  change); do not use that variant on the exact frontier.
- **Adaptation capacity:** r2 + LoRA Δ2 + m=16 memory tokens/layer + head H2;
  extra live states/layer = 17 (register+memory), matched to B6 F=16; memory
  parameters 12×16×d = 147,456 (vision ViT-B/16; same d for our backbones per
  run record).
- **Tuning allowance:** 8 configurations, same random search; matched-capacity
  protocol fixes m so extra states match F; G2 fixed default m=16.
- **Training cost:** G2 Stage A projection: 0.491 GPU-h vision, 0.506 GPU-h
  audio.
- **Deployment cost:** frozen backbone/base states + phase-2 register + m
  memory K/V slots per layer (attention keys n+1+m for phase-2); old readers
  unchanged. Storage/FLOPs grow with m per layer; measured per G2 fields.
- **Status:** implemented in `src/cow/arms/phase2_model.py` (mode `memory`),
  `phase2.py`; G2 vision run
  `G2_headroom_20261219-0936_stageB_q1_05_visionB3_s0` ok; audio G2 B3 run
  `G2_headroom_20261219-1142_stageB_q1_10_audioB3_s0` ok; retention verified at
  the fp32 noise floor (`experiments/G2_headroom/history_noncoh_diagnosis.json`).

### B4 — Appended input-conditioned patch copies
- **Publication/source:** Spec-defined G2 arm (v2.5 §5; v2.3 Z2/P1 appended
  patches with same embeddings/projections). Closest published component is
  Sandler memory tokens, but B4 copies are input-conditioned patch states at
  selected positions, not dataset-level learnable tokens.
- **Official implementation:** Ours: `src/cow/arms/phase2_model.py`
  (`phase2_forward`, mode `append`), `phase2.py`, registry `B4`.
- **Differences from our implementation:** same phase-2 r2/LoRA/head and same
  mask positions as B6; selected private states are **appended** to base keys
  and values rather than replacing the base key at that position. Phase-2
  reader sees base K/V (all n positions) + F private K/V + r2; old readers read
  base only. This directly tests the one-version-per-position CoW rule.
- **Old data / old labels:** NO / NO.
- **Exact retention:** **YES** by construction: old queries/heads read only base
  producer states; new private keys are visible only to the phase-2 reader.
  Full-run G2 vision+audio retention verified at the fp32 noise floor
  (`experiments/G2_headroom/history_noncoh_diagnosis.json`: prediction agreement
  1.0, noise-floor equality 1.0; perturbing private parameters leaves old-reader
  logits bitwise identical, residual drift is fp32 op-order noise).
- **Adaptation capacity:** r2 + LoRA Δ2 + F private appended patch states +
  head; F same as B6 (F=8,16 vision; 32 mechanism point audio); trainable
  capacity matched to B6 (same private-state parameterisation).
- **Tuning allowance:** 8 configurations, same random search; G2 fixed default.
- **Training cost:** G2 Stage A projection: 0.681 GPU-h vision, 0.532 GPU-h
  audio (more attention keys than CoW replacement).
- **Deployment cost:** base n states + F private states + register; phase-2
  attention K/V length n+F+1 (duplicate position keys), so FLOPs/storage exceed
  the replacement rule at the same F; old readers unchanged.
- **Status:** implemented; full G2 vision/audio B4 runs complete
  (`G2_headroom_20261219-1152_stageB_q2_04_visionB4_fixedF16_s0`,
  `G2_headroom_20261219-1443_stageB_r2_g0_03_audioB4_s0`); retention verified at
  the fp32 noise floor (`experiments/G2_headroom/history_noncoh_diagnosis.json`).

### B5 — Independent sparse private adaptation
- **Publication/source:** Spec-defined G2 arm (v2.5 §5; independent packed /
  versioned path; at phase 2 identical to fixed-latest CoW-F/B6; distinction
  appears at phase 3+).
- **Official implementation:** Ours: `src/cow/arms/phase2_model.py`
  (`b5_forward`, `build_p2_cow_params`), using `src/cow/versioned.py` and
  `src/cow/packed.py`; `phase2.py` registry aliases B5 to B6 and never retrains.
- **Differences from our implementation:** B5 is the independent sparse
  replacement representation (per-phase private state replacing the reader's
  key at a fork position, base/old states preserved), implemented via the
  general P=2 CoW params and packed/versioned forwards. At phase 2 its
  mathematical map coincides with fixed-latest CoW-F/B6; it is verified
  numerically (`b5_forward` vs B6, fp64/fp32 tolerance) and not trained twice.
- **Old data / old labels:** NO / NO.
- **Exact retention:** **YES** by construction: producer-rule K/V and read rule
  keep old readers on base states; verified equivalence and retention checks
  include B5.
- **Adaptation capacity:** same as B6 at phase 2: r2 + LoRA Δ2 + F private
  patch states + head. At phase 3+, independent sparse replacement differs
  structurally from the chronological latest-read CoW rule and must be
  re-evaluated under the same F/state accounting.
- **Tuning allowance:** 8 configurations, same random search; not separately
  tuned because phase-2 map is identical to B6.
- **Training cost:** no separate training at phase 2 (equivalence check only;
  smoke/equivalence cost negligible); for phase 3+ would match B6-class
  training.
- **Deployment cost:** packed/versioned path with P=2 cumulative weights;
  at phase 2 identical state/latency characteristics to fixed-latest CoW-F;
  G1b shared-projection/packed optimisations apply. Reported independently.
- **Status:** equivalence path implemented and tested (`tests/test_phase2.py`,
  smoke equivalence max diff 1.19e-6 vision / 1.04e-7 audio in Stage A record);
  not trained; inclusion in G2 table as B6 alias.

### B6 — Random allocation under CoW (CoW-F random / SA-k placement)
- **Publication/source:** Spec-defined G2 arm (v2.5 §5; CoW-F random
  allocation F=8,16; v2.3 §7.2 SA-k random selection at matched forks;
  v2.3 Z2 exact-baseline list).
- **Official implementation:** Ours: `src/cow/arms/masks.py`
  (`stable_mask`/`stable_budget`/`random_action_mask`), `phase2_model.py`
  (`phase2_forward`, mode `cow`), `phase2.py`, registry `B6`; legacy packed /
  versioned CoW paths.
- **Differences from our implementation:** random masks are process-stable
  via blake2b of `(seed, tag, item_key)` (never Python `hash()`), paired across
  B4/B6/B7 and inputs; training samples F from `{0,1,2,4,8,16}` vision and
  `{0,1,2,4,8,16,32}` audio over a 40% warm-up / 60% main schedule; fixed-F=16/8
  evaluation/selection runs are also run for matched-state comparisons. CoW-F
  latest-read rule replaces the phase-2 reader's key at forked positions with
  the private key; old readers read base producer states.
- **Old data / old labels:** NO / NO.
- **Exact retention:** **YES** by construction (fork-only, no claims; old
  readers read producer versions <= their phase). Measured in Stage A packed /
  versioned retention checks; full-run check required.
- **Adaptation capacity:** r2 + LoRA Δ2 + F private patch states (F=8,16 vision,
  8,16,32 audio mechanism) + head; extra live states/layer = 1 + F; trainable
  capacity matched to B3/B4 at stated tolerance.
- **Tuning allowance:** 8 configurations, same random search; G2 fixed default.
- **Training cost:** G2 Stage A projection: 0.745 GPU-h vision (random
  schedule), 1.229 GPU-h vision fixed F=16, 0.555 GPU-h audio random, 0.611
  audio fixed F=16; fixed-F8 planned. Actual full-run times recorded in
  `results.jsonl` / `stageB_runs.md`.
- **Deployment cost:** base n states + F private states + register; phase-2
  attention gathers one K/V per position (no duplicate keys); old readers read
  base; storage/FLOPs depend on realised F, not nominal budget (v2.3 T2). G1b
  latency cap results: see `experiments/G1b_optimization/report.md` (vision
  F>0 still above cap on graph-captured frozen reference; report honestly).
- **Status:** implemented; G2 vision
  `G2_headroom_20261219-0839_stageB_q2_01b_visionB6_sched_s0` ok and
  `G2_headroom_20261219-0924_stageB_q2_02_visionB6_fixedF16_s0` ok; fixed-F8
  vision and audio G2 runs pending/queued.

### B7 — Learned allocation under CoW (CoW-F policy)
- **Publication/source:** Spec-defined G2 arm (v2.3 §3.1/§3.2 policy; v2.4 §R2
  fork-only new-loss-improvement targets; v2.5 §5). No separate publication; it
  is our method's learned allocator.
- **Official implementation:** Ours: `src/cow/arms/policy.py` (2-layer MLP
  hidden 128 on pre-branch features: patch embedding + 3×3 neighbourhood mean;
  exact/proxy targets; policy fit), `phase2.py`, registry `B7`; `phase2_model.py`
  CoW path.
- **Differences from our implementation:** phase-2 warm-up epochs use random
  action masks (policy not yet fitted); after warm-up, policy targets are
  generated on 20% traceable subset: exact single-patch `loss(reuse)-loss(fork)`
  on 16 inputs × 32 patches via CoW path, first-order proxy elsewhere using
  `full_adapt_forward` (B8 path) while exact uses CoW path (flagged; measured
  exact–proxy correlation 0.115 vision / 0.080 audio, no tuning). Policy scores
  decoded with stored mean/std; top-budget positive-score selection (never fills
  with non-positive predicted values); no claims, no O-fit, no old-label
  feedback; policy parameters excluded from matched-capacity comparison.
- **Old data / old labels:** NO / NO; current-phase labels/loss only.
- **Exact retention:** **YES** by construction: policy only chooses fork
  positions under CoW-F; no claim action; old readers preserved.
- **Adaptation capacity:** B6 capacity at realised F + 2-layer policy MLP
  (reported separately as `policy_params`/`trainable_params_without_policy`);
  additional policy state per input only at training/routing.
- **Tuning allowance:** 8 configurations, same random search; G2 fixed default
  (policy hidden 128, lr 1e-3, 10 policy epochs, 20% targets, exact 16×32).
- **Training cost:** G2 Stage A projection: 1.065 GPU-h vision, 0.560 GPU-h
  audio including measured planned target generation (42.5 s vision ≈ 0.0118
  GPU-h; 18.0 s audio ≈ 0.0050 GPU-h measured on real subsets). Routing cost
  measured 8.9 ms/batch vision, 11.8 ms/batch audio (batch 32, main-phase
  epochs).
- **Deployment cost:** B6 deployment cost at realised F plus policy MLP
  forward over n pre-branch features and top-k routing per input; policy
  cost charged and measured separately; policy can change forks per input, so
  realised F/state/latency must be measured (not nominal budget).
- **Status:** implemented and all-arm smoke passed; B7 target generation
  measured and recorded (`..._b7targets_vision`, `..._b7targets_audio`); full
  G2 vision/audio B7 runs pending/queued. Full-run retention check required.

### B8 — Full independent phase-specific adaptation
- **Publication/source:** Spec-defined G2 arm (v2.5 §5; v2.3 Z2/P1 full private
  adaptation; practical extension reference, **not an upper bound**).
- **Official implementation:** Ours: `src/cow/arms/phase2_model.py`
  (`full_adapt_forward`, `phase2_full_logits`), `phase2.py` registry `B8`;
  cumulative P=2 `plain_forward`.
- **Differences from our implementation:** phase-2 adapts all n patch states
  privately with cumulative M2 = W0+Δ1+Δ2, r2, head H2 in a single pass over
  n+1 states (no base+extra double counting; `additional_live_states_per_layer`
  recorded as 0 under that single-pass convention, total states n+1); phase-1
  model (M1, r1, H1) is preserved separately for old-phase outputs. This is a
  practical adaptation reference, not a theoretical upper bound and not a
  fixed-state sparse method.
- **Old data / old labels:** NO / NO.
- **Exact retention:** **YES** for past-phase outputs by construction when the
  frozen phase-1 model is preserved and old queries read M1; included in G2
  retention checks (Stage A packed/versioned checks passed; full-run check
  required). It is exact only by keeping/storing the old model path; it cannot
  be merged into one phase-2 pass for old heads without invalidating retention.
- **Adaptation capacity:** all patch states + register r2 + LoRA Δ2 + head H2;
  largest adaptation capacity among G2 non-forked arms; deployment must store
  phase-1 and phase-2 parameter sets (or recover phase-1 path).
- **Tuning allowance:** 8 configurations, same random search; G2 fixed default.
- **Training cost:** G2 Stage A projection: 0.394 GPU-h vision, 0.307 GPU-h
  audio (single full private pass; no fork sparsity).
- **Deployment cost:** single phase-2 forward over n+1 states for new classes +
  stored/preserved phase-1 model forward for old classes; no extra per-fork
  keys but full parameter storage for both phase paths; state/FLOP counters use
  single-pass convention. Not an upper bound; report as reference.
- **Status:** implemented; G2 vision run
  `G2_headroom_20261219-0911_stageB_q1_04_visionB8_s0` ok; audio G2 B8 pending.

### IT-d — Isolated tails at multiple depths (depth-budget isolation)
- **Publication/source:** Spec-defined baseline IT-d (v2.3 §7.2, §P1/P6:
  "Isolated tail, depth d ∈ {2,4,8,all}, one per phase"). No single paper
  defines IT-d; closest lineage is task-specific isolated tail/side modules:
  Side-Tuning (Zhang et al., ECCV 2020, arXiv:1912.13503, frozen backbone plus
  additive side network) and Progressive Neural Networks-style column
  isolation. Spec itself is the authoritative definition here.
- **Official implementation:** No repo implementation; no official code for
  the spec-defined IT-d. Side-Tuning code exists at
  `github.com/sidetuning/sidetuning` (not vendored). We implement IT-d from
  spec, not from a paper baseline.
- **Differences from our implementation:** Not implemented in this repo. A
  faithful port: keep the phase-1 backbone (and all earlier tails) frozen; for
  each phase add an isolated tail of the last d transformer blocks (d=2,4,8,all)
  with per-phase head; phase-p input runs shared frozen backbone prefix, then
  phase-p tail; old tails/heads are never read or updated by later phases.
  Differences from published Side-Tuning: isolation is by depth/terminal
  blocks per phase rather than additive full-depth side network; no distillation
  or pruning initialisation; no side-network fusion into backbone.
- **Old data / old labels:** NO / NO (phase-2 train current labels only).
- **Exact retention:** **YES** by construction if each phase has its own frozen
  tail after the shared frozen prefix and old tails/heads are preserved;
  retention check must be run on the port. (If a shared tail is updated in
  place, old outputs change and eligibility becomes NO.)
- **Adaptation capacity:** d transformer blocks per new phase (parameters,
  FLOPs and live activations grow with d and with number of phases); tail
  depth d ∈ {2,4,8,all}. Tune d within the 8-config allowance; report the depth
  operating points separately.
- **Tuning allowance:** 8 configurations, same random search (includes d
  values and training hyperparameters; v2.3 §7.2).
- **Training cost:** only the added tail blocks are trained (shared backbone
  frozen), so lower parameter/backprop cost per phase than full adaptation;
  inference still runs shared prefix + tail. Not measured in this repo; time
  one epoch before any run.
- **Deployment cost:** shared backbone + sum of phase tails; each new phase
  adds d blocks of parameters and sequential depth/FLOPs; old tails retained
  for old inputs; compute prefix shared across tails. Measure p95 latency and
  state/parameter bytes independently; not implemented yet.
- **Status:** **not implemented** in `src/cow/arms` or `src/cow/train`; not in
  G2 pilot. Required for the strongest exact baseline comparison (v2.3
  H3a/Z2).

### LST-w — Ladder side-tuning at multiple widths (width-budget isolation)
- **Publication/source:** Sung, Cho, Bansal, "LST: Ladder Side-Tuning for
  Parameter and Memory Efficient Transfer Learning", NeurIPS 2022,
  arXiv:2206.06522v2. Read abstract and §3.2–§3.4: a lightweight ladder side
  network of width 1/r of the backbone (e.g. r=8) takes intermediate backbone
  activations via shortcut "ladders" with learned gated projections, makes
  predictions, requires backprop only through side network/ladders (backbone
  frozen), optionally initialized by structural pruning and layer dropping.
- **Official implementation:** `https://github.com/ylsung/Ladder-Side-Tuning`
  (latest commit in API check `1798e82e52f2f071084e6a10126c3da359176238`,
  2023-01-20). Not vendored/ported in this repo.
- **Differences from our implementation:** Spec LST-w is our continual
  per-phase instantiation with side-network widths d/8, d/4, d/2 (relative to
  backbone hidden width; v2.3 §7.2/P1 lists width d/8, d/4, d/2), one side
  network per phase, frozen backbone and frozen earlier side networks. The
  original LST is single-task PETL for T5/CLIP-T5, uses reduction factor r
  (default 8), depth-wise transformer side network with gated ladder inputs,
  learned projections to downsample/upsample, and optionally structural
  pruning/Fisher initialization and layer dropping; our port would omit
  task-specific backbone/language head coupling, use our ViT/BEATs frozen
  phase-1 backbone, and must declare which of pruning init/layer dropping are
  used (cannot silently add them).
- **Old data / old labels:** NO / NO (current-phase train only).
- **Exact retention:** **YES** by construction for the per-phase continual
  instantiation if each phase's ladder side network is frozen after its phase
  and the shared backbone stays frozen/unchanged; old phases read their own
  frozen side networks and never read later side networks. Original LST itself
  is not presented as continual; retention guarantee comes from our per-phase
  isolation, and must be checked on the port.
- **Adaptation capacity:** side network of width fraction w ∈ {d/8, d/4, d/2}
  (plus ladder projections and head) per phase; shared frozen backbone; no
  backbone backprop. Report width, parameter count, depth and whether layers
  are dropped.
- **Tuning allowance:** 8 configurations, same random search (widths and
  training hyperparameters per v2.3 §7.2).
- **Training cost:** lower memory than PETL inside backbone: no backprop
  through frozen backbone, training only side network + ladder projections;
  inference requires backbone forward (for ladder activations) + side-network
  forward. Not measured in this repo; time first before launching.
- **Deployment cost:** frozen backbone forward + side network + ladder
  projections/head; extra parameters and FLOPs proportional to side width and
  depth (may run in parallel with backbone in original LST, but measure
  p95/latency on our hardware; do not assume parallelism). Not implemented yet.
- **Status:** **not implemented** in `src/cow/arms` or `src/cow/train`; not in
  G2 pilot. Required by v2.3 H3a/Z2 and P1 as an exact width-budget baseline.

## 3. Approximate-retention comparators — NOT on the exact frontier

These methods have no exact old-logit guarantee by construction in the
installed/evaluated form, or their guarantee is only empirical/near-equality.
They must be reported on the accuracy–drift plane and **never** used as
"exact baselines" or placed on the exact-retention frontier without a
demonstrated guarantee (v2.5 §8).

### L3A — Label-Augmented Analytic Adaptation (ICML 2025, multi-label CIL)
- **Publication/source:** Zhang, He, Jiao, Fang, Li, Zeng, Chen, Zhuang,
  "L3A: Label-Augmented Analytic Adaptation for Multi-Label Class Incremental
  Learning", ICML 2025, arXiv:2506.00816v1 (read abstract and §3.2–§3.5).
  Pseudo-label module generates old-class pseudo-labels from the previous
  classifier on current samples; weighted analytic classifier updates
  autocorrelation/inverse `(Xᵀ Ω X + γI)⁻¹` and classifier recursively in
  closed form. Exemplar-free (no stored past samples); backbone frozen after
  base phase, random projection buffer layer.
- **Official implementation:**
  `https://github.com/scut-zx/L3A`, commit
  `1067bbd6124a7aa96136baa555080ba9183ab2ac` (2026-03-03; API check
  2026-12-19). Not ported/vendored in this repo (L3A appears only as COCO
  class-order tag in `src/cow/data/coco.py`).
- **Differences from our implementation:** Not implemented. Original uses
  ImageNet-21k TResNetM (or ViT config in repo) and COCO/VOC protocols; our
  vision stream is COCO B40-C10 (VOC-first order as in L3A configs) with our
  frozen E03 phase-1 ViT-B/16 checkpoint, BEATs audio stream, and our phase-2
  evaluation/protocol. A fair port would freeze the same phase-1 backbone,
  add the random buffer/analytic head with same data access, and tune its
  hyperparameters (γ, buffer size, pseudo-label threshold η, weighting) within
  the 8-config allowance. Original base phase trains backbone; our phase-1 is
  frozen.
- **Old data / old labels:** Old raw data **NO** (exemplar-free); stores old
  feature autocorrelation statistics (`R_t` = inverse of cumulative feature
  Gram; derived from old inputs) — flagged as retained old-feature statistics.
  Old labels **NO** (only current-phase labels supplied; old-class supervision
  comes from old-model pseudo-labels, not old ground truth).
- **Exact retention:** **NO**. The recursive update in Theorem 3.1 updates the
  old weight block `W̄_{t-1} - R_t X_tᵀ Ω_t X_t W̄_{t-1}` and recomputes/updates
  `R_t` with new-phase features, so old-class logits can change with new data;
  paper reports strong empirical retention, not exact equality. Not eligible
  for the exact frontier unless exactness is demonstrated/guaranteed.
- **Adaptation capacity:** frozen backbone + fixed random projection buffer
  (8192 in COCO/VOC configs) + closed-form linear classifier over seen classes;
  no per-phase feature/gating/token adaptation; `R_t`/`W̄_t` stored state grows
  with classes/feature dimension (buffered features).
- **Tuning allowance:** 8 configurations, same random search (v2.3 §7.2).
  Original reports γ=1000, buffer 8192, η=0.7; do not copy as tuned unless
  within the search budget.
- **Training cost:** much cheaper than gradient continual training after base:
  one feature pass + closed-form recursive matrix update per phase; base
  backbone training is outside our frozen phase-1 setting (our port should
  reuse phase-1 checkpoint and only fit the analytic head). Not measured in
  this repo.
- **Deployment cost:** frozen backbone + random projection + linear head over
  all seen classes; no extra backbone passes/token states; `R_t`/prototype
  storage grows with feature/class dimension; inference cost small extra
  projection/linear layer. Must be measured on our backbones.
- **Status:** **not implemented** in `src/cow/arms` or `src/cow/train`; not in
  G2 pilot. Required as a competitive multi-label reference per v2.4/v2.5.

### ALMA — Analytic Learning for Multi-label Audio CIL (2026, preprint)
- **Publication/source:** Luo, Xiao, Dang, "Exemplar-Free Analytic Learning for
  Multi-Label Audio Class-Incremental Learning", arXiv:2609.29777v1
  (2026-09-24; preprint, not peer-reviewed as of this registry). Read abstract
  and §2.1–§2.3: frozen audio encoder after base; recursive weighted ridge
  classifier with sufficient statistics `A_t`, `C_t`; continuous clipped
  old-class pseudo-labels from `W_{t-1}`; frequency-based sample weighting;
  closed-form `W_t=(A_t+λI)⁻¹ C_t`. Evaluated on 50-class AudioSet-R with
  CNN14.
- **Official implementation:** No public code at time of writing; paper note
  says "The code will be released publicly." Not available/ported in this
  repo.
- **Differences from our implementation:** Not implemented. Original uses
  CNN14 trained in base phase then frozen; our audio stream uses BEATs
  (phase-1 corrected checkpoint) and FSD50K-derived stream with different
  classes/labels; a port would freeze the same E03 audio encoder, use our
  current-phase-only labels and multi-label stream, and tune λ/threshold/
  weighting within 8 configs. Our evaluation pools/metrics follow v2.3 §7.1,
  not AudioSet-R.
- **Old data / old labels:** Old raw data **NO** (exemplar-free recordings);
  sufficient statistics `A_t` (d×d) and `C_t` (d×M) retain information from all
  past phases — flagged as stored old-feature/old-target statistics. Old
  ground-truth labels **NO** (only current-phase labels; old columns get
  old-model continuous pseudo-labels; paper calls this label augmentation).
- **Exact retention:** **NO** (not guaranteed). Although the abstract says
  "previously learned weights remain intact by construction" and reports local
  mAP nearly unchanged, Eq. (11)–(13) update `A_t` with current data and
  recompute `W_t=(A_t+λI)⁻¹ C_t` over all seen classes, so old-class logit
  columns can drift. The equations do not guarantee identical old logits for
  arbitrary inputs. Treat as approximate-retention unless a formal or
  demonstrated equality is supplied.
- **Adaptation capacity:** frozen encoder + linear analytic classifier;
  `A_t` (d×d) and `C_t` (d×M_t) sufficient statistics; no feature/token
  adaptation.
- **Tuning allowance:** 8 configurations, same random search; candidates
  λ, pseudo-label threshold, frequency-weight power/threshold; original default
  values from paper are not to be assumed tuned.
- **Training cost:** feature extraction + one recursive closed-form update per
  phase; no incremental backprop through encoder; base encoder training is
  outside our frozen phase-1 setting. Not measured in this repo.
- **Deployment cost:** frozen encoder + linear head over seen classes; no
  per-phase token/adaptor states; stored `A_t`/`C_t` grow with feature/class
  dimensions; inference cost small linear layer. To be measured.
- **Status:** **not implemented** in `src/cow/arms` or `src/cow/train`; not in
  G2 pilot. Required as ALMA-style audio analytic reference per v2.4 §R3-B/v2.5.

### RanPAC — Frozen backbone + random projection + analytic class prototypes
- **Publication/source:** McDonnell, Gong, Parvaneh, Abbasnejad, van den Hengel,
  "RanPAC: Random Projections and Pre-trained Models for Continual Learning",
  NeurIPS 2023, arXiv:2307.02251v3 (read abstract and §3–§4). Frozen backbone
  features; training-free random projection with nonlinearity; class-prototype
  accumulation/updates of Gram matrix `G` and prototype matrix `C`; ridge
  solution `W_o=(G+λI)⁻¹ C`; optional first-session PETL adaptation (e.g.
  AdaptFormer/VPT/SSF) frozen after first session.
- **Official implementation:** `https://github.com/RanPAC/RanPAC` (repo listed
  in paper; commit not recorded in this check). Not ported/vendored in repo.
- **Differences from our implementation:** Not implemented; if used as
  frozen-feature analytic head reference (v2.3 §7.2 FZ + RanPAC), our port
  would freeze our E03 phase-1 backbone (no first-session PETL retraining of
  phase-1); choose projection dimension M and λ within 8 configs; original
  focuses single-label CIL benchmarks (ImageNet-R, etc.), while our benchmark
  is multi-label COCO/FSD50K with different metrics. Report on accuracy–drift
  plane, not as exact.
- **Old data / old labels:** Old raw data **NO** (no rehearsal buffer); stores
  cumulative Gram matrix `G` and class-prototype sums `C`, which retain
  old-feature and old-label-derived information — flagged. Old ground-truth
  labels are not re-read at later phases, but old-label information remains in
  `C`/`W_o`.
- **Exact retention:** **NO**. Even with a frozen feature extractor, `G` is
  updated with new features and `W_o=(G+λI)⁻¹ C` is recomputed for all classes,
  so old-class scores can change; no exact-retention guarantee. Not on the
  exact frontier.
- **Adaptation capacity:** frozen backbone + frozen random projection layer
  (M) + linear/ridge classifier over seen classes; optional first-session PETL
  is frozen after phase 1 (in our port phase-1 is already fixed); no per-phase
  token states.
- **Tuning allowance:** 8 configurations, same random search (M, λ, random
  projection/activation seed, PETL choice if any; do not tune beyond budget).
- **Training cost:** after frozen feature extraction, accumulate `G`/`C` and
  solve/invert; no incremental gradient training; cheap relative to B6/B8.
  Not measured in our repo.
- **Deployment cost:** frozen backbone + random projection + linear head over
  seen classes; projection adds M-dimensional frozen weights/FLOPs and
  prototype/stat storage; no backbone duplication. Measure per our hardware.
- **Status:** **not implemented** in `src/cow/arms` or `src/cow/train`; not in
  G2 pilot. Required as competitive frozen-feature analytic head reference
  (v2.3 §7.2 FZ + RanPAC).

### B-NS / GPM-style null-space single-history adapter (spec §6.4/§7.2)
- **Publication/source:** Spec-defined B-NS (v2.3 §6.4 and §7.2: "GPM-style
  null-space single-history adapter; VERIFY projection against GPM paper").
  Primary method: Saha, Garg, Roy, "Gradient Projection Memory for Continual
  Learning", ICLR 2021, arXiv:2103.09762v1 (abstract: SVD of activations after
  each task, gradient steps orthogonal to stored gradient subspaces; uses
  stored bases/memory).
- **Official implementation:** `https://github.com/sahagobinda/GPM` (repo
  found in GitHub search; commit not recorded). Not ported/vendored in repo;
  B-NS has no implementation in `src/cow/arms` or `src/cow/train`.
- **Differences from our implementation:** B-NS is a single-history in-place
  phase-2 LoRA update projected to the null space of phase-1 input activation
  subspaces per layer (spec v2.3 §6.4; also B-AP activation-space variant
  §Z4). GPM stores SVD bases from past activations; spec requires verifying
  the projection against GPM before claiming it. Our implementation does not
  include B-NS; its LoRA/register/head setting must be matched to B2/B6 for a
  fair test.
- **Old data / old labels:** Old raw data **NO**; stores past activation
  bases/subspace statistics derived from old data — flagged. Old labels
  **NO** for training the new phase; GPM bases require phase-1 activations,
  which are computed from phase-1 inputs (if retained, that is old-data
  derived storage; report exact regime).
- **Exact retention:** **NO** in general. Null-space projection is first-order
  and does not guarantee unchanged old logits on all inputs; it is an
  approximate, interference-reducing single-history baseline, not an exact
  retention method. Do not place on the exact frontier.
- **Adaptation capacity:** single-history adapter (same phase-2 LoRA/register/
  head family as B2) with projected gradients; no private patch versions;
  stored subspace bases per layer add memory.
- **Tuning allowance:** 8 configurations, same random search (rank, lr,
  projection threshold/energy fraction, etc.).
- **Training cost:** ordinary phase-2 LoRA training plus SVD/projection and
  subspace storage overhead. Not measured in repo.
- **Deployment cost:** same as single-history adapter B2 (no extra patch
  states/forks); no routing/fork state; stored bases training-only (not
  deployed unless used for projection). Measure like B2.
- **Status:** **not implemented** in this repo; required in §7.2/§6.4 as
  approximate-retention baseline/comparator, not exact.

*Other spec §7.2 comparators not required by this brief* — LSL-0, LSL-full,
Gate-T3, O-LoRA, TDR — are likewise **not implemented** in
`src/cow/arms`/`src/cow/train`; none has an exact-retention guarantee in the
general case (Gate/LSL claim only on claim-free inputs, LSL-full/full-attention
leaks by construction, O-LoRA is single-history approximate, TDR routes
experts and changes old predictions), so none may be placed on the exact
frontier without a demonstrated guarantee. They remain to be implemented only if
the research lead requests the full §7.2 matrix.

## 4. Separately identified references (not exact; reported separately)

### Replay — Experience Replay (ER, 500-input buffer)
- **Publication/source:** Spec-defined reference row (v2.3 §7.2: "Replay: ER,
  500-input buffer; Reference (uses old data)"). Primary method:
  Rolnick, Ahuja, Schwarz, Lillicrap, Wayne, "Experience Replay for Continual
  Learning", NeurIPS 2019, arXiv:1811.11682v2 (read abstract: experience replay
  buffer of past events, mixture of on/off-policy; bounded buffer with random
  discarding works nearly as well as unbounded). Our port is ER in the
  supervised multi-label stream with 500-input buffer.
- **Official implementation:** No version linked in the arXiv abstract/page
  checked; not implemented in this repo (`src/cow/arms`, `src/cow/train` have
  no replay buffer; S1 audit explicitly classifies Replay as a separate named
  access regime).
- **Differences from our implementation:** Not implemented. A fair port would
  train the same phase-2 model (register/LoRA/head matching B2/B6) with a
  named 500-input buffer storing old-phase inputs and labels, re-presenting
  them during later-phase training; selection still on new-class dev only (no
  old-label validation feedback/online decisions). Buffer storage and any
  replay strategy are an explicit access regime, not available to exact
  exemplar-free arms.
- **Old data / old labels:** **YES** / **YES** (500 old inputs + old labels
  stored and replayed; this is the reference's purpose).
- **Exact retention:** **NO**. Backbone/adapter updates can change old logits;
  no guarantee. Not on the exact frontier. Must be reported separately as an
  old-data using reference.
- **Adaptation capacity:** same trainable phase-2 modules as its matched
  non-replay comparator (register r2 + LoRA Δ2 + head H2; optionally same
  full adaptation setting) plus the replay buffer (500 inputs+labels) at
  training. Buffer capacity is not deployed if discarded after training; report
  buffer memory separately.
- **Tuning allowance:** 8 configurations, same random search (replay batch
  ratio, buffer sampling, lr, etc.; buffer size fixed at 500 by spec unless
  spec allows sweep).
- **Training cost:** phase-2 gradient training plus replay forward/backward
  passes over buffered samples; higher than matched B2/B6 depending on replay
  ratio; not measured in repo.
- **Deployment cost:** same single model as matched continual arm (no fork
  states, no buffer needed at inference if replay buffer is training-only);
  report inference cost identical to its architecture; training memory includes
  500-input buffer.
- **Status:** **not implemented**; required only as separately identified
  reference, not as an exact baseline and not a G2-only arm.

### Joint — Offline joint training (all labels, upper reference)
- **Publication/source:** Spec-defined reference row (v2.3 §7.2: "Joint: All
  labels; Upper bound"; v2.4/v2.5 repeat as upper-bound reference). No single
  paper; standard offline joint training on the union of all phases/classes
  with all labels available simultaneously.
- **Official implementation:** No implementation in `src/cow/arms` or
  `src/cow/train`; not part of G2 pilot. It is an offline upper-bound reference
  for the final multi-phase table.
- **Differences from our implementation:** Not implemented. A fair reference
  would train the same backbone/adaptation capacity (declare whether full
  fine-tuning or same phase-2 adapter/register/head family) jointly on all
  phases' data and labels with the same optimizer/schedule/seed; it violates
  the continual data-access rule by design and is never compared as an exact
  method.
- **Old data / old labels:** **YES** / **YES** (all phases' data and labels
  available simultaneously; no continual restriction).
- **Exact retention:** **NO** (not a continual learner; no past-phase snapshot
  guarantee; old predictions are not preserved by construction and can change
  with joint optimization). Do not place on the exact frontier.
- **Adaptation capacity:** full declared trainable set for the reference
  (must be stated; if matching B8, full private adaptation; if matching frozen
  backbone + LoRA, same modules; typically an upper-bound capacity allowing
  joint updates). No per-phase private storage needed.
- **Tuning allowance:** 8 configurations, same random search (if tuned; state
  clearly it uses same budget and procedure, not extra tuning).
- **Training cost:** one joint training run over union of all phases/inputs
  and all labels; typically the highest training cost of the table; not
  measured in repo.
- **Deployment cost:** one single model (no per-phase state/forks/buffer);
  standard inference cost of the declared model. Not measured in repo.
- **Status:** **not implemented**; separately identified offline reference,
  not an exact baseline and not on the frontier.

## 5. G2 pilot coverage and what is missing to claim "strongest exact baseline"

### Already covered by G2 pilot (as of 2026-12-19, from `results.jsonl` and
`experiments/G2_headroom/runs`)
- **Vision (seed 0, dev only, 15 epochs):**
  - B0 frozen pooled head: run
    `G2_headroom_20261219-0752_stageB_q1_01b_visionB0_cpu_s0` (ok; best new
    dev mAP 0.6515 in metrics).
  - B1 register-only: `G2_headroom_20261219-0821_stageB_q1_02_visionB1_s0` (ok).
  - B2 register+LoRA zero forks: `G2_headroom_20261219-0845_stageB_q1_03_visionB2_s0` (ok).
  - B3 protected memory tokens (m=16): `G2_headroom_20261219-0936_stageB_q1_05_visionB3_s0` (ok).
  - B6 CoW-F random schedule: `G2_headroom_20261219-0839_stageB_q2_01b_visionB6_sched_s0` (ok).
  - B6 CoW-F fixed F=16: `G2_headroom_20261219-0924_stageB_q2_02_visionB6_fixedF16_s0` (ok).
  - B8 full private adaptation: `G2_headroom_20261219-0911_stageB_q1_04_visionB8_s0` (ok).
  - B5 equivalence path (numerical check only, no retraining); all-arm smoke
    tests passed prior to Stage B.
- **Audio (phase 2):** at time of writing G2 audio is in progress:
  `G2_headroom_20261219-1010_stageB_q1_06_audioB0_s0` failed and has a CPU
  retry running (`..._q1_06b_audioB0_cpu_s0`), and B1 is running; remaining
  audio arms (B2, B6 sched/F16, B8, B3, B4, B7) are queued per Stage B
  decisions. Do not claim audio coverage yet.
- **Code coverage:** B0–B8 are implemented in `src/cow/arms/` and
  `src/cow/train/phase2.py` with tests (`tests/test_phase2.py`) and `--smoke`
  for both streams. B4 and B7 are implemented/smoke-tested but their full G2
  vision/audio runs are still pending; B5 is equivalence-only by spec.

### Missing to claim "strongest exact baseline"
The exact-retention frontier is **not yet complete**, so no "strongest exact
baseline" claim is permitted yet (v2.5 §8; v2.3 H3a/Z2). Required before such a
claim:
1. **IT-d isolated tails at d ∈ {2,4,8,all}** — not implemented; must be ported,
   exactness checked, and tuned/compared within the 8-config budget (v2.3
   §7.2, P1). This is a named strongest exact-family competitor in v2.3 Z2.
2. **LST-w ladder side-tuning at widths d/8, d/4, d/2** — not implemented;
   port from LST (arXiv:2206.06522, repo `ylsung/Ladder-Side-Tuning@1798e82`),
   declare any structural-init/layer-drop choices, check exactness and tune
   within the same 8-config budget. Also a named strongest exact-family
   competitor in v2.3 Z2.
3. **Random-placement sparse path SA-k / CoW-F random at matched budgets** —
   B6 exists but full fixed-F=8/16 vision and audio runs and paired
   comparisons are not all complete; finish fixed-F runs and report realised
   forks/masks, not just nominal budgets. B6 is the CoW-F implementation of
   random placement; keep SA-k naming clear in the paper table.
4. **Appended-copy B4 and learned B7 full runs** — implemented/smoke-tested but
   full vision/audio runs pending; need them for the Q4 architectural comparison
   (B3/B4 vs B6/B7) and for complete B0–B8 table.
5. **Protected-memory B3 audio run and matched-capacity checks** — vision B3
   done; audio B3 pending. Matched states were accepted in Stage B decisions
   (m=16 gives extra states 17 = F=16; trainable +6.72% vision / +12.21% audio
   vs B6, tolerance ≤15%), but this must be reported in the paper table and
   checked for audio too.
6. **Full-run retention verification for every exact arm** — Stage A packed/
   versioned retention checks on smoke checkpoints passed (packed bitwise on
   audio; at fp32 P=1 noise floor on vision); Stage B retention must be run
   and recorded on each full-training checkpoint before calling an arm exact
   in results.
7. **Competitive tuning** — the G2 screen is one seed, dev only, fixed default
   hyperparameters. v2.3 §7.2 allows 8 configurations per method with the same
   random-search procedure; a superiority claim over the strongest exact
   baseline needs the competitors implemented and competitively tuned under
   matched data access, capacity and evaluation (no 8-config tuning has been
   done yet; one seed is a screen only).
8. **Multi-label competitive references (not exact frontier)** — L3A, ALMA,
   RanPAC/FZ analytic heads (and optionally B-NS/GPM) are required as
   competitive multi-label/analytic references on the accuracy–drift plane
   (v2.4 §R3-B, v2.5 §8) but none is implemented in this repo yet. They must
   not be presented as exact-retention baselines.
9. **Separately identified references** — Replay ER (500-input buffer) and
   offline Joint training are not implemented; include them as explicitly
   named references with old-data/old-label access, not on the exact frontier,
   if the full §7.2 table is reported.
10. **Deployment/equal-cost reporting** — all exact arms need independent
    state/parameter bytes, FLOPs, memory and measured p95 latency (G1b
    optimised path where relevant; v2.5 §5); state count is not FLOPs and is
    not latency. The original latency cap failure (G1) and G1b outcome must be
    reported as pre-registered, not hidden by state-count comparisons.

Only after items 1–7 (plus 8–10 as applicable to the claim) are satisfied can
the paper call a baseline the "strongest exact baseline"; until then, report
the implemented exact arms as partial coverage and make no superiority claim
over unimplemented IT-d/LST-w competitors.
