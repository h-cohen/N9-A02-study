# S1 phase-causal data-access audit (v2.5 new methods)

Scope: planned v2.5 methods only: **G2 arms B0–B8** and **G3 arms H0–H5**
(`docs/SPEC_N9-A02_v2.5.md` §5–§7, plus v2.4 §3.1/§R2/§R3). This is a design
and code-access audit (no new training). Dev only; no test content opened.

**Access regime required of every primary/new method under v2.5 §3.1/§5**
(also v2.4 §3.1): *current-phase supervised training, no stored old data,
unlabeled inference*. Model selection uses **new-class dev only**; no old-label
validation feedback for online training decisions.

**Definitions.**
- **Replay** = storing and/or re-presenting an **old-phase input** (pixels/waveform,
  cached features, or a replay buffer) to a later phase, or using old-phase
  labels for later-phase training. Replay is **NO** for every method below.
- **Naturally repeated multi-label example** = an input that occurs naturally in
  the current phase's training data and carries both old and new class labels in
  the stream (FSD50K / COCO are multi-label). Using such a current-phase input
  with its current-phase labels is **NOT replay**; it is not a stored or
  re-presented old-phase input. Old labels are not used for losses or decisions.
- **Future-phase examples** = labelled or unlabelled inputs/clips/images from a
  later phase (e.g., inc2+ during phase-2 training, inc3+ during phase-3
  training). NO unless a named access regime says otherwise.
- **O-fit** is diagnostic-only and **excluded from primary training** (v2.5 §3;
  its fit pools include future-phase inc1 train and label-agnostic train clips;
  see E03b §4 / G0 §5). None of B0–B8/H0–H5 may use O-fit claims as primary
  training input or selection signal.

| Method / arm | Old labelled examples in new-phase training | Future-phase labelled/unlabelled examples | Test examples | Old-label validation feedback for online training decisions | Naturally repeated multi-label input vs replay | Other access notes |
|---|---|---|---|---|---|---|
| **B0** frozen pooled head | **NO** | **NO** | **NO** | **NO** (new-class dev only) | Current-phase co-labelled input with current labels: **not replay**; no stored/re-presented old input | Frozen backbone features; head trained on phase-2 train labels only |
| **B1** register only | **NO** | **NO** | **NO** | **NO** (new-class dev only) | Same definition: naturally co-labelled phase-2 train input not replay | Phase-2 register/head trained on current-phase train labels only |
| **B2** register + LoRA zero forks | **NO** | **NO** | **NO** | **NO** (new-class dev only) | Same: phase-2 input carries current labels; no old-phase input replay | Critical strong baseline; current-phase supervised only; no O-fit |
| **B3** protected learnable memory tokens (Sandler et al., CVPR 2022; matched-capacity variant) | **NO** | **NO** | **NO** | **NO** (new-class dev only) | Same: current-phase co-labelled input not replay; frozen earlier memory tokens are learned parameters, not old inputs | Memory tokens added/protected per phase under same current-phase data access; no stored old inputs/labels; no O-fit |
| **B4** appended patch copies at same positions | **NO** | **NO** | **NO** | **NO** (new-class dev only) | Same: current-phase input only; not replay | Current reader sees base + private key; trained on phase-2 train labels only; no old data/labels |
| **B5** independent sparse replacement (phase 2 = fixed-latest CoW-F; verify equivalence, do not retrain; keep distinction for phase 3+) | **NO** | **NO** | **NO** | **NO** (new-class dev only) | Same: current-phase input only; no old-phase input re-presentation | Phase-2 equivalence check inherits CoW-F regime: exact retention, exemplar-free, no O-fit/old labels |
| **B6** CoW-F random allocation (F=8,16; reproducible process-stable randomness; paired masks) | **NO** | **NO** | **NO** | **NO** (new-class dev only) | Same: current-phase multi-label input with current phase labels is not replay | Random masks are process-stable and paired; no old labels/data; no O-fit |
| **B7** CoW-F learned allocation (v2.4 fork-only new-loss-improvement policy) | **NO** | **NO** | **NO** | **NO** (new-class dev only; no old-label feedback) | Same: current-phase input only; targets use current-phase labels/loss; not replay | No claims, **no O-fit**, no old-label feedback; target generation on current-phase training data charged to training compute; no future-phase or test data |
| **B8** full private adaptation (practical reference, not an upper bound) | **NO** | **NO** | **NO** | **NO** (new-class dev only) | Same: current-phase input only; not replay | Current-phase supervised only; no old data/labels; no O-fit |
| **H0** G3 base fallback (phase 3, F3=0; common phase-2 prefix) | **NO** | **NO** | **NO** | **NO** (new-class dev only) | Same: phase-3 co-labelled train input not replay; no stored phase-1/2 input | Phase-1/2 prefix trained on its own phases only; phase-3 training uses phase-3 train labels only; eligibility defined on common reference before outcomes; no O-fit/old labels |
| **H1** G3 fixed latest | **NO** | **NO** | **NO** | **NO** (new-class dev only) | Same: phase-3 input only; not replay | Same access as H0; latest version read rule, identical capacity/access |
| **H2** G3 global selection | **NO** | **NO** | **NO** | **NO** (new-class dev only) | Same: phase-3 input only; not replay | Per-input selection trained on phase-3 current labels/training data only; model selection on new-class dev only |
| **H3** G3 adaptive per-position selection | **NO** | **NO** | **NO** | **NO** (new-class dev only) | Same: phase-3 input only; not replay | Per-position selector trained on phase-3 train targets/labels only; no old ground truth, no future, no test, no O-fit |
| **H4** G3 shuffled selection (matched count, permuted among eligible positions) | **NO** | **NO** | **NO** | **NO** (new-class dev only) | Same: phase-3 input only; not replay | Matched-count location control; identical access/capacity to H0–H3 |
| **H5** G3 random selection at matched exposure | **NO** | **NO** | **NO** | **NO** (new-class dev only) | Same: phase-3 input only; not replay | Matched exposure control; identical access/capacity to H0–H3 |
| **O-fit (diagnostic only, excluded from primary training)** | Not used in primary training; fit pools are future-phase inc1 **train** positive pool and label-agnostic all-train negative pool (named diagnostic access regime; E03b §4, G0 §5) | Named diagnostic regime only: uses inc1 (future relative to base) **train** inputs; no dev/test at fit time | **NO** (no test inputs in fit pools or inference) | Not used for old-label feedback; excluded from primary training/selection | Fit-time pool overlap (11 audio clip IDs, 1 vision image in both pools) is a fit-pool note, not replay at training; diagnostic only | Current input's layer-0 patches scored at test time; no labels/stored old inputs; keep excluded from B0–B8/H0–H5 |

**Deferred / named separate regimes (not in B0–B8/H0–H5):**
- **CoW-FC / CoW-FC+cal** claims track is deferred (v2.5 §3; v2.4 R5).
  CoW-FC+cal's optional per-phase calibration buffer stores old-phase inputs and
  would be a named access regime (bytes reported); it is not part of primary
  training or the G2/G3 arms above.
- **Replay (ER, 500-input buffer)** is a named reference method that stores and
  re-presents old-phase inputs; it is the comparison that the "no replay" rule
  excludes from primary/exemplar-free methods.

**Conclusion.** Every new v2.5 method B0–B8 and H0–H5 is compliant with the
phase-causal access rules: **NO** old labelled examples in new-phase training,
**NO** future-phase examples, **NO** test examples, and **NO** old-label
validation feedback; naturally repeated multi-label current-phase inputs are
not replay; O-fit remains diagnostic-only and excluded from primary training.
