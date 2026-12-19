# G3_prep — counterfactual historical-knowledge control (design + cost only)

**Q0 (verbatim):** "At zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?"

Status: design and cost only; **no runs launched**. All interventions that
change a historical producer are diagnostic clone experiments. They never
modify or replace the deployed exact-retention model/checkpoint: the deployed
phase-1/phase-2 prefix and its read rule remain untouched, and any clone is
stored, labelled and reported separately (never as a trained primary arm or
the exact-retention frontier).

## Question the control answers

Does phase-3 acquisition benefit from **learned historical computation
content** carried by the phase-2 producer, or only from (i) a generic
norm-matched state/perturbation, (ii) any trained adapter with matched budget
but unrelated increment, (iii) the read/state-count machinery of a base
producer, or (iv) cumulative-weight inheritance of the phase-3 model?

## Phase-2 producer variants (common F2=16 vision prefix; F3=0 phase 3)

Eligibility and fork positions are fixed from the common reference before
outcomes (`eval_mask(seed=0, item_key, n=196, F2=16)`; `M.phase2_fork_masks`).
All variants share the same patch positions, number of live producer states
(F2=16), phase-1 frozen backbone/checkpoint, cumulative shared-adapter
convention unless explicitly stated, phase-3 arms/schedule/data (inc2 labels
only, no old labels, no old data storage, no test split).

- **A — normally trained historical adapter (reference).** The common G2 B6
  fixed-F=16 phase-2 prefix (or the completed checkpoint when available):
  phase-2 LoRA `Delta_2`, register `r_2`, head `H_2` trained on inc1 labels.
  This is the knowledge-bearing producer.
- **B — frozen randomly initialised adapter (norm-matched output perturbation
  where justified).** Same architecture and parameter shapes as A; `Delta_2`
  and register `r_2` sampled from the same zero-mean Gaussian family and
  **frozen** (no phase-2 training). Match the producer's output perturbation
  scale to A: measure A's and B's per-layer patch K/V perturbation norms
  relative to the base producer on a calibration subset of inc2 **train**
  inputs (no dev/test, no labels needed), then rescale B's LoRA B matrices by
  a single scalar per projection/layer (or a global scalar if per-layer
  matching is unstable) to match the mean RMS K/V output perturbation of A.
  Norm matching is at the **output state/K-V level**, because that is the
  quantity phase 3 reads; if a per-layer match cannot be achieved within a
  stated tolerance, record the residual norm mismatch as a confound and also
  run a global-norm-matched B. This isolates "any perturbation of matched
  magnitude" from learned historical knowledge.
- **C — adapter trained on a different, less-related increment with matched
  budget.** Train the same B6 fixed-F=16 architecture/schedule/optimiser/LoRA
  rank/register/head design on a **different increment** using only that
  increment's labels and train split, with matched budget (same number of
  optimisation steps, same F2=16 and fork schedule; choose the least-related
  available increment a priori, e.g. a distant class increment/order from
  `streams.json`; no test, no future-phase data relative to its own training,
  no old labels beyond the common phase-1 checkpoint). Freeze it and use its
  producer states on phase-3 inputs. This tests whether transfer is specific
  to the intermediate computation trained for the **same** preceding increment
  or arises from any trained adapter of matched budget/state count.
- **D — base producer with equivalent read/state-count machinery.** Keep the
  exact P=3 read path, F2=16 live states, registers and phase-3 adapter
  training, but replace the learned historical producer by a **base
  producer**: `Delta_2 = 0` and phase-2 register/head unused for producer
  states (producer version = base computation; an identical-compute dummy
  producer path with the same state count and gathers). This isolates the
  benefit of the phase-3 computational machinery/extra read states from
  learned historical content.

## Procedure (per variant, diagnostic clones only)

1. Build a diagnostic clone of the common phase-1/phase-2 prefix and swap in
   the variant producer states for the historical version at the fixed
   eligible positions. Never overwrite the deployed model directories; write
   clones under `experiments/G3_prep/diagnostic_clones/<variant>/` (small
   phase-3 adapters only; large weights in `$N9_CKPT/G3_diag/<variant>/`).
   The deployed exact-retention checkpoint hash is recorded and re-checked
   unchanged before/after.
2. Run phase-3 F3=0 training for the key comparison arms with the same seed,
   schedule, data and optimiser as the decisive pilot: **H0 base fallback**
   (negative control: reads base only, should be invariant to producer
   variants up to numerical state-graph equivalence) and **H1 fixed latest**
   (reads the producer variant). Add **H3 adaptive per-position** if exposure
   qualifies and H1/H0 show a usable signal. Evaluate new-class inc2 dev
   macro mAP/BCE/Brier, realised history reads, exposure, and phase-1/phase-2
   retention on the clone (packed path; clones are diagnostic, not the
   deployed frontier).
3. Also record the frozen-checkpoint route swap (H0/H1 routes on the same
   trained clone weights) as a secondary diagnostic, clearly labelled.
4. **Own-adapter-only repeat (activation reuse vs weight inheritance).**
   Repeat the key comparison under the v2.4 §R **own-adapter-only** convention
   `M_p = W0 + Delta_p` (phase 3 uses `W0 + Delta_3`; producer uses
   `W0 + Delta_2`) for variants A (and C/D as needed), keeping the same data,
   schedule, seeds, F2=16 and arms. The difference between cumulative
   (`W0 + Delta_1 + Delta_2 + Delta_3`) and own-adapter-only isolates
   **cumulative weight inheritance** from **activation reuse** of historical
   states. Report both conventions side by side; do not mix them in one table
   without labels.

## What each comparison shows and confounds

| comparison | what a difference shows | what it does not show / confounds |
|---|---|---|
| A vs H0 (base fallback) | total historical-read transfer under the trained producer | includes activation reuse + producer state effect; compare with B/C/D for attribution |
| A vs B (norm-matched frozen random) | whether **learned** historical computation content matters beyond a matched-magnitude random perturbation/state | norm matching at K/V output is a single-scale proxy; residual per-layer norm mismatch or random register differences are confounds; small sample/one seed can hide effects |
| A vs C (trained, unrelated increment, matched budget) | specificity to the historical increment/task vs any trained adapter with matched budget/state count | class similarity between increments may differ; compute/state count matched nominally, realised early stopping/data exposure reported; C's own old-checkpoint provenance must be stated |
| A vs D (base producer, same read/state machinery) | contribution of learned producer computation vs extra states/gathers/read path | D may still differ in feature variance/norm and register/head capacity; if A≈D, no historical-knowledge evidence beyond machinery/state count |
| cumulative vs own-adapter-only | activation reuse of historical states vs cumulative weight inheritance | own-adapter retraining is a separate optimisation run; optimisation variance is a confound; primary convention remains cumulative unless the research lead decides otherwise |
| exposure / low-exposure cells | whether a null result is due to <5% historical exposure | vision F2=16 is 8.16% (qualifies); audio F2=16 is 3.23% (<5%, use F2=32 = 6.45% mechanism prefix) |

All variants report retention on the **deployed** model unchanged (the clones
do not alter it). Negative transfer is reported honestly: if A < H0 or no
variant exceeds controls, two phases/this pilot cannot refute the central
hypothesis; report the failure and confounds.

## Cost (vision, seed 0 unless stated; compute-only projections)

- Producer A: already trained (G2 fixed-F16 B6 full run observed ~0.81 GPU-h;
  no new cost if that checkpoint is used).
- Producer B: frozen random, no training; calibration/norm matching ~0.05
  GPU-h.
- Producer C: retrain one B6 fixed-F16 producer on a different increment,
  matched budget ~0.8 GPU-h.
- Producer D: no training (~0).
- Phase-3 key comparison per producer: H0 + H1 (~2 x 0.7 = 1.4 GPU-h);
  across 4 variants A-D = **5.6 GPU-h**; adding H3 = 4 x 0.7 = 2.8 GPU-h
  (total **8.4 GPU-h**).
- Own-adapter-only repeat: retrain phase-2 B6 own-adapter prefix (~0.8 GPU-h)
  + H0, H1, H3 (~3 x 0.7 = 2.1 GPU-h) = **~2.9 GPU-h**.
- Total design-only projection: **~8.5-11.3 GPU-h** vision, one seed,
  compute-only (with loader/diagnostic allowance ~10-14 GPU-h). Three-seed
  replication ~3x (~28-37 GPU-h), which alone would exceed the remaining
  G1/G2 guard (~27 GPU-h) and definitely needs a new G3/G5 decision.
