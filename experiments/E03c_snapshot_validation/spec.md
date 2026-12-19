# E03c_snapshot_validation — v2.5 P1: genuine fork-only extension preserves historical logits

## Decision and claim
Decision: is exact historical snapshot retention (T1) established for a GENUINE fork-only extension of the trained phase-1 model, on real dev inputs, in the reference AND packed implementations, at fp64 and at deployment precision? E03b's D1 `fork_only` != intact (mean |dlogit| up to 7.5 audio / 3.0 vision) was explained as a "read-map effect". That explanation is NOT accepted until the code is audited.

Finding so far (Claude read `src/cow/diag/common.py::attention_mask_for_mode`): D1's `fork_only` mask makes version-1 (old) queries read ONLY version-2/forked patch keys + their own register (no base patch keys). That is a different model (old readers lose their own keys), not a fork-only extension. Genuine fork-only extension: old readers keep reading version<=1 states exactly as before; forks only ADD version-2 states for version-2 readers. The worker must confirm this against the code and define the conditions precisely.

## Conditions to compute for every input (same inputs, same phase-1 checkpoint)
A. Intact historical model (phase-1 plain forward, `cow.diag.common` / frozen-phase-1 path).
B. Historical model with a restricted read graph (D0/D1 `restricted_before`).
C. Restricted historical model after later-adapter perturbation (`restricted_after`).
D. Genuine fork-only extension of A: P-phase versioned model (reference `src/cow/versioned.py` AND packed `src/cow/packed.py`) with later-phase adapters/registers/forks, reading phase-1 logits through the phase-1 reader (reader=1, base states only).
Also report the D1 `fork_only` condition as "B' = read-removal map" with an explanation.

## Required grid (dev inputs only, existing 3 seeds of trained phase-1 checkpoints A-variant, both modalities)
Phases: phase 1 alone; phase 1 inside a 2-phase fork-only model; inside a 5-phase fork-only model. Forks: zero; random F in {4,8,16}; clustered F in {4,8,16}; the maximum supported fork budget (audio also 32). Later adapters: randomized (synthetic, NOT trained; label them `synthetic_later_params`) at >=3 scales (e.g. 0.01, 0.1, 1.0 of calibrated 10% block-output-change, plus one large), plus the E03 "trained phase-1 adapter reused as later delta" source. Later-phase read decisions: forced-base, forced-latest, random per-position. Use the existing 500-input D1(ii) subset (idx = default_rng(0).choice(N,500)) per stream per seed as the core set; extend to all dev inputs for the zero-fork and one random-F cell if affordable.

## Required reports (per cell)
max |dlogit|, mean |dlogit|, bitwise-equality rate (fraction of inputs with A==D exactly), per-class max difference, change in AP and Brier (old classes) A vs D, numerical precision (fp64 math fixture; fp32 deployment; bf16/fp16 only if the deployed path uses it), deterministic-kernel settings (`torch.use_deterministic_algorithms`, TF32 off/on stated), agreement between reference and packed implementations (max |ref-packed| on D and on A-vs-D).
Tolerances: keep E02 fixture tolerances (T1: fp64 <= spec tolerance, see docs/SPEC_N9-A02_v2.4.md, fixtures F0-F10 and R2); fp32 reported at its own noise floor (compare against fp32 run-to-run noise of A itself). Verify determinism: run A twice, D twice; report whether bitwise reproducible.

## Stop rule
If any cell with a genuine fork-only extension violates the specified tolerance for A vs D (beyond the A-vs-A fp32 noise floor in fp32), STOP, do not explain it away, diagnose the cause and report to Claude immediately. A restricted-map invariance result alone does not establish snapshot retention.

## Allowed files
`experiments/E03c_snapshot_validation/**`, `src/cow/diag/e03c.py` (new), `tests/test_e03c.py`. Do not modify E03/E03b outputs or existing src files except additive helper functions (ask first). Dev data only; no test split. GPU: use only the GPU Claude names (GPU 6) or CPU; leave others alone.
## Report
experiments/E03c_snapshot_validation/report.md (Q0 first, gate name, what ran, per-cell table, the A vs D answer, audit of what D1 `fork_only` computes, deviations, GPU-h, decisions). Append run records to experiments/results.jsonl (run_id E03c_snapshot_validation_<ts>_<tag>).
