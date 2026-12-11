# STATE
<!-- Overwrite, don't append. Keep under 40 lines. A fresh session must be able to resume from this file alone. -->
Updated: 2026-12-11 14:20 UTC

## Phase
Stage 0–1 infrastructure DONE (E00, E01, E02 gate passed). Uncommitted: E01/E02 results since 44c5533 (awaiting user OK to commit + push). Next: E03 spec, then HARD STOP for the user after phase 1 + D0/D1.

## Current question / hypothesis
Run-sheet (Q0): at zero backward drift and a fixed latency budget, does sparse access to historical patch states (CoW-F) buy more new-class accuracy than the strongest exact baseline? Spec: `docs/SPEC_N9-A04.md` v2.3.

## Latest evidence (one line each: run_id -> finding)
- E01_compositions_20261211-1107_partA / -1125_partB: 50 classes; audio factorial 76/76 pairs (6,080 families); overhang 3 classes; vision 43,598 composites; identity fixtures pass. Source reuse allowed (RESEARCH.md 2026-12-11).
- E02_fixtures_20261211-1309_full (CPU): all F0–F10 + PAD pass, fp64 ≤5e-15; F8 count exact; F8 latency not measured (no idle GPU).
- E02_fixtures_20261211-1157_smoke: versioned pass is 36–150x frozen latency (reference-style) -> E02b packed inference required before E04.

## Next action
1. Commit + push the E01/E02 work once the user approves.
2. Write experiments/E03_phase1_diag/spec.md from SPEC §10.4 (phase-1 checkpoints, 2 variants x 3 seeds x 2 streams; D0; D1; epoch timing and GPU-day projection), add EXPERIMENTS.md row.
3. Implement + review + run E03 (GPU policy: idle GPUs only, keep 1 free).
4. HARD STOP: report E03 to the user (Q0 first) with the Stage-2 GPU-day projection (DECISION POINT if > 5 GPU-days).
- In parallel when convenient: E02b spec (packed inference; must reproduce E02 fixtures, then F8 latency/memory on one idle GPU).

## Blockers / open questions
- Official BEATs checkpoint identity still unverified (mirror sha recorded; optional user download to /data/hadar/n9-cow/ckpt/beats_official/).
- Limitation to report: some pairs have few distinct sources (vision donor min 9, audio min 15).
- Workers on FREE models until 2026-12-24 (paid OpenCode quota nearly used). Ask before using paid models.
