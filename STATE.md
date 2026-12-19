# STATE
Updated: 2026-12-19. Protocol v2.5. HARD STOP for the research lead: read STATUS_POST_G2_PUBLICATION_DECISION.md.

## Phase
v2.5 P0-P8 complete. Nothing running. No GPU jobs. G3 training NOT launched (needs decision).

## Current question
Q0 verbatim (CLAUDE.md) + Q1-Q5 (docs/SPEC_N9-A02_v2.5.md). Recommendation: CONDITIONAL ADVANCE (G3 decisive pilot only, 4.2-4.8 GPU-h, with stop rule).

## Key evidence (dev, G2 = 1 seed)
- Retention OK (E03c). G1 cap FAIL as run; G1b passes vs eager frozen at F=0 only (graphs), fails like-for-like in vision.
- Sparse forks B6 - B2 = -0.41 pp [-0.87,-0.09] vision, 0.00 audio. B3/B4 match CoW. B8 < B2. Learned allocation inert (corrected). Audio adaptation <= frozen head.

## Next actions (only after research-lead decision)
1. If G3 funded: run experiments/G3_prep (decisive pilot H0-H5, `--select-window all`), then stop-rule check.
2. If not: STOP or implement missing exact baselines (docs/BASELINE_REGISTRY.md).

## Read first
STATUS_POST_G2_PUBLICATION_DECISION.md, docs/PUBLICATION_CLAIMS.md, experiments/G2_headroom/report.md, experiments/G3_prep/report.md.

## Budgets
G1/G2 guard 40 GPU-h: ~16.3 used. E03 58.9, E03b ~9.3, E03c 0.8 separate.

## Blockers
Research-lead decisions (see report section "Decisions needed"). Official BEATs checkpoint verification pending (research lead).
