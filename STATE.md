# STATE
Updated: 2026-12-19. Protocol v2.5 (research-lead directive) in force. Spec: docs/SPEC_N9-A02_v2.5.md (on top of v2.4.1; v2.3 frozen for provenance).

## Phase
v2.5 program P0-P8. Done: E03, G0 (row 1), E03b, G1 (correct, latency cap FAILED: vision ~8.1x, audio ~3.7x). Hard stop for the research lead only after STATUS_POST_G2_PUBLICATION_DECISION.md.

## Current question
Q0 verbatim (CLAUDE.md) + Q1-Q5 (docs/SPEC_N9-A02_v2.5.md). Primary arm CoW-F fixed-latest; candidate CoW-RS; CoW-FC/O-fit deferred.

## Next actions (priority order)
P0 archive (this commit, tag pre-v2.5) -> P1 E03c snapshot validation (A vs genuine fork-only D) -> P2 statistical dependence + data-access audit -> P3 G1b (<=5 GPU-h) -> P4/5 G2 vision -> P6 G2 audio -> P7 G3 prep (no training) -> P8 report.

## Read first
reports/STATUS_2026-12-19.md, docs/SPEC_N9-A02_v2.5.md, docs/PUBLICATION_CLAIMS.md, experiments/E02b_packed/report.md.

## Budgets
G1/G2 guard 40 GPU-h combined (used ~0.4 so far); G1b <=5 GPU-h extra, 48 h engineering. E03 58.9 GPU-h ledger separate; E03b ~7 + 2.27 duplicate.

## Stop conditions
Snapshot-retention violation; new train/dev/test contamination; GPU-h guard; a required change invalidating a frozen claim; unfair comparison. NOT: latency still failing, baseline beating CoW, audio flat.

## Blockers
None. No test split access. No G3 training. No full multi-phase matrix.
