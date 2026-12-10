# STATE
<!-- Overwrite, don't append. Keep under 40 lines. A fresh session must be able to resume from this file alone. -->
Updated: 2026-12-10

## Phase
Onboarding done; pre-implementation (Stage 0, E00_setup).

## Current question / hypothesis
Run-sheet (Q0): at zero backward drift and a fixed latency budget, does sparse access to historical patch states (CoW-F) buy more new-class accuracy than the strongest exact baseline? Spec: `docs/SPEC_N9-A04.md` v2.3.

## Latest evidence (one line each: run_id or artifact -> finding)
- `scripts/delegate.sh --check live` -> all 3 workers OK (implement: deepseek-v4-pro, ops: deepseek-v4.1-flash, review: glm-5.4).
- No code yet; repo has the template plus the spec.

## Next action
- Task: write experiments/E00_setup/spec.md, then delegate to `implement`: uv project skeleton, load BEATs + ViT-B/16, VERIFY items in spec §4.1 (patch layout, token counts, relative-position bias, front-end mixing), COCO B40-C10 split file, FSD50K class lists -> experiments/E00_setup/verify.md.
- Decision it informs: the P2 exposure table and history-test budgets; whether the read rule can be implemented on the backbones as-is.
- Read first: CLAUDE.md, docs/SPEC_N9-A04.md (§Q, §P, §Z, then §1, §4, §5, §10, §11).
- Done when: verify.md complete, P2 table recomputed, data on disk with checksums.
- Stop / ask user if: any DECISION POINT is reached (§11 defaults, A-fg, alternative backbone).

## Blockers / open questions
- **Disk**: / is 99% full (12 GB free). FSD50K + COCO need roughly 60+ GB. Where do the datasets and checkpoints live? Is there another mount?
- Confirm the §11 freeze defaults (cumulative adapter, ViT-B/16 AugReg, A-fg conditional, margins, 1.3x latency cap, calibration off).
- Which GPUs on this shared 8x A6000 box may be used?
