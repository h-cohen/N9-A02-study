# STATE
<!-- Overwrite, don't append. Keep under 40 lines. A fresh session must be able to resume from this file alone. -->
Updated: 2026-12-10

## Phase
Stage 0–1: E00 done (downloads still running); E02 part A (versioned pass + F0/F2/F3/F7) with the implement worker.

## Current question / hypothesis
Run-sheet (Q0): at zero backward drift and a fixed latency budget, does sparse access to historical patch states (CoW-F) buy more new-class accuracy than the strongest exact baseline? Spec: `docs/SPEC_N9-A04.md` v2.3.

## Latest evidence (one line each: run_id or artifact -> finding)
- E00 verify.md (review pass-with-notes): BEATs n=496 @10 s, pos_conv k=128 front end before attn (T1 input = encoder LN output), rel-bias reusable from original-index diffs; ViT n=196+CLS; P2 table unchanged.
- Downloads: FSD50K PID 753287, COCO PID 753795 -> /data/hadar/n9-cow/data (multi-hour; logs in experiments/E00_setup/runs/).

## Next action
- Task: read the E02 part A report (if it was lost: newest experiments/.agent_logs/ implement session, ask with -s). Then part B (F1, F4–F6, F8–F10), then the review gate.
- Decision it informs: whether training beyond phase 1 may start (all of F0–F10 pass).
- Read first: experiments/E02_fixtures/spec.md, RESEARCH.md decisions log.
- Done when: F0–F10 pass on both backbones, review approved.
- Stop / ask user if: a fixture fails after one debugging pass, or the spec is ambiguous.
- In parallel when FSD50K finishes: spec E01_compositions (audio part; vision waits on the class order).

## Blockers / open questions (need the user)
- COCO B40-C10 class order: L3A VOC-first (recommended primary) vs alphabetical (MULTI-LANE). This blocks E01 vision.
- A-fg: recommend exclude (no clean licensed isolated-call source).
- Confirm provisional decisions in RESEARCH.md: 10 s FSD50K inputs; no CLS / register handling.
- §11 freeze defaults: confirm before E03.
- BEATs official checkpoint: OneDrive needs a signed-in browser download to /data/hadar/n9-cow/ckpt/beats_official/ to verify the HF mirror.
- GPU policy: idle GPUs only, keep 1 free; all 8 only for occasional bursts.
