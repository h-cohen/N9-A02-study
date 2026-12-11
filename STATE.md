# STATE
<!-- Overwrite, don't append. Keep under 40 lines. A fresh session must be able to resume from this file alone. -->
Updated: 2026-12-10

## Phase
Stage 0–1. In flight (3 workers): E02 review-round-1 fixes (implement, session ses_d9e12f84bffe4p0R8o0p33ZQpz); E01 part A review; E01 part B renders (implement, session ses_d9d976943ffemaw7xiG5DbvPye).

## Current question / hypothesis
Run-sheet (Q0): at zero backward drift and a fixed latency budget, does sparse access to historical patch states (CoW-F) buy more new-class accuracy than the strongest exact baseline? Spec: `docs/SPEC_N9-A04.md` v2.3.

## Latest evidence (one line each: run_id or artifact -> finding)
- E00 (pass-with-notes): BEATs n=496 @10 s, pos_conv front end; ViT n=196; P2 table unchanged. FSD50K (MD5 ok, 40,966/10,231) and COCO (118,287/5,000) on disk under /data/hadar/n9-cow/data.
- E02_fixtures_20261210-2338_full: F0–F9 passed in fp32, but review R1 found a pool-head bug, a non-genuine F6 and F8 latency unimplemented -> fixes running (fp64 fixtures).
- E01_compositions_20261211-0104_partA: 50-class A-gen stream fixed; pairs audio 38/38, vision 81/90.

## Next action
- Task: collect the three reports. E02 -> review round 2 (the last; if it fails, revise the spec). E01 -> apply part A review findings, then review part B.
- Then: F8 latency on an idle GPU; re-run E02 at a clean commit; spec E03_phase1_diag (phase-1 ckpts 2 variants x 3 seeds x 2 streams, D0, D1, epoch timing + GPU-day projection) -> STOP for user after E03.
- Read first: EXPERIMENTS.md, RESEARCH.md decisions (2026-12-10/11), experiments/E0{1,2}_*/spec.md.
- Stop / ask user if: E02 fails review round 2; the Stage-2 projection exceeds 5 GPU-days.

## Blockers / open questions
- None blocking. All DECISION POINTs so far resolved (RESEARCH.md 2026-12-10, items a–e).
- Not blocking: official BEATs checkpoint identity (user signed-in download to /data/hadar/n9-cow/ckpt/beats_official/); F8 latency needs an idle GPU.
- GPU policy: idle GPUs only, keep 1 free; all 8 only for occasional bursts.
