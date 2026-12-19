# N9-A02 (formerly N9-A04) · Protocol changes

The method is **N9-A02** from 2026-12-14 on. Documents written before that date call it **N9-A04**; their text is kept as written. Run IDs, tags and file hashes are never rewritten.

| Date | Version | Change | Motivation | Evidence available when decided | Decided by |
|---|---|---|---|---|---|
| 2026-12-10 | v2.0 → v2.3 | Method and pilot spec; frozen for the pilot | Four external review rounds and Codex | None (no runs) | Research lead |
| 2026-12-14 | v2.4 | E03 evidence freeze and blocking split audit; D0/D1 re-reports; three selectors kept apart; new **candidate** arm CoW-RS (read selection); feasibility ladder; secondary state-saving criterion (−0.5 mAP); ALMA/L3A analytic heads as references; claims track (CoW-FC) deferred. **No v2.3 test, threshold or primary arm changed** | Reviewer proposal after the interim E03 status; CoW-RS makes the per-position historical read a learned choice | E03 interim (`STATUS_2026-12-14.md`): exactness, D1 3 seeds, D0 seed 0, phase-1 checkpoints. **No phase-2 or phase-3 acquisition result existed** | Research lead, on review |
| 2026-12-14 | v2.4.1 | Gates G0–G5; integrity-audit outcome table; source-ID independence across roles; secondary audio-reversal analysis; cheap phase-3 history diagnostic not gated on phase-2; separate spec files; ID reconciled to N9-A02 | Final review: freeze the architecture and gather evidence | Same as v2.4 | Research lead, on review |
| 2026-12-19 | v2.5 | PROSPECTIVE amendment after the G1 latency failure: G1 hard stop lifted, G2 independent of G1, bounded G1b optimisation, snapshot validation E03c, dependence-aware CIs, G3 preparation, new questions Q1-Q5 (Q0 and the 1.3x cap unchanged; G1 FAIL preserved) | G1 packed latency FAIL (vision ~8.1x, audio ~3.7x); research-lead directive | Compute only within the 40 GPU-h G1/G2 guard (+5 GPU-h G1b) | Research lead |


## Decisions at the E03 stop (2026-12-14, research lead)

1. **Audio phase-1 adaptation is flat:** accepted as is. No phase-1 recipe probe on the same dev data. Audio is kept, and its headroom is tested at G2 on the phase-2 classes.
2. **O-fit:** kept as specified. Reported as a negative result. No further investment, since CoW-FC is deferred.
3. **Commit and push:** yes, before any branching. Tag the E03 state.
4. **Official BEATs checkpoint:** to be downloaded by the research lead (needs a sign-in). Verify the mirror against it when available.

## Rule

Any later change gets a row here **before** the runs it affects. A change made after seeing the outcome it affects is marked **post hoc**.
