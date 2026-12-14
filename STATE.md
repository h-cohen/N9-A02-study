# STATE
<!-- Overwrite, don't append. Keep under 40 lines. A fresh session must be able to resume from this file alone. -->
Updated: 2026-12-14 18:20 UTC (all jobs STOPPED by the user for a clean handoff)

## Phase
Stage 1 (spec §10.4), finishing E03. Nothing is running: the E03 queue (experiments/E03_phase1_diag/queue_runner.py) was stopped, queue_state.json status=stopped_by_user. After E03 -> report + HARD STOP for the user.

## Current question / hypothesis
Q0: at zero backward drift and a fixed latency budget, does sparse access to historical patch states (CoW-F) buy more new-class accuracy than the strongest exact baseline? Spec: `docs/SPEC_N9-A04.md` v2.3.

## Read first
1. `reports/STATUS_2026-12-14.md`: full status, results, risks, the user's decisions at the stop.
2. `EXPERIMENTS.md` row E03; `experiments/E03_phase1_diag/spec.md`; `RESEARCH.md` entries from 2026-12-11 on.

## Latest evidence
- All 12 phase-1 checkpoints are valid. Best dev mAP: vision A 0.795 / B 0.701; audio A 0.524 / B 0.526 (no adaptation gain in audio).
- D1, 3 seeds (aggregate run E03_phase1_diag_20261214-0923_aggregate_d1): full-attention leak audio 0.68, vision 0.18 mean |Δlogit|; CoW read rule exactly 0.
- D0 done for seeds 0 and 1 (runs E03_phase1_diag_20261214-1501_d0, -1623_d0). Seed 0: oracle claims recover ~58% (vision) / ~26% (audio) of physical loss; O-fit claims hurt in vision (+0.054), no better than random.

## Next action
1. Relaunch the remaining queue jobs: d0:s2, d0B:s0-2, aggregate:d0. Command: `experiments/E03_phase1_diag/run_queue.sh` with `--no-resume` and only those jobs (see queue_runner.py args; the last launch used `--prior-gpu-hours 48.4 --max-gpu-hours 75`; GPU-h used since then: 2.76). Status: `./experiments/E03_phase1_diag/run_queue.sh --status`. Keep the GPU rule (idle only, always leave one idle).
2. Start a background watcher on queue_state.json (key `queue_status`, plus check that queue_pid is alive) so completion is noticed.
3. When done: write experiments/E03_phase1_diag/report.md (Q0 first; dev mAPs, D1, D0 for 3 seeds with CIs, O-fit vs oracle vs random, audio strata). Update EXPERIMENTS.md, then HARD STOP for the user (decisions are listed in STATUS_2026-12-14.md §8).
- Housekeeping: diag.py writes huge per-pair arrays into results.jsonl metrics (~3 MB/line, lines 120-123). Fix the writer to put them in the run dir (keep results.jsonl compact); do not edit old lines.

## Blockers / open questions
- None blocking. Waiting on the user at the E03 stop: audio adaptation probe? O-fit replacement for CoW-FC?
- E02b packed inference is required before any latency claim (reference pass 36-150x frozen).
- Workers: implement + ops on opencode-go/deepseek-v4.1-flash, review on opencode-go/minimax-m3.1-flash (the user's choice; monthly quota resets 2026-12-24).
- Not pushed: commits after 69e409c are local only, until the user approves a push.
