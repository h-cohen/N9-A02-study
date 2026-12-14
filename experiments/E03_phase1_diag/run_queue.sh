#!/usr/bin/env bash
# E03_phase1_diag -- launch the full run as a detached, GPU-aware job queue.
#
#   ./experiments/E03_phase1_diag/run_queue.sh            # start (detached)
#   ./experiments/E03_phase1_diag/run_queue.sh --status   # one-shot status
#
# The supervisor (queue_runner.py) starts jobs in dependency order: O-fit, the
# 12 phase-1 trainings (vision A, audio A, vision B, audio B), D0/D1 per
# training seed, then the cross-seed aggregates. It only uses GPUs that are
# idle on 3 samples over 30 s, one job per GPU, and always leaves at least one
# idle GPU untouched. State: experiments/E03_phase1_diag/queue_state.json,
# job logs: experiments/E03_phase1_diag/queue_logs/.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root"
exp="experiments/E03_phase1_diag"
mkdir -p "$exp/queue_logs"

set -a; . ./.env; set +a
: "${N9_CKPT:?N9_CKPT missing from .env}"

if [[ "${1:-}" == "--status" ]]; then
  exec python3 "$exp/queue_runner.py" --status
fi

if [[ -f "$exp/queue_state.json" ]]; then
  pid=$(python3 - "$exp/queue_state.json" <<'PY'
import json, os, sys
try:
    pid = int(json.load(open(sys.argv[1])).get("queue_pid") or 0)
    os.kill(pid, 0)
except Exception:
    pid = 0
print(pid)
PY
)
  if [[ "$pid" != "0" ]]; then
    echo "queue already running: pid $pid ($exp/queue_state.json)"
    exit 0
  fi
fi

setsid nohup python3 "$exp/queue_runner.py" \
  >> "$exp/queue_logs/queue.log" 2>&1 &
pid=$!
echo "$pid" > "$exp/queue_logs/queue.pid"
sleep 2
if kill -0 "$pid" 2>/dev/null; then
  echo "queue started: pid $pid"
else
  echo "queue failed to start; see $exp/queue_logs/queue.log" >&2
  exit 1
fi
