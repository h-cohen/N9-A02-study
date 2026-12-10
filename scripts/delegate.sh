#!/usr/bin/env bash
# Delegate a task to an OpenCode worker agent (defined in .opencode/agent/<agent>.md).
# Runs `opencode run` headless and prints ONLY the agent's final report, plus a footer:
#   -- agent | model | session | exit | tokens | cost | log
#
# Usage:
#   scripts/delegate.sh [-s SESSION_ID] [-m provider/model] <agent> "<brief>"
#   scripts/delegate.sh --check          # setup doctor: opencode, agents, models (no tokens spent)
#   scripts/delegate.sh --check live     # also sends a one-word ping to every agent (few cents)
#
# Full event stream: experiments/.agent_logs/<timestamp>_<agent>_<pid>.jsonl
# Env: OPENCODE_BIN overrides the opencode binary path.
set -uo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

OC=${OPENCODE_BIN:-$(command -v opencode || echo "$HOME/.opencode/bin/opencode")}
die() { echo "ERROR: $*" >&2; exit 2; }
agents() { ls .opencode/agent/*.md 2>/dev/null | xargs -rn1 basename | sed 's/\.md$//' | tr '\n' ' '; }
model_of() { sed -n 's/^model:[[:space:]]*//p' ".opencode/agent/$1.md" | head -1; }

[ -x "$OC" ] || die "opencode not found. Install: curl -fsSL https://opencode.ai/install | bash, then 'opencode auth login'."
command -v python3 >/dev/null || die "python3 not found (needed to parse opencode output)."

# ---------- setup doctor ----------
if [ "${1:-}" = "--check" ]; then
  fail=0
  ok()  { echo "OK    $*"; }
  bad() { echo "FAIL  $*"; fail=1; }
  ok "opencode $("$OC" --version 2>/dev/null) at $OC"
  [ -f AGENTS.md ] && ok "AGENTS.md present (worker rules)" || bad "AGENTS.md missing at repo root"
  [ -n "$(agents)" ] || bad "no agents in .opencode/agent/ (hidden dir: copy it with 'cp -r template/. repo/')"
  loaded=$("$OC" debug agents 2>/dev/null | python3 -c 'import json,sys; print(" ".join(a["id"] for a in json.load(sys.stdin)))' 2>/dev/null)
  models=$("$OC" models 2>/dev/null)
  [ -n "$models" ] || bad "'opencode models' returned nothing: run 'opencode auth login'"
  for a in $(agents); do
    m=$(model_of "$a")
    [[ " $loaded " == *" $a "* ]] || { bad "agent '$a' not loaded by opencode (check frontmatter)"; continue; }
    [ -n "$m" ] || { bad "agent '$a' has no 'model:' line"; continue; }
    grep -qxF "$m" <<<"$models" || { bad "agent '$a' model '$m' not in 'opencode models'"; continue; }
    ok "agent '$a' -> $m"
  done
  if [ "${2:-}" = "live" ] && [ $fail = 0 ]; then
    for a in $(agents); do
      out=$("$0" "$a" "Health check. Reply with exactly: PONG" 2>&1)
      grep -q PONG <<<"$out" && ok "live ping '$a'" || { bad "live ping '$a':"; echo "$out" | sed 's/^/      /'; }
    done
  fi
  [ $fail = 0 ] && echo "All checks passed." || echo "Fix the FAIL lines above before delegating."
  exit $fail
fi

# ---------- delegation ----------
extra=()
model_override=""
while getopts "s:m:" opt; do
  case $opt in
    s) extra+=(--session "$OPTARG") ;;
    m) extra+=(--model "$OPTARG"); model_override=$OPTARG ;;
    *) die "usage: $0 [-s session] [-m provider/model] <agent> \"<brief>\"   |   $0 --check [live]" ;;
  esac
done
shift $((OPTIND - 1))
[ $# -eq 2 ] || die "usage: $0 [-s session] [-m provider/model] <agent> \"<brief>\"  (quote the brief as ONE argument)"
agent=$1 brief=$2
[ -f ".opencode/agent/$agent.md" ] || die "unknown agent '$agent'. Available: $(agents). Run: $0 --check"

mkdir -p experiments/.agent_logs
log="experiments/.agent_logs/$(date +%Y%m%d-%H%M%S)_${agent}_$$.jsonl"
"$OC" run --agent "$agent" --format json ${extra[@]+"${extra[@]}"} "$brief" >"$log" 2>&1
rc=$?

python3 - "$log" "$rc" "$agent" "${model_override:-$(model_of "$agent")}" <<'PY'
import json, sys
path, rc, agent, model = sys.argv[1:5]
session, steps, errors, other = None, [], [], []
tin = tout = 0
cost = 0.0
for line in open(path, errors="replace"):
    try:
        ev = json.loads(line)
    except ValueError:
        if line.strip():
            other.append(line.rstrip())
        continue
    if not isinstance(ev, dict):
        continue
    session = ev.get("sessionID", session)
    kind, part = ev.get("type"), ev.get("part") or {}
    if kind == "step_start":
        steps.append([])
    elif kind == "text" and part.get("text"):
        if not steps:
            steps.append([])
        steps[-1].append(part["text"])
    elif kind == "step_finish":
        tok = part.get("tokens") or {}
        tin += tok.get("input", 0)
        tout += tok.get("output", 0)
        cost += part.get("cost") or 0
    elif kind == "error":
        err = ev.get("error") or {}
        errors.append(err.get("message") or json.dumps(err))
reports = [s for s in steps if s]
if reports:
    print("\n".join(reports[-1]).strip())
for e in errors:
    print(f"OPENCODE ERROR: {e}")
if not reports and not errors:
    print("NO REPORT. Last output lines:")
    print("\n".join(other[-15:]) or "(empty)")
money = f"cost ${cost:.4f}" if cost else "cost n/a (subscription/free plan)"
print(f"\n-- agent {agent} | model {model} | session {session} | exit {rc} | "
      f"tokens in {tin} out {tout} | {money} | log {path}")
PY
exit $rc
