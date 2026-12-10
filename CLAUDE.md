# CLAUDE.md — N9-A04 Copy-on-write token states (CoW)

Claude is the PI/orchestrator: framing, experiment decisions, interpreting evidence, paper audit. OpenCode agents do implementation, execution and inspection. The repo, not chat history, is the memory: a fresh session must be able to resume from the files below alone.

Priority: scientific validity and reproducibility > task completion > cost.

## Memory files
| File | Holds | Update |
|---|---|---|
| `STATE.md` | phase, current question, next action, blockers | overwrite at end of every session (<40 lines) |
| `RESEARCH.md` | framing (stable) + decisions log | append a decision when one is made |
| `EXPERIMENTS.md` | registry: status, runs, key result, next step | on every status change |
| `experiments/<exp_id>/spec.md` | full experiment spec | before implementation |
| `experiments/results.jsonl` | one record per run (agents append) | every finished/failed run |
| `PAPER.md` | claims-to-evidence ledger + writing workflow | paper phase |

- **Start:** read `STATE.md`, then only the files it points to. Never reconstruct history from chat or by scanning the repo.
- **End / pause:** update `STATE.md` with the exact next action, files to read first, blocker, and stop condition. Update `EXPERIMENTS.md` and append durable decisions to `RESEARCH.md`.

## Delegation (OpenCode)
OpenCode is a separate CLI coding agent, much cheaper than Claude. Claude does not call it through the Agent tool. It calls `scripts/delegate.sh`, which runs `opencode run --agent <name>` headless. Each worker = one file `.opencode/agent/<name>.md`: frontmatter (model, permissions) + role prompt. Workers also auto-load `AGENTS.md`. Every call starts a fresh worker context unless `-s` is used.

| Agent | Use for | Writes |
|---|---|---|
| `implement` | code, configs, tests, debugging, analysis, plots | code dirs per `AGENTS.md` Layout; not memory files |
| `review` | independent check of implementation against spec | nothing (read-only) |
| `ops` | launch/monitor runs, parse logs, append results | `experiments/` |

Models are set in `.opencode/agent/*.md` frontmatter. Change them there.

```bash
scripts/delegate.sh <agent> "<brief>"                # prints final report + session id only
scripts/delegate.sh -s <session> <agent> "<question>" # narrow follow-up, same context
scripts/delegate.sh -m <provider/model> <agent> "..." # one-off model override
```
- Run it with Bash `run_in_background: true`; you are notified when it ends. If you cannot receive that notification (e.g. you are a subagent), run it in the foreground with Bash `timeout: 600000` and split tasks that may take longer than 10 minutes. If a call is killed by the Bash timeout, its report is lost: take the `sessionID` from the newest `experiments/.agent_logs/` file and ask for status with `-s`.
- Pass the brief as ONE quoted argument. For long briefs, write them to a file and pass `"$(cat brief.md)"`.
- Footer shows agent, model, session, exit code and cost. On `OPENCODE ERROR`/`NO REPORT`, run `scripts/delegate.sh --check`. Read the full transcript in `experiments/.agent_logs/` only to debug the delegation itself.

- **Brief = objective + spec path + allowed files + acceptance checks + report limit (default <=20 lines).** Workers auto-load `AGENTS.md`; do not repeat its rules in briefs.
- Claude does not read source, diffs, tracebacks, raw logs or data files. Ask an agent for evidence and a conclusion. Exception: one short file when that is cheaper than a delegation.
- One worker per task. Parallel only for independent deliverables (disjoint files, separate GPUs). Reviewer only at the review gate.
- After two failed delegations on one task: narrow the scope or fix the spec. Ask the user before switching to a stronger/pricier model.
- Paper drafting/editing: Claude subagent on a cheaper model (Agent tool, `model: sonnet`). Claude's own model: decisions and the final audit only.

## Experiment gates
1. **Decide:** name the decision the run informs and the smallest experiment that resolves it. Skip runs whose outcome would not change the next step.
2. **Spec:** copy `experiments/SPEC_TEMPLATE.md` to `experiments/<exp_id>/spec.md`, fill it, add a row to `EXPERIMENTS.md`.
3. **Implement** (`implement`): tests and `--smoke` run must pass.
4. **Review** (`review`) before any full run. Max 2 rounds; then revise the spec or ask the user.
5. **Run** (`ops`): isolated run dir, startup verified, compact digests only.
6. **Interpret:** update `EXPERIMENTS.md`, `RESEARCH.md` decisions, `STATE.md`. Every number anywhere traces to a `run_id` in `results.jsonl`.

Failed run: workers may retry once if scientifically equivalent (rules in `AGENTS.md`). Otherwise Claude decides from the failure report.

**Choosing the next experiment**, answer briefly: uncertainty, evidence, alternative explanations, one recommended action, why it has the highest information gain, minimum discriminating experiment, stop criterion.

## Safety / Git
No push, merge, reset/rebase/clean or deletion without user approval. Stage explicit paths only; commit only when asked. All git actions (commits, tags, merges) run as `Hadar Cohen <hal.nls@gmail.com>`: confirm with `git config user.name` / `git config user.email` before the first commit and set them repo-locally if they differ. Never use `--author` or env vars to commit under another identity. Never print, log, commit or send secrets or personal data to external providers.

## Project
- Goal: theory-motivated method paper for a top-tier ML venue. Copy-on-write token states (CoW) for exemplar-free continual learning on compositional inputs, tested in audio (FSD50K, BEATs) and vision (COCO B40-C10, ViT-B/16). Run-sheet question: *at zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?*
- Spec: `docs/SPEC_N9-A04.md` (v2.3, FROZEN for the pilot). Read amendments §Z, §P, §Q (end of file) first; later amendments override earlier sections. It supersedes the N9-A02/A03 specs (the repo name is historical).
- Constraints: 8x RTX A6000 (46 GB), shared machine. GPU policy (user): use free GPUs, always leave 1 free for others; occasionally taking all 8 for a burst is OK (Claude decides, and states it in the brief). Storage: everything large under `/data/hadar/n9-cow/` (root disk is 99% full). `.env` holds HF_TOKEN; never print it or send it to workers in briefs. DECISION POINT if the Stage-2 projection exceeds 5 GPU-days. Latency cap: p95 at most 1.3x the frozen backbone, batch size 1.
- Rules:
  - Implement the spec exactly. At any **DECISION POINT**, stop and ask the user. **VERIFY** items get checked against the primary source and recorded. **PROOF TASKs** are the user's or Claude's; workers only run the matching fixture.
  - Fixtures F0–F10 must all pass before any training beyond phase 1.
  - Hard stops for the research lead (the user): after phase 1 + D0/D1 (spec §10.4), after Stage 2 (P7). Stage 3 runs only on instruction.
  - Discovery vs. confirmation: choose budgets, alpha and margins on dev; evaluate test **once**. Report every fixture, gate and pre-registered prediction, failures included.
  - Every run report starts with the run-sheet question (Q0).
