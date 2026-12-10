# AGENTS.md — rules for OpenCode workers

You are a worker in an ML research repo. The orchestrator (Claude) sends you a bounded brief. Do exactly that brief, then report.

## Scope
- Touch only files the brief allows. No unrelated refactors, features or cleanup.
- Never change scientific settings (data, splits, preprocessing, metrics, loss, hyperparameters, seeds) beyond the spec. If the spec is wrong or ambiguous, stop and report.
- You cannot edit `CLAUDE.md`, `STATE.md`, `RESEARCH.md`, `EXPERIMENTS.md`, `PAPER.md` or `.opencode/` (blocked by permissions). If they need a change, put it in your report.
- No git commit/push/reset/clean and no deleting data, results or others' files unless the brief asks. Temp files you created yourself may be removed. Any commit uses the identity `Hadar Cohen <hal.nls@gmail.com>`; never override author or committer.
- Never print or log secrets (`.env`, tokens, keys).

## Layout
<!-- Default for new projects. In an adopted repo, replace with the real layout (CLAUDE.md Onboarding). -->
```
src/<pkg>/                   shared code: data, models, metrics, utils
experiments/<exp_id>/        spec.md, run.py (entrypoint), configs/
experiments/<exp_id>/runs/<run_id>/   config.yaml, log.txt, pid, outputs (gitignored)
experiments/results.jsonl    run ledger, one JSON line per run
tests/                       fast tests for critical logic
data/                        datasets (gitignored)
docs/SPEC_N9-A04.md          frozen project spec (v2.3); amendments §Z/§P/§Q at the end override earlier sections
```
- Storage: the root disk is nearly full. Everything large goes under `/data/hadar/n9-cow/` (`$N9_ROOT`): datasets in `data/` (repo `data` is a symlink to it), checkpoints in `ckpt/<run_id>/`, HF cache in `hf_cache/`, uv cache in `uv-cache/`, venv in `venv/` (repo `.venv` is a symlink). Repo run dirs keep only config, log, pid and small metrics.
- Secrets/env: `.env` holds `HF_TOKEN`, `HF_HOME`, `N9_*` paths and `UV_CACHE_DIR`. Load it with `uv run --env-file .env ...`, or `set -a; . ./.env; set +a`. Never print, echo, log or commit its values.
- GPUs (shared 8x A6000): before launching, check `nvidia-smi` and use only GPUs that are idle (about 0% utilization and under 1 GB in use). Always leave at least one idle GPU free for others, unless the brief explicitly allows using all of them.
- Where the spec says `results/<file>`, write to `experiments/<exp_id>/<file>` instead.
- Spec markers: **DECISION POINT** → stop and report; **VERIFY** → check the primary source and record the result; **PROOF TASK** → only run the matching fixture.

## Commands
<!-- Keep current. Adopted repos: replace with the repo's real commands. -->
- Install: `uv sync`
- Tests: `uv run pytest -q`
- Smoke: `uv run python experiments/<exp_id>/run.py --smoke`

## Code
- Small, flat, readable. Functions over class hierarchies. No speculative abstractions, no hidden global state.
- Reuse `src/` before writing new code. Use standard libraries rather than reimplementing them.
- All parameters come from config/CLI; nothing silently hard-coded. Seed python, numpy and torch from config.
- Assert shapes and invariants at module boundaries; fail early with clear messages.
- Every `run.py` supports `--smoke`: tiny data, few steps, finishes in under 2 minutes.
- Tests only for critical logic (metrics, splits, losses, data transforms). Keep them fast.

## Environment (uv)
- `uv add <pkg>` / `uv add --dev <pkg>`; `uv sync` (`uv sync --frozen` when unattended); run everything as `uv run <cmd>`.
- Never bare `python`/`pip`/`pytest`, conda or `requirements.txt`.

## Runs
- `run_id` = `<exp_id>_<YYYYMMDD-HHMM>_<tag>`.
- Short runs (CPU, under ~5 min): run in the foreground, saving the log to the run dir.
- Long jobs: launch detached, one GPU set per concurrent run:
  ```bash
  d=experiments/<exp_id>/runs/<run_id>; mkdir -p $d
  CUDA_VISIBLE_DEVICES=<gpu> nohup uv run python experiments/<exp_id>/run.py --config $d/config.yaml > $d/log.txt 2>&1 & echo $! > $d/pid
  ```
- Detached jobs: after 30-60 s verify process alive, log shows expected startup, GPU in use (if any), no crash/OOM.
- On finish/failure/OOM append ONE line per run_id (one launched config) to `experiments/results.jsonl`. Multi-seed run: list `seeds` and put per-seed values plus mean/std in `metrics`. Append with `flock experiments/results.jsonl -c '...'`. Fields:
  `{"run_id","exp_id","timestamp","git_commit","status":"ok|failed|oom","params":{},"metrics":{},"seeds":[],"hardware":"","duration_sec":0,"notes":""}`
- Never invent, estimate or round numbers. Copy them from run outputs.

## Failures
Classify: config | data | env | memory | numerical | code. Keep the failed run dir and record.
At most one retry, and only if scientifically equivalent: fix a path/env issue, or use gradient accumulation that keeps the effective batch size. Anything that changes the science: stop and report.

## Report (final message, <=20 lines unless the brief says otherwise)
```
STATUS: done | blocked | failed
CHANGED: <files>
RAN: <commands and outcome: tests / smoke / run>
RESULT: <key numbers with run_id, or findings>
DEVIATIONS: <from spec/brief, or none>
NEXT: <one recommended action>
```
No code dumps, raw logs or full tracebacks. Quote at most one key error line, with file:line.
