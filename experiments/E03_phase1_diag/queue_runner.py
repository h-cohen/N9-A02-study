#!/usr/bin/env python3
"""E03_phase1_diag -- GPU-aware, dependency-ordered job queue (detached supervisor).

Jobs, in launch priority order:
  1. ``ofit``                 O-fit for both streams (no checkpoint needed).
  2. 12 trainings             vision A, audio A, vision B, audio B (seeds 0,1,2).
  3. ``d0:sS`` / ``d1:sS``    per training seed, once audio-A and vision-A
                              checkpoints of that seed and O-fit exist.
  4. ``d0B:sS``               extra D0 pass that adds the Variant-B checkpoints
                              for that seed (skipped when the D0 pass above
                              already ran with B), budget permitting.
  5. ``aggregate:d0|d1``      ``--aggregate --seeds 0,1,2`` (CPU) at the end.

Rules (AGENTS.md + brief):
  * a GPU is idle when memory.used <= 2048 MiB and utilization <= 10% on 3
    samples over 30 s;
  * we launch only onto idle GPUs, one job per GPU, and never take the last
    idle GPU (at least one idle GPU stays unused by us);
  * poll every 60 s; a failed job is retried once only for CUDA OOM;
  * stop the queue when measured cumulative GPU-hours exceed 75.

The supervisor owns ``queue_state.json``; job stdout/stderr goes to
``queue_logs/<job>_a<attempt>.log`` and supervisor decisions to ``queue.log``.

Usage:
    python3 experiments/E03_phase1_diag/queue_runner.py            # supervise
    python3 experiments/E03_phase1_diag/queue_runner.py --status   # one-shot report
"""

from __future__ import annotations

import datetime as _dt
import glob
import json
import os
import re
import subprocess
import sys
import time

EXP_ID = "E03_phase1_diag"
EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))
QUEUE_LOGS = os.path.join(EXP_DIR, "queue_logs")
STATE_PATH = os.path.join(EXP_DIR, "queue_state.json")
RESULTS_PATH = os.path.join(REPO_ROOT, "experiments", "results.jsonl")
EXP_REL = "experiments/E03_phase1_diag"

MAX_GPU_HOURS = 75.0
PRIOR_GPU_HOURS = 0.0     # GPU-hours already spent before this queue run
POLL_S = 60
GPU_MEM_MAX_MIB = 2048
GPU_UTIL_MAX_PCT = 10.0
GPU_SAMPLES = 3
GPU_SAMPLE_GAP_S = 15
# diag.py build run ids at minute resolution: never launch two diag jobs in the
# same minute (they would share a run dir and clobber records.json).
DIAG_MIN_GAP_S = 61.0
SEEDS = (0, 1, 2)
STREAMS = ("audio", "vision")
TERMINAL = {"done", "failed", "skipped", "blocked", "skipped_budget"}
DEP_OK = {"done"}            # satisfies a dependency
DEP_OK_OPTIONAL = {"done", "skipped"}   # optional recompute deps (d0B, aggregates)

# Rough GPU-hour estimates (timing_projection.json); used for logging and the
# pre-launch budget check of the optional D0-with-B pass only.
EST_GPU_H = {
    ("train", "audio", "A"): 5.0, ("train", "audio", "B"): 1.8,
    ("train", "vision", "A"): 7.5, ("train", "vision", "B"): 2.0,
}


def now_iso():
    return _dt.datetime.now(_dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def log(msg):
    print(f"[{now_iso()}] {msg}", flush=True)


# --------------------------------------------------------------------------- jobs
def build_jobs():
    """Job table in launch priority order (A first, longest first)."""
    jobs = []

    def add(jid, kind, deps=(), gpu=True, **extra):
        job = {"id": jid, "kind": kind, "deps": list(deps), "gpu": gpu,
               "status": "pending", "gpu_id": None, "pid": None, "start": None,
               "end": None, "start_ts": None, "rc": None, "attempts": 0,
               "log": None, "gpu_hours": 0.0, "notes": ""}
        job.update(extra)
        jobs.append(job)

    add("ofit", "ofit", gpu=True, est_gpu_h=0.3)
    for variant in ("A", "B"):
        for stream in ("vision", "audio"):
            for seed in SEEDS:
                add(f"train:{seed}:{stream}:{variant}", "train", stream=stream,
                    variant=variant, seed=seed, est_gpu_h=EST_GPU_H[(("train", stream, variant))])
    for seed in SEEDS:
        a_deps = [f"train:{seed}:audio:A", f"train:{seed}:vision:A", "ofit"]
        add(f"d0:s{seed}", "d0", deps=a_deps, seed=seed, est_gpu_h=2.5)
        add(f"d1:s{seed}", "d1", deps=a_deps, seed=seed, est_gpu_h=1.2)
    for seed in SEEDS:
        add(f"d0B:s{seed}", "d0", seed=seed, optional=True, est_gpu_h=2.5,
            deps=[f"d0:s{seed}", f"train:{seed}:audio:B",
                  f"train:{seed}:vision:B", "ofit"])
    add("aggregate:d0", "aggregate", which="d0", gpu=False,
        deps=[f"d0:s{s}" for s in SEEDS] + [f"d0B:s{s}" for s in SEEDS])
    add("aggregate:d1", "aggregate", which="d1", gpu=False,
        deps=[f"d1:s{s}" for s in SEEDS])
    return jobs


def job_tag(job):
    """train.py tag for a training job (mirrors its run_id suffix)."""
    return f"{job['stream']}{job['variant']}_s{job['seed']}"


def resolve_ckpt(stream, variant, seed):
    root = os.environ.get("N9_CKPT", "")
    if not root:
        return None
    pat = os.path.join(root, "E03",
                       f"{EXP_ID}_*_{stream}{variant}_s{seed}", "best.pt")
    paths = [p for p in glob.glob(pat) if "_smoke" not in p]
    return max(paths, key=os.path.getmtime) if paths else None


def job_cmd(job, state):
    jobs = state["jobs"]
    py = ["uv", "run", "--env-file", ".env", "python",
          os.path.join(EXP_REL, "diag.py")]
    if job["kind"] == "ofit":
        return py + ["--which", "ofit", "--device", "cuda", "--seed", "0"]
    if job["kind"] == "train":
        return ["uv", "run", "--env-file", ".env", "python",
                os.path.join(EXP_REL, "train.py"),
                "--stream", job["stream"], "--variant", job["variant"],
                "--seed", str(job["seed"]), "--device", "cuda"]
    def ckpt_of(stream, variant, seed):
        """Checkpoint of a job in this queue, else the newest existing one."""
        jid = f"train:{seed}:{stream}:{variant}"
        if jid in jobs and jobs[jid].get("ckpt"):
            return jobs[jid]["ckpt"]
        return resolve_ckpt(stream, variant, seed)

    if job["kind"] in ("d0", "d1"):
        seed = job["seed"]
        ck_a = {s: ckpt_of(s, "A", seed) for s in STREAMS}
        cmd = py + ["--which", job["kind"], "--seed", str(seed),
                    "--device", "cuda",
                    "--ckpt-audio-a", ck_a["audio"],
                    "--ckpt-vision-a", ck_a["vision"]]
        if job["kind"] == "d0":
            ck_b = {s: ckpt_of(s, "B", seed) for s in STREAMS}
            if all(ck_b.values()):
                cmd += ["--ckpt-audio-b", ck_b["audio"],
                        "--ckpt-vision-b", ck_b["vision"]]
        return cmd
    if job["kind"] == "aggregate":
        return py + ["--which", job["which"], "--aggregate",
                     "--seeds", ",".join(str(s) for s in SEEDS),
                     "--device", "cpu"]
    raise ValueError(job["kind"])


# ----------------------------------------------------------------------- GPUs
def gpu_sample():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True)
    stats = {}
    for line in out.strip().splitlines():
        idx, mem, util = (x.strip() for x in line.split(","))
        stats[int(idx)] = (float(mem), float(util))
    return stats


def idle_gpus():
    """GPUs idle on all 3 samples over 30 s."""
    samples = []
    for k in range(GPU_SAMPLES):
        samples.append(gpu_sample())
        if k < GPU_SAMPLES - 1:
            time.sleep(GPU_SAMPLE_GAP_S)
    idxs = set(samples[0])
    for s in samples[1:]:
        idxs &= set(s)
    idle = [i for i in sorted(idxs)
            if all(s[i][0] <= GPU_MEM_MAX_MIB and s[i][1] <= GPU_UTIL_MAX_PCT
                   for s in samples)]
    return idle, samples[-1]


# ---------------------------------------------------------------------- state
def save_state(state):
    state["updated_at"] = now_iso()
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_PATH)


def load_state():
    with open(STATE_PATH) as f:
        return json.load(f)


def gpu_hours(state, include_running=True):
    total = sum(j.get("gpu_hours", 0.0) for j in state["jobs"].values())
    if include_running:
        now = time.time()
        for j in state["jobs"].values():
            if j["status"] == "running" and j.get("gpu_id") is not None \
                    and j.get("start_ts"):
                total += (now - j["start_ts"]) / 3600.0
    return total


def running_jobs(state):
    return {jid: j for jid, j in state["jobs"].items() if j["status"] == "running"}


def deps_satisfied(job, jobs):
    for dep in job["deps"]:
        st = jobs[dep]["status"]
        allowed = DEP_OK_OPTIONAL if (job.get("optional") or job["kind"] == "aggregate") \
            else DEP_OK
        if st not in allowed:
            return False
    return True


def deps_blocked(job, jobs):
    for dep in job["deps"]:
        st = jobs[dep]["status"]
        allowed = DEP_OK_OPTIONAL if (job.get("optional") or job["kind"] == "aggregate") \
            else DEP_OK
        if st in ("failed", "blocked", "skipped_budget"):
            return f"{dep} {st}"
    return None


# -------------------------------------------------------------------- launching
def launch(state, procs, job, gpu):
    job["attempts"] += 1
    tag = job["id"].replace(":", "_")
    log_path = os.path.join(QUEUE_LOGS, f"{tag}_a{job['attempts']}.log")
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
    cmd = job_cmd(job, state)
    fh = open(log_path, "ab")
    try:
        proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env,
                                stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    finally:
        fh.close()
    procs[job["id"]] = proc
    job.update({"status": "running", "gpu_id": gpu, "pid": proc.pid,
                "start": now_iso(), "start_ts": time.time(), "rc": None,
                "log": os.path.relpath(log_path, REPO_ROOT), "end": None})
    used_b = bool(job.get("ckpt_b_used"))
    log(f"LAUNCH {job['id']} gpu={gpu if gpu is not None else 'cpu'} "
        f"pid={proc.pid} attempt={job['attempts']}"
        + (" (with variant-B ckpts)" if used_b else ""))
    if job["kind"] != "train":
        state["last_diag_launch_ts"] = time.time()


def tail_text(path, nbytes=12000):
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            f.seek(max(0, size - nbytes))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


OOM_RE = re.compile(r"CUDA out of memory|OutOfMemoryError|out of memory",
                    re.IGNORECASE)


def pick_error_line(txt):
    for line in reversed(txt.splitlines()):
        s = line.strip()
        if s and re.search(r"Error|error|Traceback|FAILED|assert", s):
            return s[:300]
    lines = [l.strip() for l in txt.splitlines() if l.strip()]
    return lines[-1][:300] if lines else ""


def complete(state, procs, job, rc):
    job["end"] = now_iso()
    job["rc"] = rc
    dur = time.time() - (job.get("start_ts") or time.time())
    job["duration_sec"] = round(dur, 1)
    if job.get("gpu_id") is not None:
        job["gpu_hours"] = round(dur / 3600.0, 4)
    procs.pop(job["id"], None)
    job["pid"] = None
    job["ckpt_b_used"] = job.get("ckpt_b_used", False)

    if rc == 0:
        if job["kind"] == "train":
            ck = resolve_ckpt(job["stream"], job["variant"], job["seed"])
            if not ck:
                job.update(status="failed", notes="rc=0 but no checkpoint found")
                log(f"DONE {job['id']}? no checkpoint under $N9_CKPT/E03 -> failed")
                job["end"] = now_iso()
                return
            job["ckpt"] = ck
        job["status"] = "done"
        log(f"DONE {job['id']} rc=0 dur={dur/60:.1f}min gpu={job.get('gpu_id')} "
            f"run_gpu_h={gpu_hours(state):.2f} "
            f"total_incl_prior={float(state.get('prior_gpu_hours') or 0) + gpu_hours(state):.2f}")
        if job["id"].startswith("d0:s") and job.get("ckpt_b_used"):
            b = state["jobs"].get(f"d0B:s{job['seed']}")
            if b and b["status"] == "pending":
                b.update(status="skipped",
                         notes="variant-B ckpts already included in the D0 pass")
                log(f"SKIP {b['id']} (B included in {job['id']})")
        return

    txt = tail_text(os.path.join(REPO_ROOT, job["log"] or ""))
    transient = bool(OOM_RE.search(txt))
    job["error_line"] = pick_error_line(txt)
    if transient and job["attempts"] < 2:
        job.update(status="pending", notes="retry after CUDA OOM (transient)")
        log(f"RETRY {job['id']} rc={rc} (CUDA OOM); scheduling one retry")
    else:
        job["status"] = "failed"
        how = "transient OOM, retry exhausted" if transient else "non-transient"
        job["notes"] = how
        log(f"FAIL {job['id']} rc={rc} ({how}) :: {job.get('error_line','')[:160]}")


# --------------------------------------------------------------------- resume
def resume_from_results(state):
    """Mark training jobs done if a matching successful non-smoke run exists."""
    if not os.path.exists(RESULTS_PATH):
        return
    done = {}
    with open(RESULTS_PATH) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("exp_id") != EXP_ID or rec.get("status") != "ok":
                continue
            p = rec.get("params") or {}
            if p.get("smoke") or p.get("variant") not in ("A", "B"):
                continue
            done[(p.get("stream"), p.get("variant"), p.get("seed"))] = rec["run_id"]
    for job in state["jobs"].values():
        if job["kind"] != "train" or job["status"] != "pending":
            continue
        key = (job["stream"], job["variant"], job["seed"])
        ck = resolve_ckpt(*key)
        if key in done and ck:
            job.update(status="done", ckpt=ck,
                       notes=f"resumed: {done[key]}")
            log(f"RESUME {job['id']} -> {done[key]}")


# ----------------------------------------------------------------------- loop
def selected_jobs():
    """Jobs requested via ``--jobs a,b`` (or E03_QUEUE_JOBS); None = all."""
    spec = os.environ.get("E03_QUEUE_JOBS", "")
    for k, arg in enumerate(sys.argv):
        if arg == "--jobs" and k + 1 < len(sys.argv):
            spec = sys.argv[k + 1]
        elif arg.startswith("--jobs="):
            spec = arg.split("=", 1)[1]
    want = [x.strip() for x in spec.split(",") if x.strip()]
    return set(want) if want else None


def filter_jobs(jobs, only):
    """Keep ``only`` and treat deps outside the selection as satisfied."""
    if only is None:
        return jobs
    unknown = only - {j["id"] for j in jobs}
    if unknown:
        raise SystemExit(f"unknown job ids: {sorted(unknown)}")
    kept = []
    for j in jobs:
        if j["id"] not in only:
            continue
        j = dict(j)
        j["deps"] = [d for d in j["deps"] if d in only]
        kept.append(j)
    return kept


def init_state():
    only = selected_jobs()
    jobs = {j["id"]: j for j in filter_jobs(build_jobs(), only)}
    if only is not None:
        log(f"job filter: {len(jobs)} jobs -> {sorted(jobs)}")
        # Dependencies outside the selection (e.g. completed trainings) are
        # reused from the previous queue state so checkpoints still resolve.
        prev = None
        if os.path.exists(STATE_PATH):
            try:
                prev = load_state()
            except Exception:  # noqa: BLE001
                prev = None
        if prev:
            for job in list(jobs.values()):
                for dep in job["deps"]:
                    if dep in jobs or dep not in prev["jobs"]:
                        continue
                    old = dict(prev["jobs"][dep])
                    old.update({"deps": [], "status": "done", "pid": None,
                                "notes": f"reused from previous queue ({old.get('ckpt')})"})
                    jobs[dep] = old
    return {
        "exp_id": EXP_ID,
        "queue_pid": os.getpid(),
        "queue_status": "running",
        "started_at": now_iso(),
        "updated_at": now_iso(),
        "repo_root": REPO_ROOT,
        "gpu_rule": ("idle = memory.used <= 2048 MiB and util <= 10% on 3 samples "
                     "over 30 s; one job per GPU; never take the last idle GPU"),
        "poll_sec": POLL_S,
        "max_gpu_hours": MAX_GPU_HOURS,
        "prior_gpu_hours": PRIOR_GPU_HOURS,
        "gpu_hours_total": 0.0,
        "budget_stop": False,
        "last_diag_launch_ts": 0.0,
        "idle_gpus_last_sample": None,
        "gpus_in_use": [],
        "jobs": jobs,
    }


def poll_once(state, procs):
    jobs = state["jobs"]

    # 1. reap.
    for jid in list(procs):
        rc = procs[jid].poll()
        if rc is not None:
            complete(state, procs, jobs[jid], rc)

    # 2. budget guard.
    prior = float(state.get("prior_gpu_hours") or 0.0)
    gh = gpu_hours(state)
    state["gpu_hours_total"] = round(gh, 3)
    if not state["budget_stop"] and prior + gh > MAX_GPU_HOURS:
        state["budget_stop"] = True
        log(f"BUDGET STOP: prior {prior:.2f} + measured {gh:.2f} GPU-h "
            f"> {MAX_GPU_HOURS}")
        for j in jobs.values():
            if j["status"] == "pending":
                j.update(status="skipped_budget",
                         notes=f"queue stopped at {gh:.2f} GPU-h")
    state["gpus_in_use"] = sorted({j["gpu_id"] for j in jobs.values()
                                   if j["status"] == "running"
                                   and j["gpu_id"] is not None})

    # 3. dependency failures -> blocked.
    for j in jobs.values():
        if j["status"] == "pending":
            why = deps_blocked(j, jobs)
            if why:
                j.update(status="blocked", notes=f"dependency {why}")
                log(f"BLOCKED {j['id']} ({why})")

    # 4. GPU jobs.
    gpu_ready = [j for j in jobs.values()
                 if j["status"] == "pending" and j["gpu"]
                 and deps_satisfied(j, jobs)]
    if gpu_ready:
        idle, last = idle_gpus()
        state["idle_gpus_last_sample"] = idle
        assigned = {j["gpu_id"] for j in jobs.values()
                    if j["status"] == "running" and j["gpu_id"] is not None}
        free = [g for g in idle if g not in assigned]
        slots = max(0, len(free) - 1)   # keep the last idle GPU unused by us
        log(f"idle={idle} ours={sorted(assigned)} free={free} slots={slots} "
            f"gpu_ready={[j['id'] for j in gpu_ready]}")
        for j in gpu_ready:
            if slots <= 0:
                break
            if prior + gpu_hours(state) > MAX_GPU_HOURS:
                break
            if j.get("optional") and prior + gpu_hours(state) \
                    + (j.get("est_gpu_h") or 3.0) > MAX_GPU_HOURS:
                j.update(status="skipped", notes="budget headroom too small")
                log(f"SKIP {j['id']} (budget headroom)")
                continue
            gpu = free.pop(0)
            slots -= 1
            if j["kind"] in ("d0", "d1"):
                gap = time.time() - state.get("last_diag_launch_ts", 0.0)
                if gap < DIAG_MIN_GAP_S:
                    log(f"HOLD {j['id']} (diag run_id minute collision guard)")
                    free.insert(0, gpu)
                    slots += 1
                    break
                if j["kind"] == "d0":
                    seed = j["seed"]
                    j["ckpt_b_used"] = all(
                        jobs.get(f"train:{seed}:{s}:B", {}).get("ckpt")
                        for s in STREAMS)
            launch(state, procs, j, gpu)
    else:
        state["idle_gpus_last_sample"] = None

    # 5. CPU jobs (aggregates): one at a time, no GPU accounting.
    cpu_running = any(j["kind"] == "aggregate" and j["status"] == "running"
                      for j in jobs.values())
    if not cpu_running:
        for j in jobs.values():
            if j["status"] == "pending" and j["kind"] == "aggregate" \
                    and deps_satisfied(j, jobs):
                gap = time.time() - state.get("last_diag_launch_ts", 0.0)
                if gap < DIAG_MIN_GAP_S:
                    break
                launch(state, procs, j, None)
                break

    save_state(state)


def is_finished(state, procs):
    if procs:
        return False
    return all(j["status"] in TERMINAL for j in state["jobs"].values())


def _arg_value(name, default=None):
    for k, arg in enumerate(sys.argv):
        if arg == name and k + 1 < len(sys.argv):
            return sys.argv[k + 1]
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
    return default


def main():
    global MAX_GPU_HOURS, PRIOR_GPU_HOURS
    os.makedirs(QUEUE_LOGS, exist_ok=True)
    if not os.environ.get("N9_CKPT"):
        raise SystemExit("N9_CKPT is not set (source .env via run_queue.sh)")
    if os.path.exists(STATE_PATH):
        try:
            old = load_state()
            pid = int(old.get("queue_pid") or 0)
            os.kill(pid, 0)
            raise SystemExit(f"queue already running (pid {pid})")
        except (ProcessLookupError, ValueError, TypeError):
            pass
        except PermissionError:
            raise SystemExit("queue pid exists")
    MAX_GPU_HOURS = float(_arg_value("--max-gpu-hours", MAX_GPU_HOURS))
    PRIOR_GPU_HOURS = float(_arg_value("--prior-gpu-hours", PRIOR_GPU_HOURS))
    state = init_state()
    if "--no-resume" not in sys.argv:
        resume_from_results(state)
    save_state(state)
    log(f"queue start pid={os.getpid()} gpu_cap={MAX_GPU_HOURS}h "
        f"prior={PRIOR_GPU_HOURS:.2f}h jobs={len(state['jobs'])} poll={POLL_S}s")

    procs = {}
    while True:
        poll_once(state, procs)
        if is_finished(state, procs):
            break
        time.sleep(POLL_S)

    counts = {}
    for j in state["jobs"].values():
        counts[j["status"]] = counts.get(j["status"], 0) + 1
    state["queue_status"] = "stopped_budget" if state["budget_stop"] else "finished"
    state["finished_at"] = now_iso()
    save_state(state)
    log(f"queue {state['queue_status']} gpu_hours={gpu_hours(state):.2f} "
        f"counts={counts}")


def status_report():
    state = load_state()
    pid = int(state.get("queue_pid") or 0)
    alive = False
    try:
        os.kill(pid, 0)
        alive = True
    except OSError:
        pass
    counts = {}
    for j in state["jobs"].values():
        counts[j["status"]] = counts.get(j["status"], 0) + 1
    print(f"queue pid={pid} alive={alive} status={state.get('queue_status')} "
          f"gpu_hours={gpu_hours(state, include_running=True):.2f}/"
          f"{state.get('max_gpu_hours')} updated={state.get('updated_at')}")
    print(f"jobs: {counts}")
    for j in state["jobs"].values():
        if j["status"] == "running":
            el = (time.time() - (j.get("start_ts") or time.time())) / 60.0
            print(f"  RUNNING {j['id']} gpu={j.get('gpu_id')} {el:.0f}min "
                  f"log={j.get('log')}")
        elif j["status"] in ("failed", "blocked"):
            print(f"  {j['status'].upper()} {j['id']} rc={j.get('rc')} "
                  f"{j.get('notes','')}")
    try:
        st = gpu_sample()
        idle = [i for i, (m, u) in sorted(st.items())
                if m <= GPU_MEM_MAX_MIB and u <= GPU_UTIL_MAX_PCT]
        print("gpu mem/util: " + " ".join(f"{i}:{int(m)}MiB/{int(u)}%"
                                          for i, (m, u) in sorted(st.items())))
        print(f"idle_now={idle} (single sample; queue requires 3/30 s)")
    except Exception as e:  # noqa: BLE001
        print(f"nvidia-smi unavailable: {e}")


if __name__ == "__main__":
    if "--status" in sys.argv:
        status_report()
    else:
        main()
