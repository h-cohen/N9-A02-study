"""Shared helpers for G1b optimisation experiments.

GPU rule (spec): physical GPU 6 only via CUDA_VISIBLE_DEVICES=6, and ONLY when
no other process is on GPU 6.  Timing helpers wait for GPU 6 to be free and
verify exclusive use before/after each block; contention snapshots are logged.
"""

from __future__ import annotations

import datetime
import fcntl
import json
import math
import os
import subprocess
import time

import torch
import torch.nn as nn


# ----------------------------------------------------------------- GPU rule

def _run_smi(args):
    try:
        return subprocess.run(args, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return ""


def gpu6_uuid():
    out = _run_smi(["nvidia-smi", "--query-gpu=index,uuid",
                    "--format=csv,noheader"])
    for line in out.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and int(parts[0]) == 6:
            return parts[1]
    return None


def compute_apps():
    out = _run_smi(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
                    "--format=csv,noheader,nounits"])
    apps = []
    for line in out.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            apps.append({"pid": int(parts[0]), "gpu_uuid": parts[1],
                         "used_mib": float(parts[2])})
        except ValueError:
            pass
    return apps


def gpu6_apps(exclude_pids=()):
    u = gpu6_uuid()
    if u is None:
        return []
    ex = set(exclude_pids)
    return [a for a in compute_apps()
            if a["gpu_uuid"] == u and a["pid"] not in ex]


def gpu_snapshot():
    gpu_out = _run_smi(["nvidia-smi",
                        "--query-gpu=index,utilization.gpu,memory.used,uuid",
                        "--format=csv,noheader,nounits"])
    gpus = []
    for line in gpu_out.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            gpus.append({"index": int(parts[0]), "util_pct": float(parts[1]),
                         "mem_mib": float(parts[2]), "uuid": parts[3]})
        except ValueError:
            pass
    apps = compute_apps()
    return {"timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "gpus": gpus, "apps": apps}


def wait_gpu6_free(timeout_s=6 * 3600, poll_s=20, log_fn=print,
                   own_pid=None):
    """Block until no other process is on physical GPU 6.

    Returns True when free, False on timeout.  Logs each wait interval.
    """
    own = os.getpid() if own_pid is None else own_pid
    t0 = time.time()
    last_log = 0.0
    while True:
        apps = gpu6_apps(exclude_pids=[own])
        if not apps:
            return True
        now = time.time()
        if now - last_log >= 30 or last_log == 0.0:
            log_fn(f"[gpu6-wait] {datetime.datetime.now():%H:%M:%S} "
                   f"waiting; other process(es) on GPU6: "
                   f"{[(a['pid'], a['used_mib']) for a in apps]}")
            last_log = now
        if timeout_s is not None and now - t0 > timeout_s:
            log_fn("[gpu6-wait] timeout waiting for GPU6")
            return False
        time.sleep(poll_s)


def assert_gpu6_exclusive(own_pid=None):
    """Raise if another process uses GPU6; return list of own/other apps."""
    own = os.getpid() if own_pid is None else own_pid
    others = gpu6_apps(exclude_pids=[own])
    if others:
        raise RuntimeError(
            f"GPU6 is shared with other process(es): "
            f"{[(a['pid'], a['used_mib']) for a in others]}")
    return gpu6_apps()


def setup_cuda_gpu6(require_free=True, wait_timeout=6 * 3600, log_fn=print):
    """Set CUDA_VISIBLE_DEVICES=6, wait for exclusive GPU6, init CUDA."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "6"
    if require_free:
        ok = wait_gpu6_free(timeout_s=wait_timeout, log_fn=log_fn)
        if not ok:
            raise RuntimeError("GPU6 not free")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available with CUDA_VISIBLE_DEVICES=6")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"expected one visible GPU, got "
                           f"{torch.cuda.device_count()}")
    torch.cuda.init()
    name = torch.cuda.get_device_name(0)
    return torch.device("cuda:0"), name


def set_deterministic_flags():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------- utilities

def p95(vals):
    s = sorted(vals)
    if not s:
        return float("nan")
    idx = min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1)
    return s[max(0, idx)]


def p50(vals):
    s = sorted(vals)
    return s[len(s) // 2]


def mean(vals):
    return sum(vals) / len(vals)


def std(vals):
    if len(vals) < 2:
        return 0.0
    m = mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def append_results(run_id, status, params, metrics, seeds, hardware,
                   duration_sec, notes):
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.normpath(os.path.join(here, "..", "results.jsonl"))
    record = {
        "run_id": run_id, "exp_id": "G1b_optimization",
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(), "status": status,
        "params": params, "metrics": metrics, "seeds": seeds,
        "hardware": hardware, "duration_sec": round(duration_sec, 1),
        "notes": notes,
    }
    line = json.dumps(record)
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(line + "\n")
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


def make_run_dir(exp_dir, run_id):
    out = os.path.join(exp_dir, "runs", run_id)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "pid"), "w") as fh:
        fh.write(str(os.getpid()) + "\n")
    return out


def new_run_id(tag):
    return f"G1b_optimization_{datetime.datetime.now():%Y%m%d-%H%M}_{tag}"


# ----------------------------------------------------------- policy stand-in

class PolicyStandin(nn.Module):
    """Shared small scorer + policy step producing V and reads [P, n].

    Exact copy of the E02b benchmark stand-in (same features/FLOPs).
    """

    def __init__(self, dim, P, hidden):
        super().__init__()
        self.P = P
        self.patch_proj = nn.Linear(dim, hidden)
        self.meta_proj = nn.Linear(4, hidden)
        self.score = nn.Linear(hidden, 1)

    def run(self, h0, pad, geom_keys, F, read_rule):
        B, n, _ = h0.shape
        P = self.P
        dev = h0.device
        pad0 = pad[0] if pad.dim() == 2 else pad
        pad0 = pad0.to(dev).bool()
        V = torch.zeros((1, n, P), dtype=torch.bool, device=dev)
        V[0, :, 0] = True
        if F > 0:
            keys = geom_keys.clone()
            keys[:, pad0] = -1e9
            idx = torch.topk(keys, F, dim=-1).indices
            rows = torch.arange(P - 1, device=dev).unsqueeze(1)
            rows = rows.expand(-1, F).reshape(-1)
            V[0, idx.reshape(-1), rows + 1] = True
        live = V[0]
        latest = torch.zeros((P, n), dtype=torch.long, device=dev)
        cur = torch.zeros(n, dtype=torch.long, device=dev)
        for r in range(P):
            cur = torch.where(live[:, r],
                              torch.full_like(cur, r + 1), cur)
            latest[r] = cur
        patch = torch.tanh(self.patch_proj(h0[0]))
        prev = torch.zeros((n, 2), device=dev)
        reads = torch.full((P, n), -1, dtype=torch.long, device=dev)
        base_ok = live[:, 0] & (~pad0)
        reads[0] = torch.where(base_ok, torch.ones_like(reads[0]),
                               torch.full_like(reads[0], -1))
        for r in range(2, P + 1):
            lv = latest[r - 1]
            base_ok = live[:, 0] & (~pad0)
            lat_ok = (lv >= 1) & (~pad0)
            age_b = torch.full((n,), float(r - 1), device=dev)
            age_l = (r - lv.clamp(min=1)).float()
            one = torch.ones(n, device=dev)
            zero = torch.zeros(n, device=dev)
            meta = torch.stack([
                torch.stack([base_ok.float(), age_b, prev[:, 0], zero], -1),
                torch.stack([lat_ok.float(), age_l, prev[:, 1], one], -1),
            ], dim=1)
            hid = torch.tanh(patch.unsqueeze(1) + self.meta_proj(meta))
            s = self.score(hid).squeeze(-1)
            choose_latest = s[:, 1] <= s[:, 0]
            if read_rule == "fixed_latest":
                choose_latest = torch.ones_like(choose_latest)
            own = live[:, r - 1]
            chosen = torch.where(choose_latest, lv, torch.ones_like(lv))
            row = torch.where(own, torch.full_like(lv, r), chosen)
            row = torch.where((~own) & (~base_ok) & (lv >= 1), lv, row)
            row = torch.where((~own) & (~base_ok) & (lv < 1),
                              torch.full_like(row, -1), row)
            row = torch.where(pad0, torch.full_like(row, -1), row)
            reads[r - 1] = row
            prev = s
        return V, reads


def geom_keys(n, P, mask_kind, seed):
    g = torch.Generator().manual_seed(seed + 9001)
    if mask_kind == "random":
        return torch.rand((P - 1, n), generator=g)
    if mask_kind == "clustered":
        keys = torch.empty((P - 1, n))
        idx = torch.arange(n).float()
        for p in range(P - 1):
            center = int(torch.randint(0, n, (1,), generator=g))
            keys[p] = -torch.abs(idx - center)
        return keys
    if mask_kind == "f0":
        return torch.zeros((P - 1, n))
    raise ValueError(mask_kind)


def time_blocks(arms, device, warmup, iters, n_blocks,
                exclude_pids=None, log_fn=print, log_prefix=""):
    """Interleaved timing over independent blocks; verifies GPU6 exclusive.

    ``arms`` is a list of ``(name, fn)``.  Returns (summary, blocks) where
    blocks holds raw sample lists per block/arm and contention snapshots.
    """
    is_cuda = device.type == "cuda"
    own = os.getpid()
    ex = list(exclude_pids or [])
    blocks = []
    attempt = 0
    while len(blocks) < n_blocks:
        attempt += 1
        if is_cuda:
            if not wait_gpu6_free(timeout_s=4 * 3600, log_fn=log_fn,
                                  own_pid=own):
                raise RuntimeError("GPU6 not free")
            others = [a for a in gpu6_apps(exclude_pids=[own] + ex)]
            if others:
                log_fn(f"{log_prefix}block retry: other pids {others}")
                time.sleep(10)
                continue
        snap_before = gpu_snapshot() if is_cuda else None
        with torch.no_grad():
            for _ in range(warmup):
                for _, fn in arms:
                    fn()
                    if is_cuda:
                        torch.cuda.synchronize(device)
            samples = {name: [] for name, _ in arms}
            for _ in range(iters):
                for name, fn in arms:
                    if is_cuda:
                        torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    fn()
                    if is_cuda:
                        torch.cuda.synchronize(device)
                    samples[name].append(time.perf_counter() - t0)
        snap_after = gpu_snapshot() if is_cuda else None
        if is_cuda:
            others = [a for a in gpu6_apps(exclude_pids=[own] + ex)]
            if others:
                log_fn(f"{log_prefix}block {len(blocks) + 1} contaminated "
                       f"by other GPU6 process(es) {others}; retrying")
                continue
        blocks.append({"block": len(blocks) + 1,
                       "snapshot_before": snap_before,
                       "snapshot_after": snap_after,
                       "samples_s": samples})
        if log_fn:
            parts = []
            for name, _ in arms:
                vals = samples[name]
                parts.append(f"{name}:p50={p50(vals)*1e3:.2f}ms"
                             f",p95={p95(vals)*1e3:.2f}ms")
            log_fn(f"{log_prefix}block {len(blocks)}/{n_blocks} "
                   + " ".join(parts))
        if attempt > n_blocks * 8 + 10:
            raise RuntimeError("too many contaminated/retried blocks")
    summary = {}
    for name, _ in arms:
        per_block = []
        for b in blocks:
            vals = b["samples_s"][name]
            per_block.append({"p50_s": p50(vals), "p95_s": p95(vals),
                              "min_s": min(vals), "max_s": max(vals),
                              "n_iters": len(vals)})
        p50s = [x["p50_s"] for x in per_block]
        p95s = [x["p95_s"] for x in per_block]
        # pooled p50/p95 across all independent timed iterations
        allv = [v for b in blocks for v in b["samples_s"][name]]
        summary[name] = {
            "blocks": per_block,
            "p50_ms_median_of_blocks": p50(p50s) * 1e3,
            "p50_ms_std_of_blocks": std(p50s) * 1e3,
            "p95_ms_median_of_blocks": p50(p95s) * 1e3,
            "p95_ms_std_of_blocks": std(p95s) * 1e3,
            "pooled_p50_ms": p50(allv) * 1e3,
            "pooled_p95_ms": p95(allv) * 1e3,
            "n_blocks": len(blocks),
            "n_iters_per_block": iters,
        }
    return summary, blocks
