"""E03c snapshot validation (v2.5 P1) runner.

Usage:
    uv run --env-file .env python experiments/E03c_snapshot_validation/run.py --smoke
    CUDA_VISIBLE_DEVICES=6 uv run --env-file .env python \
        experiments/E03c_snapshot_validation/run.py --device cuda --tag full

Condition A: intact phase-1 plain forward (training/frozen-phase-1 path).
Condition B/C/B': D0/D1 restricted-before / restricted-after / read-removal map
                 (D1 `fork_only`), batched on the same core inputs.
Condition D: genuine fork-only P-phase extension (base v1 retained everywhere,
             later forks ADD versions only), phase-1 logits through reader 1,
             in both `cow.versioned.versioned_forward` and
             `cow.packed.packed_forward` (packed weights precomputed).
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime as _dt
import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

# Load .env defaults without logging values (uv --env-file also works).
def _load_dotenv_defaults():
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(os.path.dirname(here))
    path = os.path.join(repo, ".env")
    if not os.path.exists(path):
        return
    try:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
    except OSError:
        pass


_load_dotenv_defaults()

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TIMM_FUSED_ATTN", "0")

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(16)

from cow import fixtures  # noqa: E402
from cow.diag import common as C  # noqa: E402
from cow.diag import d1 as D1  # noqa: E402
from cow.diag import e03c as E  # noqa: E402
from cow.train import data as td  # noqa: E402
from cow.train.model import load_checkpoint, plain_forward  # noqa: E402

EXP_ID = "E03c_snapshot_validation"
EXP_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.dirname(EXP_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))

# Reuse the existing E03b dev-input builders (read-only) for identical inputs.
_E03B_PATH = os.path.join(EXP_ROOT, "E03b_rereports", "diag_r.py")
_spec = importlib.util.spec_from_file_location("e03b_diag_r_mod", _E03B_PATH)
E03B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E03B)
E03 = E03B.E03

CELL_COLUMNS = [
    "run_id", "stream", "seed", "phase_P", "fork_kind", "fork_F",
    "later_source", "later_rel_scale", "read_mode", "n_inputs",
    "ref_max_abs", "ref_mean_abs", "ref_bitwise_rate",
    "packed_max_abs", "packed_mean_abs", "packed_bitwise_rate",
    "max_abs_diff", "ref_packed_max_abs", "per_class_max_max",
    "ap_A", "ap_D_ref", "ap_D_packed", "delta_ap_ref", "delta_ap_packed",
    "brier_A", "brier_D_ref", "brier_D_packed",
    "delta_brier_ref", "delta_brier_packed",
    "tol_ok_fp32", "bitwise_equal_all", "full500_headline",
    "audit_bitwise_same_as_baseline", "notes",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--streams", default="audio,vision")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--tag", default="full")
    p.add_argument("--subset", type=int, default=16,
                   help="input subset size for structural cell screening")
    p.add_argument("--calib-inputs", type=int, default=64)
    p.add_argument("--calib-iters", type=int, default=3)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--no-fp64", action="store_true")
    p.add_argument("--no-bcb", action="store_true",
                   help="skip conditions B/C/B' for a quick smoke")
    return p.parse_args()


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy().tolist()
    return obj


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _front_end_h0(bb, raws, device, batch=32):
    """Front-end outputs [N, n, d] float32 on CPU (computed in chunks)."""
    outs = []
    with torch.no_grad():
        for s in range(0, len(raws), batch):
            chunk = torch.stack([r for r in raws[s:s + batch]]).to(device)
            h0, _, _ = bb.front_end(chunk)
            outs.append(h0.float().cpu())
    return torch.cat(outs, dim=0)


def _claims_for(ofit, h0_cpu):
    """O-fit claim masks [N, n] bool numpy (same O-fit as D0/D1)."""
    out = []
    h = h0_cpu.numpy()
    for i in range(h.shape[0]):
        out.append(np.asarray(ofit.claim_mask(h[i]), dtype=bool))
    return np.stack(out, axis=0)


def _plain_logits(bb, p1, h0, device, batch=32):
    """Condition A: phase-1 plain forward, one input at a time.

    Batch-1 matches condition D's single-input versioned/packed passes, so
    A-vs-D is not inflated by batched-vs-single GEMM rounding (the batch-vs-
    single noise is measured separately below).
    """
    outs = []
    with torch.no_grad():
        for i in range(h0.shape[0]):
            hb = h0[i:i + 1].to(device)
            z = plain_forward(bb, p1, None, h0=hb)
            outs.append(z.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def _plain_logits_batched(bb, p1, h0, device, batch=32):
    outs = []
    with torch.no_grad():
        for s in range(0, h0.shape[0], batch):
            hb = h0[s:s + batch].to(device)
            z = plain_forward(bb, p1, None, h0=hb)
            outs.append(z.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def _torch_versioned_phase1_dtype(bb, params, h0_1, V):
    with torch.no_grad():
        return E.versioned_phase1(bb, params, h0_1, V).float().cpu().numpy()[0]


def _torch_packed_phase1_dtype(bb, params, h0_1, V, reads, weights):
    with torch.no_grad():
        return E.packed_phase1(bb, params, h0_1, V, reads, weights=weights).float().cpu().numpy()[0]


def _simple_diff_metrics(A, D, labels):
    A64 = np.asarray(A, dtype=np.float64)
    D64 = np.asarray(D, dtype=np.float64)
    diff = np.abs(D64 - A64)
    bit = np.all(np.asarray(A) == np.asarray(D), axis=1)
    mA = E.variant_metrics(A, labels)
    mD = E.variant_metrics(D, labels)
    return {
        "max_abs_diff": float(diff.max()) if diff.size else 0.0,
        "mean_abs_diff": float(diff.mean()) if diff.size else 0.0,
        "bitwise_equal_inputs": int(bit.sum()),
        "bitwise_equal_rate": float(bit.mean()) if A.shape[0] else 0.0,
        "per_class_max_diff": (diff.max(axis=0).tolist() if diff.size else []),
        "metrics_A": mA, "metrics_D": mD,
        "delta_brier": float(mD["brier"] - mA["brier"]),
        "delta_ap": float(mD["ap"] - mA["ap"]),
    }


def _build_cell_list(stream, smoke=False):
    if smoke:
        cells = [
            {"P": 1, "kind": "zero", "F": 0, "source": "none",
             "rel_scale": 0.0, "read": "forced_base"},
            {"P": 2, "kind": "random", "F": 4,
             "source": "synthetic_later_params", "rel_scale": 0.1,
             "read": "forced_base"},
            {"P": 5, "kind": "zero", "F": 0,
             "source": "synthetic_later_params", "rel_scale": 10.0,
             "read": "forced_latest"},
            {"P": 5, "kind": "random", "F": 16,
             "source": "synthetic_later_params", "rel_scale": 1.0,
             "read": "forced_latest"},
            {"P": 5, "kind": "random", "F": 16,
             "source": "trained", "rel_scale": 1.0,
             "read": "forced_random"},
        ]
        return cells
    cells = []
    fg = E.fork_grid(stream)
    for P in E.PHASES:
        forks = [("zero", 0)] if P == 1 else fg
        for kind, F in forks:
            if P == 1:
                cells.append({"P": P, "kind": kind, "F": F,
                              "source": "none", "rel_scale": 0.0,
                              "read": "forced_base"})
            else:
                for rel in E.SYNTH_SCALES:
                    for read in E.READ_MODES:
                        cells.append({"P": P, "kind": kind, "F": F,
                                      "source": "synthetic_later_params",
                                      "rel_scale": float(rel), "read": read})
                for read in E.READ_MODES:
                    cells.append({"P": P, "kind": kind, "F": F,
                                  "source": "trained",
                                  "rel_scale": float(E.TRAINED_REL_SCALE),
                                  "read": read})
    return cells


def _primary_cell(stream):
    return {"P": 5, "kind": "random", "F": 16,
            "source": "synthetic_later_params", "rel_scale": 1.0,
            "read": "forced_latest"}


def _cell_key(c):
    return (c["P"], c["kind"], c["F"], c["source"], round(c["rel_scale"], 8), c["read"])


def _is_structural_baseline(c):
    return (c["source"] == "synthetic_later_params" and c["rel_scale"] == 1.0
            and c["read"] == "forced_latest")


def _params_for(cell, bb, p1, stream, seed, scales, cache, dtype=torch.float32,
                device=None):
    if cell["P"] == 1 or cell["source"] == "none":
        key = (1, "none", 0.0)
        if key not in cache:
            cache[key] = E.copy_params(p1, device=device, dtype=dtype)
        return cache[key]
    src = cell["source"]
    rel = cell["rel_scale"]
    key = (cell["P"], src, round(rel, 8))
    if key not in cache:
        cal = scales["synthetic_later_params"] if src == "synthetic_later_params" \
            else scales["trained"]
        cache[key] = E.make_later_params(
            bb, p1, stream, seed, cell["P"], src, rel, cal,
            device=device, dtype=dtype)
    return cache[key]


def _evaluate_structural(bb, p1, stream, seed, cell, pairs, h0, labels, indices,
                         scales, params_cache, weights_cache, device):
    """Versioned + packed phase-1 logits on ``indices`` for one structural cell."""
    P, kind, F = cell["P"], cell["kind"], cell["F"]
    params = _params_for(cell, bb, p1, stream, seed, scales, params_cache,
                         device=device)
    if P == 1:
        wkey = (1, "none", 0.0)
    else:
        wkey = (P, cell["source"], round(cell["rel_scale"], 8))
    if wkey not in weights_cache:
        weights_cache[wkey] = E.build_packed_weights_for(bb, params)
    weights = weights_cache[wkey]
    A, Dv, Dp = [], [], []
    for i in indices:
        dev_idx = int(pairs[i]["dev_index"])
        n = int(pairs[i]["n"])
        fseed = E.stable_seed("e03c-fork", stream, seed, dev_idx, kind, F, P)
        V = E.fork_only_map(n, P, kind, F, fseed).to(device=device)
        rseed = E.stable_seed("e03c-read", stream, seed, dev_idx, kind, F, P,
                              cell["read"])
        reads = E.build_reads_map(V, cell["read"], rseed).to(device=device)
        h0i = h0[i:i + 1].to(device=device)
        zv = _torch_versioned_phase1_dtype(bb, params, h0i, V)
        zp = _torch_packed_phase1_dtype(bb, params, h0i, V, reads, weights)
        Dv.append(zv)
        Dp.append(zp)
    return (np.stack(Dv, axis=0), np.stack(Dp, axis=0))


def _fp64_fixture(stream, seed, scales, device="cpu", smoke=False):
    """fp64 math fixture: checkpoint seed0-style short random input, A vs D.

    Uses a fresh CPU backbone in float64 with the fp64 GELU override; runs a
    factor-covering cell list (all phases, fork families, adapter scales and
    read decisions) across both reference and packed passes.
    """
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bb = E03._load_backbone(stream)              # CPU
    ckpt = E03B._default_ckpt(stream, "A", seed)
    modelA = load_checkpoint(bb, ckpt)
    modelA.eval()
    bb.model.double()
    # Fresh p1 in fp64 from the fp32 checkpoint.
    p1_32 = C.phase1_cow_params(modelA)
    with fixtures.fp64_gelu_override(bb):
        raw, n = _short_input(bb, stream, seed)
        with torch.no_grad():
            h0, _, _ = bb.front_end(raw.double())
        p1_64 = E.copy_params(p1_32, device="cpu", dtype=torch.float64)
        with torch.no_grad():
            A = plain_forward(bb, p1_64, None, h0=h0).double().cpu().numpy()[0]
        # Factor-covering fp64 cells: all levels of every factor.
        if smoke:
            cells = [
                {"P": 1, "kind": "zero", "F": 0, "source": "none",
                 "rel_scale": 0.0, "read": "forced_base"},
                {"P": 5, "kind": "random", "F": 16,
                 "source": "synthetic_later_params", "rel_scale": 1.0,
                 "read": "forced_random"},
            ]
        else:
            cells = [
                {"P": 1, "kind": "zero", "F": 0, "source": "none", "rel_scale": 0.0, "read": "forced_base"},
            ]
            for P in (2, 5):
                for kind, F in [("zero", 0), ("random", 8), ("clustered", 8)]:
                    for src, rel in [("synthetic_later_params", 0.01),
                                     ("synthetic_later_params", 1.0),
                                     ("synthetic_later_params", 10.0),
                                     ("trained", 1.0)]:
                        cells.append({"P": P, "kind": kind, "F": F, "source": src,
                                      "rel_scale": rel, "read": "forced_latest"})
                for read in E.READ_MODES:
                    cells.append({"P": P, "kind": "random", "F": 16,
                                  "source": "synthetic_later_params",
                                  "rel_scale": 1.0, "read": read})
                # audio max-budget representative
                if stream == "audio":
                    cells.append({"P": P, "kind": "random", "F": 32,
                                  "source": "trained", "rel_scale": 1.0,
                                  "read": "forced_latest"})
        max_ref = max_pack = max_rp = 0.0
        n_ok = 0
        failures = []
        pcache, wcache = {}, {}
        for c in cells:
            params = _params_for(c, bb, p1_64, stream, seed, scales, pcache,
                                 dtype=torch.float64, device="cpu")
            if c["P"] == 1:
                wkey = (1, "none", 0.0)
            else:
                wkey = (c["P"], c["source"], round(c["rel_scale"], 8))
            if wkey not in wcache:
                wcache[wkey] = E.build_packed_weights_for(bb, params)
            fseed = E.stable_seed("e03c-fp64", stream, seed, c["kind"], c["F"], c["P"])
            V = E.fork_only_map(n, c["P"], c["kind"], c["F"], fseed)
            reads = E.build_reads_map(V, c["read"], fseed)
            with torch.no_grad(), fixtures.fp64_gelu_override(bb):
                zv = E.versioned_phase1(bb, params, h0, V)[0].detach().double().cpu().numpy()
                zp = E.packed_phase1(bb, params, h0, V, reads,
                                     weights=wcache[wkey])[0].detach().double().cpu().numpy()
            dr = float(np.abs(zv - A).max())
            dp = float(np.abs(zp - A).max())
            rp = float(np.abs(zv - zp).max())
            max_ref = max(max_ref, dr)
            max_pack = max(max_pack, dp)
            max_rp = max(max_rp, rp)
            ok = (dr <= E.TOL_FP64_INV and dp <= E.TOL_FP64_INV and rp <= E.TOL_FP64_T1)
            if ok:
                n_ok += 1
            else:
                failures.append({"cell": c, "ref": dr, "packed": dp, "ref_packed": rp})
        return {"stream": stream, "seed": seed, "ckpt": ckpt,
                "n_cells": len(cells), "n_ok": n_ok,
                "max_abs_ref_vs_A": max_ref, "max_abs_packed_vs_A": max_pack,
                "max_abs_ref_vs_packed": max_rp,
                "tol_fp64": E.TOL_FP64_INV, "tol_ref_packed": E.TOL_FP64_T1,
                "failures": failures}


def _short_input(bb, stream, seed):
    g = torch.Generator().manual_seed(1000 + seed)
    if stream == "audio":
        raw = torch.randn(1, 16000, generator=g)       # 1 s
        from cow.loaders import beats_n_tokens
        n = beats_n_tokens(1.0, bb.model.cfg)
    else:
        raw = torch.randn(1, 3, 224, 224, generator=g)
        n = bb.model.patch_embed.num_patches
    return raw, int(n)


def run_bcb(bb, p1, stream, seed, pairs, h0, labels, claims, scales,
            device, batch):
    """Conditions B (restricted_before), C (restricted_after), B' (D1 fork_only)."""
    def params2(source, rel):
        cal = scales["synthetic_later_params"] if source == "synthetic_later_params" else scales["trained"]
        return E.make_later_params(bb, p1, stream, seed, 2, source, rel, cal,
                                   device=device, dtype=torch.float32)
    p2_zero = E.make_later_params(bb, p1, stream, seed, 2,
                                  "synthetic_later_params", 0.0,
                                  scales["synthetic_later_params"],
                                  device=device, dtype=torch.float32)
    p2_syn = params2("synthetic_later_params", 1.0)
    p2_tr = params2("trained", E.TRAINED_REL_SCALE)
    N = h0.shape[0]
    out = {"restricted_before": [], "restricted_after_synthetic": [],
           "restricted_after_trained": [], "fork_only_synthetic": [],
           "fork_only_trained": []}
    bit_after = {"synthetic": True, "trained": True}
    with torch.no_grad():
        for s in range(0, N, batch):
            e = min(N, s + batch)
            hb = h0[s:e].to(device)
            cb = torch.as_tensor(claims[s:e], dtype=torch.bool, device=device)
            zb = C.full_attention_adapted_batch(bb, p2_zero, hb, cb,
                                                mode="restricted").float().cpu().numpy()
            zcs = C.full_attention_adapted_batch(bb, p2_syn, hb, cb,
                                                 mode="restricted").float().cpu().numpy()
            zct = C.full_attention_adapted_batch(bb, p2_tr, hb, cb,
                                                 mode="restricted").float().cpu().numpy()
            zfs = C.full_attention_adapted_batch(bb, p2_syn, hb, cb,
                                                 mode="fork_only").float().cpu().numpy()
            zft = C.full_attention_adapted_batch(bb, p2_tr, hb, cb,
                                                 mode="fork_only").float().cpu().numpy()
            total = e - s
            bit_after["synthetic"] = bit_after["synthetic"] and bool(
                np.array_equal(zb, zcs))
            bit_after["trained"] = bit_after["trained"] and bool(
                np.array_equal(zb, zct))
            out["restricted_before"].append(zb)
            out["restricted_after_synthetic"].append(zcs)
            out["restricted_after_trained"].append(zct)
            out["fork_only_synthetic"].append(zfs)
            out["fork_only_trained"].append(zft)
    arrs = {k: np.concatenate(v, axis=0) for k, v in out.items()}
    res = {"n_inputs": N, "fixed_map_bitwise_equal": bit_after,
           "claim_fraction": float(claims.mean()),
           "n_claimed_inputs": int((claims.sum(axis=1) > 0).sum()),
           "n_claims_total": int(claims.sum())}
    # Variant-vs-A metrics are filled by the caller (which holds A).
    return res, arrs


def _metrics_vs_A(A, D, labels):
    return _simple_diff_metrics(A, D, labels)


def main():
    args = parse_args()
    smoke = bool(args.smoke)
    if smoke:
        args.seeds = "0"
        args.streams = "audio,vision"
        args.calib_inputs = 1
        args.calib_iters = 1
        args.batch = 1
        args.subset = 1
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    streams = [s.strip() for s in args.streams.split(",") if s.strip()]
    now = _dt.datetime.now()
    run_id = f"{EXP_ID}_{now:%Y%m%d-%H%M}_{args.tag}"
    run_dir = os.path.join(EXP_DIR, "runs", run_id)
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "log.txt")
    logf = open(log_path, "w")
    orig_out, orig_err = sys.stdout, sys.stderr
    sys.stdout = _Tee(orig_out, logf)
    sys.stderr = _Tee(orig_err, logf)
    t_start = time.time()
    status = "ok"
    notes = ""
    results = {"run_id": run_id, "streams": {}, "fp64_fixture": {},
               "determinism": {}, "audit_B_prime": E.audit_d1_fork_only()}
    cells_rows = []
    try:
        streams_json = td.read_streams(EXP_ROOT)
        ckpts = {}
        for stream in streams:
            for seed in seeds:
                ckpts[f"{stream}_A_s{seed}"] = E03B._default_ckpt(stream, "A", seed)
        config = {
            "run_id": run_id, "exp_id": EXP_ID, "smoke": smoke,
            "device": args.device, "seeds": seeds, "streams": streams,
            "subset": args.subset, "calib_inputs": args.calib_inputs,
            "calib_iters": args.calib_iters, "batch": args.batch,
            "ckpts": ckpts,
            "kernel_settings": {
                "torch_use_deterministic_algorithms": True,
                "cudnn_benchmark": False, "cudnn_deterministic": True,
                "cudnn_allow_tf32": False, "matmul_allow_tf32": False,
                "tf32": "off", "dtype_deployment": "fp32",
                "dtype_fixture": "fp64",
            },
            "grid": {
                "phases": list(E.PHASES), "fork_grid": {
                    s: E.fork_grid(s) for s in streams},
                "synthetic_scales": list(E.SYNTH_SCALES),
                "trained_scale": E.TRAINED_REL_SCALE,
                "read_modes": list(E.READ_MODES),
                "core_subset": "D1.d1_ii_indices(N_dev,n_ii=500,ii_seed=0)",
                "structural_screen_subset": args.subset,
                "primary_cell": _primary_cell("audio"),
            },
            "git_commit": _git_commit(),
            "started_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        }
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump(_jsonable(config), f, indent=2)

        for stream in streams:
            results["streams"].setdefault(stream, {})
            for seed in seeds:
                t_s = time.time()
                print(f"\n=== {stream} seed {seed} ===", flush=True)
                bb = E03._load_backbone(stream)
                ckpt = ckpts[f"{stream}_A_s{seed}"]
                modelA = load_checkpoint(bb, ckpt)
                ofit = torch.load(E03._ofit_path(stream), map_location="cpu",
                                  weights_only=False)["model"]
                E03._move(bb, modelA, device=args.device)
                n_tok = C.assert_tokens(bb, stream,
                                        10.0 if stream == "audio" else None,
                                        device=args.device)
                n_dev = E03B.d1r_dev_input_count(stream, None)
                core_idx = D1.d1_ii_indices(n_dev, n_ii=D1.N_II, ii_seed=0)
                if smoke:
                    core_idx = core_idx[:min(1, len(core_idx))]
                pairs = E03B.build_d1r_pairs(stream, streams_json, None,
                                             n_audio=n_tok, indices=core_idx)
                assert all(p["n"] == n_tok for p in pairs)
                N = len(pairs)
                labels = np.stack([np.asarray(p["labels"], dtype=np.float64)
                                   for p in pairs])
                raws = [p["y_raw"] for p in pairs]
                h0 = _front_end_h0(bb, raws, args.device, batch=args.batch)
                claims = _claims_for(ofit, h0)
                p1 = E.copy_params(C.phase1_cow_params(modelA),
                                   device=args.device, dtype=torch.float32)

                # Condition A (plain forward) twice for determinism.
                A1 = _plain_logits(bb, p1, h0, args.device, batch=args.batch)
                A2 = _plain_logits(bb, p1, h0, args.device, batch=args.batch)
                Abat = _plain_logits_batched(bb, p1, h0, args.device, batch=args.batch)
                det_A = bool(np.array_equal(A1, A2))
                det_A_max = float(np.abs(A1.astype(np.float64) -
                                         A2.astype(np.float64)).max()) if A1.size else 0.0
                batch_noise = float(np.abs(A1.astype(np.float64) -
                                           Abat.astype(np.float64)).max()) if A1.size else 0.0
                print(f"A plain forward: N={N}, deterministic={det_A}, "
                      f"repeat_max={det_A_max:.3g}, A_single_vs_batched_max={batch_noise:.3g}",
                      flush=True)

                # Calibrate synthetic and trained later deltas to D1 10% target.
                n_cal = min(args.calib_inputs, N)
                h0_cal = h0[:n_cal].cpu()
                claims_cal = [claims[i] for i in range(n_cal)]
                syn_deltas = E.gen_later_deltas(bb, stream, seed, 2,
                                                "synthetic_later_params", p1,
                                                device=args.device, dtype=torch.float32)
                delta_syn = syn_deltas[0]
                tr_deltas = E.gen_later_deltas(bb, stream, seed, 2, "trained",
                                               p1, device=args.device,
                                               dtype=torch.float32)
                delta_tr = tr_deltas[0]
                cal_syn = D1.calibrate_scale_delta(
                    bb, p1, h0_cal, claims_cal, delta_syn, args.device,
                    calibrate_inputs=n_cal, iters=args.calib_iters)
                cal_tr = D1.calibrate_scale_delta(
                    bb, p1, h0_cal, claims_cal, delta_tr, args.device,
                    calibrate_inputs=n_cal, iters=args.calib_iters)
                scales = {"synthetic_later_params": float(cal_syn),
                          "trained": float(cal_tr)}
                print(f"calibrated scales: synthetic={cal_syn:.5g}, trained={cal_tr:.5g}",
                      flush=True)

                # Conditions B/C/B' on all core inputs (batched P=2 passes).
                bcb = None
                if not args.no_bcb:
                    bcb, arrs = run_bcb(bb, p1, stream, seed, pairs, h0, labels,
                                        claims, scales, args.device, args.batch)
                    for name, arr in arrs.items():
                        bcb[name] = _metrics_vs_A(Abat, arr, labels)
                    results["streams"][stream].setdefault(f"seed{seed}", {})[
                        "conditions_B_C_Bprime"] = bcb
                    print(f"B/C/B' done: claim_frac={bcb['claim_fraction']:.3f}, "
                          f"fixed_map_after_equal={bcb['fixed_map_bitwise_equal']}",
                          flush=True)

                # Grid cells for this stream/seed.
                cells = _build_cell_list(stream, smoke=smoke)
                primary = _primary_cell(stream)
                sub_local = sorted(np.random.default_rng(12345).choice(
                    N, size=min(args.subset, N), replace=False).tolist())
                audit_local = int(sub_local[0])
                structural_keys = []
                for c in cells:
                    sk = (c["P"], c["kind"], c["F"])
                    if sk not in structural_keys:
                        structural_keys.append(sk)
                param_cache, weights_cache = {}, {}
                # Pre-warm params/weights for baseline structural cells.
                struct_eval = {}
                struct_audit = {}
                audit_zv_cache = {}
                for (P, kind, F) in structural_keys:
                    base_cell = {"P": P, "kind": kind, "F": F,
                                 "source": "none" if P == 1 else "synthetic_later_params",
                                 "rel_scale": 0.0 if P == 1 else 1.0,
                                 "read": "forced_base" if P == 1 else "forced_latest"}
                    Dv, Dp = _evaluate_structural(
                        bb, p1, stream, seed, base_cell, pairs, h0, labels,
                        sub_local, scales, param_cache, weights_cache, args.device)
                    sub_labels = labels[sub_local]
                    metrics = E.cell_metrics(A1[sub_local], Dv, Dp, sub_labels)
                    struct_eval[(P, kind, F)] = {"metrics": metrics,
                                                 "base_cell": base_cell,
                                                 "Dv": Dv, "Dp": Dp}
                    # Audit input baseline outputs (already in subset eval at
                    # index 0) + one repeat for determinism.
                    params = _params_for(base_cell, bb, p1, stream, seed,
                                         scales, param_cache, device=args.device)
                    wkey = (1, "none", 0.0) if P == 1 else \
                        (P, base_cell["source"], round(base_cell["rel_scale"], 8))
                    weights = weights_cache[wkey]
                    dev_idx = int(pairs[audit_local]["dev_index"])
                    fseed = E.stable_seed("e03c-fork", stream, seed, dev_idx,
                                          kind, F, P)
                    V = E.fork_only_map(n_tok, P, kind, F, fseed).to(args.device)
                    rseed = E.stable_seed("e03c-read", stream, seed, dev_idx,
                                          kind, F, P, base_cell["read"])
                    reads = E.build_reads_map(V, base_cell["read"], rseed).to(args.device)
                    h0a = h0[audit_local:audit_local + 1].to(args.device)
                    pos_audit = sub_local.index(audit_local)
                    zv = struct_eval[(P, kind, F)]["Dv"][pos_audit]
                    zp = struct_eval[(P, kind, F)]["Dp"][pos_audit]
                    zv2 = _torch_versioned_phase1_dtype(bb, params, h0a, V)
                    zp2 = _torch_packed_phase1_dtype(bb, params, h0a, V, reads, weights)
                    det_v = bool(np.array_equal(zv, zv2))
                    det_p = bool(np.array_equal(zp, zp2))
                    struct_audit[(P, kind, F)] = {
                        "zv": zv, "zp": zp, "det_v": det_v, "det_p": det_p,
                        "A": A1[audit_local:audit_local + 1],
                    }
                    results["determinism"].setdefault(stream, {}).setdefault(
                        f"seed{seed}", {})[f"P{P}_{kind}_F{F}"] = {
                        "A_repeat_bitwise": det_A, "A_repeat_max": det_A_max,
                        "D_versioned_repeat_bitwise": det_v,
                        "D_packed_repeat_bitwise": det_p}
                # fp32 noise floor from A itself: batch-vs-single variation
                # (A repeat is bitwise exact), the common dense P=1 path vs A,
                # and P=1 reference/packed vs A on the same subset.
                p1_sub = struct_eval[(1, "zero", 0)]["metrics"]
                noise_ref_sub = p1_sub["ref"]["max_abs_diff"]
                noise_pack_sub = p1_sub["packed"]["max_abs_diff"]
                p2_zero_noise = E.make_later_params(
                    bb, p1, stream, seed, 2, "synthetic_later_params",
                    0.0, scales["synthetic_later_params"],
                    device=args.device, dtype=torch.float32)
                with torch.no_grad():
                    hsub = h0[sub_local].to(args.device)
                    csub = torch.zeros((hsub.shape[0], hsub.shape[1]),
                                       dtype=torch.bool, device=args.device)
                    z_common = C.full_attention_adapted_batch(
                        bb, p2_zero_noise, hsub, csub,
                        mode="dense").float().cpu().numpy()
                common_noise = float(np.abs(
                    A1[sub_local].astype(np.float64) -
                    z_common.astype(np.float64)).max()) if z_common.size else 0.0
                floor_vals = [batch_noise, common_noise, noise_ref_sub,
                              noise_pack_sub]
                fp32_floor = max(floor_vals)
                fp32_tol = max(5e-4, 4.0 * fp32_floor)
                results["determinism"][stream][f"seed{seed}"]["fp32_noise_floor"] = {
                    "n_inputs": len(sub_local),
                    "A_repeat_bitwise": det_A, "A_repeat_max": det_A_max,
                    "A_single_vs_batched_max": batch_noise,
                    "A_vs_common_dense_P1_max": common_noise,
                    "A_vs_versioned_P1_subset_max": noise_ref_sub,
                    "A_vs_packed_P1_subset_max": noise_pack_sub,
                    "max_A_fp32_path_noise": fp32_floor,
                    "tolerance_fp32": fp32_tol,
                    "tolerance_rule": "max(5e-4, 4 * max A-path fp32 noise)",
                }
                # Verify every cell on the audit input; reuse bitwise-exact
                # baseline values only when verified (recorded per cell).
                eval_sub_labels = labels[sub_local]
                primary_metrics = None
                for c in cells:
                    sk = (c["P"], c["kind"], c["F"])
                    se = struct_eval[sk]["metrics"]
                    if c == {"P": c["P"], "kind": c["kind"], "F": c["F"],
                             "source": "none" if c["P"] == 1 else "synthetic_later_params",
                             "rel_scale": 0.0 if c["P"] == 1 else 1.0,
                             "read": "forced_base" if c["P"] == 1 else "forced_latest"}:
                        audit_same = True
                        cell_metrics = se
                        own_audit = None
                    else:
                        # Run this cell's versioned/packed on the audit input.
                        params = _params_for(c, bb, p1, stream, seed, scales,
                                             param_cache, device=args.device)
                        wkey = (c["P"], c["source"], round(c["rel_scale"], 8))
                        if wkey not in weights_cache:
                            weights_cache[wkey] = E.build_packed_weights_for(bb, params)
                        weights = weights_cache[wkey]
                        dev_idx = int(pairs[audit_local]["dev_index"])
                        fseed = E.stable_seed("e03c-fork", stream, seed, dev_idx,
                                              c["kind"], c["F"], c["P"])
                        V = E.fork_only_map(n_tok, c["P"], c["kind"], c["F"],
                                            fseed).to(args.device)
                        rseed = E.stable_seed("e03c-read", stream, seed, dev_idx,
                                              c["kind"], c["F"], c["P"], c["read"])
                        reads = E.build_reads_map(V, c["read"], rseed).to(args.device)
                        h0a = h0[audit_local:audit_local + 1].to(args.device)
                        zkey = (sk, c["source"], round(c["rel_scale"], 8))
                        if zkey in audit_zv_cache:
                            zv = audit_zv_cache[zkey]
                        else:
                            zv = _torch_versioned_phase1_dtype(bb, params, h0a, V)
                            audit_zv_cache[zkey] = zv
                        zp = _torch_packed_phase1_dtype(bb, params, h0a, V, reads, weights)
                        sa = struct_audit[sk]
                        audit_same = bool(np.array_equal(zv, sa["zv"])
                                          and np.array_equal(zp, sa["zp"]))
                        own_audit = _simple_diff_metrics(
                            sa["A"], zv[None, :],
                            labels[audit_local:audit_local + 1])
                        packed_audit_max = float(
                            np.abs(zp[None, :] - sa["A"]).max())
                        # Stop rule on this genuine fork-only cell (audit input).
                        if not (own_audit["max_abs_diff"] <= fp32_tol and
                                packed_audit_max <= fp32_tol):
                            raise RuntimeError(
                                f"SNAPSHOT RETENTION VIOLATION in genuine fork-only "
                                f"cell {c} stream={stream} seed={seed}: "
                                f"ref_max={own_audit['max_abs_diff']:.3e} "
                                f"packed_max={packed_audit_max:.3e}")
                        cell_metrics = se if audit_same else None
                        if cell_metrics is None:
                            # Different output: evaluate on structural subset.
                            Dv2, Dp2 = _evaluate_structural(
                                bb, p1, stream, seed, c, pairs, h0, labels,
                                sub_local, scales, param_cache, weights_cache,
                                args.device)
                            cell_metrics = E.cell_metrics(A1[sub_local], Dv2, Dp2,
                                                          eval_sub_labels)
                    # Collect per-cell row (subset metrics; primary gets full500 later).
                    m = cell_metrics
                    row = {
                        "run_id": run_id, "stream": stream, "seed": seed,
                        "phase_P": c["P"], "fork_kind": c["kind"], "fork_F": c["F"],
                        "later_source": c["source"],
                        "later_rel_scale": c["rel_scale"], "read_mode": c["read"],
                        "n_inputs": len(sub_local),
                        "ref_max_abs": m["ref"]["max_abs_diff"],
                        "ref_mean_abs": m["ref"]["mean_abs_diff"],
                        "ref_bitwise_rate": m["ref"]["bitwise_equal_rate"],
                        "packed_max_abs": m["packed"]["max_abs_diff"],
                        "packed_mean_abs": m["packed"]["mean_abs_diff"],
                        "packed_bitwise_rate": m["packed"]["bitwise_equal_rate"],
                        "max_abs_diff": m["max_abs_diff"],
                        "ref_packed_max_abs": m["ref_packed"]["max_abs_on_D"],
                        "per_class_max_max": m["ref"]["per_class_max_diff_max"],
                        "ap_A": m["metrics_A"]["ap"],
                        "ap_D_ref": m["metrics_D_ref"]["ap"],
                        "ap_D_packed": m["metrics_D_packed"]["ap"],
                        "delta_ap_ref": m["delta_ref"]["ap"],
                        "delta_ap_packed": m["delta_packed"]["ap"],
                        "brier_A": m["metrics_A"]["brier"],
                        "brier_D_ref": m["metrics_D_ref"]["brier"],
                        "brier_D_packed": m["metrics_D_packed"]["brier"],
                        "delta_brier_ref": m["delta_ref"]["brier"],
                        "delta_brier_packed": m["delta_packed"]["brier"],
                        "tol_ok_fp32": bool(m["max_abs_diff"] <= fp32_tol),
                        "bitwise_equal_all": m["bitwise_equal_all"],
                        "full500_headline": False,
                        "audit_bitwise_same_as_baseline": audit_same,
                        "notes": "",
                    }
                    cells_rows.append(row)
                    if _cell_key(c) == _cell_key(primary):
                        primary_metrics = (row, c, cell_metrics)

                # Headline primary cell on ALL core inputs (500).
                assert primary_metrics is not None
                prow, pc, _ = primary_metrics
                Dv_full, Dp_full = _evaluate_structural(
                    bb, p1, stream, seed, pc, pairs, h0, labels,
                    list(range(N)), scales, param_cache, weights_cache,
                    args.device)
                m_full = E.cell_metrics(A1, Dv_full, Dp_full, labels)
                m_full["tolerance_ok_fp32"] = bool(m_full["max_abs_diff"] <= fp32_tol)
                m_full["tolerance_ok_fp64"] = bool(m_full["max_abs_diff"] <= E.TOL_FP64_INV)
                m_full["fp32_tolerance_used"] = fp32_tol
                m_full["fp64_tolerance"] = E.TOL_FP64_INV
                full_row = dict(prow)
                full_row["full500_headline"] = True
                full_row["notes"] = "headline: primary cell on all core inputs"
                for k_row, k_m in [
                    ("ref_max_abs", m_full["ref"]["max_abs_diff"]),
                    ("ref_mean_abs", m_full["ref"]["mean_abs_diff"]),
                    ("ref_bitwise_rate", m_full["ref"]["bitwise_equal_rate"]),
                    ("packed_max_abs", m_full["packed"]["max_abs_diff"]),
                    ("packed_mean_abs", m_full["packed"]["mean_abs_diff"]),
                    ("packed_bitwise_rate", m_full["packed"]["bitwise_equal_rate"]),
                    ("max_abs_diff", m_full["max_abs_diff"]),
                    ("ref_packed_max_abs", m_full["ref_packed"]["max_abs_on_D"]),
                    ("per_class_max_max", m_full["ref"]["per_class_max_diff_max"]),
                    ("ap_A", m_full["metrics_A"]["ap"]),
                    ("ap_D_ref", m_full["metrics_D_ref"]["ap"]),
                    ("ap_D_packed", m_full["metrics_D_packed"]["ap"]),
                    ("delta_ap_ref", m_full["delta_ref"]["ap"]),
                    ("delta_ap_packed", m_full["delta_packed"]["ap"]),
                    ("brier_A", m_full["metrics_A"]["brier"]),
                    ("brier_D_ref", m_full["metrics_D_ref"]["brier"]),
                    ("brier_D_packed", m_full["metrics_D_packed"]["brier"]),
                    ("delta_brier_ref", m_full["delta_ref"]["brier"]),
                    ("delta_brier_packed", m_full["delta_packed"]["brier"]),
                    ("tol_ok_fp32", bool(m_full["max_abs_diff"] <= fp32_tol)),
                    ("bitwise_equal_all", m_full["bitwise_equal_all"]),
                ]:
                    full_row[k_row] = k_m
                full_row["n_inputs"] = N
                cells_rows.append(full_row)
                results["streams"][stream][f"seed{seed}"]["headline_cell"] = {
                    "cell": pc, "n_inputs": N, "metrics": m_full,
                }
                print(f"headline primary (n={N}): ref max={m_full['ref']['max_abs_diff']:.3e} "
                      f"mean={m_full['ref']['mean_abs_diff']:.3e} "
                      f"bitwise={m_full['ref']['bitwise_equal_rate']:.3f}; "
                      f"packed max={m_full['packed']['max_abs_diff']:.3e} "
                      f"ref-packed max={m_full['ref_packed']['max_abs_on_D']:.3e}",
                      flush=True)


                # FP64 fixture (short synthetic input, fresh CPU model).
                if not args.no_fp64:
                    print(f"fp64 fixture {stream} seed {seed} ...", flush=True)
                    fx = _fp64_fixture(stream, seed, scales, device="cpu", smoke=smoke)
                    results["fp64_fixture"][f"{stream}_s{seed}"] = fx
                    if fx["n_ok"] != fx["n_cells"]:
                        raise RuntimeError(
                            f"SNAPSHOT RETENTION VIOLATION in fp64 fixture "
                            f"{stream} seed {seed}: {fx['failures'][:2]}")

                # save per-seed intermediate state of stream results
                results["streams"][stream][f"seed{seed}"].update({
                    "ckpt": ckpt, "n_inputs": N, "n_tok": n_tok,
                    "calibrated_scales": scales,
                    "determinism_A": det_A, "determinism_A_max": det_A_max,
                    "duration_sec": round(time.time() - t_s, 1),
                })
                print(f"=== {stream} seed {seed} done in "
                      f"{time.time() - t_s:.1f}s ===", flush=True)

        # Save cells CSV and metrics JSON.
        with open(os.path.join(run_dir, "cells.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CELL_COLUMNS, extrasaction="ignore")
            w.writeheader()
            for r in cells_rows:
                w.writerow({k: r.get(k, "") for k in CELL_COLUMNS})
        with open(os.path.join(run_dir, "metrics.json"), "w") as f:
            json.dump(_jsonable(results), f, indent=2)
        print(f"saved {run_dir}/metrics.json and cells.csv", flush=True)
    except Exception as exc:
        status = "failed"
        notes = f"{type(exc).__name__}: {exc}"
        print(f"ERROR: {notes}", flush=True)
        # Save partial artifacts for diagnosis.
        try:
            with open(os.path.join(run_dir, "metrics.json"), "w") as f:
                json.dump(_jsonable(results), f, indent=2)
            with open(os.path.join(run_dir, "cells.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=CELL_COLUMNS, extrasaction="ignore")
                w.writeheader()
                for r in cells_rows:
                    w.writerow({k: r.get(k, "") for k in CELL_COLUMNS})
        except Exception:
            pass
        raise
    finally:
        duration = time.time() - t_start
        sys.stdout = orig_out
        sys.stderr = orig_err
        logf.close()
        # append ledger record
        try:
            metrics_summary = {}
            for stream, sdict in results.get("streams", {}).items():
                for seedk, rep in sdict.items():
                    hc = rep.get("headline_cell")
                    if hc:
                        m = hc["metrics"]
                        metrics_summary[f"{stream}_{seedk}_headline"] = {
                            "ref_max_abs": m["ref"]["max_abs_diff"],
                            "ref_mean_abs": m["ref"]["mean_abs_diff"],
                            "ref_bitwise_rate": m["ref"]["bitwise_equal_rate"],
                            "packed_max_abs": m["packed"]["max_abs_diff"],
                            "packed_mean_abs": m["packed"]["mean_abs_diff"],
                            "packed_bitwise_rate": m["packed"]["bitwise_equal_rate"],
                            "ref_packed_max": m["ref_packed"]["max_abs_on_D"],
                            "max_abs_diff": m["max_abs_diff"],
                            "delta_ap_ref": m["delta_ref"]["ap"],
                            "delta_brier_ref": m["delta_ref"]["brier"],
                            "n_inputs": hc["n_inputs"],
                        }
            for k, fx in results.get("fp64_fixture", {}).items():
                metrics_summary[f"fp64_{k}"] = {
                    "n_cells": fx["n_cells"], "n_ok": fx["n_ok"],
                    "max_ref": fx["max_abs_ref_vs_A"],
                    "max_packed": fx["max_abs_packed_vs_A"],
                    "max_ref_packed": fx["max_abs_ref_vs_packed"],
                }
            record = {
                "run_id": run_id, "exp_id": EXP_ID,
                "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                "git_commit": _git_commit(), "status": status,
                "params": {
                    "smoke": smoke, "device": args.device, "seeds": seeds,
                    "streams": streams, "subset": args.subset,
                    "calib_inputs": args.calib_inputs,
                    "calib_iters": args.calib_iters,
                    "kernel_settings": config.get("kernel_settings"),
                    "ckpts": ckpts,
                },
                "metrics": metrics_summary,
                "seeds": seeds,
                "hardware": (torch.cuda.get_device_name(0)
                             if args.device.startswith("cuda") and torch.cuda.is_available()
                             else "cpu"),
                "duration_sec": round(duration, 1),
                "notes": notes,
            }
            line = json.dumps(_jsonable(record), default=str)
            path = os.path.join(REPO_ROOT, "experiments", "results.jsonl")
            with open(path, "a") as fh:
                fcntl.flock(fh, fcntl.LOCK_EX)
                try:
                    fh.write(line + "\n")
                finally:
                    fcntl.flock(fh, fcntl.LOCK_UN)
            print(f"appended results.jsonl run_id={run_id} status={status} "
                  f"duration={duration:.1f}s", flush=True)
        except Exception as e:
            print(f"failed to append results.jsonl: {e}", flush=True)


if __name__ == "__main__":
    main()
