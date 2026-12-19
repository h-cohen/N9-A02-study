"""E03c snapshot validation (v2.5 P1): genuine fork-only extension vs intact.

Condition D is a GENUINE fork-only extension of a trained phase-1 model: the
version map keeps every base (version-1) state live at every position and forks
only ADD later-version states at selected positions.  The target is the
phase-1 logit vector read through the phase-1 reader (reader 1, base states
only), in both the reference ``cow.versioned.versioned_forward`` and the
packed ``cow.packed.packed_forward`` implementations.  In contrast, the D1
``fork_only`` diagnostic is a read-removal map (old queries lose their base
patch keys); it is recorded here as B' with an explicit audit.

Nothing in this module mutates training code, data or existing diagnostics.
All randomness is seeded deterministically from stable integer sequences.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn

from cow.maps import init_version_map, rho_map
from cow.params import CowParams, Head, PROJ_KEYS, proj_dims
from cow.versioned import versioned_forward
from cow.packed import packed_forward, build_packed_weights
from cow.train.metrics import class_balanced_brier_n, macro_map

Q0 = ("At zero backward drift and a fixed latency budget, does giving a later "
      "phase access to sparse historical patch states buy more new-class "
      "accuracy than the strongest exact baseline?")

LORA_SCALE = 0.02
SYNTH_SCALES = (0.01, 0.1, 1.0, 10.0)      # multiples of calibrated 10% change
TRAINED_REL_SCALE = 1.0
READ_MODES = ("forced_base", "forced_latest", "forced_random")
PHASES = (1, 2, 5)
TOL_FP64_T1 = 1e-5       # F1 / T1 identity
TOL_FP64_INV = 1e-6      # F5/F6/F9 old-output invariance under forks / deltas
TOL_FP32 = 1e-5          # deployment precision, beyond measured A-vs-P1 noise


def _stream_id(stream: str) -> int:
    return 0 if stream == "audio" else 1


def stable_seed(*parts) -> int:
    """Process-stable 64-bit integer seed from explicit parts (never hash())."""
    vals = []
    for p in parts:
        if isinstance(p, str):
            vals.extend(int(b) for b in p.encode("utf-8"))
        else:
            vals.append(int(p))
    ss = np.random.SeedSequence(vals)
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def fork_grid(stream: str):
    """Required fork budgets/patterns per stream.

    vision max supported fork budget is 16; audio adds F=32 random and
    clustered (mechanism max).  Zero forks is one cell per phase model.
    """
    assert stream in ("audio", "vision")
    out = [("zero", 0)]
    for F in (4, 8, 16):
        out.append(("random", F))
    for F in (4, 8, 16):
        out.append(("clustered", F))
    if stream == "audio":
        out.append(("random", 32))
        out.append(("clustered", 32))
    return out


def fork_only_map(n: int, P: int, kind: str, F: int, seed: int) -> torch.Tensor:
    """Genuine fork-only version map ``[1, n, P]`` bool.

    Version 1 stays live at EVERY position (asserted): forks only ADD a later
    version in {2..P} at exactly F positions.  ``random`` chooses F distinct
    positions uniformly; ``clustered`` chooses a contiguous interval of length
    F in token order (row-major for vision, time-major for audio).  The later
    phase of each fork is drawn from {2..P} (for P=2 it is always version 2).
    """
    assert P >= 1 and 0 <= F <= n
    V = init_version_map(1, n, P)
    if P == 1:
        assert F == 0, "phase 1 alone has no later phase to fork into"
        return V
    if F == 0:
        assert kind in ("zero", "random", "clustered")
        return V
    assert kind in ("random", "clustered"), kind
    rng = np.random.default_rng(seed)
    if kind == "random":
        pos = rng.choice(n, size=F, replace=False)
    else:
        start = int(rng.integers(0, n))
        pos = (start + np.arange(F)) % n
        pos = np.unique(pos)
        assert pos.size == F, (pos.size, F, n)
    if P == 2:
        ph = np.full(F, 2, dtype=int)
    else:
        ph = rng.integers(2, P + 1, size=F)
    for k, s in zip(pos.tolist(), ph.tolist()):
        V[0, k, s - 1] = True
    # Base states preserved everywhere; exactly F extra states added.
    assert bool(V[0, :, 0].all()), "genuine fork-only must keep version 1 live"
    assert int((V[0].sum(dim=1) - 1).sum()) == F, "extra-state count != F"
    return V


def build_reads_map(V: torch.Tensor, mode: str, seed: int = 0) -> torch.Tensor:
    """Reader-specific producer map ``[P, n]`` long for genuine fork-only V.

    Row 1 (phase-1 reader) always reads version 1 (base states only).  Later
    readers r=2..P choose deterministically:
      - ``forced_base``: version 1 at every position;
      - ``forced_latest``: max{s <= r : V[k, s-1]} (the CoW read rule);
      - ``forced_random``: uniformly among available versions <= r per position.
    Missing producers would be -1 (none occur with genuine fork-only maps).
    """
    assert V.dim() == 3 and V.shape[0] == 1, tuple(V.shape)
    Vn = V[0].detach().cpu().numpy()
    n, P = Vn.shape
    assert P >= 1
    assert bool(Vn[:, 0].all()), "base version 1 must be live everywhere"
    reads = np.full((P, n), -1, dtype=np.longlong)
    reads[0, :] = 1
    if P == 1:
        return torch.as_tensor(reads)
    if mode == "forced_latest":
        rho = rho_map(V)[0].cpu().numpy()       # [n, P], column r-1 = reader r
        for r in range(2, P + 1):
            reads[r - 1] = rho[:, r - 1]
        return torch.as_tensor(reads)
    if mode == "forced_base":
        for r in range(2, P + 1):
            reads[r - 1] = 1
        return torch.as_tensor(reads)
    assert mode == "forced_random", mode
    rng = np.random.default_rng(seed)
    for r in range(2, P + 1):
        avail = Vn[:, :r]                       # versions 1..r
        scores = np.where(avail, rng.random((n, r)), -1.0)
        pick = np.argmax(scores, axis=1) + 1
        pick = np.where(avail.any(axis=1), pick, -1)
        reads[r - 1] = pick
    return torch.as_tensor(reads)


def _make_head(dim: int, num_classes: int, gen: torch.Generator,
               device, dtype: torch.dtype) -> Head:
    h = Head(dim, num_classes)
    with torch.no_grad():
        for p in h.parameters():
            p.normal_(generator=gen).mul_(LORA_SCALE)
    return h.to(device=device, dtype=dtype)


def copy_params(params: CowParams, device=None, dtype=None) -> CowParams:
    """A detached copy of ``params`` on ``device``/``dtype`` (no shared tensors)."""
    def _t(x):
        out = x.detach().clone()
        if device is not None or dtype is not None:
            out = out.to(device=device, dtype=dtype)
        return out
    loras = {k: [(_t(A), _t(B)) for A, B in v] for k, v in params.loras.items()}
    regs = [_t(r) for r in params.registers]
    heads = []
    for h in params.heads:
        hc = copy.deepcopy(h)
        if device is not None or dtype is not None:
            hc = hc.to(device=device, dtype=dtype)
        heads.append(hc)
    return CowParams(params.P, params.rank, params.dim, params.ffn_dim,
                     params.num_classes, params.adapter_mode, loras, regs,
                     nn.ModuleList(heads))


def gen_later_deltas(bb, stream: str, train_seed: int, P: int, source: str,
                     p1: CowParams, device=None, dtype: torch.dtype = torch.float32):
    """Later-phase LoRA deltas for phases 2..P (independent per phase).

    ``synthetic_later_params``: fresh random rank-r LoRAs (N(0, 0.02^2)),
    drawn per (stream, training seed, phase).  ``trained``: the trained
    phase-1 adapter of ``p1`` reused as each later delta (E03 source).
    """
    assert P >= 1
    if P == 1:
        return []
    if device is None:
        device = p1.loras[PROJ_KEYS[0]][0][0].device
    out = []
    if source == "synthetic_later_params":
        for phase in range(2, P + 1):
            g = torch.Generator(device="cpu").manual_seed(
                stable_seed("e03c", stream, train_seed, phase, source))
            d = {}
            for key in PROJ_KEYS:
                out_d, in_d = proj_dims(key, p1.dim, p1.ffn_dim)
                A = torch.randn(p1.rank, in_d, generator=g) * LORA_SCALE
                B = torch.randn(out_d, p1.rank, generator=g) * LORA_SCALE
                d[key] = (A.to(device=device, dtype=dtype),
                          B.to(device=device, dtype=dtype))
            out.append(d)
    elif source == "trained":
        for phase in range(2, P + 1):
            d = {}
            for key in PROJ_KEYS:
                A, B = p1.loras[key][0]
                d[key] = (A.detach().clone().to(device=device, dtype=dtype),
                          B.detach().clone().to(device=device, dtype=dtype))
            out.append(d)
    else:
        raise ValueError(f"unknown later adapter source {source!r}")
    return out


def make_later_params(bb, p1: CowParams, stream: str, train_seed: int, P: int,
                      source: str, rel_scale: float, calibrated_scale: float,
                      device=None, dtype: torch.dtype = torch.float32) -> CowParams:
    """Build P-phase params: phase 1 = ``p1`` unchanged, phases 2..P later.

    ``rel_scale`` multiplies the calibrated 10% scalar (applied to the B factor,
    linear in the LoRA output); ``calibrated_scale`` comes from the D1 10%
    block-output-change calibration of the phase-2 delta.
    """
    assert P >= 1
    if device is None:
        device = p1.loras[PROJ_KEYS[0]][0][0].device
    p1c = copy_params(p1, device=device, dtype=dtype)
    if P == 1:
        return p1c
    deltas = gen_later_deltas(bb, stream, train_seed, P, source, p1,
                              device=device, dtype=dtype)
    # Rescale only B (linear in the output; same convention as D1).
    mult = float(calibrated_scale) * float(rel_scale)
    loras = {}
    for key in PROJ_KEYS:
        seq = [p1c.loras[key][0]]
        for d in deltas:
            A, B = d[key]
            seq.append((A, B * mult))
        loras[key] = seq
    regs = [p1c.registers[0]]
    for phase in range(2, P + 1):
        g = torch.Generator(device="cpu").manual_seed(
            stable_seed("e03c-reg", stream, train_seed, phase, source))
        regs.append(bb.register_init(g, LORA_SCALE, dtype).to(device=device, dtype=dtype))
    heads = [p1c.heads[0]]
    for phase in range(2, P + 1):
        g = torch.Generator(device="cpu").manual_seed(
            stable_seed("e03c-head", stream, train_seed, phase, source))
        heads.append(_make_head(p1.dim, p1.num_classes, g, device, dtype))
    return CowParams(P, p1.rank, p1.dim, p1.ffn_dim, p1.num_classes,
                     "cumulative", loras, regs, nn.ModuleList(heads))


def versioned_phase1(bb, params: CowParams, h0: torch.Tensor, V: torch.Tensor):
    """Phase-1 reader logits from the reference versioned pass (batch 1)."""
    with torch.no_grad():
        return versioned_forward(bb, params, None, V, h0=h0)[0]


def packed_phase1(bb, params: CowParams, h0: torch.Tensor, V: torch.Tensor,
                  reads: torch.Tensor, weights=None):
    """Phase-1 reader logits from the packed pass (batch 1)."""
    with torch.no_grad():
        return packed_forward(bb, params, None, V, reads=reads, h0=h0,
                              weights=weights)[0]


def build_packed_weights_for(bb, params: CowParams):
    return build_packed_weights(bb, params, merge_mode="merged")


def variant_metrics(logits: np.ndarray, labels: np.ndarray) -> dict:
    """Old-class class-balanced Brier and macro AP (D1/D0 metric definitions)."""
    brier, n_def = class_balanced_brier_n(logits, labels)
    return {"brier": float(brier), "brier_n_defined": int(n_def),
            "ap": float(macro_map(logits, labels))}


def cell_metrics(A, D_ref, D_pack, labels) -> dict:
    """All required per-cell A-vs-D statistics (float32 bitwise; metrics fp64)."""
    A = np.asarray(A)
    D_ref = np.asarray(D_ref)
    D_pack = np.asarray(D_pack)
    labels = np.asarray(labels, dtype=np.float64)
    assert A.shape == D_ref.shape == D_pack.shape == labels.shape, (
        A.shape, D_ref.shape, D_pack.shape, labels.shape)
    out = {}
    for name, D in (("ref", D_ref), ("packed", D_pack)):
        diff = np.abs(D.astype(np.float64) - A.astype(np.float64))
        bit = np.all(D == A, axis=1)
        cls_max = diff.max(axis=0) if diff.size else np.zeros(A.shape[1])
        out[name] = {
            "max_abs_diff": float(diff.max()) if diff.size else 0.0,
            "mean_abs_diff": float(diff.mean()) if diff.size else 0.0,
            "bitwise_equal_inputs": int(bit.sum()),
            "bitwise_equal_rate": float(bit.mean()) if A.shape[0] else 0.0,
            "per_class_max_diff": cls_max.tolist(),
            "per_class_max_diff_max": float(cls_max.max()) if cls_max.size else 0.0,
        }
    rp = np.abs(D_ref.astype(np.float64) - D_pack.astype(np.float64))
    ad_ref = D_ref.astype(np.float64) - A.astype(np.float64)
    ad_pack = D_pack.astype(np.float64) - A.astype(np.float64)
    out["ref_packed"] = {
        "max_abs_on_D": float(rp.max()) if rp.size else 0.0,
        "max_abs_on_A_vs_D": float(np.abs(ad_ref - ad_pack).max()) if rp.size else 0.0,
        "bitwise_D": bool(np.array_equal(D_ref, D_pack)),
    }
    mA = variant_metrics(A, labels)
    mR = variant_metrics(D_ref, labels)
    mP = variant_metrics(D_pack, labels)
    out["metrics_A"] = mA
    out["metrics_D_ref"] = mR
    out["metrics_D_packed"] = mP
    out["delta_ref"] = {
        "brier": float(mR["brier"] - mA["brier"]),
        "ap": float(mR["ap"] - mA["ap"]),
    }
    out["delta_packed"] = {
        "brier": float(mP["brier"] - mA["brier"]),
        "ap": float(mP["ap"] - mA["ap"]),
    }
    out["max_abs_diff"] = max(out["ref"]["max_abs_diff"],
                              out["packed"]["max_abs_diff"])
    out["max_ref_packed"] = out["ref_packed"]["max_abs_on_D"]
    out["tolerance_ok_fp64"] = bool(out["max_abs_diff"] <= TOL_FP64_INV)
    out["tolerance_ok_fp32"] = bool(out["max_abs_diff"] <= TOL_FP32)
    out["bitwise_equal_all"] = bool(np.array_equal(A, D_ref)
                                    and np.array_equal(A, D_pack))
    return out


def audit_d1_fork_only(n: int = 12, P: int = 2) -> dict:
    """Audit of the D1 ``fork_only`` read map via ``attention_mask_for_mode``.

    Constructs a claim on positions 0,1 (version 2 only, base removed) and
    reports which key versions a version-1 (old) query can read under
    ``fork_only`` vs a genuine fork-only map (base retained).
    """
    from cow.diag.common import attention_mask_for_mode
    claim = torch.zeros(1, n, dtype=torch.bool)
    claim[0, :2] = True
    claim_full = torch.cat([claim, torch.zeros(1, 1, dtype=torch.bool)], dim=1)
    allowed_d1 = attention_mask_for_mode("fork_only", n, claim_full)[0]
    # D1 map (make_version_map) removes base at claimed positions: old query
    # keys are version-2 (claimed) patches + register only.  Choose an
    # unclaimed (version-1) query position as the old reader row.
    key_ver = torch.where(claim_full[0], 2, 1)
    query_ver = key_ver
    old_queries = (query_ver == 1).nonzero(as_tuple=True)[0]
    assert old_queries.numel() > 0, "audit needs an unclaimed old query"
    old_row = allowed_d1[int(old_queries[0])]
    reads_v1 = bool((old_row[:n] & (key_ver[:n] == 1)).any())
    reads_v2 = bool((old_row[:n] & (key_ver[:n] == 2)).any())
    reads_reg = bool(old_row[n])
    # Genuine fork-only map keeps base live at claimed positions; phase-1
    # reader reads version 1 at every position (asserted by fork_only_map).
    V = fork_only_map(n, 3, "random", 2, seed=0)
    reads = build_reads_map(V, "forced_latest")
    genuine_row = reads[0]
    return {
        "d1_fork_only_old_query_reads_base_v1": reads_v1,
        "d1_fork_only_old_query_reads_fork_v2": reads_v2,
        "d1_fork_only_old_query_reads_register": reads_reg,
        "d1_fork_only_old_query_visible_patch_count": int(old_row[:n].sum()),
        "d1_claim_count": int(claim.sum()),
        "genuine_old_query_reads_all_base_v1": bool((genuine_row == 1).all()),
        "genuine_old_query_count": int(genuine_row.numel()),
        "note": ("D1 fork_only makes version-1 queries read ONLY version-2 "
                 "(claimed/forked) patch states plus their own register: base "
                 "patch keys are removed, so old readers lose their own keys "
                 "and base states are recomputed under that read map. It is a "
                 "read-removal map (B'), not a genuine fork-only extension."),
    }
