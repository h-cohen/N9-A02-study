"""Fixtures F0-F10 on both backbones (parts A and B).

Each ``run_*`` function takes a wrapped backbone, shared random per-phase
parameters, a random input, the token count ``n``, and a seed, and returns a
dict ``{"pass": bool, "max_diff": float}`` (plus optional extra fields).

Tolerances from spec §5.1.  F10 is recorded (no pass bar).
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from .maps import init_version_map, rho_map
from .versioned import versioned_forward, versioned_states, pack_states
from .refs import ref_full_pass, ref_restricted, ref_pcdr
from .params import PROJ_KEYS, Head


def make_input(bb, seed: int, short: bool):
    """Return ``(raw, n)``: a random input and its token count."""
    g = torch.Generator().manual_seed(seed)
    if bb.kind == "beats":
        samples = 16000 if short else 160000   # 1 s vs 10 s
        raw = torch.randn(1, samples, generator=g)
        from .loaders import beats_n_tokens
        n = beats_n_tokens(1.0 if short else 10.0, bb.cfg)
        return raw, n
    raw = torch.randn(1, 3, 224, 224, generator=g)
    return raw, bb.model.patch_embed.num_patches


# ---------------------------------------------------------------- map builders

def all_reuse_map(n: int, P: int) -> torch.Tensor:
    return init_version_map(1, n, P)


def fork_everywhere_map(n: int, P: int) -> torch.Tensor:
    V = torch.zeros(1, n, P, dtype=torch.bool)
    V[:] = True
    return V


def build_stream(n: int, P: int, seed: int, fork_rate: float = 0.1,
                 claim_rate: float = 0.05, no_claim_from: int | None = None,
                 idle_phase: int | None = None, force_claim: bool = True):
    """Random 5-phase stream.  By default phase 2 always claims >=1 position
    (hiding it from phase 1).  ``no_claim_from`` disables claims for phases >=
    that value; ``idle_phase`` forces that phase to reuse everywhere (F10);
    ``force_claim=False`` disables the guaranteed phase-2 claim (F0 extra).
    """
    g = torch.Generator().manual_seed(seed)
    V = init_version_map(1, n, P)[0]
    perm = torch.randperm(n, generator=g)
    if P >= 2 and force_claim:
        V[perm[0], 0] = False
        V[perm[0], 1] = True                    # hide perm[0] from phase 1
    for p in range(2, P + 1):
        if idle_phase is not None and p == idle_phase:
            continue                            # phase p reuses everywhere
        claim_ok = (no_claim_from is None) or (p < no_claim_from)
        r = torch.rand(n, generator=g)
        fork = r < fork_rate
        claim = (r >= fork_rate) & (r < fork_rate + claim_rate)
        if p == 2 and force_claim:
            fork[perm[0]] = False
            claim[perm[0]] = False
        if not claim_ok:
            claim[:] = False
        V[fork, p - 1] = True
        V[claim, : p - 1] = False
        V[claim, p - 1] = True
    return V.unsqueeze(0)


def no_fork_map(n: int, P: int, seed: int, claim_rate: float = 0.1):
    """Reuse/claim only (no forks): each position has exactly one version."""
    g = torch.Generator().manual_seed(seed)
    V = init_version_map(1, n, P)[0]
    for p in range(2, P + 1):
        r = torch.rand(n, generator=g)
        claim = r < claim_rate
        V[claim, : p - 1] = False
        V[claim, p - 1] = True
    return V.unsqueeze(0)


def owner_from_map(V: torch.Tensor) -> torch.Tensor:
    """For a no-fork map: the single owning version of each position (1-indexed)."""
    Vn = V[0]
    return Vn.float().argmax(dim=1) + 1


def build_stream_counted(n: int, P: int, seed: int, fork_rate: float = 0.1,
                         claim_rate: float = 0.05):
    """Like build_stream but returns (V, n_forks, net_removed).

    ``net_removed`` = sum over claims of (|V_k_before| - 1), the net reduction
    in live versions (Z4: a claim replaces all older versions with one new).
    """
    g = torch.Generator().manual_seed(seed)
    V = init_version_map(1, n, P)[0]
    perm = torch.randperm(n, generator=g)
    n_forks = 0
    net_removed = 0
    if P >= 2:
        V[perm[0], 0] = False
        V[perm[0], 1] = True
        net_removed += 0                         # 1 removed, 1 added -> net 0
    for p in range(2, P + 1):
        r = torch.rand(n, generator=g)
        fork = r < fork_rate
        claim = (r >= fork_rate) & (r < fork_rate + claim_rate)
        if p == 2:
            fork[perm[0]] = False
            claim[perm[0]] = False
        V[fork, p - 1] = True
        n_forks += int(fork.sum())
        before = V[claim, : p - 1].sum(dim=1)    # versions present before claim
        V[claim, : p - 1] = False
        V[claim, p - 1] = True
        net_removed += int((before - 1).clamp(min=0).sum())
    return V.unsqueeze(0), n_forks, net_removed


# ------------------------------------------------------------ param helpers

def _rerandomize(params, phases, seed, re_head=True):
    """Copy params with the given 0-indexed phases' LoRA/register/head re-drawn."""
    g = torch.Generator().manual_seed(seed)
    p2 = copy.copy(params)
    loras = {k: [list(t) for t in v] for k, v in params.loras.items()}
    for key in PROJ_KEYS:
        for s in phases:
            A, B = params.loras[key][s]
            loras[key][s] = (torch.randn(A.shape, generator=g, device=A.device, dtype=A.dtype),
                             torch.randn(B.shape, generator=g, device=B.device, dtype=B.dtype))
    p2.loras = loras
    regs = [r.clone() for r in params.registers]
    for s in phases:
        r = regs[s]
        regs[s] = torch.randn(r.shape, generator=g, device=r.device, dtype=r.dtype)
    p2.registers = regs
    if re_head:
        heads = list(params.heads)
        for s in phases:
            h = Head(params.dim, params.num_classes)
            with torch.no_grad():
                for par in h.parameters():
                    par.normal_(generator=g).mul_(0.02)
            heads[s] = h
        p2.heads = nn.ModuleList(heads)
    return p2


def upstream_patch_states(bb, raw):
    """Unmodified upstream forward on the patch tokens (no adapters, no register).

    BEATs: ``model.extract_features(raw)`` encoder output.  ViT: timm's forward
    with the CLS token removed -- ``patch_embed + pos_embed[1:]`` (no CLS row),
    then the blocks and final norm.  (Removing CLS changes the result, so the
    anchor compares against the CLS-less sequence.)
    """
    if bb.kind == "beats":
        return bb.model.extract_features(raw)[0]
    for blk in bb.model.blocks:
        blk.attn.fused_attn = False
    x = bb.front_end(raw)[0]
    for blk in bb.model.blocks:
        x = blk(x)
    return bb.final_norm()(x)


# ------------------------------------------------------------------ fixtures

def run_f0(bb, params, raw, n, seed):
    P = params.P
    out = {}

    # (a) determinism: two identical calls are bitwise identical.
    V = build_stream(n, P, seed)
    with torch.no_grad():
        z1 = versioned_forward(bb, params, raw, V)
        z2 = versioned_forward(bb, params, raw, V)
    det = max((a - b).abs().max().item() for a, b in zip(z1, z2))
    out["det_max_diff"] = det
    out["det_pass"] = (det == 0.0)

    # (b) upstream anchor: all Delta=0, registers excluded, single version ->
    #     final patch states equal the unmodified upstream forward.
    pz = params.__class__(P, params.rank, params.dim, params.ffn_dim,
                          params.num_classes, params.adapter_mode,
                          {k: [(torch.zeros_like(A), torch.zeros_like(B)) for A, B in v]
                           for k, v in params.loras.items()},
                          [torch.zeros_like(r) for r in params.registers],
                          nn.ModuleList([Head(params.dim, params.num_classes) for _ in range(P)]))
    V1 = all_reuse_map(n, P)
    with torch.no_grad():
        x, _, _, _, _, n_patch = versioned_states(bb, pz, raw, V1, n_reg=0)
        upstream = upstream_patch_states(bb, raw)
    d_anchor = (x[:n_patch].unsqueeze(0) - upstream).abs().max().item()
    out["anchor_max_diff"] = d_anchor
    out["anchor_pass"] = d_anchor <= 1e-6

    # (b-extra) no-claim map -> phase 1 output equals ref_full_pass(1).
    V_vis = build_stream(n, P, seed, claim_rate=0.0, force_claim=False)
    with torch.no_grad():
        z = versioned_forward(bb, params, raw, V_vis)
        ref = ref_full_pass(bb, params, raw, 1)
    d_b = (z[0] - ref).abs().max().item()
    out["restricted_max_diff"] = d_b
    out["restricted_pass"] = d_b <= 1e-6

    # (c) perturbing masked / invisible positions leaves phase-1 outputs
    #     exactly unchanged (diff exactly 0).
    V_c = build_stream(n, P, seed, fork_rate=0.05, claim_rate=0.2)
    with torch.no_grad():
        z_base = versioned_forward(bb, params, raw, V_c)
    Vn = V_c[0]
    rho = rho_map(Vn.unsqueeze(0))[0][:, 0]
    invisible = (rho == -1).nonzero(as_tuple=True)[0]
    h0, _, _ = bb.front_end(raw)
    d = h0.shape[-1]
    pert = torch.zeros(1, n, d, device=raw.device, dtype=raw.dtype)
    if invisible.numel():
        pert[0, invisible] = torch.randn(invisible.numel(), d, device=raw.device)
    with torch.no_grad():
        z_pert_pos = versioned_forward(bb, params, raw, V_c, perturb=pert)
    d_pos = (z_base[0] - z_pert_pos[0]).abs().max().item()

    params2 = _rerandomize(params, list(range(1, P)), seed + 777, re_head=False)
    with torch.no_grad():
        z_pert_reg = versioned_forward(bb, params2, raw, V_c)
    d_reg = (z_base[0] - z_pert_reg[0]).abs().max().item()

    out["perturb_max_diff"] = max(d_pos, d_reg)
    out["perturb_pass"] = (d_pos == 0.0) and (d_reg == 0.0)
    out["pass"] = out["det_pass"] and out["anchor_pass"] and out["restricted_pass"] and out["perturb_pass"]
    out["max_diff"] = max(det, d_anchor, d_b, d_pos, d_reg)
    return out


def run_f1(bb, params, raw, n, seed):
    V = build_stream(n, params.P, seed)
    with torch.no_grad():
        z = versioned_forward(bb, params, raw, V)
        diffs = []
        for q in range(1, params.P + 1):
            rr = ref_restricted(bb, params, raw, V, q)
            diffs.append((z[q - 1] - rr).abs().max().item())
    d = max(diffs)
    return {"pass": d <= 1e-5, "max_diff": d, "per_q": diffs}


def run_f2(bb, params, raw, n, seed):
    V = all_reuse_map(n, params.P)
    with torch.no_grad():
        z = versioned_forward(bb, params, raw, V)
        ref = ref_full_pass(bb, params, raw, 1)
    d = (z[0] - ref).abs().max().item()
    return {"pass": d <= 1e-6, "max_diff": d}


def run_f3(bb, params, raw, n, seed):
    V = fork_everywhere_map(n, params.P)
    with torch.no_grad():
        z = versioned_forward(bb, params, raw, V)
        diffs = []
        for p in range(1, params.P + 1):
            ref = ref_full_pass(bb, params, raw, p)
            diffs.append((z[p - 1] - ref).abs().max().item())
    d = max(diffs)
    return {"pass": d <= 1e-5, "max_diff": d, "per_phase": diffs}


def run_f4(bb, params, raw, n, seed):
    V = no_fork_map(n, params.P, seed)
    owner = owner_from_map(V)
    with torch.no_grad():
        z = versioned_forward(bb, params, raw, V)
        rp = ref_pcdr(bb, params, raw, owner, params.P)
        diffs = [(z[p - 1] - rp[p - 1]).abs().max().item() for p in range(1, params.P + 1)]
    d = max(diffs)
    return {"pass": d <= 1e-5, "max_diff": d, "per_phase": diffs}


def run_f5(bb, params, raw, n, seed):
    q = 2
    V = build_stream(n, params.P, seed)
    with torch.no_grad():
        zq = versioned_forward(bb, params, raw, V)[q - 1]
    diffs = []
    bitwise = 0
    for t in range(10):
        p2 = _rerandomize(params, list(range(q, params.P)), seed + 1000 + t)
        with torch.no_grad():
            zt = versioned_forward(bb, p2, raw, V)[q - 1]
        diffs.append((zt - zq).abs().max().item())
        if torch.equal(zt, zq):
            bitwise += 1
    d = max(diffs)
    rate = bitwise / 10.0
    return {"pass": d <= 1e-6, "max_diff": d, "bitwise_rate": rate}


def run_f6(bb, params, raw, n, seed):
    q = 2
    V = build_stream(n, params.P, seed, no_claim_from=q + 1)
    with torch.no_grad():
        z = versioned_forward(bb, params, raw, V)
        rr = ref_restricted(bb, params, raw, V, q)
    d = (z[q - 1] - rr).abs().max().item()
    return {"pass": d <= 1e-6, "max_diff": d}


def run_f7(bb, params, raw, n, seed):
    P = params.P
    out = {}
    V = build_stream(n, P, seed, fork_rate=0.05, claim_rate=0.2)
    h0, pad, positions = bb.front_end(raw)
    Vn = V[0]
    pos, vers, is_reg, allowed, n_patch = pack_states(Vn, pad[0], P)
    rho = rho_map(Vn.unsqueeze(0))[0]
    ok = True
    for r in range(1, P + 1):
        row = allowed[r - 1]
        if int(row[n_patch:].sum()) != 1:
            ok = False
        for k in range(n):
            idx = (pos == k)
            cnt = int(row[idx].sum())
            vis = int(rho[k, r - 1]) >= 1
            if cnt != (1 if vis else 0):
                ok = False
        nvis = int((rho[:, r - 1] >= 1).sum())
        if int(row.sum()) != nvis + 1:
            ok = False
    out["mask_pass"] = ok

    if bb.kind == "beats":
        Vf = build_stream(n, P, seed, claim_rate=0.0)
        pos, vers, is_reg, allowed, n_patch = pack_states(Vf[0], pad[0], P)
        bias1 = bb.raw_relative_bias(pos, pos)
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(pos.numel(), generator=g)
        pos2 = pos[perm]
        bias2 = bb.raw_relative_bias(pos2, pos2)
        ref = bias1[:, perm][:, :, perm]
        diff = (bias2 - ref).abs().max().item()
        out["bias_perm_max_diff"] = diff
        out["bias_perm_pass"] = (diff == 0.0)
    else:
        out["bias_perm_pass"] = True
        out["bias_perm_max_diff"] = 0.0

    out["pass"] = out["mask_pass"] and out["bias_perm_pass"]
    out["max_diff"] = out.get("bias_perm_max_diff", 0.0)
    return out


def run_f8(bb, params, raw, n, seed):
    P = params.P
    V, n_forks, net_removed = build_stream_counted(n, P, seed)
    h0, pad, positions = bb.front_end(raw)
    pos, vers, is_reg, allowed, n_patch = pack_states(V[0], pad[0], P)
    measured = n_patch + P
    formula = n + n_forks - net_removed + P
    count_pass = (measured == formula)
    return {
        "pass": count_pass,
        "max_diff": float(measured != formula),
        "count": {"measured": measured, "formula": formula,
                  "n_forks": n_forks, "net_removed": net_removed},
        "latency_memory": "pending",           # no idle GPU for the whole measurement
    }


def run_f9(bb, params, raw, n, seed):
    P = params.P
    g = torch.Generator().manual_seed(seed)
    j = int(torch.randint(0, n, (1,), generator=g))
    # base map: phase 2 forks j; variant: phase 2 reuses j (all else identical).
    V_fork = init_version_map(1, n, P)
    V_reuse = init_version_map(1, n, P)
    V_fork[0, j, 1] = True
    with torch.no_grad():
        zf = versioned_forward(bb, params, raw, V_fork)
        zr = versioned_forward(bb, params, raw, V_reuse)
    # forking at phase 2 must leave the older (phase-1) output unchanged
    d = (zf[0] - zr[0]).abs().max().item()
    return {"pass": d <= 1e-6, "max_diff": d, "forked_pos": j}


def run_f10(bb, params, raw, n, seed):
    P = params.P
    p = 3
    V = build_stream(n, P, seed, idle_phase=p)
    with torch.no_grad():
        z_base = versioned_forward(bb, params, raw, V)[p - 1]
    changes = []
    for t in range(10):
        p2 = _rerandomize(params, [p - 1], seed + 2000 + t, re_head=False)
        with torch.no_grad():
            zt = versioned_forward(bb, p2, raw, V)[p - 1]
        changes.append((zt - z_base).abs().max().item())
    return {"pass": True, "max_diff": max(changes),
            "recorded": {"max_change": max(changes),
                         "mean_change": float(torch.tensor(changes).mean().item())}}


FIXTURES = {
    "F0": run_f0, "F1": run_f1, "F2": run_f2, "F3": run_f3, "F4": run_f4,
    "F5": run_f5, "F6": run_f6, "F7": run_f7, "F8": run_f8, "F9": run_f9,
    "F10": run_f10,
}
