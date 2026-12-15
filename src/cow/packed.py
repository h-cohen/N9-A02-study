"""Packed five-phase CoW inference pass (E02b / spec v2.4.1 R3-A, R2).

The packed pass is mathematically equivalent to ``versioned.py`` (the
correctness oracle) for the latest-available read rule, and extends it to the
reader-specific read map of CoW-RS (R2): ``reads[r-1, k]`` is the producer
version read by phase ``r`` at position ``k`` (or ``<= 0`` / a missing version,
which makes that position invisible to that reader).

Layout
------
Patch states are packed version-major: for each live version ``s`` all live
patch states ``(k, s)`` in ascending position order, followed by the phase-s
register state (unless ``n_reg`` excludes it).  This keeps every version's
states and its register in one contiguous block, so per-version projections
are plain slices of ``x`` and the queries of phase ``r`` are one contiguous
slice.  The total state count is
``n + forks - versions removed by claims + n_reg``.

Attention is computed per reader phase on the gathered producer states (one
key per visible position, plus the reader's own register).  There is no dense
``[N, N]`` mask and no Python loop over positions/queries: stores the gather
indices once, then every layer runs one batched matmul per phase (P is fixed,
typically 5).  BEATs relative bias is always computed from the original
position indices stored in the metadata, never from packed indices.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import torch
import torch.nn.functional as F

from .maps import rho_map
from .params import CowParams, PROJ_KEYS, precompute_lora, merged_cached
from .backbones import Backbone


@dataclass
class PackedMeta:
    positions: torch.Tensor          # [N] long, original index, -1 for registers
    versions: torch.Tensor           # [N] long, producer version 1..P
    is_reg: torch.Tensor             # [N] bool
    state_index: torch.Tensor        # [n, P] long packed index of (k, s), -1 absent
    reads: torch.Tensor              # [P, n] long reader-specific producer version
    starts: torch.Tensor             # [P] long inclusive block start per version
    ends: torch.Tensor               # [P] long exclusive block end per version
    reg_idx: torch.Tensor            # [P] long packed register index, -1 if absent
    key_idx: list                    # per phase: gathered producer state indices + reg
    pool_idx: list                   # per phase: gathered producer state indices (patch)
    q_pos: list                      # per phase: query original positions
    key_pos: list                    # per phase: key original positions
    n_patch: int
    n_reg: int
    N: int


def _live_and_pad(V: torch.Tensor, pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if V.dim() == 3:
        V = V[0]
    if pad.dim() == 2:
        pad = pad[0]
    if V.dim() != 2:
        raise ValueError(f"V must be [n, P] or [1, n, P], got {tuple(V.shape)}")
    if pad.shape != (V.shape[0],):
        raise ValueError(f"pad must be [n], got {tuple(pad.shape)} for n={V.shape[0]}")
    if V.dtype != torch.bool:
        raise ValueError("V must be a bool tensor")
    return V, pad.bool()


def fixed_reads(V: torch.Tensor, mode: str = "latest") -> torch.Tensor:
    """Return a deterministic ``[P, n]`` reader map for CoW-RS controls.

    ``latest``: ``rho_r(k)`` (the versioned pass read rule).
    ``base``: at a position where phase ``r`` has its own live version (fork)
    the fork wins and phase ``r`` reads ``r``; otherwise phase ``r`` reads the
    base version 1 when available, else falls back to the latest available
    earlier version, else invisible (``-1``).
    """
    Vn = V[0] if V.dim() == 3 else V
    n, P = Vn.shape
    latest = rho_map(Vn.unsqueeze(0))[0].transpose(0, 1).contiguous()  # [P, n]
    if mode == "latest":
        return latest
    if mode != "base":
        raise ValueError(f"unknown read mode {mode!r}")
    base = latest.clone()
    # A fork wins over any read: at phase r where version r is live, read r.
    # Otherwise prefer base version 1 when it is live.
    for r in range(1, P + 1):
        row = base[r - 1]
        own = Vn[:, r - 1]
        can_base = Vn[:, 0]
        row = torch.where(own, torch.full_like(row, r), row)
        row = torch.where((~own) & can_base, torch.ones_like(row), row)
        base[r - 1] = row
    return base


def _permute_within_blocks(meta: PackedMeta, permute_seed: int) -> PackedMeta:
    """Permute the packed state order inside every version block (F7 test).

    Block boundaries stay fixed so per-version projections remain contiguous
    slices; all state indices, gather indices and position metadata are remapped
    consistently.  The relative bias is computed from original positions, so the
    packed pass must be invariant to this internal reordering.
    """
    starts = meta.starts.tolist()
    ends = meta.ends.tolist()
    N = meta.N
    device = meta.positions.device
    g = torch.Generator().manual_seed(permute_seed)
    order = torch.empty(N, dtype=torch.long)
    for a, b in zip(starts, ends):
        if b > a:
            order[a:b] = torch.arange(a, b) + 0
            # permute positions within the block (deterministic on CPU generator)
            sub = torch.randperm(b - a, generator=g)
            order[a:b] = torch.arange(a, b)[sub]
    old_to_new = torch.empty(N, dtype=torch.long)
    old_to_new[order] = torch.arange(N)
    # move order to the metadata device
    order_d = order.to(device)
    old_to_new_d = old_to_new.to(device)

    positions = meta.positions[order_d]
    versions = meta.versions[order_d]
    is_reg = meta.is_reg[order_d]

    def _remap_index(t: torch.Tensor) -> torch.Tensor:
        out = torch.full_like(t, -1)
        valid = t >= 0
        out[valid] = old_to_new_d[t[valid]]
        return out

    state_index = _remap_index(meta.state_index)
    reg_idx = _remap_index(meta.reg_idx)
    key_idx = [_remap_index(k) for k in meta.key_idx]
    pool_idx = [_remap_index(k) for k in meta.pool_idx]
    q_pos = [positions[a:b] for a, b in zip(starts, ends)]
    key_pos = [positions[k] if k.numel() else positions.new_empty((0,)) for k in key_idx]
    return PackedMeta(
        positions=positions, versions=versions, is_reg=is_reg,
        state_index=state_index, reads=meta.reads,
        starts=meta.starts, ends=meta.ends, reg_idx=reg_idx,
        key_idx=key_idx, pool_idx=pool_idx, q_pos=q_pos, key_pos=key_pos,
        n_patch=meta.n_patch, n_reg=meta.n_reg, N=N,
    )


def pack_states_packed(V: torch.Tensor, pad: torch.Tensor, P: int,
                       reads: torch.Tensor | None = None,
                       n_reg: int | None = None,
                       exclude_registers: bool = False,
                       permute_seed: int | None = None) -> PackedMeta:
    """Build the packed-state metadata and reader-specific gather indices."""
    Vn, padn = _live_and_pad(V, pad)
    n, Pv = Vn.shape
    if Pv != P:
        raise ValueError(f"V has {Pv} versions, expected P={P}")
    if n_reg is None:
        n_reg = P
    if not (0 <= n_reg <= P):
        raise ValueError(f"n_reg must be in [0, {P}], got {n_reg}")

    device = Vn.device
    live = Vn & (~padn).unsqueeze(1)                  # [n, P]
    counts = live.sum(dim=0).tolist()                 # patch states per version
    block = [counts[s] + (1 if s < n_reg else 0) for s in range(P)]
    starts = []
    off = 0
    for c in block:
        starts.append(off)
        off += c
    N = off
    n_patch = int(sum(counts))

    positions = torch.full((N,), -1, dtype=torch.long, device=device)
    versions = torch.empty((N,), dtype=torch.long, device=device)
    is_reg = torch.zeros((N,), dtype=torch.bool, device=device)
    state_index = torch.full((n, P), -1, dtype=torch.long, device=device)
    reg_idx = torch.full((P,), -1, dtype=torch.long, device=device)

    for s in range(1, P + 1):
        ks = live[:, s - 1].nonzero(as_tuple=True)[0]
        a = starts[s - 1]
        b = a + ks.numel()
        if ks.numel():
            positions[a:b] = ks
            versions[a:b] = s
            state_index[ks, s - 1] = torch.arange(a, b, device=device)
        if s <= n_reg:
            positions[b] = -1
            versions[b] = s
            is_reg[b] = True
            reg_idx[s - 1] = b
    ends = torch.tensor([starts[s - 1] + block[s - 1] for s in range(1, P + 1)],
                        dtype=torch.long, device=device)
    starts_t = torch.tensor(starts, dtype=torch.long, device=device)

    if reads is None:
        reads_t = rho_map(Vn.unsqueeze(0))[0].transpose(0, 1).contiguous()
    else:
        reads_t = reads.to(device=device, dtype=torch.long)
        if reads_t.shape == (1, P, n):
            reads_t = reads_t[0]
        if reads_t.shape != (P, n):
            raise ValueError(f"reads must be [P, n] = ({P}, {n}), got {tuple(reads_t.shape)}")
    if bool((reads_t > P).any()):
        raise ValueError("reads contains a version > P")

    k_arange = torch.arange(n, device=device)
    key_idx, pool_idx, q_pos, key_pos = [], [], [], []
    for r in range(1, P + 1):
        chosen = reads_t[r - 1]
        if bool((chosen > r).any()):
            raise ValueError(f"reader {r} requests a producer version later than its phase")
        safe = chosen.clamp(min=1, max=P)
        lookup = state_index[k_arange, safe - 1]
        valid = (chosen >= 1) & (lookup >= 0)
        patch_keys = lookup[valid]
        pool_idx.append(patch_keys)
        reg_keys = []
        if (not exclude_registers) and r <= n_reg:
            reg_keys.append(reg_idx[r - 1])
        if reg_keys:
            keys = torch.cat([patch_keys, reg_keys[0].reshape(1)], dim=0)
        else:
            keys = patch_keys
        key_idx.append(keys)
        sa, sb = starts[r - 1], starts[r - 1] + block[r - 1]
        q_pos.append(positions[sa:sb])
        key_pos.append(positions[keys] if keys.numel() else positions.new_empty((0,)))

    meta = PackedMeta(
        positions=positions, versions=versions, is_reg=is_reg,
        state_index=state_index, reads=reads_t,
        starts=starts_t, ends=ends, reg_idx=reg_idx,
        key_idx=key_idx, pool_idx=pool_idx, q_pos=q_pos, key_pos=key_pos,
        n_patch=n_patch, n_reg=n_reg, N=N,
    )
    if permute_seed is not None:
        meta = _permute_within_blocks(meta, permute_seed)
    return meta


def _layer_packed_weights(bb: Backbone, params: CowParams, layer: int,
                          merge_mode: str, lora_cache: dict | None) -> dict:
    """Per-layer per-key list of ``(W, b, adapters)`` over versions 1..P."""
    if merge_mode not in ("merged", "onthefly"):
        raise ValueError(merge_mode)
    out = {}
    for key in PROJ_KEYS:
        W0, b0 = bb.proj(layer, key)
        entries = []
        for s in range(1, params.P + 1):
            if merge_mode == "onthefly":
                entries.append((W0, b0, params.adapters_for(key, s)))
            else:
                entries.append((merged_cached(params, key, W0, s, lora_cache), b0, ()))
        out[key] = entries
    return out


def build_packed_weights(bb: Backbone, params: CowParams, merge_mode: str = "merged",
                         layers: list[int] | None = None):
    """Precompute per-layer, per-version projection weights (optional).

    With ``layers=None`` returns a list indexed by layer covering the whole
    backbone; for a subset returns a dict ``{layer: layer_weights}``.  The
    merged form materialises all per-version weights, which is ``P`` copies of
    the backbone projections (report memory separately, Z4).
    """
    lora_cache = precompute_lora(params) if merge_mode == "merged" else None
    if layers is None:
        return [_layer_packed_weights(bb, params, l, merge_mode, lora_cache)
                for l in range(bb.num_layers)]
    return {l: _layer_packed_weights(bb, params, l, merge_mode, lora_cache)
            for l in layers}


def _packed_proj(lw: dict, key: str, x: torch.Tensor,
                 starts: list[int], ends: list[int], P: int) -> torch.Tensor:
    out_dim = lw[key][0][0].shape[0]
    out = torch.empty((x.shape[0], out_dim), device=x.device, dtype=x.dtype)
    for vi in range(P):
        a, b = starts[vi], ends[vi]
        if a == b:
            continue
        W, bias, adapters = lw[key][vi]
        xs = x[a:b]
        y = F.linear(xs, W, bias)
        for A, B in adapters:
            y = y + F.linear(F.linear(xs, A), B)
        out[a:b] = y
    return out


def _packed_attention(bb: Backbone, lw: dict, layer: int, x: torch.Tensor,
                      meta: PackedMeta, starts: list[int], ends: list[int]) -> torch.Tensor:
    P = len(starts)
    N, d = x.shape
    H, hd = bb.num_heads, bb.head_dim
    q = _packed_proj(lw, "q", x, starts, ends, P)
    k = _packed_proj(lw, "k", x, starts, ends, P)
    v = _packed_proj(lw, "v", x, starts, ends, P)
    qh = q.view(N, H, hd)
    kh = k.view(N, H, hd)
    vh = v.view(N, H, hd)

    attn_out = torch.empty((N, d), device=x.device, dtype=x.dtype)
    for vi in range(P):
        a, b = starts[vi], ends[vi]
        if a == b:
            continue
        ki = meta.key_idx[vi]
        if ki.numel() == 0:
            attn_out[a:b] = 0
            continue
        Q = qh[a:b].permute(1, 0, 2).contiguous()          # [H, nq, hd]
        K = kh[ki].permute(1, 0, 2).contiguous()           # [H, nk, hd]
        Vh = vh[ki].permute(1, 0, 2).contiguous()
        q_s = Q * bb.scale
        q_s = q_s * (1.0 / bb.alpha)
        logits = torch.bmm(q_s, K.transpose(-1, -2))       # [H, nq, nk]
        if bb.subtract_max:
            logits = (logits - logits.max(dim=-1, keepdim=True).values) * bb.alpha
        bias = bb.attention_bias(layer, meta.q_pos[vi], meta.key_pos[vi], q_s.unsqueeze(0))
        if bias is not None:
            logits = logits + bias[0]
        probs = logits.softmax(dim=-1)
        out = torch.bmm(probs, Vh).permute(1, 0, 2).reshape(b - a, d)
        attn_out[a:b] = out
    return _packed_proj(lw, "out", attn_out, starts, ends, P)


def _packed_layer(bb: Backbone, lw: dict, layer: int, x: torch.Tensor,
                  meta: PackedMeta, starts: list[int], ends: list[int]) -> torch.Tensor:
    P = len(starts)
    if bb.pre_norm:
        x_norm = bb.attn_norm(layer)(x)
        attn_out = _packed_attention(bb, lw, layer, x_norm, meta, starts, ends)
        x = x + attn_out
        mlp_in = bb.mlp_norm(layer)(x)
        h = _packed_proj(lw, "fc1", mlp_in, starts, ends, P)
        h = bb.act(h)
        h = _packed_proj(lw, "fc2", h, starts, ends, P)
        x = x + h
    else:
        attn_out = _packed_attention(bb, lw, layer, x, meta, starts, ends)
        x = x * bb.deep_norm_alpha + attn_out
        x = bb.attn_norm(layer)(x)
        residual = x
        h = _packed_proj(lw, "fc1", x, starts, ends, P)
        h = bb.act(h)
        h = _packed_proj(lw, "fc2", h, starts, ends, P)
        x = residual * bb.deep_norm_alpha + h
        x = bb.mlp_norm(layer)(x)
    return x


def packed_states(bb: Backbone, params: CowParams, raw: torch.Tensor, V: torch.Tensor,
                  pad: torch.Tensor | None = None,
                  reads: torch.Tensor | None = None,
                  perturb: torch.Tensor | None = None,
                  exclude_registers: bool = False, n_reg: int | None = None,
                  merge_mode: str = "merged", h0: torch.Tensor | None = None,
                  weights=None, permute_seed: int | None = None,
                  profile_timings: dict | None = None):
    """Run the packed pass and return ``(x, meta)`` final packed states."""
    def _sync():
        if h0 is not None and h0.device.type == "cuda":
            torch.cuda.synchronize(h0.device)

    def _mark(key, start):
        if profile_timings is not None:
            _sync()
            now = time.perf_counter()
            profile_timings[key] = profile_timings.get(key, 0.0) + (now - start)
            return now
        return start

    t = time.perf_counter() if profile_timings is not None else 0.0
    if h0 is None:
        h0, pad_auto, _ = bb.front_end(raw)
    else:
        pad_auto = torch.zeros(h0.shape[0], h0.shape[1], dtype=torch.bool,
                               device=h0.device)
    if perturb is not None:
        h0 = h0 + perturb
    if pad is None:
        pad = pad_auto
    Vn, padn = _live_and_pad(V, pad)
    if n_reg is None:
        n_reg = params.P
    t = _mark("front_end", t) if profile_timings is not None else t
    meta = pack_states_packed(Vn, padn, params.P, reads=reads, n_reg=n_reg,
                              exclude_registers=exclude_registers,
                              permute_seed=permute_seed)
    if meta.N == 0:
        raise ValueError("packed pass has no states")
    if profile_timings is not None:
        t = _mark("pack_meta", t)
    d = bb.dim
    x = torch.empty((meta.N, d), device=h0.device, dtype=h0.dtype)
    patch_mask = ~meta.is_reg
    if bool(patch_mask.any()):
        x[patch_mask] = h0[0, meta.positions[patch_mask]]
    if meta.n_reg:
        reg_mask = meta.is_reg
        reg_versions = meta.versions[reg_mask]
        regs = torch.stack([params.registers[int(s) - 1].to(x.dtype)
                            for s in reg_versions.tolist()], dim=0)
        x[reg_mask] = regs
    if profile_timings is not None:
        t = _mark("state_init", t)

    starts = meta.starts.tolist()
    ends = meta.ends.tolist()
    lora_cache = precompute_lora(params) if (weights is None and merge_mode == "merged") else None
    for layer in range(bb.num_layers):
        if weights is None:
            lw = _layer_packed_weights(bb, params, layer, merge_mode, lora_cache)
        elif isinstance(weights, dict):
            lw = weights[layer]
        else:
            lw = weights[layer]
        x = _packed_layer(bb, lw, layer, x, meta, starts, ends)
    if profile_timings is not None:
        t = _mark("layers", t)
    fn = bb.final_norm()
    if fn is not None:
        x = fn(x)
    if profile_timings is not None:
        _mark("final_norm", t)
    return x, meta


def packed_forward(bb: Backbone, params: CowParams, raw: torch.Tensor, V: torch.Tensor,
                   pad: torch.Tensor | None = None,
                   reads: torch.Tensor | None = None,
                   head_mode: str = "register",
                   perturb: torch.Tensor | None = None,
                   exclude_registers: bool = False, n_reg: int | None = None,
                   merge_mode: str = "merged", h0: torch.Tensor | None = None,
                   weights=None, permute_seed: int | None = None,
                   profile_timings: dict | None = None):
    """Run the packed pass and return ``[z_1, ..., z_P]`` logits.

    ``reads`` is the optional reader-specific producer map ``[P, n]`` (default
    latest-available ``rho_r(k)``); missing/invalid producers make that position
    invisible to that reader.  ``weights`` may be the precomputed merged or
    on-the-fly layer weights from :func:`build_packed_weights`.
    """
    x, meta = packed_states(bb, params, raw, V, pad=pad, reads=reads,
                            perturb=perturb, exclude_registers=exclude_registers,
                            n_reg=n_reg, merge_mode=merge_mode, h0=h0, weights=weights,
                            permute_seed=permute_seed,
                            profile_timings=profile_timings)
    t_heads = None
    if profile_timings is not None:
        if x.device.type == "cuda":
            torch.cuda.synchronize(x.device)
        t_heads = time.perf_counter()
    outs = []
    d = bb.dim
    for s in range(1, params.P + 1):
        if head_mode == "register":
            ridx = int(meta.reg_idx[s - 1])
            if ridx < 0:
                raise ValueError(f"head_mode='register' needs register r_{s}, but n_reg={meta.n_reg}")
            feat = x[ridx]
        elif head_mode == "pool":
            idx = meta.pool_idx[s - 1]
            feat = x[idx].mean(dim=0) if idx.numel() else torch.zeros(
                d, device=x.device, dtype=x.dtype)
        else:
            raise ValueError(head_mode)
        outs.append(params.heads[s - 1](feat.unsqueeze(0)))
    if profile_timings is not None:
        if x.device.type == "cuda":
            torch.cuda.synchronize(x.device)
        profile_timings["heads"] = profile_timings.get("heads", 0.0) + (
            time.perf_counter() - t_heads)
    return outs
