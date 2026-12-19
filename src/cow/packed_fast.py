"""Optimised packed CoW inference paths (G1b).

Two forward paths live here; neither changes ``src/cow/packed.py``:

* ``packed_fast_forward``: specialised **zero-fork** path (no live version > 1
  on any unpadded patch position).  Original patch tokens follow the phase-1
  computation (version-1 merged weights, plain attention / SDPA); registers
  r_2..r_P query the layer-wise phase-1 K/V in a batched register attention;
  no general version management or packed metadata is built.
* ``packed_opt_forward``: optimised **general** packed path for arbitrary
  version maps / reader-specific reads (forks included): fused QKV, shared
  base projections with grouped low-rank LoRA corrections (modes B/C),
  cached BEATs relative bias (computed once per forward, not per layer),
  batched/normalised attention via SDPA where the mask allows it, and no
  per-phase Python projection loops in shared mode.

Weight modes (work item 3):
  ``merged`` (A): materialised per-version merged weights W_p.
  ``shared`` (B): one dense W_0 projection + applicable low-rank corrections
                  applied per version block.
  ``grouped`` (C): one dense W_0 projection + low-rank corrections applied
                  once per adapter to the grouped states that use it
                  (cumulative: version >= t; own: version == t).

Every path reproduces the exact mathematical forward pass of ``packed.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import torch
import torch.nn.functional as F

from .backbones import Backbone
from .params import CowParams, PROJ_KEYS, precompute_lora, merged_cached
from .packed import PackedMeta, pack_states_packed, _live_and_pad


# ----------------------------------------------------------------- utilities

def _sync(h0):
    if h0 is not None and h0.device.type == "cuda":
        torch.cuda.synchronize(h0.device)


def _mark(profile_timings, key, t, h0):
    if profile_timings is None:
        return t
    _sync(h0)
    now = time.perf_counter()
    profile_timings[key] = profile_timings.get(key, 0.0) + (now - t)
    return now


def can_use_fast(
    V: torch.Tensor,
    pad: torch.Tensor | None,
    params: CowParams,
    reads: torch.Tensor | None = None,
    n_reg: int | None = None,
    exclude_registers: bool = False,
    permute_seed: int | None = None,
    batch_size: int = 1,
) -> bool:
    """Whether the zero-fork specialised path applies to this input.

    Requires batch 1, no internal metadata permutation, and every unpadded
    patch position live *only* at version 1.  Padded positions are ignored.
    Reader maps, if given, must pick version 1 at every visible position
    (the latest-available rule for a version-1-only map).
    """
    if batch_size != 1 or permute_seed is not None:
        return False
    if n_reg is not None and not (0 <= n_reg <= params.P):
        return False
    try:
        Vn, padn = _live_and_pad(V, pad if pad is not None else torch.zeros(
            V.shape[-2], dtype=torch.bool, device=V.device))
    except Exception:
        return False
    if Vn.shape[1] != params.P:
        return False
    live = Vn & (~padn).unsqueeze(1)
    if bool(live[:, 1:].any()):
        return False
    if not bool(live[:, 0][~padn].all()):
        return False
    # padded positions do not produce states regardless of V
    if reads is not None:
        r, p = reads, params.P
        if r.dim() == 3 and r.shape[0] == 1:
            r = r[0]
        if r.shape != (p, Vn.shape[0]):
            return False
        vis = ~padn
        if r.shape[1] != vis.shape[0]:
            return False
        if bool((r[:, vis] != 1).any()):
            return False
        # padded positions select nothing (their producer state is absent)
    return True


def _adapter_cat(params: CowParams, phase: int, device, dtype):
    """Concatenate the q/k/v LoRA factors of ``phase`` (1-indexed)."""
    As, Bs = [], []
    for key in ("q", "k", "v"):
        A, B = params.loras[key][phase - 1]
        As.append(A)
        Bs.append(B)
    A_cat = torch.cat(As, dim=0)                # [3r, in]
    B_cat = torch.stack(Bs, dim=0)              # [3, out, r]
    return A_cat, B_cat


def build_fast_weights(bb: Backbone, params: CowParams,
                       weight_mode: str = "grouped",
                       layers: list[int] | None = None):
    """Precompute layer weights for the fast/optimised paths.

    ``weight_mode`` is ``merged`` (A), ``shared`` (B) or ``grouped`` (C).
    For ``merged`` the materialised per-version weights (A) are stored; for
    ``shared``/``grouped`` only W0 and the LoRA factors are kept (no dense
    per-version copies, no B@A cache).
    """
    if weight_mode not in ("merged", "shared", "grouped", "hybrid"):
        raise ValueError(f"unknown weight_mode {weight_mode!r}")
    lora_cache = precompute_lora(params) if weight_mode in ("merged", "hybrid") else None
    layer_ids = range(bb.num_layers) if layers is None else layers
    out = {}
    for l in layer_ids:
        keys = {}
        for key in PROJ_KEYS:
            W0, b0 = bb.proj(l, key)
            adapters = [(params.loras[key][s][0], params.loras[key][s][1])
                        for s in range(params.P)]
            entry = {"W0": W0, "b0": b0, "adapters": adapters,
                     "W1": None, "delta_stack": None,
                     "resA": None, "resB": None, "ranks": None}
            if weight_mode == "merged":
                Ws = [merged_cached(params, key, W0, s + 1, lora_cache)
                      for s in range(params.P)]
                entry["W1"] = Ws[0]
                if params.P > 1:
                    entry["delta_stack"] = torch.stack(
                        [W - Ws[0] for W in Ws[1:]], dim=0)  # [P-1, out, in]
            elif weight_mode == "hybrid":
                entry["W1"] = merged_cached(params, key, W0, 1, lora_cache)
                if params.P > 1:
                    rank = params.rank
                    if params.adapter_mode == "cumulative":
                        max_rank = (params.P - 1) * rank
                    else:
                        max_rank = 2 * rank
                    out_d, in_d = W0.shape
                    resA = torch.zeros((params.P - 1, max_rank, in_d),
                                       device=W0.device, dtype=W0.dtype)
                    resB = torch.zeros((params.P - 1, out_d, max_rank),
                                       device=W0.device, dtype=W0.dtype)
                    ranks = []
                    for s in range(2, params.P + 1):
                        if params.adapter_mode == "cumulative":
                            ts = list(range(2, s + 1))
                            As = [params.loras[key][t - 1][0] for t in ts]
                            Bs = [params.loras[key][t - 1][1] for t in ts]
                            A_st = torch.cat(As, dim=0)
                            B_st = torch.cat(Bs, dim=1)
                        else:
                            A_s, B_s = params.loras[key][s - 1]
                            A_1, B_1 = params.loras[key][0]
                            A_st = torch.cat([A_s, A_1], dim=0)
                            B_st = torch.cat([B_s, -B_1], dim=1)
                        r_s = A_st.shape[0]
                        resA[s - 2, :r_s] = A_st
                        resB[s - 2, :, :r_s] = B_st
                        ranks.append(r_s)
                    entry["resA"] = resA
                    entry["resB"] = resB
                    entry["ranks"] = ranks
            keys[key] = entry
        qkv = {}
        W0q, b0q = keys["q"]["W0"], keys["q"]["b0"]
        W0k, b0k = keys["k"]["W0"], keys["k"]["b0"]
        W0v, b0v = keys["v"]["W0"], keys["v"]["b0"]
        qkv["W0"] = torch.cat([W0q, W0k, W0v], dim=0)
        qkv["b0"] = torch.cat([b0q, b0k, b0v], dim=0)
        qkv["A_cat"], qkv["B_cat"] = [], []
        for t in range(params.P):
            A_cat, B_cat = _adapter_cat(params, t + 1, W0q.device, W0q.dtype)
            qkv["A_cat"].append(A_cat)
            qkv["B_cat"].append(B_cat)
        if weight_mode in ("merged", "hybrid"):
            qkv["W1"] = torch.cat(
                [keys["q"]["W1"], keys["k"]["W1"], keys["v"]["W1"]],
                dim=0)                                  # [3d, d]
        else:
            qkv["W1"] = None
        if weight_mode == "merged" and params.P > 1:
            qkv["delta_stack"] = torch.cat(
                [keys["q"]["delta_stack"], keys["k"]["delta_stack"],
                 keys["v"]["delta_stack"]], dim=1)      # [P-1, 3d, d]
        else:
            qkv["delta_stack"] = None
        if weight_mode == "hybrid" and params.P > 1:
            max_rank = keys["q"]["resA"].shape[1]
            out_d = keys["q"]["resB"].shape[1]
            # batched over (q,k,v,version): [3(P-1), rank, in] / [3(P-1), out, rank]
            qkv["resA_cat"] = torch.stack(
                [keys["q"]["resA"], keys["k"]["resA"], keys["v"]["resA"]],
                dim=0)                                  # [3, P-1, rank, in]
            qkv["resB_cat"] = torch.stack(
                [keys["q"]["resB"], keys["k"]["resB"], keys["v"]["resB"]],
                dim=0)                                  # [3, P-1, out, rank]
            qkv["ranks"] = keys["q"]["ranks"]
        else:
            qkv["resA_cat"] = None
            qkv["resB_cat"] = None
            qkv["ranks"] = None
        # q/k/v are consumed into the fused qkv block; drop duplicate entries.
        for kk in ("q", "k", "v"):
            keys.pop(kk, None)
        out[l] = {"keys": keys, "qkv": qkv,
                  "mode": weight_mode,
                  "adapter_mode": params.adapter_mode}
    return out


# -------------------------------------------------------------- projections

def _add_single_corr(y, x, start, stop, entry, t):
    if stop <= start:
        return
    A, B = entry["adapters"][t - 1]
    xt = x[start:stop]
    y[start:stop].add_(F.linear(F.linear(xt, A), B))


def _add_qkv_corr(y, x, start, stop, qkv, t):
    if stop <= start:
        return
    m = stop - start
    xt = x[start:stop]
    tmp = F.linear(xt, qkv["A_cat"][t - 1])       # [m, 3r]
    r = tmp.shape[-1] // 3
    tmp = tmp.view(m, 3, r).permute(1, 0, 2)      # [3, m, r]
    corr = torch.bmm(qkv["B_cat"][t - 1], tmp.transpose(1, 2))  # [3, out, m]
    corr = corr.permute(2, 0, 1)                  # [m, 3, out]
    out_dim = corr.shape[-1]
    y[start:stop].view(m, 3, out_dim).add_(corr)


def _add_qkv_corr_pack(y, x, start, stop, A_cat, B_cat):
    if stop <= start:
        return
    m = stop - start
    xt = x[start:stop]
    tmp = F.linear(xt, A_cat)
    r = tmp.shape[-1] // 3
    tmp = tmp.view(m, 3, r).permute(1, 0, 2)
    corr = torch.bmm(B_cat, tmp.transpose(1, 2))
    corr = corr.permute(2, 0, 1)
    out_dim = corr.shape[-1]
    y[start:stop].view(m, 3, out_dim).add_(corr)


def _corr_ranges_fast(mode, adapter_mode, N, n_v1, n_reg):
    """Contiguous (start, stop) ranges + adapter index for the fast layout.

    State order: [version-1 block (patches + reg1), reg2, ..., reg_n_reg].
    """
    max_v = max(1, n_reg)
    ranges = []  # (start, stop, t)
    if adapter_mode == "cumulative":
        if mode == "grouped":
            for t in range(1, max_v + 1):
                start = 0 if t == 1 else n_v1 + (t - 2)
                if start < N:
                    ranges.append((start, N, t))
        else:  # shared: per version block
            # version 1 block needs only t=1
            ranges.append((0, n_v1, 1))
            for s in range(2, n_reg + 1):
                idx = n_v1 + (s - 2)
                for t in range(1, s + 1):
                    ranges.append((idx, idx + 1, t))
    else:  # own
        if mode == "grouped":
            ranges.append((0, n_v1, 1))
            for s in range(2, n_reg + 1):
                idx = n_v1 + (s - 2)
                ranges.append((idx, idx + 1, s))
        else:  # shared
            ranges.append((0, n_v1, 1))
            for s in range(2, n_reg + 1):
                idx = n_v1 + (s - 2)
                ranges.append((idx, idx + 1, s))
    return ranges


def _proj_single_fast(x, entry, mode, adapter_mode, n_v1, n_reg):
    N = x.shape[0]
    b0 = entry["b0"]
    if mode == "merged":
        # Base W1 over every state (bias included), then delta_s on registers
        # of version s (delta_stack[s-2] = W_s - W_1).  No slice copies/cats.
        y = F.linear(x, entry["W1"], b0)
        R = N - n_v1
        if R > 0:
            Wd = entry["delta_stack"][:R]            # [R, out, in]
            delta = torch.bmm(x[n_v1:].unsqueeze(1),
                              Wd.transpose(1, 2)).squeeze(1)
            y[n_v1:].add_(delta)
        return y
    if mode == "hybrid":
        y = F.linear(x, entry["W1"], b0)
        R = N - n_v1
        if R > 0:
            xr = x[n_v1:]
            tmp = torch.bmm(entry["resA"][:R], xr.unsqueeze(2))  # [R, rk, 1]
            corr = torch.bmm(entry["resB"][:R], tmp).squeeze(2)
            y[n_v1:].add_(corr)
        return y
    y = F.linear(x, entry["W0"], b0)
    for start, stop, t in _corr_ranges_fast(
            mode, adapter_mode, N, n_v1, n_reg):
        _add_single_corr(y, x, start, stop, entry, t)
    return y


def _proj_qkv_fast(x, qkv, mode, adapter_mode, n_v1, n_reg):
    N, d = x.shape
    if mode == "merged":
        y = F.linear(x, qkv["W1"], qkv["b0"])
        R = N - n_v1
        if R > 0:
            Wd = qkv["delta_stack"][:R]              # [R, 3d, d]
            delta = torch.bmm(x[n_v1:].unsqueeze(1),
                              Wd.transpose(1, 2)).squeeze(1)
            y[n_v1:].add_(delta)
        return y
    if mode == "hybrid":
        y = F.linear(x, qkv["W1"], qkv["b0"])
        R = N - n_v1
        if R > 0:
            xr = x[n_v1:]
            x_rep = xr.repeat(3, 1)
            P1 = qkv["resA_cat"].shape[1]
            if R == P1:
                Ac = qkv["resA_cat"].reshape(-1, qkv["resA_cat"].shape[-2],
                                             qkv["resA_cat"].shape[-1])
                Bc = qkv["resB_cat"].reshape(-1, qkv["resB_cat"].shape[-2],
                                             qkv["resB_cat"].shape[-1])
            else:
                Ac = qkv["resA_cat"][:, :R].reshape(
                    -1, qkv["resA_cat"].shape[-2], qkv["resA_cat"].shape[-1])
                Bc = qkv["resB_cat"][:, :R].reshape(
                    -1, qkv["resB_cat"].shape[-2], qkv["resB_cat"].shape[-1])
            tmp = torch.bmm(Ac, x_rep.unsqueeze(2))
            corr = torch.bmm(Bc, tmp).squeeze(2)
            corr = corr.view(3, R, d).permute(1, 0, 2)   # [R, 3, d]
            y[n_v1:].view(R, 3, d).add_(corr)
        return y
    y = F.linear(x, qkv["W0"], qkv["b0"])
    for start, stop, t in _corr_ranges_fast(
            mode, adapter_mode, N, n_v1, n_reg):
        _add_qkv_corr(y, x, start, stop, qkv, t)
    return y


def _corr_ranges_general(mode, adapter_mode, starts, ends, P):
    N = ends[-1].item() if isinstance(ends, torch.Tensor) else ends[-1]
    ranges = []
    if mode == "grouped":
        if adapter_mode == "cumulative":
            for t in range(1, P + 1):
                a = starts[t - 1]
                if a < N:
                    ranges.append((a, N, t))
        else:
            for t in range(1, P + 1):
                a, b = starts[t - 1], ends[t - 1]
                if b > a:
                    ranges.append((a, b, t))
    else:  # shared: per version block, applicable adapters
        for s in range(1, P + 1):
            a, b = starts[s - 1], ends[s - 1]
            if b <= a:
                continue
            if adapter_mode == "cumulative":
                for t in range(1, s + 1):
                    ranges.append((a, b, t))
            else:
                ranges.append((a, b, s))
    return ranges


def _equal_blocks(starts, ends, P):
    """If version blocks 2..P are contiguous and equally sized, return
    ``(start_version2, block_len, P-1)``; else None."""
    if P < 2:
        return None
    blocks = [(starts[s], ends[s]) for s in range(1, P)]
    sizes = [b - a for a, b in blocks]
    if any(sz <= 0 for sz in sizes) or len(set(sizes)) != 1:
        return None
    for (a, b), (a2, b2) in zip(blocks, blocks[1:]):
        if a2 != b:
            return None
    return blocks[0][0], sizes[0], P - 1


def _proj_single_general(x, entry, mode, adapter_mode, starts, ends, P):
    N = x.shape[0]
    b0 = entry["b0"]
    out_dim = entry["W0"].shape[0]
    if mode == "merged":
        y = F.linear(x, entry["W1"], b0)
        for s in range(2, P + 1):
            a, b = starts[s - 1], ends[s - 1]
            if b > a:
                y[a:b].add_(F.linear(x[a:b], entry["delta_stack"][s - 2]))
        return y
    if mode == "hybrid":
        y = F.linear(x, entry["W1"], b0)
        blk = _equal_blocks(starts, ends, P)
        if blk is not None:
            a0, L, G = blk
            xb = x[a0:a0 + G * L].view(G, L, -1)
            tmp = torch.bmm(entry["resA"][:G], xb.transpose(1, 2))
            corr = torch.bmm(entry["resB"][:G], tmp).permute(0, 2, 1)
            y[a0:a0 + G * L].view(G, L, out_dim).add_(corr)
        else:
            for s in range(2, P + 1):
                a, b = starts[s - 1], ends[s - 1]
                if b > a:
                    r_s = entry["ranks"][s - 2]
                    A_st = entry["resA"][s - 2, :r_s]
                    B_st = entry["resB"][s - 2, :, :r_s]
                    y[a:b].add_(F.linear(F.linear(x[a:b], A_st), B_st))
        return y
    y = F.linear(x, entry["W0"], b0)
    for a, b, t in _corr_ranges_general(
            mode, adapter_mode, starts, ends, P):
        _add_single_corr(y, x, a, b, entry, t)
    return y


def _proj_qkv_general(x, qkv, mode, adapter_mode, starts, ends, P):
    N, d = x.shape
    if mode == "merged":
        y = F.linear(x, qkv["W1"], qkv["b0"])
        for s in range(2, P + 1):
            a, b = starts[s - 1], ends[s - 1]
            if b > a:
                y[a:b].add_(F.linear(x[a:b], qkv["delta_stack"][s - 2]))
        return y
    if mode == "hybrid":
        y = F.linear(x, qkv["W1"], qkv["b0"])
        blk = _equal_blocks(starts, ends, P)
        if blk is not None:
            a0, L, G = blk
            xb = x[a0:a0 + G * L].view(G, L, -1)
            xb3 = xb.repeat(3, 1, 1)
            rank = qkv["resA_cat"].shape[-2]
            in_d = qkv["resA_cat"].shape[-1]
            Ac = qkv["resA_cat"][:, :G].reshape(3 * G, rank, in_d)
            Bc = qkv["resB_cat"][:, :G].reshape(3 * G, d, rank)
            tmp = torch.bmm(Ac, xb3.transpose(1, 2))
            corr = torch.bmm(Bc, tmp).view(3, G, d, L)
            corr = corr.permute(1, 3, 0, 2)          # [G, L, 3, d]
            y[a0:a0 + G * L].view(G, L, 3, d).add_(corr)
        else:
            for s in range(2, P + 1):
                a, b = starts[s - 1], ends[s - 1]
                if b > a:
                    r_s = qkv["ranks"][s - 2]
                    Ac = qkv["resA_cat"][:, s - 2, :r_s].reshape(
                        3 * r_s, -1)
                    Bc = qkv["resB_cat"][:, s - 2, :, :r_s]
                    _add_qkv_corr_pack(y, x, a, b, Ac, Bc)
        return y
    y = F.linear(x, qkv["W0"], qkv["b0"])
    for a, b, t in _corr_ranges_general(
            mode, adapter_mode, starts, ends, P):
        _add_qkv_corr(y, x, a, b, qkv, t)
    return y


# ----------------------------------------------------------------- attention

def _gate_bias(bb: Backbone, layer: int, q_scaled_h: torch.Tensor,
               base_bias: torch.Tensor) -> torch.Tensor:
    """BEATs GRU-gated relative bias from scaled queries ``[H, nq, hd]``."""
    sa = bb.model.encoder.layers[layer].self_attn
    q_s4 = q_scaled_h.unsqueeze(0)                 # [1, H, nq, hd]
    B, H, Nq, hd = q_s4.shape
    query_layer = q_s4 * bb.alpha / bb.scale       # = raw q (same as packed)
    gate_a, gate_b = torch.sigmoid(
        sa.grep_linear(query_layer).view(B, H, Nq, 2, 4).sum(-1, keepdim=False)
    ).chunk(2, dim=-1)
    gate_a_1 = gate_a * (gate_b * sa.grep_a - 1.0) + 2.0
    return (gate_a_1 * base_bias.unsqueeze(0))[0]


def _gate_bias_q(bb: Backbone, layer: int, Q: torch.Tensor,
                 base_bias: torch.Tensor) -> torch.Tensor:
    """BEATs GRU-gated relative bias from raw query projections ``[H, nq, hd]``."""
    sa = bb.model.encoder.layers[layer].self_attn
    q4 = Q.unsqueeze(0)                            # [1, H, nq, hd]
    B, H, Nq, hd = q4.shape
    gate_a, gate_b = torch.sigmoid(
        sa.grep_linear(q4).view(B, H, Nq, 2, 4).sum(-1, keepdim=False)
    ).chunk(2, dim=-1)
    gate_a_1 = gate_a * (gate_b * sa.grep_a - 1.0) + 2.0
    return (gate_a_1 * base_bias.unsqueeze(0))[0]


def _gate_bias_q_batched(bb: Backbone, layer: int, Q: torch.Tensor,
                         base_bias: torch.Tensor) -> torch.Tensor:
    """Gated relative bias for batched queries ``Q [G, H, nq, hd]`` and
    ``base_bias [G, H, nq, nk]`` (BEATs)."""
    sa = bb.model.encoder.layers[layer].self_attn
    G, H, Nq, hd = Q.shape
    gate_a, gate_b = torch.sigmoid(
        sa.grep_linear(Q).view(G, H, Nq, 2, 4).sum(-1, keepdim=False)
    ).chunk(2, dim=-1)
    gate_a_1 = gate_a * (gate_b * sa.grep_a - 1.0) + 2.0
    return gate_a_1 * base_bias


def _attend_h(Q: torch.Tensor, K: torch.Tensor, Vh: torch.Tensor,
              bb: Backbone, layer: int, base_bias: torch.Tensor | None,
              use_sdpa: bool) -> torch.Tensor:
    """Attention over pre-shaped ``[H, nq, hd]`` / ``[H, nk, hd]`` tensors.

    Reproduces ``packed._packed_attention`` (scaled q, optional subtract-max
    and BEATs gated relative bias).  ``base_bias`` is the ungated relative
    bias ``[H, nq, nk]`` cached for the phase, or None when it is zero.
    """
    if use_sdpa:
        if base_bias is not None:
            bias = _gate_bias_q(bb, layer, Q, base_bias)
            mask = bias.unsqueeze(0)
        else:
            mask = None
        out = F.scaled_dot_product_attention(
            Q.unsqueeze(0), K.unsqueeze(0), Vh.unsqueeze(0),
            attn_mask=mask, scale=bb.scale, is_causal=False)
        return out.squeeze(0)
    q_s = Q * bb.scale
    q_s = q_s * (1.0 / bb.alpha)
    bias = None
    if base_bias is not None:
        bias = _gate_bias(bb, layer, q_s, base_bias)
    logits = torch.bmm(q_s, K.transpose(-1, -2))
    if bb.subtract_max:
        logits = (logits - logits.max(dim=-1, keepdim=True).values) * bb.alpha
    if bias is not None:
        logits = logits + bias
    probs = logits.softmax(dim=-1)
    return torch.bmm(probs, Vh)


def _attend_registers(q_regs: torch.Tensor, k_patch: torch.Tensor,
                      v_patch: torch.Tensor, k_self: torch.Tensor | None,
                      v_self: torch.Tensor | None,
                      bb: Backbone) -> torch.Tensor:
    """Batched attention for registers r_2..r_n_reg (no relative bias).

    Each register queries the shared patch keys (version 1) plus its own
    register key/value when registers are not excluded.
    """
    R, d = q_regs.shape
    if R == 0:
        return q_regs.new_zeros((0, d))
    H, hd = bb.num_heads, bb.head_dim
    m = k_patch.shape[0]
    Qh = q_regs.view(R, H, hd).permute(1, 0, 2)          # [H, R, hd]
    q_s = Qh * bb.scale
    q_s = q_s * (1.0 / bb.alpha)
    if m > 0:
        Kp = k_patch.view(m, H, hd).permute(1, 0, 2)     # [H, m, hd]
        Vp = v_patch.view(m, H, hd).permute(1, 0, 2)
        logits = torch.bmm(q_s, Kp.transpose(1, 2))      # [H, R, m]
        out = None
    else:
        Vp = None
        logits = q_regs.new_zeros((H, R, 0))
    if k_self is not None:
        Ks = k_self.view(R, H, hd).permute(1, 0, 2)
        Vs = v_self.view(R, H, hd).permute(1, 0, 2)
        self_logits = (q_s * Ks).sum(dim=-1, keepdim=True)   # [H, R, 1]
        logits = torch.cat([logits, self_logits], dim=-1)
    if logits.shape[-1] == 0:
        return q_regs.new_zeros((R, d))
    if bb.subtract_max:
        logits = (logits - logits.max(dim=-1, keepdim=True).values) * bb.alpha
    probs = logits.softmax(dim=-1)
    if m > 0:
        out = torch.bmm(probs[..., :m], Vp)
    else:
        out = q_regs.new_zeros((H, R, hd))
    if k_self is not None:
        out = out + probs[..., m:m + 1] * Vs
    return out.permute(1, 0, 2).reshape(R, d)


# ------------------------------------------------------------- zero-fork path

def prepare_fast_context(bb: Backbone, params: CowParams, V: torch.Tensor,
                         pad: torch.Tensor | None = None,
                         reads: torch.Tensor | None = None,
                         exclude_registers: bool = False,
                         n_reg: int | None = None,
                         weights=None,
                         weight_mode: str = "hybrid",
                         use_sdpa: bool = True,
                         permute_seed: int | None = None,
                         device=None, dtype=None):
    """Precompute all shape/position metadata for the zero-fork fast path.

    The returned context can be reused across forwards with the same map/pad
    (and captured in a CUDA graph); only ``h0`` changes between calls.
    """
    if n_reg is None:
        n_reg = params.P
    if pad is None:
        pad = torch.zeros(V.shape[-2], dtype=torch.bool, device=V.device)
    if not can_use_fast(V, pad, params, reads=reads, n_reg=n_reg,
                        exclude_registers=exclude_registers,
                        permute_seed=permute_seed, batch_size=1):
        raise ValueError("input is not zero-fork eligible for packed_fast")
    if device is None:
        device = params.registers[0].device if params.registers else V.device
    if dtype is None:
        dtype = params.registers[0].dtype if params.registers else torch.float32
    Vn, padn = _live_and_pad(V, pad)
    pos = (~padn).nonzero(as_tuple=True)[0]
    m = int(pos.numel())
    d = bb.dim
    has_reg1 = n_reg >= 1
    n_v1 = m + (1 if has_reg1 else 0)
    R = max(n_reg - 1, 0)
    N = n_v1 + R
    if N == 0:
        raise ValueError("packed pass has no states")
    if weights is None:
        weights = build_fast_weights(bb, params, weight_mode)
    key_end = n_v1 if not exclude_registers else m
    # Positions (original indices) for all states: patches then registers (-1).
    q_pos_full = (torch.cat([pos, pos.new_full((n_reg,), -1)])
                  if n_reg else pos)
    base_bias1 = None
    if bb.kind == "beats" and key_end > 0:
        base_bias_full = bb.raw_relative_bias(q_pos_full, q_pos_full)
        base_bias1 = base_bias_full[:, :n_v1, :key_end]
    reg_mask = None
    if R > 0 and not exclude_registers:
        reg_mask = torch.zeros((R, N), dtype=torch.bool, device=device)
        if m:
            reg_mask[:, :m] = True
        ridx = torch.arange(R, device=device)
        reg_mask[ridx, n_v1 + ridx] = True
    if n_reg:
        reg_init = torch.stack(
            [params.registers[i].to(device=device, dtype=dtype)
             for i in range(n_reg)], dim=0)
    else:
        reg_init = None
    return {
        "pos": pos, "m": m, "n_reg": n_reg, "n_v1": n_v1, "R": R, "N": N,
        "has_reg1": has_reg1, "reg_init": reg_init, "key_end": key_end,
        "base_bias1": base_bias1, "reg_mask": reg_mask,
        "weights": weights, "mode": weight_mode,
        "adapter_mode": params.adapter_mode, "use_sdpa": use_sdpa,
        "exclude_registers": exclude_registers,
        "H": bb.num_heads, "hd": bb.head_dim, "d": d,
    }


def fast_core_layers(bb: Backbone, params: CowParams, ctx: dict,
                     x: torch.Tensor,
                     profile_timings: dict | None = None,
                     h0_ref: torch.Tensor | None = None):
    """Run the transformer layers + final norm for a prepared fast context."""
    d = ctx["d"]
    H, hd = ctx["H"], ctx["hd"]
    mode = ctx["mode"]
    adapter_mode = ctx["adapter_mode"]
    n_v1, R, N, m = ctx["n_v1"], ctx["R"], ctx["N"], ctx["m"]
    n_reg = ctx["n_reg"]
    key_end = ctx["key_end"]
    exclude_registers = ctx["exclude_registers"]
    base_bias1 = ctx["base_bias1"]
    reg_mask = ctx["reg_mask"]
    use_sdpa = ctx["use_sdpa"]
    weights = ctx["weights"]
    t_prof = profile_timings.get("_t", 0.0) if profile_timings is not None else 0.0
    for layer in range(bb.num_layers):
        lw = weights[layer] if isinstance(weights, dict) else weights[layer]
        if bb.pre_norm:
            x_norm = bb.attn_norm(layer)(x)
            qkv = _proj_qkv_fast(x_norm, lw["qkv"], mode, adapter_mode,
                                 n_v1, n_reg)
            q = qkv[:, :d]
            k = qkv[:, d:2 * d]
            v = qkv[:, 2 * d:]
            if key_end == 0:
                a1 = q.new_zeros((n_v1, d))
            else:
                Q = q[:n_v1].view(n_v1, H, hd).permute(1, 0, 2)
                K = k[:key_end].view(key_end, H, hd).permute(1, 0, 2)
                Vh = v[:key_end].view(key_end, H, hd).permute(1, 0, 2)
                a1 = _attend_h(Q, K, Vh, bb, layer, base_bias1, use_sdpa)
                a1 = a1.permute(1, 0, 2).reshape(n_v1, d)
            if R:
                if use_sdpa:
                    Qr = q[n_v1:].view(R, H, hd).permute(1, 0, 2)
                    if exclude_registers:
                        if m == 0:
                            ar = q.new_zeros((R, d))
                        else:
                            K = k[:m].view(m, H, hd).permute(1, 0, 2)
                            Vh = v[:m].view(m, H, hd).permute(1, 0, 2)
                            out = F.scaled_dot_product_attention(
                                Qr.unsqueeze(0), K.unsqueeze(0),
                                Vh.unsqueeze(0), scale=bb.scale,
                                is_causal=False)
                            ar = out.squeeze(0).permute(1, 0, 2).reshape(R, d)
                    else:
                        K = k.view(N, H, hd).permute(1, 0, 2)
                        Vh = v.view(N, H, hd).permute(1, 0, 2)
                        out = F.scaled_dot_product_attention(
                            Qr.unsqueeze(0), K.unsqueeze(0),
                            Vh.unsqueeze(0), attn_mask=reg_mask,
                            scale=bb.scale, is_causal=False)
                        ar = out.squeeze(0).permute(1, 0, 2).reshape(R, d)
                else:
                    ar = _attend_registers(
                        q[n_v1:], k[:m], v[:m],
                        None if exclude_registers else k[n_v1:],
                        None if exclude_registers else v[n_v1:], bb)
                attn = torch.cat([a1, ar], dim=0)
            else:
                attn = a1
            attn = _proj_single_fast(attn, lw["keys"]["out"], mode,
                                     adapter_mode, n_v1, n_reg)
            x = x + attn
            mlp_in = bb.mlp_norm(layer)(x)
            h = _proj_single_fast(mlp_in, lw["keys"]["fc1"], mode,
                                  adapter_mode, n_v1, n_reg)
            h = bb.act(h)
            h = _proj_single_fast(h, lw["keys"]["fc2"], mode,
                                  adapter_mode, n_v1, n_reg)
            x = x + h
        else:
            qkv = _proj_qkv_fast(x, lw["qkv"], mode, adapter_mode,
                                 n_v1, n_reg)
            q = qkv[:, :d]
            k = qkv[:, d:2 * d]
            v = qkv[:, 2 * d:]
            if key_end == 0:
                a1 = q.new_zeros((n_v1, d))
            else:
                Q = q[:n_v1].view(n_v1, H, hd).permute(1, 0, 2)
                K = k[:key_end].view(key_end, H, hd).permute(1, 0, 2)
                Vh = v[:key_end].view(key_end, H, hd).permute(1, 0, 2)
                a1 = _attend_h(Q, K, Vh, bb, layer, base_bias1, use_sdpa)
                a1 = a1.permute(1, 0, 2).reshape(n_v1, d)
            if R:
                if use_sdpa:
                    Qr = q[n_v1:].view(R, H, hd).permute(1, 0, 2)
                    if exclude_registers:
                        if m == 0:
                            ar = q.new_zeros((R, d))
                        else:
                            K = k[:m].view(m, H, hd).permute(1, 0, 2)
                            Vh = v[:m].view(m, H, hd).permute(1, 0, 2)
                            out = F.scaled_dot_product_attention(
                                Qr.unsqueeze(0), K.unsqueeze(0),
                                Vh.unsqueeze(0), scale=bb.scale,
                                is_causal=False)
                            ar = out.squeeze(0).permute(1, 0, 2).reshape(R, d)
                    else:
                        K = k.view(N, H, hd).permute(1, 0, 2)
                        Vh = v.view(N, H, hd).permute(1, 0, 2)
                        out = F.scaled_dot_product_attention(
                            Qr.unsqueeze(0), K.unsqueeze(0),
                            Vh.unsqueeze(0), attn_mask=reg_mask,
                            scale=bb.scale, is_causal=False)
                        ar = out.squeeze(0).permute(1, 0, 2).reshape(R, d)
                else:
                    ar = _attend_registers(
                        q[n_v1:], k[:m], v[:m],
                        None if exclude_registers else k[n_v1:],
                        None if exclude_registers else v[n_v1:], bb)
                attn = torch.cat([a1, ar], dim=0)
            else:
                attn = a1
            attn = _proj_single_fast(attn, lw["keys"]["out"], mode,
                                     adapter_mode, n_v1, n_reg)
            x = x * bb.deep_norm_alpha + attn
            x = bb.attn_norm(layer)(x)
            residual = x
            h = _proj_single_fast(x, lw["keys"]["fc1"], mode,
                                  adapter_mode, n_v1, n_reg)
            h = bb.act(h)
            h = _proj_single_fast(h, lw["keys"]["fc2"], mode,
                                  adapter_mode, n_v1, n_reg)
            x = residual * bb.deep_norm_alpha + h
            x = bb.mlp_norm(layer)(x)
    if profile_timings is not None:
        t_prof = _mark(profile_timings, "layers", t_prof, h0_ref)
    fn = bb.final_norm()
    if fn is not None:
        x = fn(x)
    if profile_timings is not None:
        _mark(profile_timings, "final_norm", t_prof, h0_ref)
    return x


def fast_core_states(bb: Backbone, params: CowParams, ctx: dict,
                     h0: torch.Tensor):
    """Build the initial fast states from ``h0`` and run layer core."""
    return fast_core_layers(bb, params, ctx, _fast_init_states(ctx, h0),
                            h0_ref=h0)


def fast_heads(bb: Backbone, params: CowParams, ctx: dict,
               x: torch.Tensor, head_mode: str = "register",
               profile_timings: dict | None = None):
    t_heads = None
    if profile_timings is not None:
        _sync(x)
        t_heads = time.perf_counter()
    outs = []
    d = ctx["d"]
    m, n_v1, n_reg = ctx["m"], ctx["n_v1"], ctx["n_reg"]
    for s in range(1, params.P + 1):
        if head_mode == "register":
            if s > n_reg or n_reg == 0:
                raise ValueError(
                    f"head_mode='register' needs register r_{s}, "
                    f"but n_reg={n_reg}")
            ridx = m if s == 1 else n_v1 + (s - 2)
            feat = x[ridx]
        elif head_mode == "pool":
            feat = x[:m].mean(dim=0) if m else torch.zeros(
                d, device=x.device, dtype=x.dtype)
        else:
            raise ValueError(head_mode)
        outs.append(params.heads[s - 1](feat.unsqueeze(0)))
    if profile_timings is not None:
        _sync(x)
        profile_timings["heads"] = profile_timings.get("heads", 0.0) + (
            time.perf_counter() - t_heads)
    return outs


def packed_fast_forward_ctx(bb: Backbone, params: CowParams, ctx: dict,
                            h0: torch.Tensor, head_mode: str = "register",
                            profile_timings: dict | None = None):
    """Graph-capturable fast forward for a prepared context."""
    x = fast_core_states(bb, params, ctx, h0)
    return fast_heads(bb, params, ctx, x, head_mode,
                      profile_timings=profile_timings)


def packed_fast_states(bb: Backbone, params: CowParams, raw: torch.Tensor,
                       V: torch.Tensor, pad: torch.Tensor | None = None,
                       reads: torch.Tensor | None = None,
                       perturb: torch.Tensor | None = None,
                       exclude_registers: bool = False,
                       n_reg: int | None = None,
                       h0: torch.Tensor | None = None,
                       weights=None,
                       weight_mode: str = "hybrid",
                       use_sdpa: bool = True,
                       permute_seed: int | None = None,
                       profile_timings: dict | None = None):
    """Zero-fork specialised pass; returns ``(x, state_info)``."""
    if h0 is None:
        h0, pad_auto, _ = bb.front_end(raw)
    else:
        pad_auto = torch.zeros(h0.shape[0], h0.shape[1],
                               dtype=torch.bool, device=h0.device)
    if perturb is not None:
        h0 = h0 + perturb
    if pad is None:
        pad = pad_auto
    if h0.shape[0] != 1:
        raise ValueError("zero-fork fast path supports batch size 1")
    t = time.perf_counter() if profile_timings is not None else 0.0
    t = _mark(profile_timings, "front_end", t, h0) if profile_timings is not None else t
    ctx = prepare_fast_context(
        bb, params, V, pad=pad, reads=reads,
        exclude_registers=exclude_registers, n_reg=n_reg, weights=weights,
        weight_mode=weight_mode, use_sdpa=use_sdpa,
        permute_seed=permute_seed, device=h0.device, dtype=h0.dtype)
    if profile_timings is not None:
        t = _mark(profile_timings, "state_init", t, h0)
        profile_timings["_t"] = t
    x = fast_core_layers(bb, params, ctx, _fast_init_states(ctx, h0),
                         profile_timings=profile_timings, h0_ref=h0)
    if profile_timings is not None:
        profile_timings.pop("_t", None)
    info = {"kind": "fast", "n_patch": ctx["m"], "n_reg": ctx["n_reg"],
            "N": ctx["N"], "n_v1": ctx["n_v1"], "positions": ctx["pos"],
            "reg_idx": [ctx["m"] if ctx["has_reg1"] else -1]
            + [ctx["n_v1"] + i for i in range(ctx["R"])],
            "patch_idx": torch.arange(ctx["m"], device=x.device)}
    return x, info


def _fast_init_states(ctx: dict, h0: torch.Tensor) -> torch.Tensor:
    if ctx["n_reg"]:
        return torch.cat([h0[0, ctx["pos"]], ctx["reg_init"]], dim=0)
    return h0[0, ctx["pos"]]


def packed_fast_forward(bb: Backbone, params: CowParams, raw: torch.Tensor,
                        V: torch.Tensor, pad: torch.Tensor | None = None,
                        reads: torch.Tensor | None = None,
                        head_mode: str = "register",
                        perturb: torch.Tensor | None = None,
                        exclude_registers: bool = False,
                        n_reg: int | None = None,
                        h0: torch.Tensor | None = None,
                        weights=None,
                        weight_mode: str = "hybrid",
                        use_sdpa: bool = True,
                        permute_seed: int | None = None,
                        profile_timings: dict | None = None):
    """Return ``[z_1, ..., z_P]`` logits from the zero-fork fast pass."""
    x, info = packed_fast_states(
        bb, params, raw, V, pad=pad, reads=reads, perturb=perturb,
        exclude_registers=exclude_registers, n_reg=n_reg, h0=h0,
        weights=weights, weight_mode=weight_mode, use_sdpa=use_sdpa,
        permute_seed=permute_seed, profile_timings=profile_timings)
    # Rebuild minimal ctx-free head path from info (same as fast_heads)
    t_heads = None
    if profile_timings is not None:
        _sync(h0)
        t_heads = time.perf_counter()
    outs = []
    d = bb.dim
    patch_idx = info["patch_idx"]
    for s in range(1, params.P + 1):
        if head_mode == "register":
            ridx = info["reg_idx"][s - 1] if s - 1 < len(info["reg_idx"]) else -1
            if ridx < 0 or s > info["n_reg"]:
                raise ValueError(
                    f"head_mode='register' needs register r_{s}, "
                    f"but n_reg={info['n_reg']}")
            feat = x[ridx]
        elif head_mode == "pool":
            feat = x[patch_idx].mean(dim=0) if patch_idx.numel() else torch.zeros(
                d, device=x.device, dtype=x.dtype)
        else:
            raise ValueError(head_mode)
        outs.append(params.heads[s - 1](feat.unsqueeze(0)))
    if profile_timings is not None:
        _sync(h0)
        profile_timings["heads"] = profile_timings.get("heads", 0.0) + (
            time.perf_counter() - t_heads)
    return outs


# ------------------------------------------------------ general optimised path

def _prepare_opt_groups(meta: PackedMeta, starts, ends, P, base_biases):
    """Group attention phases with identical (nq, nk, bias-presence) shapes
    so the general pass can run one batched SDPA per group."""
    buckets = {}
    zero_ranges = []
    for r in range(P):
        a, b = starts[r], ends[r]
        if b <= a:
            continue
        ki = meta.key_idx[r]
        if ki.numel() == 0:
            zero_ranges.append((a, b))
            continue
        nq, nk = b - a, ki.numel()
        has_bias = base_biases[r] is not None
        buckets.setdefault((nq, nk, has_bias), []).append(r)
    groups = []
    for (nq, nk, has_bias), phases in buckets.items():
        idx = torch.cat([meta.key_idx[r] for r in phases], dim=0)
        bias = None
        if has_bias:
            bias = torch.stack([base_biases[r] for r in phases], dim=0)
        # contiguous destination only if phases are consecutive state blocks
        contig = True
        for r1, r2 in zip(phases, phases[1:]):
            if ends[r1] != starts[r2]:
                contig = False
                break
        groups.append({
            "phases": phases, "nq": nq, "nk": nk, "idx": idx,
            "bias": bias, "contig": contig,
            "a0": starts[phases[0]],
            "b_end": ends[phases[-1]],
        })
    return groups, zero_ranges


def _opt_attention(q, k, v, attn_out, meta, groups, zero_ranges, bb, layer,
                   P, starts, ends, base_biases, use_sdpa):
    H, hd, d = bb.num_heads, bb.head_dim, bb.dim
    if not use_sdpa:
        for a, b in zero_ranges:
            attn_out[a:b] = 0
        qh = q.view(meta.N, H, hd).permute(1, 0, 2).contiguous()
        kh = k.view(meta.N, H, hd).permute(1, 0, 2).contiguous()
        vh = v.view(meta.N, H, hd).permute(1, 0, 2).contiguous()
        for r in range(P):
            a, b = starts[r], ends[r]
            if b <= a:
                continue
            ki = meta.key_idx[r]
            if ki.numel() == 0:
                continue
            nq = b - a
            Q = qh[:, a:b, :].contiguous()
            K = kh.index_select(1, ki)
            Vh = vh.index_select(1, ki)
            out_h = _attend_h(Q, K, Vh, bb, layer, base_biases[r], False)
            attn_out[a:b] = out_h.permute(1, 0, 2).reshape(nq, d)
        return
    for a, b in zero_ranges:
        attn_out[a:b] = 0
    for grp in groups:
        phases = grp["phases"]
        G = len(phases)
        nq, nk = grp["nq"], grp["nk"]
        if G == 1:
            a, b = starts[phases[0]], ends[phases[0]]
            Q = q[a:b].view(nq, H, hd).permute(1, 0, 2).unsqueeze(0)
        else:
            Q = torch.cat([q[starts[r]:ends[r]] for r in phases],
                          dim=0).view(G, nq, H, hd).permute(0, 2, 1, 3)
        Kg = k.index_select(0, grp["idx"])
        Vg = v.index_select(0, grp["idx"])
        K = Kg.view(G, nk, H, hd).permute(0, 2, 1, 3)
        Vh = Vg.view(G, nk, H, hd).permute(0, 2, 1, 3)
        mask = None
        if grp["bias"] is not None:
            mask = _gate_bias_q_batched(bb, layer, Q, grp["bias"])
        out = F.scaled_dot_product_attention(
            Q, K, Vh, attn_mask=mask, scale=bb.scale, is_causal=False)
        if grp["contig"]:
            attn_out[grp["a0"]:grp["b_end"]] = (
                out.permute(0, 2, 1, 3).reshape(G * nq, d))
        else:
            for g, r in enumerate(phases):
                a, b = starts[r], ends[r]
                attn_out[a:b] = out[g].permute(1, 0, 2).reshape(nq, d)


def _opt_ctx_from_meta(bb: Backbone, params: CowParams, meta: PackedMeta,
                       weights, weight_mode: str, use_sdpa: bool,
                       exclude_registers: bool):
    starts = meta.starts.tolist()
    ends = meta.ends.tolist()
    P = params.P
    d = bb.dim
    if weights is None:
        weights = build_fast_weights(bb, params, weight_mode)
    # Cached ungated relative biases per phase (BEATs): independent of layer.
    base_biases = [None] * P
    if bb.kind == "beats":
        for r in range(P):
            a, b = starts[r], ends[r]
            ki = meta.key_idx[r]
            if b <= a or ki.numel() == 0:
                continue
            q_pos = meta.q_pos[r]
            k_pos = meta.key_pos[r]
            if bool((q_pos >= 0).any()) and bool((k_pos >= 0).any()):
                base_biases[r] = bb.raw_relative_bias(q_pos, k_pos)
    attn_groups, zero_ranges = _prepare_opt_groups(
        meta, starts, ends, P, base_biases)
    w0, _ = bb.proj(0, "q")
    dt = w0.dtype
    n_orig = int(meta.reads.shape[1])
    if meta.n_reg:
        reg_flat = torch.stack(
            [params.registers[i].to(device=meta.positions.device, dtype=dt)
             for i in range(meta.n_reg)], dim=0)
    else:
        reg_flat = None
    # meta.gather maps every packed state to [h0 tokens..., registers...]
    gather_idx = torch.where(
        meta.is_reg,
        n_orig + (meta.versions - 1),
        meta.positions)
    device = meta.positions.device
    attn_out = torch.empty((meta.N, d), device=device, dtype=dt)
    return {
        "kind": "opt", "meta": meta, "starts": starts, "ends": ends,
        "P": P, "weights": weights, "mode": weight_mode,
        "adapter_mode": params.adapter_mode, "use_sdpa": use_sdpa,
        "exclude_registers": exclude_registers,
        "base_biases": base_biases, "attn_groups": attn_groups,
        "zero_ranges": zero_ranges, "reg_flat": reg_flat,
        "gather_idx": gather_idx, "attn_out": attn_out,
        "reg_idx_list": [int(v) for v in meta.reg_idx.tolist()],
        "H": bb.num_heads, "hd": bb.head_dim, "d": d,
    }


def prepare_opt_context(bb: Backbone, params: CowParams, V: torch.Tensor,
                        pad: torch.Tensor | None = None,
                        reads: torch.Tensor | None = None,
                        exclude_registers: bool = False,
                        n_reg: int | None = None,
                        weights=None,
                        weight_mode: str = "hybrid",
                        use_sdpa: bool = True,
                        permute_seed: int | None = None):
    """Precompute metadata/weights for the optimised general path (graphable)."""
    if n_reg is None:
        n_reg = params.P
    if pad is None:
        pad = torch.zeros(V.shape[-2], dtype=torch.bool, device=V.device)
    Vn, padn = _live_and_pad(V, pad)
    meta = pack_states_packed(Vn, padn, params.P, reads=reads, n_reg=n_reg,
                              exclude_registers=exclude_registers,
                              permute_seed=permute_seed)
    if meta.N == 0:
        raise ValueError("packed pass has no states")
    return _opt_ctx_from_meta(bb, params, meta, weights, weight_mode,
                              use_sdpa, exclude_registers)


def _opt_core_layers(bb: Backbone, ctx: dict, x: torch.Tensor):
    meta = ctx["meta"]
    starts, ends, P = ctx["starts"], ctx["ends"], ctx["P"]
    weights = ctx["weights"]
    mode, adapter_mode = ctx["mode"], ctx["adapter_mode"]
    use_sdpa = ctx["use_sdpa"]
    base_biases = ctx["base_biases"]
    attn_groups = ctx["attn_groups"]
    zero_ranges = ctx["zero_ranges"]
    d = ctx["d"]
    attn_out = ctx["attn_out"]
    for layer in range(bb.num_layers):
        lw = weights[layer] if isinstance(weights, dict) else weights[layer]
        if bb.pre_norm:
            x_norm = bb.attn_norm(layer)(x)
            qkv = _proj_qkv_general(x_norm, lw["qkv"], mode, adapter_mode,
                                    starts, ends, P)
            q = qkv[:, :d]
            k = qkv[:, d:2 * d]
            v = qkv[:, 2 * d:]
            _opt_attention(q, k, v, attn_out, meta, attn_groups, zero_ranges,
                           bb, layer, P, starts, ends, base_biases, use_sdpa)
            out = _proj_single_general(attn_out, lw["keys"]["out"], mode,
                                       adapter_mode, starts, ends, P)
            x = x + out
            mlp_in = bb.mlp_norm(layer)(x)
            h = _proj_single_general(mlp_in, lw["keys"]["fc1"], mode,
                                     adapter_mode, starts, ends, P)
            h = bb.act(h)
            h = _proj_single_general(h, lw["keys"]["fc2"], mode,
                                     adapter_mode, starts, ends, P)
            x = x + h
        else:
            qkv = _proj_qkv_general(x, lw["qkv"], mode, adapter_mode,
                                    starts, ends, P)
            q = qkv[:, :d]
            k = qkv[:, d:2 * d]
            v = qkv[:, 2 * d:]
            _opt_attention(q, k, v, attn_out, meta, attn_groups, zero_ranges,
                           bb, layer, P, starts, ends, base_biases, use_sdpa)
            out = _proj_single_general(attn_out, lw["keys"]["out"], mode,
                                       adapter_mode, starts, ends, P)
            x = x * bb.deep_norm_alpha + out
            x = bb.attn_norm(layer)(x)
            residual = x
            h = _proj_single_general(x, lw["keys"]["fc1"], mode,
                                     adapter_mode, starts, ends, P)
            h = bb.act(h)
            h = _proj_single_general(h, lw["keys"]["fc2"], mode,
                                     adapter_mode, starts, ends, P)
            x = residual * bb.deep_norm_alpha + h
            x = bb.mlp_norm(layer)(x)
    return x


def opt_core_states(bb: Backbone, params: CowParams, ctx: dict,
                    h0: torch.Tensor):
    if ctx["reg_flat"] is not None:
        source = torch.cat([h0[0], ctx["reg_flat"]], dim=0)
    else:
        source = h0[0]
    x = source.index_select(0, ctx["gather_idx"])
    return _opt_core_layers(bb, ctx, x)


def _opt_heads(meta: PackedMeta, params: CowParams, x: torch.Tensor,
               head_mode: str, d: int, reg_idx_list=None):
    outs = []
    for s in range(1, params.P + 1):
        if head_mode == "register":
            ridx = (reg_idx_list[s - 1] if reg_idx_list is not None
                    else int(meta.reg_idx[s - 1]))
            if ridx < 0:
                raise ValueError(
                    f"head_mode='register' needs register r_{s}, "
                    f"but n_reg={meta.n_reg}")
            feat = x[ridx]
        elif head_mode == "pool":
            idx = meta.pool_idx[s - 1]
            feat = x[idx].mean(dim=0) if idx.numel() else torch.zeros(
                d, device=x.device, dtype=x.dtype)
        else:
            raise ValueError(head_mode)
        outs.append(params.heads[s - 1](feat.unsqueeze(0)))
    return outs


def packed_opt_forward_ctx(bb: Backbone, params: CowParams, ctx: dict,
                           h0: torch.Tensor, head_mode: str = "register"):
    """Graph-capturable optimised general forward for a prepared context."""
    x = opt_core_states(bb, params, ctx, h0)
    fn = bb.final_norm()
    if fn is not None:
        x = fn(x)
    return _opt_heads(ctx["meta"], params, x, head_mode, ctx["d"],
                       ctx.get("reg_idx_list"))


def packed_opt_states(bb: Backbone, params: CowParams, raw: torch.Tensor,
                      V: torch.Tensor, pad: torch.Tensor | None = None,
                      reads: torch.Tensor | None = None,
                      perturb: torch.Tensor | None = None,
                      exclude_registers: bool = False,
                      n_reg: int | None = None,
                      h0: torch.Tensor | None = None,
                      weights=None,
                      weight_mode: str = "hybrid",
                      use_sdpa: bool = True,
                      permute_seed: int | None = None,
                      profile_timings: dict | None = None):
    """Optimised general packed pass for arbitrary maps/reads/forks."""
    if h0 is None:
        h0, pad_auto, _ = bb.front_end(raw)
    else:
        pad_auto = torch.zeros(h0.shape[0], h0.shape[1],
                               dtype=torch.bool, device=h0.device)
    if perturb is not None:
        h0 = h0 + perturb
    if pad is None:
        pad = pad_auto
    if n_reg is None:
        n_reg = params.P
    if h0.shape[0] != 1:
        raise ValueError("packed_opt_states supports batch size 1")
    t = time.perf_counter() if profile_timings is not None else 0.0
    t = _mark(profile_timings, "front_end", t, h0) if profile_timings is not None else t
    Vn, padn = _live_and_pad(V, pad)
    meta = pack_states_packed(Vn, padn, params.P, reads=reads, n_reg=n_reg,
                              exclude_registers=exclude_registers,
                              permute_seed=permute_seed)
    if meta.N == 0:
        raise ValueError("packed pass has no states")
    if profile_timings is not None:
        t = _mark(profile_timings, "pack_meta", t, h0)
    ctx = _opt_ctx_from_meta(bb, params, meta, weights, weight_mode,
                             use_sdpa, exclude_registers)
    if ctx["reg_flat"] is not None:
        source = torch.cat([h0[0], ctx["reg_flat"]], dim=0)
    else:
        source = h0[0]
    x = source.index_select(0, ctx["gather_idx"])
    if profile_timings is not None:
        t = _mark(profile_timings, "state_init", t, h0)
    x = _opt_core_layers(bb, ctx, x)
    if profile_timings is not None:
        t = _mark(profile_timings, "layers", t, h0)
    fn = bb.final_norm()
    if fn is not None:
        x = fn(x)
    if profile_timings is not None:
        _mark(profile_timings, "final_norm", t, h0)
    return x, meta


def packed_opt_forward(bb: Backbone, params: CowParams, raw: torch.Tensor,
                       V: torch.Tensor, pad: torch.Tensor | None = None,
                       reads: torch.Tensor | None = None,
                       head_mode: str = "register",
                       perturb: torch.Tensor | None = None,
                       exclude_registers: bool = False,
                       n_reg: int | None = None,
                       h0: torch.Tensor | None = None,
                       weights=None,
                       weight_mode: str = "hybrid",
                       use_sdpa: bool = True,
                       permute_seed: int | None = None,
                       profile_timings: dict | None = None):
    """Return ``[z_1, ..., z_P]`` logits from the optimised general pass."""
    x, meta = packed_opt_states(
        bb, params, raw, V, pad=pad, reads=reads, perturb=perturb,
        exclude_registers=exclude_registers, n_reg=n_reg, h0=h0,
        weights=weights, weight_mode=weight_mode, use_sdpa=use_sdpa,
        permute_seed=permute_seed, profile_timings=profile_timings)
    t_heads = None
    if profile_timings is not None:
        _sync(h0)
        t_heads = time.perf_counter()
    outs = []
    d = bb.dim
    for s in range(1, params.P + 1):
        if head_mode == "register":
            ridx = int(meta.reg_idx[s - 1])
            if ridx < 0:
                raise ValueError(
                    f"head_mode='register' needs register r_{s}, "
                    f"but n_reg={meta.n_reg}")
            feat = x[ridx]
        elif head_mode == "pool":
            idx = meta.pool_idx[s - 1]
            feat = x[idx].mean(dim=0) if idx.numel() else torch.zeros(
                d, device=x.device, dtype=x.dtype)
        else:
            raise ValueError(head_mode)
        outs.append(params.heads[s - 1](feat.unsqueeze(0)))
    if profile_timings is not None:
        _sync(h0)
        profile_timings["heads"] = profile_timings.get("heads", 0.0) + (
            time.perf_counter() - t_heads)
    return outs


# ------------------------------------------------------- batched zero-fork path

def prepare_fast_context_batch(bb: Backbone, params: CowParams,
                               V: torch.Tensor, pad: torch.Tensor | None,
                               B: int, weights=None,
                               weight_mode: str = "hybrid",
                               use_sdpa: bool = True,
                               n_reg: int | None = None,
                               exclude_registers: bool = False,
                               device=None, dtype=None):
    """Precompute zero-fork context for a batch of B identical-map samples.

    All samples must share the same unpadded positions and the same
    version-1-only map (the batch-32 secondary protocol uses replicated
    zero-fork maps); only ``h0`` differs per sample.
    """
    if n_reg is None:
        n_reg = params.P
    if weight_mode not in ("merged", "hybrid"):
        raise NotImplementedError(
            "batched fast path supports merged/hybrid weight modes")
    if V.dim() == 2:
        V = V.unsqueeze(0)
    if V.shape[0] == 1:
        V = V.expand(B, -1, -1)
    if V.shape[0] != B:
        raise ValueError(f"V batch {V.shape[0]} != B={B}")
    if pad is None:
        pad = torch.zeros((B, V.shape[1]), dtype=torch.bool, device=V.device)
    if pad.dim() == 1:
        pad = pad.unsqueeze(0)
    if pad.shape[0] == 1:
        pad = pad.expand(B, -1)
    if not torch.equal(pad, pad[0:1].expand_as(pad)):
        raise ValueError("batched fast path requires identical padding rows")
    # every sample must be zero-fork eligible (same map)
    for b in range(B):
        if not can_use_fast(V[b:b + 1], pad[b:b + 1], params, reads=None,
                            n_reg=n_reg, exclude_registers=exclude_registers,
                            batch_size=1):
            raise ValueError("input is not zero-fork eligible for batch")
    if device is None:
        device = params.registers[0].device if params.registers else V.device
    if dtype is None:
        dtype = params.registers[0].dtype if params.registers else torch.float32
    pos = (~pad[0].bool()).nonzero(as_tuple=True)[0]
    m = int(pos.numel())
    d = bb.dim
    has_reg1 = n_reg >= 1
    n_v1 = m + (1 if has_reg1 else 0)
    R = max(n_reg - 1, 0)
    N = n_v1 + R
    if N == 0:
        raise ValueError("packed pass has no states")
    if weights is None:
        weights = build_fast_weights(bb, params, weight_mode)
    key_end = n_v1 if not exclude_registers else m
    q_pos_full = (torch.cat([pos, pos.new_full((n_reg,), -1)])
                  if n_reg else pos)
    base_bias1 = None
    if bb.kind == "beats" and key_end > 0:
        base_bias_full = bb.raw_relative_bias(q_pos_full, q_pos_full)
        base_bias1 = base_bias_full[:, :n_v1, :key_end]
    reg_mask = None
    if R > 0 and not exclude_registers:
        reg_mask = torch.zeros((R, N), dtype=torch.bool, device=device)
        if m:
            reg_mask[:, :m] = True
        ridx = torch.arange(R, device=device)
        reg_mask[ridx, n_v1 + ridx] = True
    if n_reg:
        reg_init = torch.stack(
            [params.registers[i].to(device=device, dtype=dtype)
             for i in range(n_reg)], dim=0)
    else:
        reg_init = None
    return {
        "B": B, "pos": pos, "m": m, "n_reg": n_reg, "n_v1": n_v1,
        "R": R, "N": N, "has_reg1": has_reg1, "reg_init": reg_init,
        "key_end": key_end, "base_bias1": base_bias1, "reg_mask": reg_mask,
        "weights": weights, "mode": weight_mode,
        "adapter_mode": params.adapter_mode, "use_sdpa": use_sdpa,
        "exclude_registers": exclude_registers,
        "H": bb.num_heads, "hd": bb.head_dim, "d": d,
    }


def _proj_single_fast_batch(x, entry, mode, adapter_mode, B, N, n_v1, R):
    b0 = entry["b0"]
    out_dim = entry["W0"].shape[0]
    y = F.linear(x, entry["W1"], b0)
    if mode == "merged" and R > 0:
        xr = x.view(B, N, -1)[:, n_v1:, :]
        yv = y.view(B, N, out_dim)
        Wd = entry["delta_stack"][:R]
        for i in range(R):
            yv[:, n_v1 + i, :].add_(F.linear(xr[:, i, :], Wd[i]))
    elif mode == "hybrid" and R > 0:
        xr = x.view(B, N, -1)[:, n_v1:, :]
        yv = y.view(B, N, out_dim)
        for i in range(R):
            r_s = entry["ranks"][i]
            A = entry["resA"][i, :r_s]
            Bm = entry["resB"][i, :, :r_s]
            yv[:, n_v1 + i, :].add_(
                F.linear(F.linear(xr[:, i, :], A), Bm))
    return y


def _proj_qkv_fast_batch(x, qkv, mode, adapter_mode, B, N, n_v1, R, d):
    y = F.linear(x, qkv["W1"], qkv["b0"])
    if R <= 0:
        return y
    xr = x.view(B, N, d)[:, n_v1:, :]                 # [B, R, d]
    yv = y.view(B, N, 3, d)
    if mode == "merged":
        for i in range(R):
            delta = F.linear(xr[:, i, :], qkv["delta_stack"][i])  # [B, 3d]
            yv[:, n_v1 + i, :, :].add_(delta.view(B, 3, d))
    else:
        for i in range(R):
            r_s = qkv["ranks"][i]
            Ac = qkv["resA_cat"][:, i, :r_s]          # [3, r_s, d]
            Bc = qkv["resB_cat"][:, i, :, :r_s]       # [3, d, r_s]
            for kk in range(3):
                tmp = F.linear(xr[:, i, :], Ac[kk])
                yv[:, n_v1 + i, kk, :].add_(F.linear(tmp, Bc[kk]))
    return y


def _attend_batched_h(Q, K, Vh, bb, layer, base_bias, use_sdpa):
    if use_sdpa:
        mask = None
        if base_bias is not None:
            mask = _gate_bias_q_batched(bb, layer, Q, base_bias)
        return F.scaled_dot_product_attention(
            Q, K, Vh, attn_mask=mask, scale=bb.scale, is_causal=False)
    q_s = Q * bb.scale
    q_s = q_s * (1.0 / bb.alpha)
    logits = torch.matmul(q_s, K.transpose(-1, -2))
    if bb.subtract_max:
        logits = (logits - logits.max(dim=-1, keepdim=True).values) * bb.alpha
    if base_bias is not None:
        logits = logits + _gate_bias_q_batched(bb, layer, Q, base_bias)
    probs = logits.softmax(dim=-1)
    return torch.matmul(probs, Vh)


def fast_core_states_batch(bb: Backbone, params: CowParams, ctx: dict,
                           h0: torch.Tensor):
    B, d = ctx["B"], ctx["d"]
    N, m, n_v1, R, n_reg = ctx["N"], ctx["m"], ctx["n_v1"], ctx["R"], ctx["n_reg"]
    H, hd = ctx["H"], ctx["hd"]
    mode, adapter_mode = ctx["mode"], ctx["adapter_mode"]
    key_end = ctx["key_end"]
    exclude_registers = ctx["exclude_registers"]
    base_bias1 = ctx["base_bias1"]
    reg_mask = ctx["reg_mask"]
    use_sdpa = ctx["use_sdpa"]
    weights = ctx["weights"]
    if ctx["n_reg"]:
        regs = ctx["reg_init"].unsqueeze(0).expand(B, -1, -1)
        x = torch.cat([h0[:, ctx["pos"]], regs], dim=1)
    else:
        x = h0[:, ctx["pos"]]
    x = x.reshape(B * N, d)
    for layer in range(bb.num_layers):
        lw = weights[layer] if isinstance(weights, dict) else weights[layer]
        if bb.pre_norm:
            x_norm = bb.attn_norm(layer)(x)
            qkv = _proj_qkv_fast_batch(x_norm, lw["qkv"], mode, adapter_mode,
                                       B, N, n_v1, R, d)
            qkv3 = qkv.view(B, N, 3, d)
            q = qkv3[:, :, 0, :]
            k = qkv3[:, :, 1, :]
            v = qkv3[:, :, 2, :]
            if key_end == 0:
                a1 = q.new_zeros((B, n_v1, d))
            else:
                Q = q[:, :n_v1].view(B, n_v1, H, hd).permute(0, 2, 1, 3)
                K = k[:, :key_end].view(B, key_end, H, hd).permute(0, 2, 1, 3)
                Vh = v[:, :key_end].view(B, key_end, H, hd).permute(0, 2, 1, 3)
                a1 = _attend_batched_h(Q, K, Vh, bb, layer, base_bias1,
                                       use_sdpa)
                a1 = a1.permute(0, 2, 1, 3).reshape(B, n_v1, d)
            if R:
                Qr = q[:, n_v1:].view(B, R, H, hd).permute(0, 2, 1, 3)
                if exclude_registers:
                    if m == 0:
                        ar = q.new_zeros((B, R, d))
                    else:
                        K = k[:, :m].view(B, m, H, hd).permute(0, 2, 1, 3)
                        Vh = v[:, :m].view(B, m, H, hd).permute(0, 2, 1, 3)
                        if use_sdpa:
                            ar = F.scaled_dot_product_attention(
                                Qr, K, Vh, scale=bb.scale).permute(
                                    0, 2, 1, 3).reshape(B, R, d)
                        else:
                            ar = _attend_batched_h(Qr, K, Vh, bb, layer,
                                                   None, False).permute(
                                0, 2, 1, 3).reshape(B, R, d)
                else:
                    K = k.view(B, N, H, hd).permute(0, 2, 1, 3)
                    Vh = v.view(B, N, H, hd).permute(0, 2, 1, 3)
                    if use_sdpa:
                        ar = F.scaled_dot_product_attention(
                            Qr, K, Vh, attn_mask=reg_mask,
                            scale=bb.scale).permute(0, 2, 1, 3).reshape(
                                B, R, d)
                    else:
                        ar = _attend_batched_h(Qr, K, Vh, bb, layer, None,
                                               False).permute(
                            0, 2, 1, 3).reshape(B, R, d)
                attn = torch.cat([a1, ar], dim=1)
            else:
                attn = a1
            attn = _proj_single_fast_batch(
                attn.reshape(B * N, d), lw["keys"]["out"], mode, adapter_mode,
                B, N, n_v1, R)
            x = x + attn
            mlp_in = bb.mlp_norm(layer)(x)
            h = _proj_single_fast_batch(mlp_in, lw["keys"]["fc1"], mode,
                                        adapter_mode, B, N, n_v1, R)
            h = bb.act(h)
            h = _proj_single_fast_batch(h, lw["keys"]["fc2"], mode,
                                        adapter_mode, B, N, n_v1, R)
            x = x + h
        else:
            qkv = _proj_qkv_fast_batch(x, lw["qkv"], mode, adapter_mode,
                                       B, N, n_v1, R, d)
            qkv3 = qkv.view(B, N, 3, d)
            q = qkv3[:, :, 0, :]
            k = qkv3[:, :, 1, :]
            v = qkv3[:, :, 2, :]
            if key_end == 0:
                a1 = q.new_zeros((B, n_v1, d))
            else:
                Q = q[:, :n_v1].view(B, n_v1, H, hd).permute(0, 2, 1, 3)
                K = k[:, :key_end].view(B, key_end, H, hd).permute(0, 2, 1, 3)
                Vh = v[:, :key_end].view(B, key_end, H, hd).permute(0, 2, 1, 3)
                a1 = _attend_batched_h(Q, K, Vh, bb, layer, base_bias1,
                                       use_sdpa)
                a1 = a1.permute(0, 2, 1, 3).reshape(B, n_v1, d)
            if R:
                Qr = q[:, n_v1:].view(B, R, H, hd).permute(0, 2, 1, 3)
                if exclude_registers:
                    if m == 0:
                        ar = q.new_zeros((B, R, d))
                    else:
                        K = k[:, :m].view(B, m, H, hd).permute(0, 2, 1, 3)
                        Vh = v[:, :m].view(B, m, H, hd).permute(0, 2, 1, 3)
                        if use_sdpa:
                            ar = F.scaled_dot_product_attention(
                                Qr, K, Vh, scale=bb.scale).permute(
                                    0, 2, 1, 3).reshape(B, R, d)
                        else:
                            ar = _attend_batched_h(Qr, K, Vh, bb, layer,
                                                   None, False).permute(
                                0, 2, 1, 3).reshape(B, R, d)
                else:
                    K = k.view(B, N, H, hd).permute(0, 2, 1, 3)
                    Vh = v.view(B, N, H, hd).permute(0, 2, 1, 3)
                    if use_sdpa:
                        ar = F.scaled_dot_product_attention(
                            Qr, K, Vh, attn_mask=reg_mask,
                            scale=bb.scale).permute(0, 2, 1, 3).reshape(
                                B, R, d)
                    else:
                        ar = _attend_batched_h(Qr, K, Vh, bb, layer, None,
                                               False).permute(
                            0, 2, 1, 3).reshape(B, R, d)
                attn = torch.cat([a1, ar], dim=1)
            else:
                attn = a1
            attn = _proj_single_fast_batch(
                attn.reshape(B * N, d), lw["keys"]["out"], mode, adapter_mode,
                B, N, n_v1, R)
            x = x * bb.deep_norm_alpha + attn
            x = bb.attn_norm(layer)(x)
            residual = x
            h = _proj_single_fast_batch(x, lw["keys"]["fc1"], mode,
                                        adapter_mode, B, N, n_v1, R)
            h = bb.act(h)
            h = _proj_single_fast_batch(h, lw["keys"]["fc2"], mode,
                                        adapter_mode, B, N, n_v1, R)
            x = residual * bb.deep_norm_alpha + h
            x = bb.mlp_norm(layer)(x)
    fn = bb.final_norm()
    if fn is not None:
        x = fn(x)
    return x.view(B, N, d)


def packed_fast_forward_batch_ctx(bb: Backbone, params: CowParams, ctx: dict,
                                  h0: torch.Tensor,
                                  head_mode: str = "register"):
    B, d = ctx["B"], ctx["d"]
    x = fast_core_states_batch(bb, params, ctx, h0)
    m, n_v1, n_reg = ctx["m"], ctx["n_v1"], ctx["n_reg"]
    outs = []
    for s in range(1, params.P + 1):
        if head_mode == "register":
            if s > n_reg or n_reg == 0:
                raise ValueError(
                    f"head_mode='register' needs register r_{s}, "
                    f"but n_reg={n_reg}")
            ridx = m if s == 1 else n_v1 + (s - 2)
            feat = x[:, ridx, :]
        elif head_mode == "pool":
            feat = x[:, :m, :].mean(dim=1) if m else torch.zeros(
                B, d, device=x.device, dtype=x.dtype)
        else:
            raise ValueError(head_mode)
        outs.append(params.heads[s - 1](feat))
    return outs


def packed_fast_forward_batch(bb: Backbone, params: CowParams,
                              raw: torch.Tensor, V: torch.Tensor,
                              pad: torch.Tensor | None = None,
                              head_mode: str = "register",
                              exclude_registers: bool = False,
                              n_reg: int | None = None,
                              h0: torch.Tensor | None = None,
                              weights=None,
                              weight_mode: str = "hybrid",
                              use_sdpa: bool = True):
    """Batched zero-fork fast path (B identical zero-fork maps)."""
    if h0 is None:
        h0, pad_auto, _ = bb.front_end(raw)
    else:
        pad_auto = torch.zeros(h0.shape[0], h0.shape[1],
                               dtype=torch.bool, device=h0.device)
    if pad is None:
        pad = pad_auto
    B = h0.shape[0]
    ctx = prepare_fast_context_batch(
        bb, params, V, pad=pad, B=B, weights=weights,
        weight_mode=weight_mode, use_sdpa=use_sdpa, n_reg=n_reg,
        exclude_registers=exclude_registers, device=h0.device,
        dtype=h0.dtype)
    return packed_fast_forward_batch_ctx(bb, params, ctx, h0, head_mode)
