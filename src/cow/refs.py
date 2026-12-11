"""Independent reference implementations (spec E02 Method item 5).

These are written separately from ``versioned.py`` and share no code with it
beyond the frozen backbone weights (accessed through the ``Backbone``
wrapper).  ``ref_full_pass`` runs the real backbone layers with LoRA merged
into the weights, so it is the ground truth for F2/F3.  ``ref_restricted`` and
``ref_pcdr`` are literal state-by-state loops (for F1/F4, part B).
"""

from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F

from .params import CowParams, PROJ_KEYS, precompute_lora, merged_cached
from .backbones import Backbone


def _merge(W0: torch.Tensor, adapters: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
    W = W0
    for A, B in adapters:
        W = W + (B @ A)
    return W


def _merged(params: CowParams, key: str, W0: torch.Tensor, version: int,
            lora_cache: dict) -> torch.Tensor:
    return merged_cached(params, key, W0, version, lora_cache)


@contextlib.contextmanager
def _patched_weights(modules, weights, biases):
    saved = []
    for m, W, b in zip(modules, weights, biases):
        saved.append((
            m.weight.data.clone(),
            m.bias.data.clone() if m.bias is not None else None,
        ))
        m.weight.data.copy_(W)
        if m.bias is not None:
            m.bias.data.copy_(b)
    try:
        yield
    finally:
        for m, (w0, b0) in zip(modules, saved):
            m.weight.data.copy_(w0)
            if m.bias is not None:
                m.bias.data.copy_(b0)


def ref_full_pass(bb: Backbone, params: CowParams, raw: torch.Tensor, p: int,
                  head_mode: str = "register"):
    """Ordinary single-history forward with M_p and register r_p.

    ``head_mode`` selects the register readout (default) or mean-pooling over
    the ``n`` patch states (the full pass has no version map, so phase ``p``
    reads every patch)."""
    h0, pad, positions = bb.front_end(raw)
    B, n, d = h0.shape
    reg = params.registers[p - 1].to(h0.dtype).reshape(1, d)
    lora_cache = precompute_lora(params)

    if bb.kind == "beats":
        seq = torch.cat([h0, reg.unsqueeze(0)], dim=1)          # [B, n+1, d]
        q_pos = torch.cat([positions, torch.tensor([-1], device=positions.device)])
        rb = bb.raw_relative_bias(q_pos, q_pos)                 # [H, n+1, n+1]
        pos_bias = rb.reshape(B * bb.num_heads, n + 1, n + 1).contiguous()

        modules, weights, biases = [], [], []
        for layer in range(bb.num_layers):
            for key in ("q", "k", "v", "out", "fc1", "fc2"):
                m = bb.proj_module(layer, key)
                W0, b0 = bb.proj(layer, key)
                modules.append(m)
                weights.append(_merged(params, key, W0, p, lora_cache))
                biases.append(b0)

        x = seq.transpose(0, 1)
        with _patched_weights(modules, weights, biases):
            for layer in range(bb.num_layers):
                l = bb.model.encoder.layers[layer]
                x, _, _ = l(x, need_weights=False, pos_bias=pos_bias)
        x = x.transpose(0, 1)
        feat = x[:, :n].mean(dim=1) if head_mode == "pool" else x[:, -1]
        return params.heads[p - 1](feat)

    # ViT
    seq = torch.cat([h0, reg.unsqueeze(0)], dim=1)
    modules, weights, biases = [], [], []
    for layer in range(bb.num_layers):
        blk = bb.model.blocks[layer]
        (qW, qb), (kW, kb), (vW, vb) = bb._split_qkv(layer)
        modules.append(blk.attn.qkv)
        weights.append(torch.cat([_merged(params, "q", qW, p, lora_cache),
                                  _merged(params, "k", kW, p, lora_cache),
                                  _merged(params, "v", vW, p, lora_cache)], dim=0))
        biases.append(torch.cat([qb, kb, vb], dim=0))
        Wo, bo = bb.proj(layer, "out")
        modules.append(blk.attn.proj)
        weights.append(_merged(params, "out", Wo, p, lora_cache))
        biases.append(bo)
        W1, b1 = bb.proj(layer, "fc1")
        modules.append(blk.mlp.fc1)
        weights.append(_merged(params, "fc1", W1, p, lora_cache))
        biases.append(b1)
        W2, b2 = bb.proj(layer, "fc2")
        modules.append(blk.mlp.fc2)
        weights.append(_merged(params, "fc2", W2, p, lora_cache))
        biases.append(b2)
        blk.attn.fused_attn = False

    x = seq
    with _patched_weights(modules, weights, biases):
        for layer in range(bb.num_layers):
            x = bb.model.blocks[layer](x)
    x = bb.final_norm()(x)
    feat = x[:, :n].mean(dim=1) if head_mode == "pool" else x[:, -1]
    return params.heads[p - 1](feat)


def _batched_attn(bb, layer, Q, K, V, q_pos, k_pos):
    """Batched multi-head attention: queries Q [nq, d] over keys K/V [nk, d].

    ``q_pos``/``k_pos`` are the original position indices (for the BEATs bias).
    Returns ``[nq, d]`` (before the out projection).
    """
    nq, d = Q.shape
    nk = K.shape[0]
    H = bb.num_heads
    hd = bb.head_dim
    Qh = Q.view(nq, H, hd).permute(1, 0, 2).contiguous()   # [H, nq, hd]
    Kh = K.view(nk, H, hd).permute(1, 0, 2).contiguous()
    Vh = V.view(nk, H, hd).permute(1, 0, 2).contiguous()
    q_s = Qh * bb.scale
    q_s = q_s * (1.0 / bb.alpha)
    logits = torch.bmm(q_s, Kh.transpose(-1, -2))           # [H, nq, nk]
    if bb.subtract_max:
        logits = (logits - logits.max(dim=-1, keepdim=True).values) * bb.alpha
    bias = bb.attention_bias(layer, q_pos, k_pos, q_s.unsqueeze(0))
    if bias is not None:
        logits = logits + bias[0]
    probs = logits.softmax(dim=-1)
    out = torch.bmm(probs, Vh)                               # [H, nq, hd]
    return out.permute(1, 0, 2).reshape(nq, d)


def _run_phases(bb, params, h0, states, phase_queries, phase_keys):
    """Explicit-read-rule forward, batched per phase.

    ``states`` is a list of (pos, ver, is_reg); ``phase_queries``/``phase_keys``
    map a phase (1-indexed) to the tensor of query / key state indices.  All
    queries of a phase share one key set (the read rule depends only on the
    query's phase), so each phase's attention is one batched matmul.
    """
    B, n, d = h0.shape
    N = len(states)
    x = torch.empty((N, d), device=h0.device, dtype=h0.dtype)
    for j, (k, s, is_reg) in enumerate(states):
        x[j] = params.registers[s - 1].to(x.dtype) if is_reg else h0[0, k]

    pos_t = torch.tensor([st[0] for st in states])
    vers_t = torch.tensor([st[1] for st in states])
    present = sorted(phase_queries.keys())
    lora_cache = precompute_lora(params)

    for layer in range(bb.num_layers):
        merged = {}
        for key in ("q", "k", "v", "out", "fc1", "fc2"):
            W0, b0 = bb.proj(layer, key)
            for s in present:
                merged[(key, s)] = (merged_cached(params, key, W0, s, lora_cache), b0)

        xa = bb.attn_norm(layer)(x) if bb.pre_norm else x
        Q = torch.empty_like(x)
        K = torch.empty_like(x)
        V = torch.empty_like(x)
        for s in present:
            idx = (vers_t == s).nonzero(as_tuple=True)[0]
            Q[idx] = F.linear(xa[idx], *merged[("q", s)])
            K[idx] = F.linear(xa[idx], *merged[("k", s)])
            V[idx] = F.linear(xa[idx], *merged[("v", s)])

        attn_out = torch.empty_like(x)
        for r in present:
            q_idx = phase_queries[r]
            k_idx = phase_keys[r]
            attn_out[q_idx] = _batched_attn(bb, layer, Q[q_idx], K[k_idx], V[k_idx],
                                            pos_t[q_idx], pos_t[k_idx])

        out_p = torch.empty_like(x)
        for s in present:
            idx = (vers_t == s).nonzero(as_tuple=True)[0]
            out_p[idx] = F.linear(attn_out[idx], *merged[("out", s)])

        if bb.pre_norm:
            x = x + out_p
            mlp_in = bb.mlp_norm(layer)(x)
            h = torch.empty_like(x)
            for s in present:
                idx = (vers_t == s).nonzero(as_tuple=True)[0]
                hh = bb.act(F.linear(mlp_in[idx], *merged[("fc1", s)]))
                h[idx] = F.linear(hh, *merged[("fc2", s)])
            x = x + h
        else:
            x = x * bb.deep_norm_alpha + out_p
            x = bb.attn_norm(layer)(x)
            residual = x
            h = torch.empty_like(x)
            for s in present:
                idx = (vers_t == s).nonzero(as_tuple=True)[0]
                hh = bb.act(F.linear(x[idx], *merged[("fc1", s)]))
                h[idx] = F.linear(hh, *merged[("fc2", s)])
            x = bb.mlp_norm(layer)(residual * bb.deep_norm_alpha + h)

    fn = bb.final_norm()
    if fn is not None:
        x = fn(x)
    return x


def _rho(Vn, k, r):
    for s in range(r, 0, -1):
        if bool(Vn[k, s - 1]):
            return s
    return -1


def ref_restricted(bb: Backbone, params: CowParams, raw: torch.Tensor, V: torch.Tensor, q: int,
                   head_mode: str = "register"):
    """f_q(x; V^{<=q}) with an explicit read rule (for F1, part B)."""
    h0, pad, positions = bb.front_end(raw)
    B, n, d = h0.shape
    Vn = V[0].clone()
    Vn[:, q:] = False

    states = []
    for k in range(n):
        for s in range(1, q + 1):
            if bool(Vn[k, s - 1]):
                states.append((k, s, False))
    n_patch = len(states)
    for s in range(1, q + 1):
        states.append((-1, s, True))

    phase_queries = {r: [] for r in range(1, q + 1)}
    for j, (k, s, is_reg) in enumerate(states):
        phase_queries[s].append(j)

    phase_keys = {r: [] for r in range(1, q + 1)}
    for j, (k, s, is_reg) in enumerate(states):
        for r in range(1, q + 1):
            if is_reg:
                if s == r:
                    phase_keys[r].append(j)
            elif s == _rho(Vn, k, r):
                phase_keys[r].append(j)

    phase_queries = {r: torch.tensor(v) for r, v in phase_queries.items()}
    phase_keys = {r: torch.tensor(v) for r, v in phase_keys.items()}

    x = _run_phases(bb, params, h0, states, phase_queries, phase_keys)
    if head_mode == "pool":
        k_idx = phase_keys[q]
        k_idx = k_idx[k_idx < n_patch]                 # patch states only (read set)
        feat = x[k_idx].mean(dim=0) if k_idx.numel() else torch.zeros(x.shape[1], device=x.device)
        return params.heads[q - 1](feat.unsqueeze(0))
    reg_state = x[n_patch + (q - 1)]
    return params.heads[q - 1](reg_state.unsqueeze(0))


def ref_pcdr(bb: Backbone, params: CowParams, raw: torch.Tensor, owner: torch.Tensor, P: int,
             head_mode: str = "register"):
    """Phase-causal owner-mask routing: one history per position (no forks).

    ``head_mode`` selects the register readout (default) or mean-pooling over
    the positions phase ``r`` reads (owner <= r)."""
    h0, pad, positions = bb.front_end(raw)
    B, n, d = h0.shape
    states = [(int(k), int(owner[k]), False) for k in range(n)]
    n_patch = len(states)
    for s in range(1, P + 1):
        states.append((-1, s, True))

    phase_queries = {r: [] for r in range(1, P + 1)}
    for j, (k, s, is_reg) in enumerate(states):
        phase_queries[s].append(j)

    phase_keys = {r: [] for r in range(1, P + 1)}
    for j, (k, s, is_reg) in enumerate(states):
        for r in range(1, P + 1):
            if is_reg:
                if s == r:
                    phase_keys[r].append(j)
            elif s <= r:
                phase_keys[r].append(j)

    phase_queries = {r: torch.tensor(v) for r, v in phase_queries.items()}
    phase_keys = {r: torch.tensor(v) for r, v in phase_keys.items()}

    x = _run_phases(bb, params, h0, states, phase_queries, phase_keys)
    outs = []
    for s in range(1, P + 1):
        if head_mode == "pool":
            k_idx = phase_keys[s]
            k_idx = k_idx[k_idx < n_patch]          # patch states with owner <= s
            feat = x[k_idx].mean(dim=0) if k_idx.numel() else torch.zeros(x.shape[1], device=x.device)
        else:
            feat = x[n_patch + (s - 1)]
        outs.append(params.heads[s - 1](feat.unsqueeze(0)))
    return outs
