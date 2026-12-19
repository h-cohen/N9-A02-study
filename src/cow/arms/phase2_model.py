"""Batched phase-2 forward passes for arms B0-B8 (G2 / v2.5 §5).

Phase 1 is frozen (W0 + Delta_1, register r_1, head H_1).  A phase-2 reader
may add its own register r_2, LoRA Delta_2 (same rank-16 projection-key
placement as phase 1, cumulative M_2 = W0 + Delta_1 + Delta_2), per-class head
H_2, protected memory tokens (B3) or sparse private patch states (B4/B6/B7).
Base patch states are computed with M_1 and are never modified; phase-2 states
read base K/V computed by the producer rule (K/V of state (k,s) once with M_s).
This mirrors ``cow.versioned`` for P=2 and is validated against it in
``tests/test_phase2.py`` (fp64 <= 1e-6).

Arm conventions:
- B0: frozen pooled features of the phase-1 model (M_1 + r_1), head only.
- B1: register only (no LoRA).  B2: register + LoRA, zero forks.
- B3: register + LoRA + ``m`` task-specific memory tokens per layer appended
  as keys at every layer (Sandler et al. CVPR 2022 §2.2/Table 1: memory tokens
  do not attend and are not propagated; old queries never see them).  No
  private patch states.  m is set so extra live states per layer equal F.
- B4: register + LoRA + F appended private patch states at the CoW fork
  positions; phase-2 reader sees base keys AND private keys (one extra key per
  selected position), old readers keep reading base only.
- B6: CoW-F fixed-latest, sparse replacement (base key at a fork position is
  replaced for the phase-2 reader by the private key).  B7 uses the same path
  with policy-selected masks.  B5 is the same mathematical map via the
  independent packed/versioned path (``b5_forward``) and is not retrained.
- B8: full private adaptation via ``plain_forward`` with cumulative P=2.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from cow.params import (CowParams, Head, PROJ_KEYS, merged_cached,
                        precompute_lora, proj_dims)
from cow.train.model import plain_forward

LORA_SCALE = 0.02


# --------------------------------------------------------------- init / params


def _init_head(head: Head, gen: torch.Generator) -> None:
    with torch.no_grad():
        for p in head.parameters():
            p.normal_(generator=gen).mul_(LORA_SCALE)


def init_adapter(bb, dim: int, num_classes: int, rank: int, seed: int,
                 use_lora: bool, use_register: bool, n_memory: int = 0,
                 use_policy: bool = False, policy_hidden: int = 128):
    """Construct a ``Phase2Adapter`` with deterministic, arm-matched init.

    Register/head/memory/policy draws use dedicated generator seeds so the
    register and head initialisations are identical across arms regardless of
    whether an arm has LoRA/memory/policy.
    """
    adapter = Phase2Adapter(bb, dim, num_classes, rank, use_lora,
                            use_register, n_memory, use_policy, policy_hidden)
    if use_lora:
        g = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():
            for key in PROJ_KEYS:
                out_d, in_d = proj_dims(key, dim, bb.ffn_dim)
                adapter.lora_A[key] = nn.Parameter(
                    torch.randn(rank, in_d, generator=g) * LORA_SCALE)
                adapter.lora_B[key] = nn.Parameter(
                    torch.randn(out_d, rank, generator=g) * LORA_SCALE)
    if use_register:
        g = torch.Generator().manual_seed(int(seed) + 1000)
        adapter.register = nn.Parameter(bb.register_init(g, LORA_SCALE, torch.float32))
    g = torch.Generator().manual_seed(int(seed) + 2000)
    adapter.head = Head(dim, num_classes)
    _init_head(adapter.head, g)
    if n_memory > 0:
        g = torch.Generator().manual_seed(int(seed) + 3000)
        adapter.memory = nn.Parameter(
            torch.randn(bb.num_layers, int(n_memory), dim, generator=g) * LORA_SCALE)
    if use_policy:
        g = torch.Generator().manual_seed(int(seed) + 4000)
        adapter.policy = _make_policy(2 * dim, policy_hidden, g)
    return adapter


def _make_policy(in_dim: int, hidden: int, gen: torch.Generator) -> nn.Module:
    lin1 = nn.Linear(in_dim, hidden)
    lin2 = nn.Linear(hidden, 1)
    with torch.no_grad():
        for lin in (lin1, lin2):
            bound = 1.0 / math.sqrt(lin.in_features)
            lin.weight.uniform_(-bound, bound, generator=gen)
            lin.bias.uniform_(-bound, bound, generator=gen)
    return nn.Sequential(lin1, nn.GELU(), lin2)


class Phase2Adapter(nn.Module):
    """Trainable phase-2 parameters (LoRA Delta_2, r_2, H_2, memory, policy)."""

    def __init__(self, bb, dim: int, num_classes: int, rank: int,
                 use_lora: bool, use_register: bool, n_memory: int = 0,
                 use_policy: bool = False, policy_hidden: int = 128):
        super().__init__()
        self.dim = int(dim)
        self.num_classes = int(num_classes)
        self.rank = int(rank)
        self.use_lora = bool(use_lora)
        self.use_register = bool(use_register)
        self.num_layers = bb.num_layers
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        self.register = None
        self.head = None
        self.memory = None
        self.policy = None
        # placeholders are replaced in init_adapter with seeded tensors
        if use_lora:
            for key in PROJ_KEYS:
                out_d, in_d = proj_dims(key, dim, bb.ffn_dim)
                self.lora_A[key] = nn.Parameter(torch.zeros(rank, in_d))
                self.lora_B[key] = nn.Parameter(torch.zeros(out_d, rank))
        if use_register:
            self.register = nn.Parameter(torch.zeros(dim))
        self.head = Head(dim, num_classes)
        if n_memory > 0:
            self.memory = nn.Parameter(torch.zeros(bb.num_layers, int(n_memory), dim))
            self.n_memory = int(n_memory)
        else:
            self.n_memory = 0
        if use_policy:
            self.policy = _make_policy(2 * dim, policy_hidden,
                                       torch.Generator().manual_seed(0))

    def lora_params(self):
        return [*self.lora_A.parameters(), *self.lora_B.parameters()]


# ------------------------------------------------------- phase-1 frozen weights


def precompute_phase1_weights(bb, p1: CowParams):
    """Per-layer merged phase-1 projection weights ``W_1 = W_0 + Delta_1``."""
    cache = precompute_lora(p1)
    out = []
    for layer in range(bb.num_layers):
        lw = {}
        for key in PROJ_KEYS:
            W0, b0 = bb.proj(layer, key)
            W = merged_cached(p1, key, W0, 1, cache)
            lw[key] = (W.detach(), b0.detach())
        out.append(lw)
    return out


def _proj1(fw, layer: int, key: str, x: torch.Tensor) -> torch.Tensor:
    W, b = fw[layer][key]
    return F.linear(x, W, b)


def _proj2(fw, adapter: Phase2Adapter, layer: int, key: str,
           x: torch.Tensor) -> torch.Tensor:
    W, b = fw[layer][key]
    y = F.linear(x, W, b)
    if adapter.use_lora:
        A = adapter.lora_A[key]
        B = adapter.lora_B[key]
        y = y + F.linear(F.linear(x, A), B)
    return y


# ------------------------------------------------------------------- attention


def _as_batched_pos(pos, B: int, device) -> torch.Tensor:
    if pos.dim() == 1:
        return pos.unsqueeze(0).expand(B, -1)
    return pos


def _beats_bias(bb, layer: int, q_pos, k_pos, q_s):
    """Batched BEATs gated relative bias ``[B, H, Nq, Nk]`` from raw positions."""
    sa = bb.model.encoder.layers[layer].self_attn
    rel = k_pos[:, None, :] - q_pos[:, :, None]          # [B, Nq, Nk]
    bucket = bb._bucket(rel)                             # [B, Nq, Nk]
    bias = bb.rel_bias_weight[bucket]                    # [B, Nq, Nk, H]
    bias = bias.permute(0, 3, 1, 2)                      # [B, H, Nq, Nk]
    valid = (q_pos != -1)[:, :, None] & (k_pos != -1)[:, None, :]
    bias = bias * valid[:, None, :, :].to(bias.dtype)
    B, H, Nq, _ = q_s.shape
    query_layer = q_s * bb.alpha / bb.scale
    gate_a, gate_b = torch.sigmoid(
        sa.grep_linear(query_layer).view(B, H, Nq, 2, 4).sum(-1)
    ).chunk(2, dim=-1)
    gate_a_1 = gate_a * (gate_b * sa.grep_a - 1.0) + 2.0
    return gate_a_1 * bias


def _attn_core(bb, layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
               q_pos, k_pos, key_valid: torch.Tensor | None = None):
    """Multi-head attention with optional key-validity mask and BEATs bias."""
    B, Nq, d = q.shape
    Nk = k.shape[1]
    H, hd = bb.num_heads, bb.head_dim
    qh = q.view(B, Nq, H, hd).permute(0, 2, 1, 3).contiguous()
    kh = k.view(B, Nk, H, hd).permute(0, 2, 1, 3).contiguous()
    vh = v.view(B, Nk, H, hd).permute(0, 2, 1, 3).contiguous()
    q_s = qh * bb.scale
    q_s = q_s * (1.0 / bb.alpha)
    logits = q_s @ kh.transpose(-1, -2)                  # [B, H, Nq, Nk]
    if key_valid is not None:
        bad = ~key_valid.to(torch.bool)[:, None, None, :]
        logits = logits.masked_fill(bad, float("-inf"))
    if bb.subtract_max:
        logits = (logits - logits.max(dim=-1, keepdim=True).values) * bb.alpha
    if bb.kind == "beats":
        qp = _as_batched_pos(q_pos, B, q.device)
        kp = _as_batched_pos(k_pos, B, q.device)
        bias = _beats_bias(bb, layer, qp, kp, q_s)
        logits = logits + bias
        if key_valid is not None:
            logits = logits.masked_fill(bad, float("-inf"))
    probs = logits.softmax(dim=-1)
    attn = probs @ vh
    return attn.permute(0, 2, 1, 3).reshape(B, Nq, d)


def _base_layer(bb, fw, layer: int, x: torch.Tensor, pos: torch.Tensor):
    """One phase-1 (M_1) block on base states ``[B, n+1, d]``.

    Returns ``(x_new, k_patch, v_patch)`` where ``k_patch/v_patch`` are the
    base patch K/V at this layer input (first n tokens; producer rule).
    """
    B, S, d = x.shape
    n = S - 1
    if bb.pre_norm:
        xn = bb.attn_norm(layer)(x)
        q = _proj1(fw, layer, "q", xn)
        k = _proj1(fw, layer, "k", xn)
        v = _proj1(fw, layer, "v", xn)
        attn = _attn_core(bb, layer, q, k, v, pos, pos)
        x = x + _proj1(fw, layer, "out", attn)
        mlp_in = bb.mlp_norm(layer)(x)
        h = _proj1(fw, layer, "fc1", mlp_in)
        h = bb.act(h)
        h = _proj1(fw, layer, "fc2", h)
        x = x + h
    else:
        q = _proj1(fw, layer, "q", x)
        k = _proj1(fw, layer, "k", x)
        v = _proj1(fw, layer, "v", x)
        attn = _attn_core(bb, layer, q, k, v, pos, pos)
        x = x * bb.deep_norm_alpha + _proj1(fw, layer, "out", attn)
        x = bb.attn_norm(layer)(x)
        residual = x
        h = _proj1(fw, layer, "fc1", x)
        h = bb.act(h)
        h = _proj1(fw, layer, "fc2", h)
        x = residual * bb.deep_norm_alpha + h
        x = bb.mlp_norm(layer)(x)
    return x, k[:, :n], v[:, :n]


def _phase2_layer_update(bb, fw, adapter, layer: int, x, attn_out):
    """Apply out projection + MLP of the backbone layer to phase-2 states."""
    if bb.pre_norm:
        x = x + _proj2(fw, adapter, layer, "out", attn_out)
        mlp_in = bb.mlp_norm(layer)(x)
        h = _proj2(fw, adapter, layer, "fc1", mlp_in)
        h = bb.act(h)
        h = _proj2(fw, adapter, layer, "fc2", h)
        return x + h
    x = x * bb.deep_norm_alpha + _proj2(fw, adapter, layer, "out", attn_out)
    x = bb.attn_norm(layer)(x)
    residual = x
    h = _proj2(fw, adapter, layer, "fc1", x)
    h = bb.act(h)
    h = _proj2(fw, adapter, layer, "fc2", h)
    x = residual * bb.deep_norm_alpha + h
    return bb.mlp_norm(layer)(x)


# ------------------------------------------------------------- base-only paths


def base_forward_states(bb, fw, p1: CowParams, h0: torch.Tensor):
    """Run the frozen phase-1 transformer on base patches + r_1.

    Returns final (normed) states ``[B, n+1, d]`` (patch states, r_1).
    """
    B, n, d = h0.shape
    r1 = p1.registers[0].to(device=h0.device, dtype=h0.dtype)
    x = torch.cat([h0, r1.reshape(1, 1, d).expand(B, 1, d)], dim=1)
    pos = torch.cat([torch.arange(n, device=h0.device),
                     torch.tensor([-1], device=h0.device)])
    for layer in range(bb.num_layers):
        x, _, _ = _base_layer(bb, fw, layer, x, pos)
    fn = bb.final_norm()
    if fn is not None:
        x = fn(x)
    return x


def phase1_pooled_features(bb, fw, p1: CowParams, h0: torch.Tensor) -> torch.Tensor:
    """B0 features: mean over final phase-1 patch states (r_1 in attention)."""
    x = base_forward_states(bb, fw, p1, h0)
    n = h0.shape[1]
    return x[:, :n, :].mean(dim=1)


# ----------------------------------------------------------- phase-2 forward


def phase2_forward(bb, fw, p1: CowParams, adapter: Phase2Adapter,
                   h0: torch.Tensor, mask: torch.Tensor | None = None,
                   mode: str | None = None):
    """Batched phase-2 logits ``[B, C_new]``.

    ``mask`` is a ``[B, n]`` bool tensor of forked patch positions for
    ``'cow'`` (B2/B6/B7) or ``'append'`` (B4).  Other modes ignore it.
    """
    if mode is None:
        if adapter.policy is not None:
            mode = "cow"
        elif adapter.n_memory > 0:
            mode = "memory"
        else:
            mode = "zero"
    B, n, d = h0.shape
    dev = h0.device
    if mode in ("zero", "memory") or mask is None:
        mask_t = torch.zeros(B, n, dtype=torch.bool, device=dev)
    else:
        mask_t = mask.to(device=dev, dtype=torch.bool)
        assert mask_t.shape == (B, n), f"mask must be [{B},{n}], got {tuple(mask_t.shape)}"

    counts = mask_t.sum(dim=1).tolist()
    K = int(max(counts)) if counts else 0
    if K > 0:
        pos_priv = torch.zeros(B, K, dtype=torch.long, device=dev)
        valid_priv = torch.zeros(B, K, dtype=torch.bool, device=dev)
        for b in range(B):
            idx = torch.nonzero(mask_t[b], as_tuple=False).squeeze(-1)
            m = idx.numel()
            pos_priv[b, :m] = idx
            valid_priv[b, :m] = True
        bidx = torch.arange(B, device=dev)[:, None].expand(B, K)
        x_priv = h0[bidx, pos_priv] * valid_priv.unsqueeze(-1).to(h0.dtype)
    else:
        pos_priv = None
        valid_priv = None
        x_priv = None

    r1 = p1.registers[0].to(device=dev, dtype=h0.dtype)
    x_base = torch.cat([h0, r1.reshape(1, 1, d).expand(B, 1, d)], dim=1)
    base_pos = torch.cat([torch.arange(n, device=dev),
                          torch.tensor([-1], device=dev)])
    p2_positions = base_pos[:n].unsqueeze(0).expand(B, n)

    r2 = adapter.register.to(device=dev, dtype=h0.dtype).reshape(1, d).expand(B, 1, d)
    x_reg = r2
    n_mem = adapter.n_memory if mode == "memory" else 0
    if mode == "memory":
        assert adapter.memory is not None, "memory mode needs memory tokens"
        assert adapter.memory.shape[1] == n_mem
    if K > 0:
        assert mode in ("cow", "append"), f"forks are not used by mode {mode}"

    for layer in range(bb.num_layers):
        # ---- frozen phase-1 base block; also gives base patch K/V (producer rule)
        x_base, k_base, v_base = _base_layer(bb, fw, layer, x_base, base_pos)

        # ---- phase-2 query states at this layer input
        if bb.pre_norm:
            reg_in = bb.attn_norm(layer)(x_reg)
        else:
            reg_in = x_reg
        q_reg = _proj2(fw, adapter, layer, "q", reg_in)
        k_reg = _proj2(fw, adapter, layer, "k", reg_in)
        v_reg = _proj2(fw, adapter, layer, "v", reg_in)
        if K > 0:
            priv_in = bb.attn_norm(layer)(x_priv) if bb.pre_norm else x_priv
            q_priv = _proj2(fw, adapter, layer, "q", priv_in)
            k_priv = _proj2(fw, adapter, layer, "k", priv_in)
            v_priv = _proj2(fw, adapter, layer, "v", priv_in)
        else:
            q_priv = k_priv = v_priv = None

        neg1 = torch.full((B, 1), -1, dtype=torch.long, device=dev)
        if mode in ("zero", "cow"):
            k_keys = k_base.clone()
            v_keys = v_base.clone()
            if K > 0:
                bidx = torch.arange(B, device=dev)[:, None].expand(B, K)
                idx = pos_priv.clamp(0, n - 1)
                k_keys[bidx[valid_priv], idx[valid_priv]] = k_priv[valid_priv]
                v_keys[bidx[valid_priv], idx[valid_priv]] = v_priv[valid_priv]
            k_all = torch.cat([k_keys, k_reg], dim=1)
            v_all = torch.cat([v_keys, v_reg], dim=1)
            k_pos = torch.cat([p2_positions, neg1], dim=1)
            q_all = torch.cat([q_reg, q_priv], dim=1) if K > 0 else q_reg
            q_pos = torch.cat([neg1, pos_priv], dim=1) if K > 0 else neg1
            key_valid = None
        elif mode == "append":
            ones = torch.ones(B, n, dtype=torch.bool, device=dev)
            reg_ok = torch.ones(B, 1, dtype=torch.bool, device=dev)
            if K > 0:
                k_all = torch.cat([k_base, k_priv, k_reg], dim=1)
                v_all = torch.cat([v_base, v_priv, v_reg], dim=1)
                k_pos = torch.cat([p2_positions, pos_priv, neg1], dim=1)
                key_valid = torch.cat([ones, valid_priv, reg_ok], dim=1)
                q_all = torch.cat([q_reg, q_priv], dim=1)
                q_pos = torch.cat([neg1, pos_priv], dim=1)
            else:
                k_all = torch.cat([k_base, k_reg], dim=1)
                v_all = torch.cat([v_base, v_reg], dim=1)
                k_pos = torch.cat([p2_positions, neg1], dim=1)
                key_valid = None
                q_all = q_reg
                q_pos = neg1
        elif mode == "memory":
            mem = adapter.memory[layer].to(dtype=h0.dtype, device=dev)  # [m, d]
            mem_in = bb.attn_norm(layer)(mem) if bb.pre_norm else mem
            k_mem = _proj2(fw, adapter, layer, "k", mem_in).unsqueeze(0).expand(B, -1, -1)
            v_mem = _proj2(fw, adapter, layer, "v", mem_in).unsqueeze(0).expand(B, -1, -1)
            k_all = torch.cat([k_base, k_reg, k_mem], dim=1)
            v_all = torch.cat([v_base, v_reg, v_mem], dim=1)
            mem_pos = torch.full((B, n_mem), -1, dtype=torch.long, device=dev)
            k_pos = torch.cat([p2_positions, neg1, mem_pos], dim=1)
            q_all = q_reg
            q_pos = neg1
            key_valid = None
        else:
            raise ValueError(f"unknown phase-2 mode {mode!r}")

        attn = _attn_core(bb, layer, q_all, k_all, v_all, q_pos, k_pos,
                          key_valid=key_valid)
        attn_reg = attn[:, :1, :]
        x_reg = _phase2_layer_update(bb, fw, adapter, layer, x_reg, attn_reg)
        if K > 0:
            attn_priv = attn[:, 1:, :]
            x_priv = _phase2_layer_update(bb, fw, adapter, layer, x_priv, attn_priv)

    feat = x_reg[:, 0, :]
    fn = bb.final_norm()
    if fn is not None:
        feat = fn(feat)
    head = adapter.head
    return head(feat.to(head.fc1_weight.dtype))


# ------------------------------------------------------- B8 full adaptation


def full_adapt_forward(bb, fw, p1: CowParams, adapter: Phase2Adapter,
                       h0: torch.Tensor, mid_layer: int | None = None):
    """Full private adaptation (B8) in the functional M_2 path.

    Equivalent to ``plain_forward(..., p=2)``; optionally returns patch states
    after ``mid_layer`` blocks (used for B7 first-order proxy targets).
    """
    B, n, d = h0.shape
    dev = h0.device
    r2 = adapter.register.to(device=dev, dtype=h0.dtype).reshape(1, d).expand(B, 1, d)
    x = torch.cat([h0, r2], dim=1)
    pos = torch.cat([torch.arange(n, device=dev),
                     torch.tensor([-1], device=dev)])
    h_mid = None
    for layer in range(bb.num_layers):
        if bb.pre_norm:
            xn = bb.attn_norm(layer)(x)
            q = _proj2(fw, adapter, layer, "q", xn)
            k = _proj2(fw, adapter, layer, "k", xn)
            v = _proj2(fw, adapter, layer, "v", xn)
            attn = _attn_core(bb, layer, q, k, v, pos, pos)
            x = x + _proj2(fw, adapter, layer, "out", attn)
            mlp_in = bb.mlp_norm(layer)(x)
            h = _proj2(fw, adapter, layer, "fc1", mlp_in)
            h = bb.act(h)
            h = _proj2(fw, adapter, layer, "fc2", h)
            x = x + h
        else:
            q = _proj2(fw, adapter, layer, "q", x)
            k = _proj2(fw, adapter, layer, "k", x)
            v = _proj2(fw, adapter, layer, "v", x)
            attn = _attn_core(bb, layer, q, k, v, pos, pos)
            x = x * bb.deep_norm_alpha + _proj2(fw, adapter, layer, "out", attn)
            x = bb.attn_norm(layer)(x)
            residual = x
            h = _proj2(fw, adapter, layer, "fc1", x)
            h = bb.act(h)
            h = _proj2(fw, adapter, layer, "fc2", h)
            x = residual * bb.deep_norm_alpha + h
            x = bb.mlp_norm(layer)(x)
        if mid_layer is not None and layer + 1 == int(mid_layer):
            h_mid = x                                  # full [B, n+1, d] graph node
    feat = x[:, -1, :]
    fn = bb.final_norm()
    if fn is not None:
        feat = fn(feat)
    head = adapter.head
    logits = head(feat.to(head.fc1_weight.dtype))
    if mid_layer is not None:
        return logits, h_mid
    return logits


def base_patch_states_mid(bb, fw, p1: CowParams, h0: torch.Tensor,
                          mid_layer: int) -> torch.Tensor:
    """Frozen phase-1 patch states after ``mid_layer`` blocks (for B7 proxy)."""
    B, n, d = h0.shape
    dev = h0.device
    r1 = p1.registers[0].to(device=dev, dtype=h0.dtype)
    x = torch.cat([h0, r1.reshape(1, 1, d).expand(B, 1, d)], dim=1)
    pos = torch.cat([torch.arange(n, device=dev),
                     torch.tensor([-1], device=dev)])
    for layer in range(int(mid_layer)):
        x, _, _ = _base_layer(bb, fw, layer, x, pos)
    return x[:, :n, :]


def phase2_full_logits(bb, p1: CowParams, adapter: Phase2Adapter, raw: torch.Tensor,
                       h0: torch.Tensor | None = None):
    """B8: full private phase-2 adaptation (cumulative M_2 + r_2), phase 1 preserved."""
    loras = {}
    for key in PROJ_KEYS:
        A1, B1 = p1.loras[key][0]
        if adapter.use_lora:
            A2, B2 = adapter.lora_A[key], adapter.lora_B[key]
        else:
            A2 = torch.zeros(adapter.rank, A1.shape[1], device=A1.device, dtype=A1.dtype)
            B2 = torch.zeros(B1.shape[0], adapter.rank, device=B1.device, dtype=B1.dtype)
        loras[key] = [(A1, B1), (A2, B2)]
    regs = [p1.registers[0], adapter.register.to(p1.registers[0].dtype)]
    heads = nn.ModuleList([p1.heads[0], adapter.head])
    params2 = CowParams(2, p1.rank, p1.dim, p1.ffn_dim, adapter.num_classes,
                        "cumulative", loras, regs, heads)
    return plain_forward(bb, params2, raw, p=2, h0=h0)


# ------------------------------------------- B5 packed/versioned equivalence


def build_p2_cow_params(p1: CowParams, adapter: Phase2Adapter) -> CowParams:
    """CowParams P=2 for the independent packed/versioned (B5) path."""
    loras = {}
    for key in PROJ_KEYS:
        A1, B1 = p1.loras[key][0]
        if adapter.use_lora:
            A2, B2 = adapter.lora_A[key], adapter.lora_B[key]
        else:
            A2 = torch.zeros(adapter.rank, A1.shape[1], device=A1.device, dtype=A1.dtype)
            B2 = torch.zeros(B1.shape[0], adapter.rank, device=B1.device, dtype=B1.dtype)
        loras[key] = [(A1, B1), (A2, B2)]
    regs = [p1.registers[0], adapter.register.to(p1.registers[0].dtype)]
    heads = nn.ModuleList([p1.heads[0], adapter.head])
    return CowParams(2, p1.rank, p1.dim, p1.ffn_dim, adapter.num_classes,
                     "cumulative", loras, regs, heads)


def b5_forward(bb, p1: CowParams, adapter: Phase2Adapter, h0: torch.Tensor,
               mask: torch.Tensor | None = None, path: str = "versioned",
               head_phase: int = 2):
    """Independent sparse-replacement (B5) via the P=2 versioned/packed path.

    At phase 2 the fixed-latest read rule with fork-only maps is identical to
    CoW-F/B6; this is used to verify equivalence numerically and is never
    trained separately.  Batch size is 1 per call (one item at a time).

    ``head_phase`` selects which phase's head produces the logits (default 2 =
    phase-2 new-class head; 1 = phase-1 historical head, used by the retention /
    historical metrics check).
    """
    if int(head_phase) not in (1, 2):
        raise ValueError(f"head_phase must be 1 or 2, got {head_phase!r}")
    from cow.maps import init_version_map, apply_action, FORK
    from cow.versioned import versioned_forward
    from cow.packed import packed_forward

    B, n, _ = h0.shape
    params2 = build_p2_cow_params(p1, adapter)
    outs = []
    for b in range(B):
        V = init_version_map(1, n, 2, device=h0.device)
        if mask is not None and bool(mask[b].any()):
            pos = torch.nonzero(mask[b].to(h0.device), as_tuple=False).squeeze(-1)
            apply_action(V[0], pos, phase=2, action=FORK)
        if path == "packed":
            zs = packed_forward(bb, params2, None, V, head_mode="register",
                                h0=h0[b:b + 1])
        else:
            zs = versioned_forward(bb, params2, None, V, head_mode="register",
                                   h0=h0[b:b + 1])
        outs.append(zs[int(head_phase) - 1])
    return torch.cat(outs, dim=0)


# ------------------------------------------------------- policy features/scores


def policy_features(bb, h0: torch.Tensor, grid_shape) -> torch.Tensor:
    """Pre-branch policy features: patch embedding + 3x3 neighbourhood mean.

    ``h0`` is ``[B, n, d]`` from the frozen front end (before the first
    adapted block).  ``grid_shape`` is ``(H, W)`` for the patch grid
    (vision 14x14; audio 62x8 time x frequency, matching the front-end
    row-major order).  The 3x3 window includes the center and averages only
    valid in-grid neighbours (edge-aware).
    """
    B, n, d = h0.shape
    H, W = int(grid_shape[0]), int(grid_shape[1])
    assert H * W == n, f"grid_shape {grid_shape} does not match n={n}"
    g = h0.view(B, H, W, d).permute(0, 3, 1, 2)          # [B, d, H, W]
    x = g.reshape(B * d, 1, H, W)
    # sum over valid 3x3 window via unfold on zero-padded grid
    pad = F.pad(x, (1, 1, 1, 1))
    win = pad.unfold(2, 3, 1).unfold(3, 3, 1)            # [B*d,1,H,W,3,3]
    s = win.sum(dim=(-1, -2))
    # count valid neighbours (padding zeros in original grid count as zeros; use mask)
    mask = torch.ones(1, 1, H, W, device=h0.device, dtype=x.dtype)
    pm = F.pad(mask, (1, 1, 1, 1))
    cnt = pm.unfold(2, 3, 1).unfold(3, 3, 1).sum(dim=(-1, -2))
    mean = (s / cnt).reshape(B, d, H, W).permute(0, 2, 3, 1).reshape(B, n, d)
    return torch.cat([h0, mean], dim=-1)


def policy_scores(bb, adapter: Phase2Adapter, h0: torch.Tensor, grid_shape) -> torch.Tensor:
    feats = policy_features(bb, h0, grid_shape)
    return adapter.policy(feats).squeeze(-1)            # [B, n]
