"""Independent state-by-state reference for reader-specific reads (R2).

Used only by the packed-pass correctness fixtures/tests.  It shares no pass
code with ``packed.py`` and does not change ``refs.py``; it runs the explicit
read rule directly from the version map and an optional ``[P, n]`` reader map.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .params import CowParams, PROJ_KEYS, precompute_lora, merged_cached
from .backbones import Backbone


def _latest_read(Vn: torch.Tensor) -> torch.Tensor:
    """Brute-force latest available read map ``[P, n]`` (no ``maps.py``)."""
    n, P = Vn.shape
    reads = torch.full((P, n), -1, dtype=torch.long, device=Vn.device)
    for k in range(n):
        for r in range(1, P + 1):
            for s in range(r, 0, -1):
                if bool(Vn[k, s - 1]):
                    reads[r - 1, k] = s
                    break
    return reads


def _attn(bb: Backbone, layer: int, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
          q_pos: torch.Tensor, k_pos: torch.Tensor) -> torch.Tensor:
    nq, d = Q.shape
    nk = K.shape[0]
    H, hd = bb.num_heads, bb.head_dim
    Qh = Q.view(nq, H, hd).permute(1, 0, 2).contiguous()
    Kh = K.view(nk, H, hd).permute(1, 0, 2).contiguous()
    Vh = V.view(nk, H, hd).permute(1, 0, 2).contiguous()
    q_s = Qh * bb.scale
    q_s = q_s * (1.0 / bb.alpha)
    logits = torch.bmm(q_s, Kh.transpose(-1, -2))
    if bb.subtract_max:
        logits = (logits - logits.max(dim=-1, keepdim=True).values) * bb.alpha
    bias = bb.attention_bias(layer, q_pos, k_pos, q_s.unsqueeze(0))
    if bias is not None:
        logits = logits + bias[0]
    probs = logits.softmax(dim=-1)
    return torch.bmm(probs, Vh).permute(1, 0, 2).reshape(nq, d)


def _layer_weights(bb: Backbone, params: CowParams, layer: int, present: list[int],
                   lora_cache: dict, merge_mode: str) -> dict:
    merged = {}
    for key in PROJ_KEYS:
        W0, b0 = bb.proj(layer, key)
        for s in present:
            if merge_mode == "onthefly":
                merged[(key, s)] = (W0, b0, params.adapters_for(key, s))
            else:
                merged[(key, s)] = (merged_cached(params, key, W0, s, lora_cache), b0, ())
    return merged


def _proj(merged: dict, key: str, x: torch.Tensor, idx_by_ver: dict,
          present: list[int]) -> torch.Tensor:
    out_dim = merged[(key, present[0])][0].shape[0]
    out = torch.empty((x.shape[0], out_dim), device=x.device, dtype=x.dtype)
    for s in present:
        idx = idx_by_ver[s]
        if idx.numel() == 0:
            continue
        W, b, ads = merged[(key, s)]
        y = F.linear(x[idx], W, b)
        for A, B in ads:
            y = y + F.linear(F.linear(x[idx], A), B)
        out[idx] = y
    return out


def ref_reader_specific(bb: Backbone, params: CowParams, raw: torch.Tensor, V: torch.Tensor,
                        reads: torch.Tensor | None = None,
                        pad: torch.Tensor | None = None,
                        head_mode: str = "register",
                        perturb: torch.Tensor | None = None,
                        h0: torch.Tensor | None = None,
                        n_reg: int | None = None,
                        exclude_registers: bool = False,
                        merge_mode: str = "merged"):
    """Explicit-read-rule reference pass with optional reader-specific reads.

    Missing or invalid selected producers make the position invisible to that
    reader.  Produces the same ``[z_1, ..., z_P]`` list as the packed pass.
    """
    if h0 is None:
        h0, pad_auto, _ = bb.front_end(raw)
    else:
        pad_auto = torch.zeros(h0.shape[0], h0.shape[1], dtype=torch.bool,
                               device=h0.device)
    if perturb is not None:
        h0 = h0 + perturb
    if pad is None:
        pad = pad_auto
    if V.dim() == 3:
        Vn = V[0]
    else:
        Vn = V
    if pad.dim() == 2:
        padn = pad[0]
    else:
        padn = pad
    n, P = Vn.shape
    if P != params.P:
        raise ValueError(f"V has {P} versions, params.P={params.P}")
    if n_reg is None:
        n_reg = P

    # Explicit state list: patches position-major, then registers (independent
    # layout from packed.py's version-major layout).
    states = []
    lookup = {}
    for k in range(n):
        if bool(padn[k]):
            continue
        for s in range(1, P + 1):
            if bool(Vn[k, s - 1]):
                lookup[(k, s)] = len(states)
                states.append((k, s, False))
    reg_pos = {}
    for s in range(1, n_reg + 1):
        reg_pos[s] = len(states)
        states.append((-1, s, True))
    N = len(states)
    vers_t = torch.tensor([st[1] for st in states], dtype=torch.long, device=Vn.device)
    pos_t = torch.tensor([st[0] for st in states], dtype=torch.long, device=Vn.device)

    if reads is None:
        reads_t = _latest_read(Vn)
    else:
        reads_t = reads.to(device=Vn.device, dtype=torch.long)
        if reads_t.dim() == 3 and reads_t.shape[0] == 1:
            reads_t = reads_t[0]
        if reads_t.shape != (P, n):
            raise ValueError(f"reads must be [P, n], got {tuple(reads_t.shape)}")

    q_idx = {r: [] for r in range(1, P + 1)}
    for j, (k, s, is_reg) in enumerate(states):
        q_idx[s].append(j)
    k_idx = {r: [] for r in range(1, P + 1)}
    pool_idx = {r: [] for r in range(1, P + 1)}
    for r in range(1, P + 1):
        for k in range(n):
            if bool(padn[k]):
                continue
            s = int(reads_t[r - 1, k])
            if s < 1 or s > r or s > P:
                continue
            j = lookup.get((k, s))
            if j is None:
                continue
            k_idx[r].append(j)
            pool_idx[r].append(j)
        if (not exclude_registers) and r <= n_reg:
            k_idx[r].append(reg_pos[r])

    dev = Vn.device
    q_idx = {r: torch.tensor(v, dtype=torch.long, device=dev) for r, v in q_idx.items()}
    k_idx = {r: torch.tensor(v, dtype=torch.long, device=dev) for r, v in k_idx.items()}
    pool_idx = {r: torch.tensor(v, dtype=torch.long, device=dev)
                for r, v in pool_idx.items()}
    present = [r for r in range(1, P + 1) if q_idx[r].numel() > 0]

    d = bb.dim
    x = torch.empty((N, d), device=h0.device, dtype=h0.dtype)
    for j, (k, s, is_reg) in enumerate(states):
        x[j] = params.registers[s - 1].to(x.dtype) if is_reg else h0[0, k]
    idx_by_ver = {s: (vers_t == s).nonzero(as_tuple=True)[0] for s in present}
    lora_cache = precompute_lora(params) if merge_mode == "merged" else None

    for layer in range(bb.num_layers):
        merged = _layer_weights(bb, params, layer, present, lora_cache, merge_mode)
        xa = bb.attn_norm(layer)(x) if bb.pre_norm else x
        Q = _proj(merged, "q", xa, idx_by_ver, present)
        K = _proj(merged, "k", xa, idx_by_ver, present)
        Vv = _proj(merged, "v", xa, idx_by_ver, present)
        attn_out = torch.empty_like(x)
        for r in present:
            qi, ki = q_idx[r], k_idx[r]
            if qi.numel() == 0:
                continue
            if ki.numel() == 0:
                attn_out[qi] = 0
                continue
            attn_out[qi] = _attn(bb, layer, Q[qi], K[ki], Vv[ki],
                                 pos_t[qi], pos_t[ki])
        out_p = _proj(merged, "out", attn_out, idx_by_ver, present)
        if bb.pre_norm:
            x = x + out_p
            mlp_in = bb.mlp_norm(layer)(x)
            h = _proj(merged, "fc1", mlp_in, idx_by_ver, present)
            h = bb.act(h)
            h = _proj(merged, "fc2", h, idx_by_ver, present)
            x = x + h
        else:
            x = x * bb.deep_norm_alpha + out_p
            x = bb.attn_norm(layer)(x)
            residual = x
            h = _proj(merged, "fc1", x, idx_by_ver, present)
            h = bb.act(h)
            h = _proj(merged, "fc2", h, idx_by_ver, present)
            x = residual * bb.deep_norm_alpha + h
            x = bb.mlp_norm(layer)(x)

    fn = bb.final_norm()
    if fn is not None:
        x = fn(x)

    outs = []
    for r in range(1, P + 1):
        if head_mode == "register":
            if r not in reg_pos:
                raise ValueError("register head requires a register state")
            feat = x[reg_pos[r]]
        elif head_mode == "pool":
            idx = pool_idx[r]
            feat = x[idx].mean(dim=0) if idx.numel() else torch.zeros(
                d, device=x.device, dtype=x.dtype)
        else:
            raise ValueError(head_mode)
        outs.append(params.heads[r - 1](feat.unsqueeze(0)))
    return outs
