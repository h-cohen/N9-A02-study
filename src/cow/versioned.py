"""The versioned forward pass (spec E02 Method item 4).

One packed sequence of ``N = sum_k |V_k| + P`` states runs through the frozen
backbone: for each live version s there is one state per position carrying
version s, plus one register state per phase.  Each state is processed with its
own version's model ``M_s``; the K/V of a state are produced once with ``M_s``
(Z4) and read unchanged by every reader.

The attention mask allows, for a query of phase r, exactly one key per visible
position k -- the state ``(k, rho_r(k))`` -- plus its own register ``r_r``
(Z5).  Positions keep their original index so the BEATs relative bias is
gathered from index differences, never from the packed arange.

Batch size is 1 (the fixtures use one input per draw); the tensors keep a
leading batch dim of 1 where convenient.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .maps import rho_map
from .params import CowParams, PROJ_KEYS, precompute_lora, merged_cached
from .backbones import Backbone


def pack_states(V: torch.Tensor, pad: torch.Tensor, P: int, n_reg: int | None = None):
    """Build the packed-state metadata for a single input.

    ``V`` is ``[n, P]`` bool, ``pad`` ``[n]`` bool.  Returns
    ``(positions [N], versions [N], is_reg [N], allowed [P, N], n_patch)``.
    ``n_reg`` is the number of register states to append (default P; 0 for the
    F0 upstream anchor, where registers are excluded entirely).
    """
    if n_reg is None:
        n_reg = P
    n, _ = V.shape
    rho = rho_map(V.unsqueeze(0))[0]                  # [n, P], rho[k, r-1]
    positions: list[int] = []
    versions: list[int] = []
    is_reg: list[bool] = []
    for k in range(n):
        if bool(pad[k]):
            continue
        for s in range(1, P + 1):
            if bool(V[k, s - 1]):
                positions.append(k)
                versions.append(s)
                is_reg.append(False)
    n_patch = len(positions)
    for s in range(1, n_reg + 1):
        positions.append(-1)
        versions.append(s)
        is_reg.append(True)

    positions = torch.tensor(positions, dtype=torch.long, device=V.device)
    versions = torch.tensor(versions, dtype=torch.long, device=V.device)
    is_reg = torch.tensor(is_reg, dtype=torch.bool, device=V.device)
    N = positions.numel()

    allowed = torch.zeros(P, N, dtype=torch.bool, device=V.device)
    for r in range(1, P + 1):
        for j in range(n_patch):
            k = int(positions[j])
            if int(versions[j]) == int(rho[k, r - 1]):
                allowed[r - 1, j] = True
        for j in range(n_patch, N):
            if int(versions[j]) == r:
                allowed[r - 1, j] = True
    return positions, versions, is_reg, allowed, n_patch


def _layer_merged(bb: Backbone, params: CowParams, layer: int, versions: torch.Tensor,
                  lora_cache: dict, merge_mode: str = "merged"):
    """Per-(key, version) projection for one layer.

    Returns ``(W, b, adapters)`` tuples: for ``merge_mode='merged'`` ``W`` is
    the merged ``W0 + sum B A`` and ``adapters`` is empty; for ``'onthefly'``
    ``W`` is ``W0`` and ``adapters`` holds the active ``(A, B)`` (applied as
    ``B(A(x))`` in ``_apply_proj``).
    """
    cache: dict[tuple[str, int], tuple] = {}
    present = sorted(set(versions.tolist()))
    for key in PROJ_KEYS:
        W0, b0 = bb.proj(layer, key)
        for s in present:
            if merge_mode == "onthefly":
                ads = (params.loras[key][:s] if params.adapter_mode == "cumulative"
                       else [params.loras[key][s - 1]])
                cache[(key, s)] = (W0, b0, ads)
            else:
                cache[(key, s)] = (merged_cached(params, key, W0, s, lora_cache), b0, ())
    return cache


def _apply_proj(merged, key: str, x: torch.Tensor, versions: torch.Tensor) -> torch.Tensor:
    out_dim = merged[(key, int(versions[0]))][0].shape[0]
    out = torch.empty((x.shape[0], out_dim), device=x.device, dtype=x.dtype)
    for s in sorted(set(versions.tolist())):
        idx = (versions == s).nonzero(as_tuple=True)[0]
        W, b, adapters = merged[(key, s)]
        y = F.linear(x[idx], W, b)
        for A, B in adapters:
            y = y + F.linear(F.linear(x[idx], A), B)
        out[idx] = y
    return out


def _attention(bb: Backbone, layer: int, x, versions, positions, allowed, merged):
    N, d = x.shape
    H = bb.num_heads
    hd = bb.head_dim

    q = _apply_proj(merged, "q", x, versions)          # [N, d]
    k = _apply_proj(merged, "k", x, versions)
    v = _apply_proj(merged, "v", x, versions)

    q_bh = q.view(1, N, H, hd).permute(0, 2, 1, 3).contiguous()   # [1, H, N, hd]
    k_bh = k.view(1, N, H, hd).permute(0, 2, 1, 3).contiguous()
    v_bh = v.view(1, N, H, hd).permute(0, 2, 1, 3).contiguous()

    # scale q exactly as the backbone does (two in-place steps).
    q_scaled = q_bh * bb.scale
    q_scaled = q_scaled * (1.0 / bb.alpha)

    logits = q_scaled @ k_bh.transpose(-1, -2)          # [1, H, N, N]

    row = allowed[versions - 1]                          # [N, N], query phase -> keys
    logits = logits.masked_fill(~row.unsqueeze(0).unsqueeze(0), float("-inf"))

    if bb.subtract_max:
        logits = (logits - logits.max(dim=-1, keepdim=True).values) * bb.alpha

    bias = bb.attention_bias(layer, positions, positions, q_scaled)
    if bias is not None:
        logits = logits + bias

    probs = logits.softmax(dim=-1)
    attn = probs @ v_bh                                  # [1, H, N, hd]
    attn = attn.permute(0, 2, 1, 3).reshape(N, d)
    out = _apply_proj(merged, "out", attn, versions)
    return out


def _versioned_layer(bb: Backbone, params: CowParams, layer: int,
                     x: torch.Tensor, versions: torch.Tensor, positions: torch.Tensor,
                     allowed: torch.Tensor, lora_cache: dict,
                     merge_mode: str = "merged") -> torch.Tensor:
    merged = _layer_merged(bb, params, layer, versions, lora_cache, merge_mode)

    if bb.pre_norm:
        # ViT: x = x + attn(norm1(x)); x = x + mlp(norm2(x))
        x_norm = bb.attn_norm(layer)(x)
        attn_out = _attention(bb, layer, x_norm, versions, positions, allowed, merged)
        x = x + attn_out
        mlp_in = bb.mlp_norm(layer)(x)
        h = _apply_proj(merged, "fc1", mlp_in, versions)
        h = bb.act(h)
        h = _apply_proj(merged, "fc2", h, versions)
        x = x + h
    else:
        # BEATs: deep_norm residual + layer_norm after attention, then MLP.
        attn_out = _attention(bb, layer, x, versions, positions, allowed, merged)
        x = x * bb.deep_norm_alpha + attn_out
        x = bb.attn_norm(layer)(x)
        residual = x
        h = _apply_proj(merged, "fc1", x, versions)
        h = bb.act(h)
        h = _apply_proj(merged, "fc2", h, versions)
        x = residual * bb.deep_norm_alpha + h
        x = bb.mlp_norm(layer)(x)
    return x


def versioned_states(bb: Backbone, params: CowParams, raw: torch.Tensor, V: torch.Tensor,
                     pad: torch.Tensor | None = None, perturb: torch.Tensor | None = None,
                     exclude_registers: bool = False, n_reg: int | None = None,
                     merge_mode: str = "merged", h0: torch.Tensor | None = None):
    """Run the versioned pass and return the final packed states + metadata.

    Returns ``(x, positions, versions, is_reg, allowed, n_patch)`` where ``x``
    is ``[N, d]`` (patch states in position-major order, then registers),
    after the final norm (if any).  ``exclude_registers`` drops register keys
    from every query's mask; ``n_reg=0`` omits registers entirely (the F0
    upstream anchor, so patch attention has no masked register keys).

    ``h0`` (optional) is the precomputed front-end output ``[B, n, d]``; when
    given, ``bb.front_end`` is skipped (used by F8 latency to run the front end
    once in fp32 and time only the transformer in the timed dtype).
    """
    if h0 is None:
        h0, pad_auto, positions_orig = bb.front_end(raw)
    else:
        pad_auto = torch.zeros(h0.shape[0], h0.shape[1], dtype=torch.bool,
                               device=h0.device)
    if perturb is not None:
        h0 = h0 + perturb
    if pad is None:
        pad = pad_auto
    Vn = V[0]                                            # [n, P]
    padn = pad[0]                                        # [n]

    positions, versions, is_reg, allowed, n_patch = pack_states(Vn, padn, params.P, n_reg=n_reg)
    if exclude_registers:
        allowed = allowed.clone()
        allowed[:, n_patch:] = False

    N = positions.numel()
    d = bb.dim
    x = torch.empty((N, d), device=h0.device, dtype=h0.dtype)
    x[:n_patch] = h0[0, positions[:n_patch]]
    for s in range(1, N - n_patch + 1):
        x[n_patch + (s - 1)] = params.registers[s - 1].to(x.dtype)

    lora_cache = precompute_lora(params)
    for layer in range(bb.num_layers):
        x = _versioned_layer(bb, params, layer, x, versions, positions, allowed,
                             lora_cache, merge_mode)

    fn = bb.final_norm()
    if fn is not None:
        x = fn(x)
    return x, positions, versions, is_reg, allowed, n_patch


def versioned_forward(bb: Backbone, params: CowParams, raw: torch.Tensor, V: torch.Tensor,
                      pad: torch.Tensor | None = None, head_mode: str = "register",
                      perturb: torch.Tensor | None = None, exclude_registers: bool = False,
                      merge_mode: str = "merged", h0: torch.Tensor | None = None):
    """Run the versioned pass and return ``[z_1, ..., z_P]`` logits.

    ``V`` is ``[1, n, P]`` bool; ``pad`` optional ``[1, n]`` bool; ``perturb``
    optional ``[1, n, d]`` added to the front-end output (used by F0 to show
    invisible positions are never read).  Returns a list of
    ``[1, num_classes]`` tensors, one per phase.  ``h0`` (optional) skips the
    front end (see ``versioned_states``).
    """
    x, positions, versions, is_reg, allowed, n_patch = versioned_states(
        bb, params, raw, V, pad=pad, perturb=perturb, exclude_registers=exclude_registers,
        merge_mode=merge_mode, h0=h0)
    d = bb.dim

    # read outputs
    outs = []
    for s in range(1, params.P + 1):
        reg_state = x[n_patch + (s - 1)]                 # final register state [d]
        if head_mode == "register":
            feat = reg_state
        elif head_mode == "pool":
            # mean over phase s's read set {h^(rho_s(k))_{k,L} : k visible to s}
            # = exactly the patch keys phase s attends to, never other versions.
            read = allowed[s - 1][:n_patch]
            idx = torch.nonzero(read).squeeze(-1)
            feat = x[idx].mean(dim=0) if idx.numel() else torch.zeros(d, device=x.device)
        else:
            raise ValueError(head_mode)
        z = params.heads[s - 1](feat.unsqueeze(0))       # [1, num_classes]
        outs.append(z)
    return outs
