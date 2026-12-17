"""Normalized view of the two frozen backbones for the versioned pass.

The versioned forward (``versioned.py``) and the reference implementations
(``refs.py``) both read the backbone through this wrapper so that a single
packed implementation serves BEATs (post-norm, deep_norm, gated relative bias)
and ViT-B/16 (pre-norm, absolute position embedding, no relative bias).

Everything here is read-only over the frozen ``W0``; it exposes the weight
tensors and small per-layer facts the passes need, plus a front end that stops
exactly at the T1 input (verify.md: the BEATs encoder ``layer_norm`` output,
i.e. the last step before the first attention; for ViT, patch_embed +
``pos_embed[1:]`` with no CLS).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .beats import BEATs
from .loaders import BEATS_SAMPLE_RATE


class Backbone:
    """Common interface for BEATs and ViT-B/16."""

    kind: str
    dim: int
    num_heads: int
    head_dim: int
    num_layers: int
    ffn_dim: int

    pre_norm: bool          # ViT True, BEATs False
    deep_norm_alpha: float  # BEATs (2L)^{1/4}; ViT 1.0
    subtract_max: bool      # BEATs attention stability trick; ViT False
    alpha: float            # BEATs 32, ViT 1
    scale: float            # head_dim ** -0.5 (both)

    def front_end(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def proj(self, layer: int, key: str) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def attn_norm(self, layer: int):
        raise NotImplementedError

    def mlp_norm(self, layer: int):
        raise NotImplementedError

    def final_norm(self):
        raise NotImplementedError

    def act(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x)

    def register_init(self, gen: torch.Generator, scale: float,
                      dtype: torch.dtype = torch.float32) -> torch.Tensor:
        raise NotImplementedError

    def attention_bias(self, layer: int, q_pos: torch.Tensor, k_pos: torch.Tensor,
                       q_scaled: torch.Tensor) -> torch.Tensor | None:
        raise NotImplementedError

    def raw_relative_bias(self, q_pos: torch.Tensor, k_pos: torch.Tensor) -> torch.Tensor | None:
        return None


class BeatsBackbone(Backbone):
    def __init__(self, model: BEATs):
        cfg = model.cfg
        self.kind = "beats"
        self.model = model
        self.cfg = cfg
        self.dim = cfg.encoder_embed_dim
        self.num_heads = cfg.encoder_attention_heads
        self.head_dim = self.dim // self.num_heads
        self.num_layers = cfg.encoder_layers
        self.ffn_dim = cfg.encoder_ffn_embed_dim
        self.pre_norm = cfg.layer_norm_first
        self.deep_norm_alpha = model.encoder.layers[0].deep_norm_alpha
        self.subtract_max = True
        self.alpha = 32.0
        self.scale = self.head_dim ** -0.5
        # relative bias table (shared across layers)
        self.rel_bias_weight = model.encoder.layers[0].self_attn.relative_attention_bias.weight
        self.num_buckets = cfg.num_buckets
        self.max_distance = cfg.max_distance

    def front_end(self, raw):
        m = self.model
        fbank = m.preprocess(raw)                     # [B, T, 128]
        fbank = fbank.unsqueeze(1)                    # [B, 1, T, 128]
        features = m.patch_embedding(fbank)           # [B, 512, T', 8]
        features = features.reshape(features.shape[0], features.shape[1], -1)
        features = features.transpose(1, 2)           # [B, n, 512]
        features = m.layer_norm(features)
        features = m.post_extract_proj(features)      # [B, n, 768]
        features = m.dropout_input(features)          # eval no-op
        x_conv = m.encoder.pos_conv(features.transpose(1, 2)).transpose(1, 2)
        features = features + x_conv
        features = m.encoder.layer_norm(features)     # T1 input
        B, n, d = features.shape
        pad = torch.zeros(B, n, dtype=torch.bool, device=features.device)
        positions = torch.arange(n, device=features.device)
        return features, pad, positions

    def proj(self, layer, key):
        l = self.model.encoder.layers[layer]
        mods = {
            "q": l.self_attn.q_proj,
            "k": l.self_attn.k_proj,
            "v": l.self_attn.v_proj,
            "out": l.self_attn.out_proj,
            "fc1": l.fc1,
            "fc2": l.fc2,
        }
        m = mods[key]
        return m.weight.detach(), m.bias.detach()

    def proj_module(self, layer, key):
        l = self.model.encoder.layers[layer]
        return {
            "q": l.self_attn.q_proj,
            "k": l.self_attn.k_proj,
            "v": l.self_attn.v_proj,
            "out": l.self_attn.out_proj,
            "fc1": l.fc1,
            "fc2": l.fc2,
        }[key]

    def attn_norm(self, layer):
        return self.model.encoder.layers[layer].self_attn_layer_norm

    def mlp_norm(self, layer):
        return self.model.encoder.layers[layer].final_layer_norm

    def final_norm(self):
        return None

    def register_init(self, gen: torch.Generator, scale: float,
                      dtype: torch.dtype = torch.float32) -> torch.Tensor:
        out = torch.randn(self.dim, generator=gen, dtype=dtype) * scale
        return out.to(next(self.model.parameters()).device)

    def act(self, x: torch.Tensor) -> torch.Tensor:
        # BEATs uses the custom gelu (modules.py): F.gelu(x.float()).type_as(x),
        # which is computed in fp32 even when the model runs in fp64.
        return F.gelu(x.float()).type_as(x)

    def _bucket(self, rel: torch.Tensor) -> torch.Tensor:
        # Exact replica of backbone._relative_positions_bucket (bidirectional).
        num_buckets = self.num_buckets // 2
        max_distance = self.max_distance
        relative_buckets = torch.zeros_like(rel)
        relative_buckets += (rel > 0).to(torch.long) * num_buckets
        relative_positions = torch.abs(rel)
        max_exact = num_buckets // 2
        is_small = relative_positions < max_exact
        import math
        relative_position_if_large = max_exact + (
            torch.log(relative_positions.float() / max_exact)
            / math.log(max_distance / max_exact)
            * (num_buckets - max_exact)
        ).to(torch.long)
        relative_position_if_large = torch.min(
            relative_position_if_large, torch.full_like(relative_position_if_large, num_buckets - 1))
        relative_buckets += torch.where(is_small, relative_positions, relative_position_if_large)
        return relative_buckets

    def raw_relative_bias(self, q_pos, k_pos):
        """Ungated relative bias ``[H, Nq, Nk]`` with register pairs zeroed."""
        rel = k_pos[None, :] - q_pos[:, None]         # memory - context
        bucket = self._bucket(rel)                    # [Nq, Nk]
        bias = self.rel_bias_weight[bucket]           # [Nq, Nk, H]
        bias = bias.permute(2, 0, 1)                  # [H, Nq, Nk]
        # zero bias for register pairs (provisional, RESEARCH.md 2026-12-10)
        valid = (q_pos != -1)[:, None] & (k_pos != -1)[None, :]
        bias = bias * valid.unsqueeze(0)
        return bias

    def attention_bias(self, layer, q_pos, k_pos, q_scaled):
        l = self.model.encoder.layers[layer]
        sa = l.self_attn
        bias = self.raw_relative_bias(q_pos, k_pos).unsqueeze(0)  # [1, H, Nq, Nk]
        # gated relative bias (gru_rel_pos): gate from the query's (scaled) q,
        # replicating backbone `query_layer = q * alpha / scaling`.
        B, H, Nq, hd = q_scaled.shape
        query_layer = q_scaled * self.alpha / self.scale
        gate_a, gate_b = torch.sigmoid(sa.grep_linear(query_layer).view(B, H, Nq, 2, 4)
                                       .sum(-1, keepdim=False)).chunk(2, dim=-1)
        gate_a_1 = gate_a * (gate_b * sa.grep_a - 1.0) + 2.0   # [B, H, Nq, 1]
        bias = gate_a_1 * bias                        # [B, H, Nq, Nk]
        return bias


class VitBackbone(Backbone):
    def __init__(self, model):
        self.kind = "vit"
        self.model = model
        self.dim = model.embed_dim
        self.num_heads = model.blocks[0].attn.num_heads
        self.head_dim = model.blocks[0].attn.head_dim
        self.num_layers = len(model.blocks)
        self.ffn_dim = model.blocks[0].mlp.fc1.out_features
        self.pre_norm = True
        self.deep_norm_alpha = 1.0
        self.subtract_max = False
        self.alpha = 1.0
        self.scale = self.head_dim ** -0.5

    def front_end(self, raw):
        m = self.model
        x = m.patch_embed(raw)                        # [B, n, d]
        x = x + m.pos_embed[:, 1:]                    # patch rows only, no CLS
        x = m.patch_drop(x)
        x = m.norm_pre(x)
        B, n, d = x.shape
        pad = torch.zeros(B, n, dtype=torch.bool, device=x.device)
        positions = torch.arange(n, device=x.device)
        return x, pad, positions

    def _split_qkv(self, layer):
        blk = self.model.blocks[layer]
        W = blk.attn.qkv.weight.detach()
        b = blk.attn.qkv.bias.detach()
        d = self.dim
        return (W[0:d], b[0:d]), (W[d:2*d], b[d:2*d]), (W[2*d:3*d], b[2*d:3*d])

    def proj(self, layer, key):
        blk = self.model.blocks[layer]
        if key in ("q", "k", "v"):
            (qW, qb), (kW, kb), (vW, vb) = self._split_qkv(layer)
            return {"q": (qW, qb), "k": (kW, kb), "v": (vW, vb)}[key]
        if key == "out":
            return blk.attn.proj.weight.detach(), blk.attn.proj.bias.detach()
        if key == "fc1":
            return blk.mlp.fc1.weight.detach(), blk.mlp.fc1.bias.detach()
        if key == "fc2":
            return blk.mlp.fc2.weight.detach(), blk.mlp.fc2.bias.detach()
        raise ValueError(key)

    def attn_norm(self, layer):
        return self.model.blocks[layer].norm1

    def mlp_norm(self, layer):
        return self.model.blocks[layer].norm2

    def final_norm(self):
        return self.model.norm

    def register_init(self, gen, scale, dtype: torch.dtype = torch.float32):
        base = (self.model.cls_token + self.model.pos_embed[:, 0]).reshape(self.dim).to(dtype)
        noise = torch.randn(self.dim, generator=gen, dtype=dtype) * scale
        return base + noise.to(base.device)

    def attention_bias(self, layer, q_pos, k_pos, q_scaled):
        return None


def wrap_backbone(model_or_kind):
    """Wrap a loaded model (or ``'beats'``/``'vit'`` to load it)."""
    if isinstance(model_or_kind, str):
        from .loaders import load_beats, load_vit
        if model_or_kind == "beats":
            model_or_kind, _, _ = load_beats("cpu")
        elif model_or_kind == "vit":
            model_or_kind, _ = load_vit("cpu")
        else:
            raise ValueError(model_or_kind)
    if isinstance(model_or_kind, BEATs):
        return BeatsBackbone(model_or_kind)
    return VitBackbone(model_or_kind)
