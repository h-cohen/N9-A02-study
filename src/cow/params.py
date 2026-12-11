"""Per-phase parameters (LoRA deltas, registers, heads) and LoRA merging.

Every phase p owns:
- a LoRA delta ``Delta_p`` (rank 16) on the attention q/k/v/out projections and
  on the MLP fc1/fc2 in every block;
- one register token ``r_p`` (d);
- a per-class head ``H_p`` (d -> 256 -> num_classes).

The per-version model is ``M_p = W0 + sum_{s<=p} Delta_s`` (``adapter_mode``
``cumulative``) or ``W0 + Delta_p`` (``own``).  Both are implemented; the choice
is a §11 freeze decision and is NOT made here.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Projection key -> (out_features, in_features).  d and ffn depend on the
# backbone; both default backbones use d=768, ffn=3072.
PROJ_KEYS = ["q", "k", "v", "out", "fc1", "fc2"]


def proj_dims(key: str, dim: int, ffn_dim: int) -> tuple[int, int]:
    if key in ("q", "k", "v", "out"):
        return (dim, dim)
    if key == "fc1":
        return (ffn_dim, dim)
    if key == "fc2":
        return (dim, ffn_dim)
    raise ValueError(key)


def merge_weight(W0: torch.Tensor, adapters: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
    """``W0 + sum (B @ A)`` in adapter order; returns a new tensor.

    ``adapters`` is a list of ``(A, B)`` with ``A`` ``[rank, in]`` and ``B``
    ``[out, rank]``.  Phase order is the list order, so cumulative vs own is
    expressed by which adapters are passed.
    """
    W = W0
    for A, B in adapters:
        W = W + (B @ A)
    return W


def precompute_lora(params: "CowParams") -> dict:
    """Precompute each phase's ``B @ A`` once: ``{(key, phase0): B @ A}``.

    ``B @ A`` does not depend on the layer, so computing it once per (key,
    phase) and reusing it turns per-version merging from ``O(P^2)`` matmuls into
    ``O(P)`` matmuls plus cheap additions.
    """
    cache = {}
    for key in PROJ_KEYS:
        for s in range(params.P):
            A, B = params.loras[key][s]
            cache[(key, s)] = B @ A
    return cache


def merged_cached(params: "CowParams", key: str, W0: torch.Tensor, version: int,
                  cache: dict) -> torch.Tensor:
    """Merged weight ``M_version`` using the precomputed ``B @ A`` cache."""
    if params.adapter_mode == "cumulative":
        W = W0
        for s in range(version):
            W = W + cache[(key, s)]
        return W
    return W0 + cache[(key, version - 1)]


class Head(nn.Module):
    """Per-phase head: one independent 2-layer MLP (d -> 256 -> 1) per class.

    Spec §5.2: per-class heads, no shared hidden layer.  Batched as weights
    ``[C, d, 256]`` and ``[C, 256, 1]`` so every class has its own d->256->1
    path.  ``forward`` returns ``[B, C]`` logits (one per class).
    """

    def __init__(self, dim: int, num_classes: int, hidden: int = 256):
        super().__init__()
        self.dim = dim
        self.num_classes = num_classes
        self.fc1_weight = nn.Parameter(torch.empty(num_classes, dim, hidden))
        self.fc1_bias = nn.Parameter(torch.empty(num_classes, hidden))
        self.fc2_weight = nn.Parameter(torch.empty(num_classes, hidden, 1))
        self.fc2_bias = nn.Parameter(torch.empty(num_classes, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.einsum("bd,cdh->bch", x, self.fc1_weight) + self.fc1_bias  # [B, C, h]
        h = F.gelu(h)
        z = torch.einsum("bch,cho->bco", h, self.fc2_weight) + self.fc2_bias  # [B, C, 1]
        return z.reshape(x.shape[0], -1)                                    # [B, C]


class CowParams:
    """All P phases' parameters, generated once and shared by every pass."""

    def __init__(
        self,
        P: int,
        rank: int,
        dim: int,
        ffn_dim: int,
        num_classes: int,
        adapter_mode: str,
        loras: dict[str, list[tuple[torch.Tensor, torch.Tensor]]],
        registers: list[torch.Tensor],
        heads: nn.ModuleList,
    ):
        assert adapter_mode in ("cumulative", "own"), adapter_mode
        self.P = P
        self.rank = rank
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_classes = num_classes
        self.adapter_mode = adapter_mode
        self.loras = loras
        self.registers = registers
        self.heads = heads

    def adapters_for(self, key: str, version: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Adapters of ``key`` active for ``version`` (1-indexed)."""
        all_ad = self.loras[key]
        if self.adapter_mode == "cumulative":
            return all_ad[:version]
        return [all_ad[version - 1]]

    def merged(self, key: str, W0: torch.Tensor, version: int) -> torch.Tensor:
        return merge_weight(W0, self.adapters_for(key, version))


def make_params(
    backbone,
    P: int,
    rank: int,
    num_classes: int,
    adapter_mode: str,
    seed: int,
    scale: float = 0.02,
    dtype: torch.dtype = torch.float32,
) -> CowParams:
    """Random per-phase parameters for the fixtures (LoRA / registers / heads).

    ``backbone`` provides ``dim``, ``ffn_dim`` and ``register_init(gen)``.
    ``dtype`` selects float32 (reported) or float64 (pass/fail).
    """
    g = torch.Generator().manual_seed(seed)
    dim = backbone.dim
    ffn_dim = backbone.ffn_dim

    loras: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {k: [] for k in PROJ_KEYS}
    for _ in range(P):
        for key in PROJ_KEYS:
            out_d, in_d = proj_dims(key, dim, ffn_dim)
            A = torch.randn(rank, in_d, generator=g, dtype=dtype) * scale
            B = torch.randn(out_d, rank, generator=g, dtype=dtype) * scale
            loras[key].append((A, B))

    registers = [backbone.register_init(g, scale, dtype) for _ in range(P)]
    heads = nn.ModuleList([Head(dim, num_classes).to(dtype) for _ in range(P)])
    # Randomize the head weights with the same generator.
    for h in heads:
        with torch.no_grad():
            for p in h.parameters():
                p.normal_(generator=g).mul_(scale)

    return CowParams(P, rank, dim, ffn_dim, num_classes, adapter_mode, loras, registers, heads)


def truncate_params(params: CowParams, q: int) -> CowParams:
    """A separate model instance with only phases <= q (the end-of-phase-q model).

    Shares the phase 1..q values (LoRA / register / head) with ``params``.
    """
    return CowParams(
        q, params.rank, params.dim, params.ffn_dim, params.num_classes,
        params.adapter_mode,
        {k: [list(t) for t in v[:q]] for k, v in params.loras.items()},
        [r.clone() for r in params.registers[:q]],
        nn.ModuleList(list(params.heads)[:q]),
    )
