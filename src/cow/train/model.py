"""Phase-1 models for E03 training and diagnostics.

Variant A (``Phase1CowModel``): frozen backbone + phase-1 LoRA (rank 16 on
q/k/v/out/fc1/fc2 in every block) + register r_1 + per-class 2-layer head on the
register output.  Init as in E02 ``src/cow/params.py`` (LoRA A,B ~ N(0, 0.02^2);
register via ``bb.register_init``; head weights ~ N(0, 0.02^2)).  The forward
runs the E02 versioned pass (P=1, all-reuse version map), one input at a time.

Variant B (``Phase1FrozenModel``): frozen backbone, no LoRA, no register;
per-class 2-layer head on mean-pooled final patch states.  Frozen features are
recomputed from the backbone (BEATs ``extract_features`` / ViT patch path
without CLS), so they are identical across seeds and may be cached.
"""

from __future__ import annotations

import contextlib

import torch
import torch.nn as nn

from cow.backbones import Backbone
from cow.params import CowParams, Head, PROJ_KEYS, merged_cached, precompute_lora, proj_dims
from cow.versioned import versioned_forward

LORA_SCALE = 0.02


def _head_init(head: Head, gen: torch.Generator) -> None:
    with torch.no_grad():
        for p in head.parameters():
            p.normal_(generator=gen).mul_(LORA_SCALE)


class Phase1CowModel(nn.Module):
    """Variant A: CoW phase-1 model (LoRA + register + register head)."""

    def __init__(self, bb: Backbone, num_classes: int, rank: int = 16, seed: int = 0):
        super().__init__()
        self.bb = bb
        self.dim = bb.dim
        self.ffn_dim = bb.ffn_dim
        self.num_classes = num_classes
        self.rank = rank
        g = torch.Generator().manual_seed(seed)
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        for key in PROJ_KEYS:
            out_d, in_d = proj_dims(key, self.dim, self.ffn_dim)
            self.lora_A[key] = nn.Parameter(torch.randn(rank, in_d, generator=g) * LORA_SCALE)
            self.lora_B[key] = nn.Parameter(torch.randn(out_d, rank, generator=g) * LORA_SCALE)
        self.register = nn.Parameter(bb.register_init(g, LORA_SCALE, torch.float32))
        self.head = Head(self.dim, num_classes)
        _head_init(self.head, g)

    def _params(self) -> CowParams:
        loras = {k: [(self.lora_A[k], self.lora_B[k])] for k in PROJ_KEYS}
        regs = [self.register]
        heads = nn.ModuleList([self.head])
        return CowParams(1, self.rank, self.dim, self.ffn_dim, self.num_classes,
                         "cumulative", loras, regs, heads)

    def forward(self, raw: torch.Tensor, p: int = 1) -> torch.Tensor:
        """Phase-1 logits ``[B, C]`` by the plain single-history forward.

        ``raw`` is a batched backbone input (audio ``[B, samples]``, vision
        ``[B, 3, 224, 224]``).  Training uses this path (one version only); the
        E02 versioned pass is used by the diagnostics.
        """
        return plain_forward(self.bb, self._params(), raw, p=p)


class Phase1FrozenModel(nn.Module):
    """Variant B: frozen backbone + pooled head (no LoRA, no register)."""

    def __init__(self, bb: Backbone, num_classes: int, seed: int = 0):
        super().__init__()
        self.bb = bb
        self.dim = bb.dim
        self.num_classes = num_classes
        g = torch.Generator().manual_seed(seed)
        self.head = Head(bb.dim, num_classes)
        _head_init(self.head, g)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        """``pooled`` is ``[B, d]`` mean-pooled final patch states."""
        return self.head(pooled)


@contextlib.contextmanager
def _patched_weights(modules, weights, biases):
    saved = []
    for m, W, b in zip(modules, weights, biases):
        saved.append((m.weight.data.clone(),
                      m.bias.data.clone() if m.bias is not None else None))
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


def plain_forward(bb: Backbone, params: CowParams, raw: torch.Tensor, p: int = 1,
                  h0: torch.Tensor | None = None,
                  keep: torch.Tensor | None = None) -> torch.Tensor:
    """Ordinary single-history forward: backbone + ``M_p`` + ``r_p`` + register head.

    This is the phase-1 **training** path (spec amendment: phase 1 has a single
    version, so the versioned pass is not used for training).  LoRA is merged
    into the projection weights (fp32, outside autocast) and the real backbone
    layers run, exactly as in ``cow.refs.ref_full_pass``; the difference is that
    ``h0`` may be passed in (the front end then runs once, in fp32, outside
    autocast) and the per-class head runs in fp32 for BCE stability.
    Correctness is asserted against the P=1 versioned pass in
    ``tests/test_train.py::test_plain_forward_matches_versioned``.

    ``keep`` (``[B, n]`` bool) is the D0 restriction: patch keys outside ``keep``
    are removed from attention for every query; the register key always stays
    visible.  ``keep=None`` is the unrestricted pass.
    """
    if h0 is None:
        h0 = bb.front_end(raw)[0]
    B, n, d = h0.shape
    reg = params.registers[p - 1].to(h0.dtype).reshape(1, 1, d)
    lora_cache = precompute_lora(params)
    if keep is not None:
        keep = keep.to(device=h0.device, dtype=torch.bool)
        assert keep.shape == (B, n), f"keep must be [B, n] = {(B, n)}, got {tuple(keep.shape)}"

    if bb.kind == "beats":
        q_pos = torch.cat([torch.arange(n, device=h0.device),
                           torch.tensor([-1], device=h0.device)])
        rb = bb.raw_relative_bias(q_pos, q_pos)                 # [H, n+1, n+1]
        pos_bias = rb.reshape(bb.num_heads, n + 1, n + 1)
        if B > 1:
            pos_bias = pos_bias.repeat(B, 1, 1)
        modules, weights, biases = [], [], []
        for layer in range(bb.num_layers):
            for key in ("q", "k", "v", "out", "fc1", "fc2"):
                W0, b0 = bb.proj(layer, key)
                modules.append(bb.proj_module(layer, key))
                weights.append(merged_cached(params, key, W0, p, lora_cache))
                biases.append(b0)
        seq = torch.cat([h0, reg.expand(B, 1, d)], dim=1)        # [B, n+1, d]
        x = seq.transpose(0, 1)                                 # [n+1, B, d]
        # BEATs MultiheadAttention key padding mask: True = ignored key.
        pad_mask = None
        if keep is not None:
            pad_mask = torch.cat([~keep, torch.zeros(B, 1, dtype=torch.bool,
                                                     device=h0.device)], dim=1)
        with _patched_weights(modules, weights, biases):
            for layer in range(bb.num_layers):
                x, _, _ = bb.model.encoder.layers[layer](
                    x, need_weights=False, pos_bias=pos_bias,
                    self_attn_padding_mask=pad_mask)
        feat = x.transpose(0, 1)[:, -1]                         # register state
    else:
        modules, weights, biases = [], [], []
        for layer in range(bb.num_layers):
            blk = bb.model.blocks[layer]
            (qW, qb), (kW, kb), (vW, vb) = bb._split_qkv(layer)
            modules.append(blk.attn.qkv)
            weights.append(torch.cat([merged_cached(params, "q", qW, p, lora_cache),
                                      merged_cached(params, "k", kW, p, lora_cache),
                                      merged_cached(params, "v", vW, p, lora_cache)],
                                     dim=0))
            biases.append(torch.cat([qb, kb, vb], dim=0))
            for key in ("out", "fc1", "fc2"):
                W0, b0 = bb.proj(layer, key)
                modules.append({"out": blk.attn.proj, "fc1": blk.mlp.fc1,
                                "fc2": blk.mlp.fc2}[key])
                weights.append(merged_cached(params, key, W0, p, lora_cache))
                biases.append(b0)
            blk.attn.fused_attn = False
        x = torch.cat([h0, reg.expand(B, 1, d)], dim=1)         # [B, n+1, d]
        # timm attn_mask is an additive bias: -inf blocks the key.
        bias_mask = None
        if keep is not None:
            bias_mask = torch.zeros(B, 1, n + 1, n + 1, dtype=x.dtype, device=x.device)
            bias_mask[:, :, :, :n] = torch.where(
                keep[:, None, None, :].expand(B, 1, n + 1, n),
                torch.zeros((), dtype=x.dtype, device=x.device),
                torch.full((), float("-inf"), dtype=x.dtype, device=x.device))
        with _patched_weights(modules, weights, biases):
            for layer in range(bb.num_layers):
                x = bb.model.blocks[layer](x, attn_mask=bias_mask)
        fn = bb.final_norm()
        if fn is not None:
            x = fn(x)
        feat = x[:, -1]

    # Per-class head in the head's own dtype (fp32 under bf16 autocast, for BCE
    # stability; fp64 in the fp64 equivalence test).
    head = params.heads[p - 1]
    return head(feat.to(head.fc1_weight.dtype))


def frozen_pooled_features(bb: Backbone, raw_batch: torch.Tensor) -> torch.Tensor:
    """Mean-pooled final patch states of the frozen backbone (``[B, d]``).

    No CLS (BEATs has none; ViT drops it), no register.  Run without grad.
    """
    with torch.no_grad():
        feats = []
        for raw in raw_batch:
            r = raw.unsqueeze(0)
            if bb.kind == "beats":
                x = bb.model.extract_features(r)[0]            # [1, n, d]
            else:
                m = bb.model
                for blk in m.blocks:
                    blk.attn.fused_attn = False
                x = m.patch_embed(r)
                x = x + m.pos_embed[:, 1:]
                x = m.pos_drop(x)
                for blk in m.blocks:
                    x = blk(x)
                x = m.norm(x)                                   # [1, n, d]
            feats.append(x[0].mean(dim=0))
        return torch.stack(feats)


def checkpoint_variant(model) -> str:
    return "A" if isinstance(model, Phase1CowModel) else "B"



def save_checkpoint(model, path: str, cfg: dict) -> None:
    """Save a phase-1 checkpoint (best/last) to ``path``."""
    state = {
        "variant": checkpoint_variant(model),
        "num_classes": model.num_classes,
        "dim": model.dim,
        "head": model.head.state_dict(),
        "cfg": cfg,
    }
    if isinstance(model, Phase1CowModel):
        state["rank"] = model.rank
        state["lora_A"] = {k: v.detach().cpu() for k, v in model.lora_A.items()}
        state["lora_B"] = {k: v.detach().cpu() for k, v in model.lora_B.items()}
        state["register"] = model.register.detach().cpu()
    torch.save(state, path)


def load_checkpoint(bb: Backbone, path: str):
    """Load a phase-1 checkpoint (returns a model in eval mode on ``bb``'s device)."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["variant"] == "A":
        model = Phase1CowModel(bb, state["num_classes"], rank=state["rank"], seed=0)
        sd = {f"head.{k}": v for k, v in state["head"].items()}
        sd.update({f"lora_A.{k}": v for k, v in state["lora_A"].items()})
        sd.update({f"lora_B.{k}": v for k, v in state["lora_B"].items()})
        sd["register"] = state["register"]
    else:
        model = Phase1FrozenModel(bb, state["num_classes"], seed=0)
        sd = {f"head.{k}": v for k, v in state["head"].items()}
    model.load_state_dict(sd, strict=True)
    model.to(next(bb.model.parameters()).device)
    model.eval()
    return model
