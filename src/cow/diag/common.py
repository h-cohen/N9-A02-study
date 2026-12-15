"""Shared helpers for E03 diagnostics (D0 / D1).

- convert a trained ``Phase1CowModel`` into the ``CowParams`` used by the E02
  versioned pass, optionally adding a random phase-2 LoRA (P=2);
- front-end batches (fp32) and a full-attention adapted forward (D1 (i));
- dev family loading (audio factorial / vision composites) and the three D0
  mask types (O-orc, O-fit, random).
"""

from __future__ import annotations

import csv
import os

import numpy as np
import torch
import torch.nn as nn

from cow.maps import init_version_map
from cow.params import (CowParams, Head, PROJ_KEYS, merged_cached, proj_dims,
                        precompute_lora)
from cow.versioned import _versioned_layer

LORA_SCALE = 0.02


def phase1_cow_params(model) -> CowParams:
    """The P=1 ``CowParams`` of a trained ``Phase1CowModel``."""
    return model._params()


def make_p2_params(p1: CowParams, delta2=None, seed: int = 0, device=None):
    """A P=2 ``CowParams``: phase 1 = ``p1``, phase 2 = ``delta2`` (or random).

    Returns ``(params2, delta2)``.  All generated tensors live on ``device``
    (default: the device of ``p1``).  The phase-2 register/head are random
    dummies (never read by phase 1)."""
    dim, ffn, rank = p1.dim, p1.ffn_dim, p1.rank
    if device is None:
        device = p1.loras[PROJ_KEYS[0]][0][0].device
    g = torch.Generator(device=device).manual_seed(seed)
    if delta2 is None:
        delta2 = {}
        for key in PROJ_KEYS:
            out_d, in_d = proj_dims(key, dim, ffn)
            delta2[key] = (torch.randn(rank, in_d, generator=g, device=device) * LORA_SCALE,
                           torch.randn(out_d, rank, generator=g, device=device) * LORA_SCALE)
    else:
        delta2 = {k: (A.to(device), B.to(device)) for k, (A, B) in delta2.items()}
    loras = {k: [p1.loras[k][0], delta2[k]] for k in PROJ_KEYS}
    r2 = torch.randn(dim, generator=g, device=device) * LORA_SCALE
    regs = [p1.registers[0], r2]
    h2 = Head(dim, p1.num_classes).to(device)
    with torch.no_grad():
        for p in h2.parameters():
            p.normal_(generator=g).mul_(LORA_SCALE)
    heads = nn.ModuleList([p1.heads[0], h2])
    return CowParams(2, rank, dim, ffn, p1.num_classes, "cumulative", loras, regs, heads), delta2


def scale_delta2(delta2, s: float):
    """Scale the phase-2 LoRA by ``s`` linearly in its output.

    Only the ``B`` factor is scaled: the LoRA delta is ``B @ A @ x``, so scaling
    both factors would make the output change quadratic in ``s``.
    """
    return {k: (A, B * s) for k, (A, B) in delta2.items()}


def full_attention_states(bb, params: CowParams, claimed, h0, return_layers=False):
    """In-place adapted full-attention forward (D1 (i), LSL-like), final states.

    Each patch has a single state: claimed patches are computed with version 2
    (``M_2 = W0 + D1 + D2``, cumulative), unclaimed patches and the phase-1
    register with version 1 (``M_1``).  Every state attends to every state
    (dense, no phase-2 register).  Returns the final packed states ``[N, d]``
    (patch states first, then the register r_1); with ``return_layers`` returns
    the list of block outputs (before the final norm), one per layer, for the
    D1 scale calibration.
    """
    B, n, d = h0.shape
    claimed = torch.as_tensor(claimed).bool().to(h0.device)
    versions = [2 if bool(claimed[k]) else 1 for k in range(n)] + [1]
    positions = list(range(n)) + [-1]
    positions = torch.tensor(positions, device=h0.device)
    versions = torch.tensor(versions, device=h0.device)
    N = positions.numel()

    x = torch.empty((N, d), device=h0.device, dtype=h0.dtype)
    x[:n] = h0[0]
    x[n] = params.registers[0].to(x.dtype)                  # register r_1

    allowed = torch.ones(2, N, dtype=torch.bool, device=h0.device)  # dense
    lora_cache = precompute_lora(params)
    layer_outs = [x]
    for layer in range(bb.num_layers):
        x = _versioned_layer(bb, params, layer, x, versions, positions, allowed,
                             lora_cache, "merged")
        layer_outs.append(x)
    fn = bb.final_norm()
    if fn is not None:
        x = fn(x)
    if return_layers:
        return layer_outs[1:]      # per-block outputs (input excluded)
    return x


def full_attention_adapted(bb, params: CowParams, raw, claimed, h0=None):
    """D1 (i): phase-1 logits under full attention with claimed patches adapted."""
    if h0 is None:
        h0, _, _ = bb.front_end(raw)
    x = full_attention_states(bb, params, claimed, h0)
    n = h0.shape[1]
    return params.heads[0](x[n].unsqueeze(0))


def _adapt_proj(params, cache1, cache2, layer, key, bb, x, claim):
    """Per-token version projection: v1 for unclaimed tokens, v2 for claimed.

    ``claim`` is ``[B, N]`` bool (patch tokens; the register is always v1).
    Computed as ``lin(x; W1) + claim * (lin(x; W2) - lin(x; W1))`` so it is
    batched over inputs (no per-token weight loops).
    """
    W0, b0 = bb.proj(layer, key)
    W1 = merged_cached(params, key, W0, 1, cache1)
    W2 = merged_cached(params, key, W0, 2, cache2)
    y1 = torch.nn.functional.linear(x, W1, b0)
    y2 = torch.nn.functional.linear(x, W2, b0)
    return y1 + (y2 - y1) * claim.unsqueeze(-1).to(y1.dtype)


def attention_mask_for_mode(mode: str, n: int, claim_full: torch.Tensor) -> torch.Tensor:
    """Token-key visibility ``[B, N, N]`` for the read-map variants.

    Tokens are the ``n`` patches (version 2 if claimed, else 1) followed by the
    phase-1 register (version 1).  ``N = n + 1``.

    - ``dense``: every query reads every key (D1 (i) full attention).
    - ``restricted``: a version-1 query reads only version-1 keys (unclaimed
      patches and the phase-1 register); a version-2 query reads every key.
      This is the P=2 read rule with claimed patches version-2-only and visible
      patches version-1-only (D0 restriction map), no phase-2 register.
    - ``fork_only``: a version-1 (old) query reads only version-2 (claimed /
      forked) patch states plus its own phase-1 register key -- no base patch
      reads; a version-2 query reads every key.  Because the read map changes
      the attention pattern, all base (unclaimed) patch states are likewise
      recomputed under this fork-only read map; ``fork_only - intact`` is
      therefore a "fork-only read-map" effect, not a clean leak measure.
    """
    B, N = claim_full.shape
    device = claim_full.device
    if mode == "dense":
        return torch.ones((B, N, N), dtype=torch.bool, device=device)
    assert mode in ("restricted", "fork_only"), mode
    key_ver = torch.where(claim_full, 2, 1)                # [B, N]
    query_ver = key_ver                                  # each token queries its own version
    is_reg = torch.zeros(N, dtype=torch.bool, device=device)
    is_reg[n] = True
    allowed = torch.ones((B, N, N), dtype=torch.bool, device=device)
    if mode == "restricted":
        old_row = key_ver == 1                           # [B, N] keys per batch
        # broadcast query x key for version-1 queries, version-2 queries all
        allowed = torch.where((query_ver == 1).unsqueeze(-1), old_row.unsqueeze(1),
                              torch.ones((B, N, N), dtype=torch.bool, device=device))
    else:  # fork_only
        fork_keys = (key_ver == 2) | is_reg.reshape(1, N)  # [B, N] keys
        allowed = torch.where((query_ver == 1).unsqueeze(-1), fork_keys.unsqueeze(1),
                              torch.ones((B, N, N), dtype=torch.bool, device=device))
    return allowed


def full_attention_adapted_batch(bb, params: CowParams, h0, claim, mode: str = "dense",
                                 return_layers: bool = False):
    """Batched adapted forward for ``B`` inputs under ``mode`` (D1 / D1 re-report).

    ``h0`` is ``[B, n, d]`` (fp32 front end) and ``claim`` is ``[B, n]`` bool.
    Claimed patches use ``M_2 = W0 + D1 + D2`` (cumulative), unclaimed patches
    and the register use ``M_1``; no phase-2 register.  ``mode`` selects the
    attention read mask (see :func:`attention_mask_for_mode`): ``dense`` is the
    original D1 (i) full-attention path (unchanged); ``restricted`` and
    ``fork_only`` are the D1 re-report read maps.  Returns phase-1 logits
    ``[B, C]``; with ``return_layers`` returns ``(logits, layer_outs)`` where
    ``layer_outs[k]`` is the packed state ``[B, n+1, d]`` after block ``k``
    (before the final norm; input excluded).  Exactly the math of
    ``full_attention_states`` for ``mode='dense'`` (checked in
    ``tests/test_diag.py::test_adapted_batch_matches_per_input``).
    """
    B, n, d = h0.shape
    claim = claim.to(device=h0.device, dtype=torch.bool)
    assert claim.shape == (B, n), f"claim must be [B, n]={(B, n)}, got {tuple(claim.shape)}"
    reg = params.registers[0].to(h0.dtype).reshape(1, 1, d).expand(B, 1, d)
    x = torch.cat([h0, reg], dim=1)                       # [B, n+1, d]
    # register token is v1 (claim mask covers patches only)
    claim_full = torch.cat([claim, torch.zeros(B, 1, dtype=torch.bool,
                                              device=h0.device)], dim=1)
    positions = torch.cat([torch.arange(n, device=h0.device),
                           torch.tensor([-1], device=h0.device)])
    cache1 = precompute_lora(params)
    cache2 = precompute_lora(params)
    H, hd = bb.num_heads, bb.head_dim
    N = n + 1
    allowed = None if mode == "dense" else attention_mask_for_mode(mode, n, claim_full)
    layer_outs = []

    for layer in range(bb.num_layers):
        if bb.pre_norm:
            xa = bb.attn_norm(layer)(x)
        else:
            xa = x

        def proj(key, inp):
            return _adapt_proj(params, cache1, cache2, layer, key, bb, inp, claim_full)

        q, k, v = proj("q", xa), proj("k", xa), proj("v", xa)
        qb = q.view(B, N, H, hd).permute(0, 2, 1, 3)       # [B, H, N, hd]
        kb = k.view(B, N, H, hd).permute(0, 2, 1, 3)
        vb = v.view(B, N, H, hd).permute(0, 2, 1, 3)
        qs = qb * bb.scale
        qs = qs * (1.0 / bb.alpha)
        logits = qs @ kb.transpose(-1, -2)                  # [B, H, N, N]
        if allowed is not None:
            logits = logits.masked_fill(~allowed.unsqueeze(1), float("-inf"))
        if bb.subtract_max:
            logits = (logits - logits.max(dim=-1, keepdim=True).values) * bb.alpha
        bias = bb.attention_bias(layer, positions, positions, qs)
        if bias is not None:
            logits = logits + bias
        attn = logits.softmax(dim=-1) @ vb
        attn = attn.permute(0, 2, 1, 3).reshape(B, N, d)
        out = proj("out", attn)

        if bb.pre_norm:
            x = x + out
            mlp_in = bb.mlp_norm(layer)(x)
            h = bb.act(proj("fc1", mlp_in))
            x = x + proj("fc2", h)
        else:
            x = x * bb.deep_norm_alpha + out
            x = bb.attn_norm(layer)(x)
            residual = x
            h = bb.act(proj("fc1", x))
            x = residual * bb.deep_norm_alpha + proj("fc2", h)
            x = bb.mlp_norm(layer)(x)
        if return_layers:
            layer_outs.append(x)

    fn = bb.final_norm()
    if fn is not None:
        x = fn(x)
    head = params.heads[0]
    logits = head(x[:, -1].to(head.fc1_weight.dtype))
    if return_layers:
        return logits, layer_outs
    return logits


AUDIO_TOKENS = {10.0: 496, 4.0: 192}   # 10 s : 4 s smoke
VISION_TOKENS = 196                    # 14 x 14 patches
AUDIO_SR = 16000
AUDIO_FRAME_LEN = 400                  # 25 ms at 16 kHz
AUDIO_FRAME_SHIFT = 160                # 10 ms at 16 kHz
AUDIO_PATCH_SIZE = 16
AUDIO_FREQ_PATCHES = 128 // AUDIO_PATCH_SIZE   # 8 mel patches per time patch


def audio_valid_support(n_samples: int, n_tokens: int, *,
                        sr: int = AUDIO_SR,
                        frame_len: int = AUDIO_FRAME_LEN,
                        frame_shift: int = AUDIO_FRAME_SHIFT,
                        patch_size: int = AUDIO_PATCH_SIZE,
                        freq_patches: int = AUDIO_FREQ_PATCHES) -> np.ndarray:
    """Non-padded BEATs patch-token support for a clip of ``n_samples`` samples.

    BEATs ``preprocess`` uses kaldi fbank frames
    ``frames = 1 + (n_samples - frame_len) // frame_shift`` (0 if the clip is
    shorter than one frame) and patches the time axis by ``patch_size`` with
    ``time_patches = frames // patch_size``; the ``freq_patches = 128 // 16 = 8``
    frequency patches are flattened time-major (``token = t * freq_patches + f``)
    as in ``BeatsBackbone.front_end``.  Patches whose time position is at or
    beyond ``time_patches`` correspond to zero padding and are invalid.
    """
    assert n_samples >= 0 and n_tokens >= 0
    if n_samples < frame_len:
        frames = 0
    else:
        frames = 1 + (n_samples - frame_len) // frame_shift
    time_patches = frames // patch_size
    expected = time_patches * freq_patches
    assert expected <= n_tokens, (
        f"clip of {n_samples} samples ({sr} Hz) has {expected} non-padded "
        f"tokens, more than n_tokens={n_tokens}")
    t = np.arange(n_tokens, dtype=np.int64) // freq_patches
    return t < time_patches


def vision_valid_support(n_tokens: int, grid_shape=(14, 14)) -> np.ndarray:
    """Valid ViT patch-token support: all patches valid (no padding/mask).

    Verified in ``VitBackbone.front_end``: inputs are fixed 3x224x224 tensors
    (E01 composites resized shorter-side 224 and center-cropped), ``patch_embed``
    with 16x16 patches yields exactly ``14*14 = 196`` tokens and ``front_end``
    returns a padding mask of all-False; no real token mask exists in E03/E03b.
    """
    H, W = int(grid_shape[0]), int(grid_shape[1])
    assert H * W == n_tokens, (grid_shape, n_tokens)
    return np.ones(n_tokens, dtype=bool)


def assert_tokens(bb, stream: str, target_seconds: float | None, device="cpu"):
    """Probe the front end and assert the spec token count for ``stream``."""
    if stream == "audio":
        seconds = 10.0 if target_seconds is None else float(target_seconds)
        assert seconds in AUDIO_TOKENS, (
            f"no reference token count for {seconds}s audio "
            f"(known: {sorted(AUDIO_TOKENS)})")
        expected = AUDIO_TOKENS[seconds]
        probe = torch.zeros(1, int(round(seconds * 16000)))
    else:
        expected = VISION_TOKENS
        probe = torch.zeros(1, 3, 224, 224)
    with torch.no_grad():
        h0, _, _ = bb.front_end(probe.to(device))
    n = int(h0.shape[1])
    assert n == expected, (
        f"{stream}: front end returns {n} tokens, expected {expected} "
        f"(versioned.py silently truncates on a mismatch)")
    return n


# ------------------------------------------------------------------ families


def load_audio_families(exp_dir, smoke_count=None):
    rows = []
    path = os.path.join(exp_dir, "E01_compositions", "audio_families.csv")
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == "dev":
                rows.append(r)
    if smoke_count:
        rows = rows[:smoke_count]
    return rows


def load_vision_families(exp_dir, smoke_count=None):
    """Dev vision family rows grouped by family; limit to ``smoke_count`` families."""
    rows = []
    path = os.path.join(exp_dir, "E01_compositions", "vision_families.csv")
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == "dev":
                rows.append(r)
    if smoke_count:
        seen = []
        out = []
        for r in rows:
            if r["family_id"] not in seen:
                if len(seen) >= smoke_count:
                    break
                seen.append(r["family_id"])
            out.append(r)
        rows = out
    return rows


def _load_audio_members(row, sr=16000):
    """Return the four members as float32 waveforms ``{00,01,10,11}`` and
    isolated patch energies ``{bg,o,n}``."""
    import wave

    out_dir = row["out_dir"]
    members = {}
    for m in ("00", "01", "10", "11"):
        with wave.open(os.path.join(out_dir, f"member_{m}.wav"), "rb") as w:
            raw = w.readframes(w.getnframes())
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        members[m] = data
    patches = np.load(os.path.join(out_dir, "patches.npz"))
    return members, {k: patches[k].astype(np.float64) for k in ("bg", "o", "n")}


def _load_vision_composite(row):
    from PIL import Image

    from cow.train.data import VIT_MEAN, VIT_STD

    img = np.asarray(Image.open(os.path.join(row["out_dir"], f"{row['kind']}.png"))
                     .convert("RGB"), dtype=np.uint8)
    x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
    x = (x - VIT_MEAN) / VIT_STD
    patches = np.load(os.path.join(row["out_dir"], f"{row['kind']}_patches.npz"))
    return x, patches


def orc_mask_vision(patches, n_patches):
    owner = patches["o_orc_owner"].reshape(-1)[:n_patches]
    return owner.astype(bool)


def make_version_map(n: int, mask: np.ndarray, P: int = 2,
                     device=None) -> torch.Tensor:
    """Version map for a restriction: ``mask`` True = visible to phase 1 (v1),
    False = claimed by phase 2 (v2 only).  All-True mask == all-reuse."""
    V = init_version_map(1, n, P, device=device)
    m = torch.as_tensor(mask, dtype=torch.bool, device=device)
    V[0, ~m, 0] = False
    V[0, ~m, 1] = True
    return V
