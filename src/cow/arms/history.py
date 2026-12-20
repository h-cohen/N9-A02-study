"""Phase-3 historical-read arms H0-H5 (v2.5 P7 / v2.4 R2, R3-C, S3).

Phase 3 starts from a common trained phase-2 prefix (F2 forks live at the
eligible positions; F3=0 creates no new patch states) and learns only the
phase-3 register ``r_3``, head ``H_3`` and LoRA ``Delta_3`` under the
cumulative (shared-adapter) convention ``M_3 = W0 + Delta_1 + Delta_2 +
Delta_3``.  The phase-3 reader chooses, at each eligible position (a position
whose version set contains the intermediate phase-2 version), whether to read
the phase-2 producer or fall back to the phase-1 base producer.  Non-eligible
positions always read base; eligibility comes from the common structure of the
phase-2 prefix, never from outcomes.

Arms (same register/head capacity, data and schedule):

- **H0** base fallback: every reused position reads phase 1.
- **H1** fixed latest: every eligible position reads the phase-2 version.
- **H2** global selection: one read convention per input, a learned scalar gate
  on pooled pre-branch features (straight-through hard decision).
- **H3** adaptive per-position selection: a small MLP on pre-branch features
  (patch embedding + 3x3 neighbourhood mean) emits one base/history gate per
  eligible position, trained end-to-end with a straight-through estimator
  (hard decision in the forward pass, sigmoid derivative in the backward pass).
  This replaces the v2.4 paired-target construction with an equivalent no-extra-
  pass objective using only current-phase labels; no old labels, no O-fit.
- **H4** shuffled-selection control: per input it preserves the reference
  count of historical reads (from H3) and draws a uniformly random subset of
  that size among the eligible positions with a process-stable RNG
  (count-preserving random subset among eligible positions, per input; it
  does not use H3's selected positions).
- **H5** random selection at matched realised historical exposure: per batch it
  selects uniformly among eligible positions a subset whose total count equals
  the H3 reference realised historical-read count summed over the same batch
  (per-batch matching; not per-input matching).

The batched forward mirrors ``phase2_model.phase2_forward`` for the frozen
phase-1 pass and the phase-2 producer states and is validated against the
independent packed P=3 path in ``tests/test_phase3.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cow.arms import masks as M
from cow.arms.phase2_model import (
    _attn_core, _base_layer, _phase2_layer_update, _proj1, _proj2,
    policy_features,
)
from cow.params import CowParams, PROJ_KEYS, precompute_lora, merged_cached
from cow.versioned import versioned_forward
from cow.packed import packed_forward

H_ARM_IDS = ["H0", "H1", "H2", "H3", "H4", "H5"]

H_ARM_INFO = {
    "H0": {"mode": "base", "selector": None,
           "desc": "base fallback: every reused position reads phase 1"},
    "H1": {"mode": "latest", "selector": None,
           "desc": "fixed latest: eligible positions read phase 2"},
    "H2": {"mode": "global", "selector": "gate",
           "desc": "per-input global base/latest selection (learned scalar gate)"},
    "H3": {"mode": "adaptive", "selector": "position",
           "desc": "per-position adaptive base/history selection (small MLP)"},
    "H4": {"mode": "shuffled", "selector": None,
           "desc": "shuffled-selection control: count-preserving random subset of eligible positions per input"},
    "H5": {"mode": "random", "selector": None,
           "desc": "random selection at matched realised historical exposure"},
}

H_COMMON_DEFAULTS = {
    "f2": 16,
    "phase2_seed": 0,
    "selector_hidden": 128,
    "rank": 16,
    "lr_lora": 1e-4,
    "lr_head": 1e-3,
    "selector_lr": 1e-3,
    "weight_decay": 1e-2,
    "epochs": 15,
    "batch_size": 32,
    "seed": 0,
    "amp": True,
    "n_tokens": 196,
    "grid_shape": [14, 14],
}

H_STREAM_DEFAULTS = {
    "vision": {"epochs": 15, "batch_size": 32, "n_tokens": 196,
               "grid_shape": [14, 14], "n_new_classes": 10},
    "audio": {"epochs": 20, "batch_size": 32, "n_tokens": 496,
              "grid_shape": [62, 8], "n_new_classes": 5},
}


def arm_info(arm: str) -> dict:
    if arm not in H_ARM_INFO:
        raise ValueError(f"unknown history arm {arm!r}; expected one of {H_ARM_IDS}")
    return dict(H_ARM_INFO[arm])


# --------------------------------------------------------------- eligibility


def common_prefix_mask(item_ids, n: int, seed: int, f2: int) -> torch.Tensor:
    """Common phase-2 fork mask ``[B, n]`` (fixed before any outcome).

    Uses the process-stable evaluation mask of the phase-2 prefix at ``F2`` so
    eligibility is identical for every phase-3 arm and reproducible.
    """
    k = min(int(f2), int(n))
    rows = [M.eval_mask(int(seed), key, int(n), k) for key in item_ids]
    return torch.from_numpy(np.stack(rows, axis=0))


def version_map_phase3(phase2_mask: torch.Tensor,
                       fork3_mask: torch.Tensor | None = None) -> torch.Tensor:
    """``[B, n, 3]`` version map: base everywhere, phase 2 at forks, F3=0."""
    p2 = phase2_mask.to(dtype=torch.bool)
    B, n = p2.shape
    V = torch.zeros(B, n, 3, dtype=torch.bool, device=p2.device)
    V[:, :, 0] = True
    V[:, :, 1] = p2
    if fork3_mask is not None:
        V[:, :, 2] = fork3_mask.to(device=p2.device, dtype=torch.bool)
    return V


def build_reads(phase2_mask: torch.Tensor,
                history: torch.Tensor | None = None,
                fork3_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Reader-specific read map ``[B, 3, n]`` for the P=3 packed/versioned pass.

    Row 1 (phase-1 reader) reads base version 1 everywhere.  Row 2 (phase-2
    reader) reads the phase-2 fork where live, else base.  Row 3 (phase-3
    reader) reads base, the phase-2 version at eligible positions selected by
    ``history``, and a diagnostic phase-3 fork where ``fork3_mask`` is set.
    """
    p2 = phase2_mask.to(dtype=torch.bool)
    B, n = p2.shape
    dev = p2.device
    reads = torch.ones(B, 3, n, dtype=torch.long, device=dev)
    reads[:, 1, :] = torch.where(p2, torch.full_like(reads[:, 1, :], 2),
                                 torch.ones_like(reads[:, 1, :]))
    r3 = torch.ones(B, n, dtype=torch.long, device=dev)
    if history is not None:
        h = history.to(device=dev, dtype=torch.bool) & p2
        r3 = torch.where(h, torch.full_like(r3, 2), r3)
    if fork3_mask is not None:
        f3 = fork3_mask.to(device=dev, dtype=torch.bool)
        r3 = torch.where(f3, torch.full_like(r3, 3), r3)
    reads[:, 2, :] = r3
    return reads


# ---------------------------------------------------------------- selectors


def _eligible_float(eligible: torch.Tensor) -> torch.Tensor:
    return eligible.to(dtype=torch.float32)


def selector_weight(arm: str, adapter3, h0: torch.Tensor, eligible: torch.Tensor,
                    grid_shape, forced_mask: torch.Tensor | None = None
                    ) -> tuple[torch.Tensor, dict]:
    """Per-position history-weight ``[B, n]`` for the phase-3 reader.

    Forward value is binary (0 base / 1 history).  For the learned arms H2/H3
    the returned tensor carries a straight-through gradient through the
    selector sigmoid; the dict records the soft gate values for logging.
    """
    info = arm_info(arm)
    mode = info["mode"]
    B, n = eligible.shape
    dev = h0.device
    elig_f = eligible.to(device=dev, dtype=torch.float32)
    aux = {"selector_soft_mean": None}
    if mode == "base":
        return torch.zeros(B, n, dtype=torch.float32, device=dev), aux
    if mode == "latest":
        return elig_f, aux
    if mode in ("shuffled", "random"):
        if forced_mask is None:
            raise ValueError(f"{arm} needs a forced history mask (reference counts/exposure)")
        fm = forced_mask.to(device=dev, dtype=torch.bool) & eligible.to(dev, dtype=torch.bool)
        return fm.to(torch.float32), aux
    if adapter3.policy is None:
        raise ValueError(f"{arm} requires a selector policy on adapter3")
    feats = policy_features(None, h0, grid_shape)             # [B, n, 2d]
    if mode == "global":
        pooled = feats.mean(dim=1)                             # [B, 2d]
        logit = adapter3.policy(pooled).squeeze(-1)            # [B]
        p = torch.sigmoid(logit)
        hard = (p > 0.5) & eligible.any(dim=1)
        w = (hard.to(p.dtype)[:, None] + (p - p.detach())[:, None]) * elig_f
        aux["selector_soft_mean"] = float(p.detach().mean().item())
        aux["selector_soft"] = p.detach()
        return w, aux
    if mode == "adaptive":
        logit = adapter3.policy(feats).squeeze(-1)             # [B, n]
        p = torch.sigmoid(logit)
        hard = (logit > 0.0) & eligible
        w = (hard.to(p.dtype) + (p - p.detach())) * elig_f
        aux["selector_soft_mean"] = float(p.detach()[eligible].mean().item()) \
            if bool(eligible.any()) else None
        aux["selector_soft"] = p.detach()
        return w, aux
    raise ValueError(f"unknown history arm mode {mode!r}")


def reference_counts_from_weights(eligible: torch.Tensor,
                                  history_weight: torch.Tensor) -> np.ndarray:
    """Per-input integer count of historical reads (hard forward decision)."""
    el = eligible.detach().to(dtype=torch.bool).cpu()
    hw = history_weight.detach().cpu()
    hard = (hw > 0.5) & el
    return hard.sum(dim=1).to(torch.long).numpy()


def masked_from_counts(item_ids, eligible: torch.Tensor, counts, seed: int,
                       tag: str) -> torch.Tensor:
    """Deterministic per-input subset of ``eligible`` of size ``counts[i]``."""
    el = eligible.detach().cpu().numpy().astype(bool)
    out = np.zeros_like(el, dtype=bool)
    for b, key in enumerate(item_ids):
        idx = np.flatnonzero(el[b])
        k = int(max(0, min(int(counts[b]), idx.size)))
        if k == 0 or idx.size == 0:
            continue
        if k == idx.size:
            out[b, idx] = True
            continue
        rng = M.stable_rng(int(seed), tag, key)
        perm = rng.permutation(idx)
        out[b, perm[:k]] = True
    return torch.from_numpy(out)


def random_mask_matched_rate(item_ids, eligible: torch.Tensor, rate: float,
                             seed: int) -> torch.Tensor:
    """Random eligible subsets at matched realised exposure ``rate``.

    Per input, draw ``k ~ Binomial(|E_i|, rate)`` from the process-stable RNG
    and choose ``k`` eligible positions uniformly.  The expected exposure equals
    the reference realised exposure rate, while per-input counts vary like the
    random-selection control.
    """
    el = eligible.detach().cpu().numpy().astype(bool)
    out = np.zeros_like(el, dtype=bool)
    rate = float(max(0.0, min(1.0, rate)))
    for b, key in enumerate(item_ids):
        idx = np.flatnonzero(el[b])
        if idx.size == 0 or rate <= 0.0:
            continue
        if rate >= 1.0:
            out[b, idx] = True
            continue
        rng = M.stable_rng(int(seed), "H5_random", key)
        k = int(rng.binomial(idx.size, rate))
        k = int(max(0, min(k, idx.size)))
        if k == 0:
            continue
        if k == idx.size:
            out[b, idx] = True
            continue
        perm = rng.permutation(idx)
        out[b, perm[:k]] = True
    return torch.from_numpy(out)


def random_mask_matched_batch(item_ids, eligible: torch.Tensor,
                              target_total: int | None = None,
                              rate: float | None = None, seed: int = 0,
                              tag: str = "H5_random_batch") -> torch.Tensor:
    """Per-batch random eligible subset at matched realised exposure.

    H5 matches H3's realised exposure **per batch**: ``target_total`` is the
    total number of H3 historical reads summed over the items in this batch
    (``sum(counts_i)``).  If ``target_total`` is None, it is
    ``round(rate * |eligible in batch|)``.  Exactly that many eligible
    positions in the batch are chosen uniformly without replacement using a
    process-stable RNG keyed by ``(seed, tag, ordered item_ids)``.
    """
    el = eligible.detach().cpu().numpy().astype(bool) if isinstance(
        eligible, torch.Tensor) else np.asarray(eligible, dtype=bool)
    out = np.zeros_like(el, dtype=bool)
    flat = np.flatnonzero(el.ravel())
    if flat.size == 0:
        return torch.from_numpy(out)
    if target_total is None:
        if rate is None:
            raise ValueError("H5 needs target_total or rate")
        target_total = int(round(float(rate) * flat.size))
    k = int(max(0, min(int(target_total), flat.size)))
    if k == 0:
        return torch.from_numpy(out)
    if k == flat.size:
        out.ravel()[flat] = True
        return torch.from_numpy(out)
    key = "|".join(str(x) for x in item_ids)
    rng = M.stable_rng(int(seed), tag, key)
    pick = rng.choice(flat, size=k, replace=False)
    out.ravel()[pick] = True
    return torch.from_numpy(out)


def forced_mask_for_arm(arm: str, item_ids, eligible: torch.Tensor,
                        ref_counts, exposure_rate: float, seed: int
                        ) -> torch.Tensor | None:
    """Build the fixed history mask for H4/H5 from the H3 reference exposure."""
    mode = arm_info(arm)["mode"]
    if mode == "shuffled":
        if ref_counts is None:
            raise ValueError("H4 requires reference per-input history counts (from H3)")
        counts = [int(ref_counts[key]) if isinstance(ref_counts, dict)
                  else int(ref_counts[i]) for i, key in enumerate(item_ids)]
        return masked_from_counts(item_ids, eligible, counts, seed, "H4_shuffle")
    if mode == "random":
        if exposure_rate is None:
            raise ValueError("H5 requires a reference realised exposure rate (from H3)")
        return random_mask_matched_rate(item_ids, eligible, exposure_rate, seed)
    return None


# ----------------------------------------------------------- phase-3 forward


def _proj3(fw, adapter2, adapter3, layer: int, key: str, x: torch.Tensor):
    y = _proj2(fw, adapter2, layer, key, x)
    if adapter3.use_lora:
        y = y + F.linear(F.linear(x, adapter3.lora_A[key]), adapter3.lora_B[key])
    return y


def _phase3_layer_update(bb, fw, adapter2, adapter3, layer: int, x, attn_out):
    if bb.pre_norm:
        x = x + _proj3(fw, adapter2, adapter3, layer, "out", attn_out)
        mlp_in = bb.mlp_norm(layer)(x)
        h = _proj3(fw, adapter2, adapter3, layer, "fc1", mlp_in)
        h = bb.act(h)
        h = _proj3(fw, adapter2, adapter3, layer, "fc2", h)
        return x + h
    x = x * bb.deep_norm_alpha + _proj3(fw, adapter2, adapter3, layer, "out", attn_out)
    x = bb.attn_norm(layer)(x)
    residual = x
    h = _proj3(fw, adapter2, adapter3, layer, "fc1", x)
    h = bb.act(h)
    h = _proj3(fw, adapter2, adapter3, layer, "fc2", h)
    x = residual * bb.deep_norm_alpha + h
    return bb.mlp_norm(layer)(x)


def _gather_priv(h0: torch.Tensor, mask: torch.Tensor):
    """Build padded private query states from ``h0`` at ``mask`` positions."""
    B, n, d = h0.shape
    dev = h0.device
    counts = mask.to(dtype=torch.bool).sum(dim=1).tolist()
    K = int(max(counts)) if counts else 0
    if K == 0:
        return None, None, None, None
    pos = torch.zeros(B, K, dtype=torch.long, device=dev)
    valid = torch.zeros(B, K, dtype=torch.bool, device=dev)
    for b in range(B):
        idx = torch.nonzero(mask[b], as_tuple=False).squeeze(-1)
        m = idx.numel()
        pos[b, :m] = idx
        valid[b, :m] = True
    bidx = torch.arange(B, device=dev)[:, None].expand(B, K)
    x0 = h0[bidx, pos] * valid.unsqueeze(-1).to(h0.dtype)
    return pos, valid, x0, K


def _place_priv(x_priv: torch.Tensor, pos_priv, valid_priv, n: int) -> torch.Tensor:
    """Scatter padded private states ``[B, K, d]`` into ``[B, n, d]``."""
    B, _, d = x_priv.shape
    out = x_priv.new_zeros(B, n, d)
    bidx = torch.arange(B, device=x_priv.device)[:, None].expand(B, x_priv.shape[1])
    out[bidx[valid_priv], pos_priv[valid_priv]] = x_priv[valid_priv]
    return out


def phase3_forward(bb, fw, p1: CowParams, adapter2, adapter3,
                   h0: torch.Tensor, hist_weight: torch.Tensor,
                   phase2_mask: torch.Tensor,
                   fork3_mask: torch.Tensor | None = None,
                   return_all: bool = False):
    """Batched phase-3 forward.

    ``hist_weight`` is a ``[B, n]`` history/gate weight (hard 0/1 forward,
    optional straight-through gradient for H2/H3).  ``phase2_mask`` marks the
    phase-2 fork positions (eligible); ``fork3_mask`` is a diagnostic-only
    phase-3 fork mask (never used for the F3=0 training arms).

    Returns the phase-3 logits ``[B, C_3]``, or ``(z1, z2, z3)`` when
    ``return_all`` is True (phase-1 and phase-2 logits are unaffected by the
    phase-3 parameters).
    """
    B, n, d = h0.shape
    dev = h0.device
    p2m = phase2_mask.to(device=dev, dtype=torch.bool)
    assert p2m.shape == (B, n), f"phase2_mask must be [{B},{n}]"
    w = hist_weight.to(device=dev, dtype=h0.dtype)
    assert w.shape == (B, n), f"hist_weight must be [{B},{n}]"
    f3m = fork3_mask.to(device=dev, dtype=torch.bool) if fork3_mask is not None else None

    # padded private phase-2 producer states (at eligible positions)
    pos2, valid2, x_priv2, K2 = _gather_priv(h0, p2m)
    pos3, valid3, x_priv3, K3 = (_gather_priv(h0, f3m) if f3m is not None
                                 else (None, None, None, 0))

    r1 = p1.registers[0].to(device=dev, dtype=h0.dtype)
    r2 = adapter2.register.to(device=dev, dtype=h0.dtype)
    r3 = adapter3.register.to(device=dev, dtype=h0.dtype)
    x_base = torch.cat([h0, r1.reshape(1, 1, d).expand(B, 1, d)], dim=1)
    base_pos = torch.cat([torch.arange(n, device=dev),
                          torch.tensor([-1], device=dev)])
    x_reg2 = r2.reshape(1, 1, d).expand(B, 1, d).contiguous()
    x_reg3 = r3.reshape(1, 1, d).expand(B, 1, d).contiguous()
    neg1 = torch.full((B, 1), -1, dtype=torch.long, device=dev)

    for layer in range(bb.num_layers):
        # Phase-1/2 states are frozen constants for phase-3 training; run them
        # without building a graph so only adapter3/selector receive gradients.
        with torch.no_grad():
            x_base, k_base, v_base = _base_layer(bb, fw, layer, x_base, base_pos)

            # ---- phase-2 states (register + private at eligible positions)
            if bb.pre_norm:
                reg2_in = bb.attn_norm(layer)(x_reg2)
            else:
                reg2_in = x_reg2
            q_reg2 = _proj2(fw, adapter2, layer, "q", reg2_in)
            k_reg2 = _proj2(fw, adapter2, layer, "k", reg2_in)
            v_reg2 = _proj2(fw, adapter2, layer, "v", reg2_in)
            if K2 > 0:
                priv2_in = bb.attn_norm(layer)(x_priv2) if bb.pre_norm else x_priv2
                q_priv2 = _proj2(fw, adapter2, layer, "q", priv2_in)
                k_priv2 = _proj2(fw, adapter2, layer, "k", priv2_in)
                v_priv2 = _proj2(fw, adapter2, layer, "v", priv2_in)
                bidx2 = torch.arange(B, device=dev)[:, None].expand(B, K2)
                idx2 = pos2.clamp(0, n - 1)
                k_keys2 = k_base.clone()
                v_keys2 = v_base.clone()
                k_keys2[bidx2[valid2], idx2[valid2]] = k_priv2[valid2].to(k_keys2.dtype)
                v_keys2[bidx2[valid2], idx2[valid2]] = v_priv2[valid2].to(v_keys2.dtype)
                k_all2 = torch.cat([k_keys2, k_reg2], dim=1)
                v_all2 = torch.cat([v_keys2, v_reg2], dim=1)
                k_pos2 = torch.cat([base_pos[:n].unsqueeze(0).expand(B, n), neg1], dim=1)
                q_all2 = torch.cat([q_reg2, q_priv2], dim=1)
                q_pos2 = torch.cat([neg1, pos2], dim=1)
            else:
                k_all2 = torch.cat([k_base, k_reg2], dim=1)
                v_all2 = torch.cat([v_base, v_reg2], dim=1)
                k_pos2 = torch.cat([base_pos[:n].unsqueeze(0).expand(B, n), neg1], dim=1)
                q_all2 = q_reg2
                q_pos2 = neg1
            attn2 = _attn_core(bb, layer, q_all2, k_all2, v_all2, q_pos2, k_pos2)
            x_reg2 = _phase2_layer_update(bb, fw, adapter2, layer, x_reg2, attn2[:, :1, :])
            if K2 > 0:
                x_priv2 = _phase2_layer_update(bb, fw, adapter2, layer, x_priv2,
                                               attn2[:, 1:, :])

        # ---- phase-3 keys: base replaced by phase-2 at selected eligible
        #      positions (straight-through weight), then fork3 overrides.
        if K2 > 0:
            k_hist = _place_priv(k_priv2, pos2, valid2, n)
            v_hist = _place_priv(v_priv2, pos2, valid2, n)
        else:
            k_hist = torch.zeros_like(k_base)
            v_hist = torch.zeros_like(v_base)
        w_key = w.to(dtype=k_base.dtype)
        k_sel = k_base + w_key.unsqueeze(-1) * (k_hist - k_base)
        v_sel = v_base + w_key.unsqueeze(-1) * (v_hist - v_base)

        if bb.pre_norm:
            reg3_in = bb.attn_norm(layer)(x_reg3)
        else:
            reg3_in = x_reg3
        q_reg3 = _proj3(fw, adapter2, adapter3, layer, "q", reg3_in)
        k_reg3 = _proj3(fw, adapter2, adapter3, layer, "k", reg3_in)
        v_reg3 = _proj3(fw, adapter2, adapter3, layer, "v", reg3_in)
        if K3 > 0:
            priv3_in = bb.attn_norm(layer)(x_priv3) if bb.pre_norm else x_priv3
            q_priv3 = _proj3(fw, adapter2, adapter3, layer, "q", priv3_in)
            k_priv3 = _proj3(fw, adapter2, adapter3, layer, "k", priv3_in)
            v_priv3 = _proj3(fw, adapter2, adapter3, layer, "v", priv3_in)
            bidx3 = torch.arange(B, device=dev)[:, None].expand(B, K3)
            idx3 = pos3.clamp(0, n - 1)
            k_sel = k_sel.clone()
            v_sel = v_sel.clone()
            k_sel[bidx3[valid3], idx3[valid3]] = k_priv3[valid3].to(k_sel.dtype)
            v_sel[bidx3[valid3], idx3[valid3]] = v_priv3[valid3].to(v_sel.dtype)
            k_all3 = torch.cat([k_sel, k_reg3], dim=1)
            v_all3 = torch.cat([v_sel, v_reg3], dim=1)
            k_pos3 = torch.cat([base_pos[:n].unsqueeze(0).expand(B, n), neg1], dim=1)
            q_all3 = torch.cat([q_reg3, q_priv3], dim=1)
            q_pos3 = torch.cat([neg1, pos3], dim=1)
        else:
            k_all3 = torch.cat([k_sel, k_reg3], dim=1)
            v_all3 = torch.cat([v_sel, v_reg3], dim=1)
            k_pos3 = torch.cat([base_pos[:n].unsqueeze(0).expand(B, n), neg1], dim=1)
            q_all3 = q_reg3
            q_pos3 = neg1
        attn3 = _attn_core(bb, layer, q_all3, k_all3, v_all3, q_pos3, k_pos3)
        x_reg3 = _phase3_layer_update(bb, fw, adapter2, adapter3, layer,
                                      x_reg3, attn3[:, :1, :])
        if K3 > 0:
            x_priv3 = _phase3_layer_update(bb, fw, adapter2, adapter3, layer,
                                           x_priv3, attn3[:, 1:, :])

    fn = bb.final_norm()

    def _feat(s: torch.Tensor):
        return fn(s) if fn is not None else s

    head3 = adapter3.head
    z3 = head3(_feat(x_reg3[:, 0, :]).to(head3.fc1_weight.dtype))
    if not return_all:
        return z3
    head1 = p1.heads[0]
    head2 = adapter2.head
    z1 = head1(_feat(x_base[:, -1, :]).to(head1.fc1_weight.dtype))
    z2 = head2(_feat(x_reg2[:, 0, :]).to(head2.fc1_weight.dtype))
    return z1, z2, z3


def batch_loss(bb, fw, p1, adapter2, adapter3, h0, labels, hist_weight,
               phase2_mask, fork3_mask=None):
    logits = phase3_forward(bb, fw, p1, adapter2, adapter3, h0, hist_weight,
                            phase2_mask, fork3_mask=fork3_mask)
    return F.binary_cross_entropy_with_logits(logits.float(), labels.float())


# --------------------------------------------- packed P=3 helper / retention


def build_p3_cow_params(p1: CowParams, adapter2, adapter3) -> CowParams:
    """Cumulative P=3 ``CowParams`` (shared adapter convention v2.4 §R)."""
    loras = {}
    for key in PROJ_KEYS:
        A1, B1 = p1.loras[key][0]
        if getattr(adapter2, "use_lora", False):
            A2, B2 = adapter2.lora_A[key], adapter2.lora_B[key]
        else:
            A2 = torch.zeros(p1.rank, A1.shape[1], device=A1.device, dtype=A1.dtype)
            B2 = torch.zeros(B1.shape[0], p1.rank, device=B1.device, dtype=B1.dtype)
        if getattr(adapter3, "use_lora", False):
            A3, B3 = adapter3.lora_A[key], adapter3.lora_B[key]
        else:
            A3 = torch.zeros(p1.rank, A1.shape[1], device=A1.device, dtype=A1.dtype)
            B3 = torch.zeros(B1.shape[0], p1.rank, device=B1.device, dtype=B1.dtype)
        loras[key] = [(A1, B1), (A2, B2), (A3, B3)]
    regs = [p1.registers[0],
            adapter2.register.to(p1.registers[0].dtype),
            adapter3.register.to(p1.registers[0].dtype)]
    heads = nn.ModuleList([p1.heads[0], adapter2.head, adapter3.head])
    return CowParams(3, p1.rank, p1.dim, p1.ffn_dim, adapter3.num_classes,
                     "cumulative", loras, regs, heads)


def packed_phase3_forward(bb, p1: CowParams, adapter2, adapter3,
                          h0: torch.Tensor, V: torch.Tensor,
                          reads: torch.Tensor, head_phase: int | None = None):
    """Packed/versioned P=3 pass; returns list ``[z1, z2, z3]``."""
    params3 = build_p3_cow_params(p1, adapter2, adapter3)
    B = h0.shape[0]
    per_phase = [[], [], []]
    for b in range(B):
        outs = packed_forward(bb, params3, None, V[b:b + 1], h0=h0[b:b + 1],
                              reads=reads[b:b + 1], head_mode="register")
        for s in range(3):
            per_phase[s].append(outs[s])
    zs = [torch.cat(x, dim=0) for x in per_phase]
    if head_phase is not None:
        return zs[int(head_phase) - 1]
    return zs


def packed_prefix_forward(bb, p1: CowParams, adapter2, h0: torch.Tensor,
                          phase2_mask: torch.Tensor):
    """Intact phase-1 and phase-2 logits through the packed path (P=1, P=2)."""
    from cow.arms.phase2_model import build_p2_cow_params
    B, n, _ = h0.shape
    z1s, z2s = [], []
    params2 = build_p2_cow_params(p1, adapter2)
    V1 = torch.zeros(1, n, 1, dtype=torch.bool, device=h0.device)
    V1[:, :, 0] = True
    for b in range(B):
        V2 = torch.zeros(1, n, 2, dtype=torch.bool, device=h0.device)
        V2[:, :, 0] = True
        V2[:, :, 1] = phase2_mask[b].to(h0.device).bool()
        o1 = packed_forward(bb, p1, None, V1, h0=h0[b:b + 1],
                            head_mode="register")
        z1s.append(o1[0])
        r2 = torch.ones(1, 2, n, dtype=torch.long, device=h0.device)
        r2[:, 1, :] = torch.where(phase2_mask[b].to(h0.device).bool(),
                                  torch.full((n,), 2, dtype=torch.long, device=h0.device),
                                  torch.ones(n, dtype=torch.long, device=h0.device))
        o2 = packed_forward(bb, params2, None, V2, h0=h0[b:b + 1],
                            reads=r2, head_mode="register")
        z2s.append(o2[1])
    return torch.cat(z1s, dim=0), torch.cat(z2s, dim=0)


# ------------------------------------------------------- exposure statistics


def exposure_summary(eligible: np.ndarray, history: np.ndarray,
                     labels: np.ndarray | None = None,
                     V: np.ndarray | None = None,
                     fork3: np.ndarray | None = None,
                     n_transition: int = 3,
                     low_exposure_threshold: float = 0.05) -> dict:
    """Exposure report per input and transition.

    ``eligible`` and ``history`` are ``[N, n]`` bool arrays on a common input
    set.  ``V`` optionally gives the ``[N, n, 3]`` version map; ``fork3`` an
    optional current-phase fork mask.  All fractions are reported both pooled
    over positions and averaged per input where meaningful.
    """
    el = np.asarray(eligible, dtype=bool)
    hi = np.asarray(history, dtype=bool) & el
    N, n = el.shape
    tot_pos = N * n
    eligible_pos = int(el.sum())
    history_pos = int(hi.sum())
    el_per_input = el.sum(axis=1)
    hi_per_input = hi.sum(axis=1)
    n_nz = max(1, int((el_per_input > 0).sum()))
    frac_hist_among_eligible = (float(history_pos / eligible_pos)
                                if eligible_pos else 0.0)
    frac_hist_all = float(history_pos / max(1, tot_pos))
    frac_inputs_any_hist = float((hi_per_input > 0).mean()) if N else 0.0
    # multiple distinct earlier historical alternatives at a position
    if V is not None:
        Vv = np.asarray(V, dtype=bool)
        earlier = Vv[:, :, :max(0, int(n_transition) - 1)].sum(axis=2)
        multi = earlier >= 2
    else:
        # P=3 with base everywhere and the intermediate version live at
        # eligible positions: eligible positions have base + phase-2 (2).
        multi = el
    multi_pos = int(multi.sum())
    # old fork positions overwritten by current forks
    if fork3 is not None:
        f3 = np.asarray(fork3, dtype=bool)
        n_old = int(el.sum())
        overwritten_frac = (float((f3 & el).sum() / n_old) if n_old else 0.0)
    else:
        overwritten_frac = 0.0

    def _group(mask_rows):
        m = np.asarray(mask_rows, dtype=bool)
        gN = int(m.sum())
        if gN == 0:
            return {"n_inputs": 0, "eligible_fraction": None,
                    "history_fraction_among_eligible": None,
                    "history_fraction_all_positions": None,
                    "fraction_inputs_with_any_history": None}
        g_el = el[m]
        g_hi = hi[m]
        ge = int(g_el.sum())
        gh = int(g_hi.sum())
        return {
            "n_inputs": gN,
            "eligible_fraction": float(ge / max(1, gN * n)),
            "history_fraction_among_eligible": (float(gh / ge) if ge else 0.0),
            "history_fraction_all_positions": float(gh / max(1, gN * n)),
            "fraction_inputs_with_any_history": float((g_hi.sum(axis=1) > 0).mean()),
        }

    out = {
        "n_inputs": int(N),
        "n_positions_per_input": int(n),
        "n_positions": int(tot_pos),
        "eligible_positions_total": int(eligible_pos),
        "eligible_positions_mean_per_input": float(el_per_input.mean()) if N else 0.0,
        "eligible_fraction_pooled": (float(eligible_pos / max(1, tot_pos))
                                     if tot_pos else 0.0),
        "eligible_fraction_mean_per_input": float(el.mean()) if N else 0.0,
        "fraction_with_intermediate_version": (float(eligible_pos / max(1, tot_pos))
                                               if tot_pos else 0.0),
        "history_positions_total": int(history_pos),
        "fraction_actually_reading_intermediate_among_eligible": frac_hist_among_eligible,
        "fraction_actually_reading_intermediate_all_positions": frac_hist_all,
        "fraction_inputs_with_any_history_read": frac_inputs_any_hist,
        "fraction_with_multiple_distinct_historical_alternatives": (
            float(multi_pos / max(1, tot_pos))),
        "fraction_old_fork_positions_overwritten_by_current_forks": overwritten_frac,
        "low_exposure_threshold": float(low_exposure_threshold),
        "low_exposure_convention": (
            "original 5% convention: low-exposure flag when realised historical "
            "reads are < 5% of all positions"),
        "low_exposure_transition": bool(frac_hist_all < float(low_exposure_threshold)),
        "fraction_inputs_below_5pct_exposure": (
            float((hi_per_input / np.maximum(1, n) < float(low_exposure_threshold)).mean())
            if N else 0.0),
        "low_exposure_inputs_fraction": (
            float(((hi_per_input > 0).mean() < float(low_exposure_threshold)))
            if N else 0.0),
    }
    if labels is not None:
        lab = np.asarray(labels, dtype=np.float32)
        per_class = {}
        for c in range(lab.shape[1]):
            row = lab[:, c] > 0.5
            if not row.any():
                per_class[str(c)] = {"n_inputs": 0, "positive_inputs": 0}
                continue
            g = _group(row)
            g["positive_inputs"] = int(row.sum())
            per_class[str(c)] = g
        out["per_class_exposure"] = per_class
        # composition type from current-phase label count
        counts = (lab > 0.5).sum(axis=1)
        comp = {
            "zero_class": _group(counts == 0),
            "single_class": _group(counts == 1),
            "multi_class": _group(counts >= 2),
        }
        out["exposure_by_composition_type"] = {
            k: v for k, v in comp.items() if v["n_inputs"] > 0}
    return out


# ------------------------------------------------- negative-transfer helper


def negative_transfer_analysis(bb, fw, p1, adapter2, adapter3, h0: torch.Tensor,
                               labels: torch.Tensor,
                               phase2_mask: torch.Tensor,
                               reference_weight: torch.Tensor | None = None,
                               tol: float = 1e-4) -> dict:
    """Matched-assignment negative-transfer diagnostic on eligible positions.

    For one batch, each eligible position is flipped between base and history
    while all other positions keep the reference assignment (given by
    ``reference_weight`` or H1 latest).  Loss differences classify history as
    better/base better/approx equal, and a single-position phase-3 fresh fork
    quantifies whether history eliminates or increases the need for a fork.
    Diagnostic only; never used for training or selection.
    """
    B, n = phase2_mask.shape
    dev = h0.device
    if reference_weight is None:
        ref = phase2_mask.to(dev, torch.bool).to(torch.float32)
    else:
        ref = reference_weight.to(dev, torch.bool).to(torch.float32)
    ref = ref * phase2_mask.to(dev, torch.bool).to(torch.float32)
    counts = {"history_better": 0, "base_better": 0, "approx_equal": 0,
              "history_eliminates_fresh_fork_need": 0,
              "history_increases_fresh_fork_need": 0,
              "history_reduces_fresh_fork_need_partial": 0,
              "eligible_positions_tested": 0}
    deltas, need_base_vals, need_hist_vals = [], [], []
    hist_edges = [-1e6, -0.1, -0.01, -0.001, -1e-4, 0.0, 1e-4, 0.001,
                  0.01, 0.1, 1e6]

    def _loss(hw, h0x, labx, p2x, f3=None):
        logits = phase3_forward(bb, fw, p1, adapter2, adapter3, h0x, hw,
                                p2x, fork3_mask=f3)
        return F.binary_cross_entropy_with_logits(
            logits.float(), labx.float(), reduction="none").mean(dim=1)

    with torch.no_grad():
        for b in range(B):
            elig = torch.nonzero(phase2_mask[b], as_tuple=False).squeeze(-1)
            k = int(elig.numel())
            if k == 0:
                continue
            h0_exp = h0[b:b + 1].expand(k, -1, -1).contiguous()
            lab_exp = labels[b:b + 1].expand(k, -1).contiguous()
            p2_exp = phase2_mask[b:b + 1].expand(k, -1).contiguous()
            ref_exp = ref[b:b + 1].expand(k, -1).contiguous()
            masks_hist = ref_exp.clone()
            masks_hist[torch.arange(k, device=dev), elig] = 1.0
            masks_base = ref_exp.clone()
            masks_base[torch.arange(k, device=dev), elig] = 0.0
            f3 = torch.zeros(k, n, dtype=torch.bool, device=dev)
            f3[torch.arange(k, device=dev), elig] = True
            loss_h = _loss(masks_hist, h0_exp, lab_exp, p2_exp)
            loss_b = _loss(masks_base, h0_exp, lab_exp, p2_exp)
            fork_loss = _loss(masks_hist, h0_exp, lab_exp, p2_exp, f3=f3)
            fork_loss_b = _loss(masks_base, h0_exp, lab_exp, p2_exp, f3=f3)
            for j in range(k):
                d = float((loss_h[j] - loss_b[j]).item())
                deltas.append(d)
                if d < -tol:
                    counts["history_better"] += 1
                elif d > tol:
                    counts["base_better"] += 1
                else:
                    counts["approx_equal"] += 1
                # positive need = fork improves loss at this position
                nb = float((loss_b[j] - fork_loss_b[j]).item())
                nh = float((loss_h[j] - fork_loss[j]).item())
                need_base_vals.append(nb)
                need_hist_vals.append(nh)
                if nb > tol and nh <= tol:
                    counts["history_eliminates_fresh_fork_need"] += 1
                elif nh > nb + tol:
                    counts["history_increases_fresh_fork_need"] += 1
                elif nb > tol and tol < nh < nb:
                    counts["history_reduces_fresh_fork_need_partial"] += 1
                counts["eligible_positions_tested"] += 1
    out = dict(counts)
    if deltas:
        counts_hist, _ = np.histogram(np.asarray(deltas, dtype=np.float64),
                                      bins=np.asarray(hist_edges, dtype=np.float64))
        q = np.percentile(np.asarray(deltas, dtype=np.float64),
                          [0, 5, 25, 50, 75, 95, 100]).tolist()
        hist_obj = {
            "edges": [float(x) for x in hist_edges],
            "counts": [int(x) for x in counts_hist],
            "quantity": "per-position BCE(new-class logits) history_minus_base "
                        "with all other routes fixed at the matched reference",
            "n": int(len(deltas)),
        }
        delta_stats = {
            "mean": float(np.mean(deltas)),
            "std": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
            "quantiles_q0_q5_q25_q50_q75_q95_q100": [float(x) for x in q],
        }
    else:
        hist_obj = {"edges": [float(x) for x in hist_edges],
                    "counts": [0] * (len(hist_edges) - 1),
                    "quantity": "per-position BCE(new-class logits) "
                                "history_minus_base with all other routes fixed",
                    "n": 0}
        delta_stats = {"mean": None, "std": None,
                       "quantiles_q0_q5_q25_q50_q75_q95_q100": None}
    out.update({
        "mean_loss_delta_history_minus_base": (float(np.mean(deltas)) if deltas else None),
        "loss_delta_stats": delta_stats,
        "loss_delta_histogram": hist_obj,
        "mean_fork_need_base": (float(np.mean(need_base_vals)) if need_base_vals else None),
        "mean_fork_need_history": (float(np.mean(need_hist_vals)) if need_hist_vals else None),
        "tol": float(tol),
        "note": ("matched assignments: each eligible position is flipped "
                 "base<->history individually with all other positions fixed "
                 "at the matched reference assignment; diagnostic only, never "
                 "used for training/selection"),
    })
    return out
