"""B7 policy targets and fitting (v2.3 §3.1/§3.2, v2.1 Z1, v2.4 R2).

CoW-F learned allocation predicts the fork-only new-loss improvement
``n^RF_j = loss(reuse at j) - loss(fork at j)`` with a 2-layer MLP (hidden 128)
on pre-branch features (patch embedding + 3x3 neighbourhood mean).  Exact
single-patch targets are computed on a small affordable subset via the CoW
phase-2 path (``phase2_forward(..., mode="cow")``).  First-order proxies
``-g_j . (h_adapt_j - h_reuse_j)`` at layer L/2 are used elsewhere and flagged;
**the proxy uses ``full_adapt_forward`` (the B8 full private-adaptation path,
all patch states adapted), not the arm's CoW path**, while exact targets use
the CoW path.  This proxy-vs-exact mismatch is reported with the exact/proxy
correlation and its caveat in the run metrics, and is never tuned on.  No old
labels, no old data, no O-fit.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from cow.arms.phase2_model import (
    base_patch_states_mid, full_adapt_forward, phase2_forward,
    policy_features, policy_scores,
)


def proxy_targets(bb, fw, p1, adapter, h0: torch.Tensor, labels: torch.Tensor):
    """First-order fork-only proxy ``-g . (h_adapt - h_reuse)`` at layer L/2.

    Caveat: ``h_adapt`` comes from ``full_adapt_forward`` (B8 full private
    adaptation), whereas exact targets come from the CoW path; report the
    proxy-vs-exact correlation with this caveat (no tuning).
    """
    mid_layer = bb.num_layers // 2
    with torch.no_grad():
        h_reuse = base_patch_states_mid(bb, fw, p1, h0, mid_layer)
    logits, h_states = full_adapt_forward(bb, fw, p1, adapter, h0,
                                          mid_layer=mid_layer)
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits.float(), labels.float(), reduction="mean")
    if not h_states.requires_grad:
        raise RuntimeError("h_states is detached; proxy targets need adapter grads")
    g_full = torch.autograd.grad(loss, h_states, retain_graph=False)[0]
    n = h0.shape[1]
    g = g_full[:, :n, :].float()
    dh = h_states.detach()[:, :n, :].float() - h_reuse.float()
    target = -(g * dh).sum(dim=-1)                         # [B, n]
    return target.detach(), logits.detach()


def exact_targets(bb, fw, p1, adapter, h0_1: torch.Tensor,
                  label_1: torch.Tensor, positions, mode: str = "cow",
                  amp_ctx=None):
    """Exact single-patch n^RF targets for one input at selected positions.

    Uses the CoW phase-2 path (``phase2_forward(..., mode="cow")``), unlike the
    first-order proxy which uses ``full_adapt_forward``.
    ``h0_1`` is ``[1, n, d]``; ``label_1`` is ``[1, C]``; returns numpy
    ``[len(positions)]`` of ``loss(reuse) - loss(fork at j)`` with all other
    positions reused (R0).  Loss is mean BCE over the current-phase classes.
    """
    positions = [int(p) for p in positions]
    n = h0_1.shape[1]
    dev = h0_1.device
    K = len(positions)
    with torch.no_grad():
        zero_mask = torch.zeros(1, n, dtype=torch.bool, device=dev)
        if amp_ctx is not None:
            with amp_ctx:
                z0 = phase2_forward(bb, fw, p1, adapter, h0_1, mask=zero_mask,
                                    mode=mode)
        else:
            z0 = phase2_forward(bb, fw, p1, adapter, h0_1, mask=zero_mask,
                                mode=mode)
        loss_reuse = nn.functional.binary_cross_entropy_with_logits(
            z0.float(), label_1.float(), reduction="mean").item()
        if K == 0:
            return np.zeros(0, dtype=np.float32)
        h_exp = h0_1.expand(K, n, h0_1.shape[2]).contiguous()
        masks = torch.zeros(K, n, dtype=torch.bool, device=dev)
        for i, j in enumerate(positions):
            masks[i, j] = True
        if amp_ctx is not None:
            with amp_ctx:
                z = phase2_forward(bb, fw, p1, adapter, h_exp, mask=masks,
                                   mode=mode)
        else:
            z = phase2_forward(bb, fw, p1, adapter, h_exp, mask=masks, mode=mode)
        labs = label_1.float().expand(K, -1)
        losses = nn.functional.binary_cross_entropy_with_logits(
            z.float(), labs, reduction="none").mean(dim=1)
        return (loss_reuse - losses.cpu().numpy()).astype(np.float32)


def prepare_policy_features(bb, h0: torch.Tensor, grid_shape):
    with torch.no_grad():
        return policy_features(bb, h0, grid_shape).detach().float().cpu().half()


def fit_policy(adapter, feats_cpu: torch.Tensor, targets_cpu: torch.Tensor,
               epochs: int, lr: float, batch_size: int, seed: int,
               device, log=None) -> dict:
    """Fit the 2-layer policy on standardized targets with MSE (Z5 defaults)."""
    assert adapter.policy is not None
    targets = targets_cpu.float().reshape(-1)
    mean = float(targets.mean().item())
    std = float(targets.std(unbiased=False).item())
    if not np.isfinite(std) or std < 1e-8:
        std = 1.0
    adapter.policy_mean = mean
    adapter.policy_std = std
    y = ((targets - mean) / std).reshape(-1, 1)
    n = feats_cpu.shape[0]
    assert y.shape[0] == n, f"{n} feature rows vs {y.shape[0]} targets"
    opt = torch.optim.AdamW(adapter.policy.parameters(), lr=lr, weight_decay=0.0)
    adapter.policy.to(device)
    adapter.policy.train()
    rng = np.random.default_rng(int(seed))
    losses = []
    for ep in range(int(epochs)):
        order = rng.permutation(n)
        tot, nb = 0.0, 0
        for i in range(0, n, int(batch_size)):
            idx = torch.as_tensor(order[i:i + int(batch_size)], dtype=torch.long)
            xb = feats_cpu[idx].to(device=device, dtype=torch.float32)
            yb = y[idx].to(device=device, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            pred = adapter.policy(xb)
            loss = nn.functional.mse_loss(pred, yb)
            loss.backward()
            opt.step()
            tot += float(loss.detach().item())
            nb += 1
        losses.append(tot / max(1, nb))
        if log is not None:
            log(f"policy epoch {ep + 1}/{epochs} mse {losses[-1]:.5f}")
    adapter.policy.eval()
    return {"policy_target_mean": mean, "policy_target_std": std,
            "policy_train_mse_per_epoch": losses}


def decoded_policy_scores(adapter, h0: torch.Tensor, grid_shape) -> torch.Tensor:
    """Policy score in target units (standardization undone); ``[B, n]``."""
    raw = policy_scores(None, adapter, h0, grid_shape)
    mean = float(getattr(adapter, "policy_mean", 0.0))
    std = float(getattr(adapter, "policy_std", 1.0))
    return raw * std + mean
