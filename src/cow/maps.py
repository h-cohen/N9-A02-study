"""Version maps, the three actions, and the read rule (spec §1.2).

A version map ``V`` is a bool tensor ``[B, n, P]`` where ``V[b, k, s-1]`` is True
iff version ``s`` is live at position ``k`` of input ``b``.  Initially only
version 1 is live.  Phases 2..P apply one action per position (reuse / fork /
claim) in phase order.

The read rule ``rho_r(k) = max{s in V_k : s <= r}`` (or -1, invisible) is the
core of the versioned pass.
"""

from __future__ import annotations

import torch

# Action constants.
REUSE = 0
FORK = 1
CLAIM = 2


def init_version_map(batch: int, n: int, P: int, device=None) -> torch.Tensor:
    """Initial version map: only version 1 live at every position."""
    V = torch.zeros(batch, n, P, dtype=torch.bool, device=device)
    V[:, :, 0] = True
    return V


def apply_action(V: torch.Tensor, pos: torch.Tensor, phase: int, action: int) -> None:
    """Apply ``action`` (REUSE/FORK/CLAIM) of ``phase`` (1-indexed) at ``pos``.

    Operates in place on ``V`` for the positions indexed by ``pos``
    (a tensor of position indices for a single batch item).
    """
    if phase == 1:
        raise ValueError("phase 1 has no action (V already {1})")
    p = phase - 1  # 0-indexed
    if action == REUSE:
        return
    if action == FORK:
        V[pos, p] = True
    elif action == CLAIM:
        V[pos, :p] = False
        V[pos, p] = True
    else:
        raise ValueError(f"unknown action {action}")


def rho_map(V: torch.Tensor) -> torch.Tensor:
    """Read map ``rho[b, k, r-1] = max{s in V_k : s <= r}`` or -1 if invisible.

    Returns a long tensor ``[B, n, P]``.
    """
    B, n, P = V.shape
    rho = torch.full((B, n, P), -1, dtype=torch.long, device=V.device)
    for r in range(P):
        for s in range(r, -1, -1):
            mask = V[:, :, s] & (rho[:, :, r] == -1)
            rho[:, :, r] = torch.where(mask, torch.full_like(rho[:, :, r], s + 1), rho[:, :, r])
    return rho


def read_rule(V: torch.Tensor, r: int) -> torch.Tensor:
    """``rho_r(k)`` for phase ``r`` (1-indexed): ``[B, n]`` long, -1 = invisible."""
    return rho_map(V)[:, :, r - 1]


def live_versions(V: torch.Tensor) -> list[list[int]]:
    """Per-position sorted lists of live versions for a single batch item.

    ``V`` is ``[n, P]``; returns ``[[s...], ...]`` (1-indexed versions).
    """
    n, P = V.shape
    out = []
    for k in range(n):
        out.append([int(s + 1) for s in range(P) if bool(V[k, s])])
    return out
