"""Process-stable random fork masks and policy action helpers.

Masks are seeded from a cryptographic hash (blake2b) of
``(seed, tag, item_key)`` -- never from Python's salted ``hash()`` -- so the
same input gets the same mask in every process and across paired controls
(B4/B6/B7 warm-up).  All functions return a boolean ``[n]`` numpy array.
"""

from __future__ import annotations

import hashlib

import numpy as np


def _seed_int(seed: int, tag: str, item_key) -> int:
    h = hashlib.blake2b(
        f"{int(seed)}|{tag}|{item_key}".encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(h, "little", signed=False)


def stable_rng(seed: int, tag: str, item_key) -> np.random.Generator:
    """Deterministic numpy Generator for one (seed, tag, item)."""
    return np.random.default_rng(np.random.SeedSequence([_seed_int(seed, tag, item_key)]))


def stable_mask(seed: int, item_key, n: int, k: int, tag: str = "fork") -> np.ndarray:
    """Uniform random mask with exactly ``min(k, n)`` True entries."""
    kk = int(min(max(int(k), 0), int(n)))
    mask = np.zeros(int(n), dtype=bool)
    if kk == 0:
        return mask
    if kk == n:
        mask[:] = True
        return mask
    rng = stable_rng(seed, tag, item_key)
    idx = rng.choice(int(n), size=kk, replace=False)
    mask[idx] = True
    return mask


def stable_budget(seed: int, item_key, budgets, epoch: int | None = None) -> int:
    """Sample a fork budget uniformly from ``budgets``."""
    tag = "budget" if epoch is None else f"budget:{int(epoch)}"
    rng = stable_rng(seed, tag, item_key)
    return int(budgets[int(rng.integers(0, len(budgets)))])


def random_action_mask(seed: int, item_key, n: int, budgets,
                       epoch: int | None = None) -> np.ndarray:
    """Warm-up / random-exploration action: sample F and F positions."""
    tag = "budget" if epoch is None else f"budget:{int(epoch)}"
    rng = stable_rng(seed, tag, item_key)
    f = int(budgets[int(rng.integers(0, len(budgets)))])
    mtag = "mask" if epoch is None else f"mask:{int(epoch)}"
    return stable_mask(seed, item_key, n, f, tag=mtag)


def eval_mask(seed: int, item_key, n: int, f: int) -> np.ndarray:
    """Fixed-budget evaluation mask (paired across B4/B6)."""
    return stable_mask(seed, item_key, n, f, tag="eval")


def policy_mask(scores: np.ndarray, budget: int) -> np.ndarray:
    """Top-``budget`` positions with positive score; ties by position index.

    Never fills the budget with non-positive predicted values (v2.3 Z1/P4).
    ``scores`` is a 1-D numpy array of length ``n``.
    """
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = scores.shape[0]
    mask = np.zeros(n, dtype=bool)
    b = int(min(max(int(budget), 0), n))
    if b == 0:
        return mask
    order = np.lexsort((np.arange(n), -scores))  # descending score, index tie
    pos = [int(i) for i in order[:b] if scores[int(i)] > 0.0]
    if pos:
        mask[pos] = True
    return mask
