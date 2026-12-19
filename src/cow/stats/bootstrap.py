"""Multiway source-level bootstrap and weighted metrics.

The dependence-aware bootstrap implemented here is a multiway / pigeonhole
bootstrap (Owen, 2007) in its Bayesian-bootstrap weighting form:

* every distinct source identity (recording / image / background / donor / host)
  gets an independent positive weight (Exp(1), i.e. Dirichlet(1) weights over the
  source levels of a factor);
* an observation's weight is the product of the weights of the distinct source
  IDs it uses (one factor per source identity, so the same image ID used in two
  roles shares one weight);
* a weighted statistic is recomputed at each replicate (e.g. class-balanced
  Brier or macro AP from the weighted observations).

This captures repeated old sources, repeated new sources, repeated backgrounds
and shared non-source inputs across families/arms without requiring independent
connected components of the family-source graph.
"""

from __future__ import annotations

import numpy as np


def iter_cluster_weights(group_codes, n_boot: int, rng: np.random.Generator,
                         chunk: int = 128):
    """Yield ``(start, W)`` for the original one-way cluster bootstrap.

    ``group_codes`` are integer group indices ``0..G-1`` (one per observation).
    ``W`` is ``[nb, N]`` and row ``b`` gives each observation the
    multiplicity of its group in a resample of the ``G`` groups with
    replacement (the weights used by the old diagnostics' bootstrap).
    """
    codes = np.asarray(group_codes, dtype=np.intp)
    if codes.ndim != 1:
        raise ValueError(f"group_codes must be 1-D, got {codes.shape}")
    if codes.size and codes.min() < 0:
        raise ValueError("group_codes must be non-negative")
    G = int(codes.max()) + 1 if codes.size else 0
    assert n_boot >= 0 and chunk > 0
    for start in range(0, n_boot, chunk):
        nb = min(chunk, n_boot - start)
        if G == 0:
            yield start, np.zeros((nb, codes.size), dtype=np.float64)
            continue
        m = rng.multinomial(G, np.full(G, 1.0 / G), size=nb).astype(np.float64)
        yield start, m[:, codes]


def source_codes_from_lists(source_lists):
    """Encode one set of distinct source IDs per observation.

    ``source_lists`` is a sequence of iterables of hashable source IDs (duplicate
    IDs within one observation are collapsed: a source identity is one factor).
    Returns ``(codes, n_levels)`` where ``codes`` is ``[N, max_len]`` int with
    ``-1`` padding and values in ``0..n_levels-1``.
    """
    obs = [list(dict.fromkeys(x)) for x in source_lists]
    if not obs:
        return np.zeros((0, 0), dtype=np.intp), 0
    max_len = max(len(x) for x in obs)
    levels: dict = {}
    codes = np.full((len(obs), max_len), -1, dtype=np.intp)
    for i, lst in enumerate(obs):
        for j, src in enumerate(lst):
            if src not in levels:
                levels[src] = len(levels)
            codes[i, j] = levels[src]
    return codes, len(levels)


def iter_pigeonhole_weights(codes, n_levels: int, n_boot: int,
                            rng: np.random.Generator, chunk: int = 128,
                            weight: str = "exponential"):
    """Yield ``(start, W)`` for the multiway source bootstrap.

    ``codes`` is an int array ``[N, R]`` (``-1`` for absent slots; see
    :func:`source_codes_from_lists`).  For each source level, an independent
    factor weight is drawn per replicate; an observation's weight is the
    product over its distinct source codes present in the row.

    ``weight='exponential'`` (default) draws Exp(1) factor weights (Dirichlet(1)
    Bayesian bootstrap; strictly positive).  ``weight='multinomial'`` draws
    multinomial counts of the ``n_levels`` levels, i.e. classical resampling
    of source levels (non-negative integer multiplicities, may be all zero for
    an observation).
    """
    c = np.asarray(codes, dtype=np.intp)
    if c.ndim != 2:
        raise ValueError(f"codes must be [N, R], got {c.shape}")
    N = c.shape[0]
    if weight not in ("exponential", "multinomial"):
        raise ValueError(f"unknown weight={weight!r}")
    for start in range(0, n_boot, chunk):
        nb = min(chunk, n_boot - start)
        if weight == "exponential":
            factor = rng.exponential(1.0, size=(nb, int(n_levels)))
        else:
            factor = rng.multinomial(int(n_levels),
                                     np.full(int(n_levels), 1.0 / max(1, n_levels)),
                                     size=nb).astype(np.float64)
        W = np.ones((nb, N), dtype=np.float64)
        for j in range(c.shape[1]):
            valid = c[:, j] >= 0
            if not np.any(valid):
                continue
            idx = c[valid, j]
            W[:, valid] *= factor[:, idx]
        yield start, W


def class_balanced_brier_from_weighted(pos_sum, pos_cnt, neg_sum, neg_cnt):
    """Class-balanced Brier from weighted sufficient statistics.

    All inputs are ``[B, C]`` (positive/negative weighted Brier sums and
    counts).  Classes with both positive and negative weight are defined;
    per class 0.5 * (pos_sum/pos_cnt + neg_sum/neg_cnt); mean over defined
    classes.  Returns ``[B]``, NaN where no class is defined.  Identical to
    ``cow.diag.d0._weighted_class_balanced_brier``.
    """
    pos_sum = np.asarray(pos_sum, dtype=np.float64)
    pos_cnt = np.asarray(pos_cnt, dtype=np.float64)
    neg_sum = np.asarray(neg_sum, dtype=np.float64)
    neg_cnt = np.asarray(neg_cnt, dtype=np.float64)
    assert pos_sum.shape == pos_cnt.shape == neg_sum.shape == neg_cnt.shape
    defined = (pos_cnt > 0) & (neg_cnt > 0)
    safe_pos = np.where(defined, pos_cnt, 1.0)
    safe_neg = np.where(defined, neg_cnt, 1.0)
    per_class = 0.5 * (pos_sum / safe_pos + neg_sum / safe_neg)
    n_def = defined.sum(axis=1)
    total = np.where(defined, per_class, 0.0).sum(axis=1)
    return np.where(n_def > 0, total / np.maximum(n_def, 1), np.nan)


def weighted_class_balanced_brier(logits, labels, weights):
    """Class-balanced Brier for ``logits``/``labels`` [N,C] under ``W`` [B,N].

    The metric is recomputed inside each replicate from the weighted
    observations (not a bootstrap average of precomputed metrics).
    """
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    W = np.asarray(weights, dtype=np.float64)
    if W.ndim == 1:
        W = W[None, :]
    assert logits.shape == labels.shape and logits.ndim == 2
    assert W.ndim == 2 and W.shape[1] == logits.shape[0]
    prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -709.0, 709.0)))
    brier = (prob - labels) ** 2
    pos = (labels == 1).astype(np.float64)
    neg = (labels == 0).astype(np.float64)
    pos_sum = W @ (brier * pos)
    neg_sum = W @ (brier * neg)
    pos_cnt = W @ pos
    neg_cnt = W @ neg
    return class_balanced_brier_from_weighted(pos_sum, pos_cnt, neg_sum, neg_cnt)


def prepare_ap(scores, labels):
    """Precompute per-class descending-score order and positive masks for AP."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if scores.ndim == 1:
        scores, labels = scores[:, None], labels[:, None]
    assert scores.shape == labels.shape
    pre = []
    for c in range(scores.shape[1]):
        order = np.argsort(-scores[:, c], kind="mergesort")
        pre.append((order, labels[order, c] == 1))
    return pre


def weighted_macro_ap_from_pre(pre, weights):
    """Weighted macro AP from :func:`prepare_ap` under weights ``W`` [B,N].

    AP_c = sum_{i positive} w_i * (cum_pos_i / cum_tot_i) / sum_{i positive} w_i,
    with observations processed in descending score order (the weighted
    analogue of standard non-interpolated AP; equals ``macro_map`` for unit
    weights).  A class is defined in a replicate when its positive and total
    negative weights are both > 0.
    """
    W = np.asarray(weights, dtype=np.float64)
    if W.ndim == 1:
        W = W[None, :]
    assert W.ndim == 2
    nb = W.shape[0]
    ap_sum = np.zeros(nb, dtype=np.float64)
    n_defined = np.zeros(nb, dtype=np.float64)
    for order, y_pos in pre:
        w_order = W[:, order]
        w_pos = w_order * y_pos[None, :]
        tot = np.cumsum(w_order, axis=1)
        if not bool(np.any(y_pos)):
            continue
        tp = np.cumsum(w_pos, axis=1)
        safe_tot = np.where(tot > 0, tot, 1.0)
        prec = np.where(tot > 0, tp / safe_tot, 0.0)
        pos_w = w_pos.sum(axis=1)
        neg_w = tot[:, -1] - pos_w
        defined = (pos_w > 0) & (neg_w > 0)
        ap = np.where(defined, (w_pos * prec).sum(axis=1) /
                      np.where(pos_w > 0, pos_w, 1.0), 0.0)
        ap_sum += ap
        n_defined += defined.astype(np.float64)
    return np.where(n_defined > 0, ap_sum / np.maximum(n_defined, 1), np.nan)


def weighted_macro_ap(scores, labels, weights):
    """Weighted macro AP, recomputed inside each replicate."""
    return weighted_macro_ap_from_pre(prepare_ap(scores, labels), weights)
