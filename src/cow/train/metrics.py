"""Metrics for E03 phase-1 training and diagnostics.

- ``average_precision``: the standard "mean precision at each positive"
  definition (identical to sklearn's non-interpolated AP).
- ``macro_map``: mean AP over classes with >=1 positive and >=1 negative.
- ``class_balanced_brier``: per class, mean of positive-pool and negative-pool
  Brier, then mean over classes with both pools non-empty (D0 loss, §7.1 /
  spec §5.2).  All in numpy (no sklearn dependency).
"""

from __future__ import annotations

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -709.0, 709.0)))


def average_precision(y_true, y_score) -> float:
    """AP = mean of precision at each positive example (sklearn-equivalent)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.size == 0:
        return 0.0
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    y_true = y_true[order]
    tp = np.cumsum(y_true)
    fp = np.cumsum(1.0 - y_true)
    prec = tp / (tp + fp)
    return float(np.sum(prec[y_true == 1]) / n_pos)


def macro_map(scores: np.ndarray, labels: np.ndarray) -> float:
    """Macro mAP over classes; classes without both pools are skipped.

    ``scores``/``labels`` are ``[N, C]`` float arrays (labels 0/1).
    Returns ``nan`` when no class has both pools (undefined mAP).
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if labels.ndim == 1:
        scores, labels = scores[:, None], labels[:, None]
    aps = []
    for c in range(labels.shape[1]):
        y = labels[:, c]
        if (y == 1).any() and (y == 0).any():
            aps.append(average_precision(y, scores[:, c]))
    if not aps:
        return float("nan")
    return float(np.mean(aps))


def class_balanced_brier(scores: np.ndarray, labels: np.ndarray) -> float:
    """Class-balanced Brier over classes with a defined pool (>=1 pos, >=1 neg).

    Per class: 0.5 * (mean positive-pool Brier + mean negative-pool Brier);
    then mean over defined classes.  ``scores`` are logits (``[N, C]``).
    Returns ``nan`` when no class has both pools defined (undefined loss); use
    ``class_balanced_brier_n(scores, labels)[1]`` for the number of classes
    that entered the mean.
    """
    value, _ = class_balanced_brier_n(scores, labels)
    return value


def class_balanced_brier_n(scores: np.ndarray, labels: np.ndarray):
    """``(class_balanced_brier, n_defined_classes)``; NaN when undefined."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if labels.ndim == 1:
        scores, labels = scores[:, None], labels[:, None]
    assert scores.shape == labels.shape and scores.ndim == 2, (
        f"class_balanced_brier expects [N, C] scores and labels, got "
        f"{scores.shape} and {labels.shape}")
    p = sigmoid(scores)
    brier = (p - labels) ** 2
    per_class = []
    for c in range(labels.shape[1]):
        pos = labels[:, c] == 1
        neg = labels[:, c] == 0
        if pos.any() and neg.any():
            per_class.append(0.5 * (float(brier[pos, c].mean()) + float(brier[neg, c].mean())))
    if not per_class:
        return float("nan"), 0
    return float(np.mean(per_class)), len(per_class)
