"""Synthetic coverage check for the multiway source bootstrap.

Data: a full old-source x new-source grid (one family per cell; group =
(o,n) is unique, matching the D0 original cluster key) plus a background
source assigned round-robin.  y = a_o + b_n + c_bg + eps with unit-variance
source effects.  The true mean is 0.  The old one-way cluster bootstrap treats
each family as independent and ignores shared old/new/background sources; the
multiway source bootstrap resamples/weights every source identity.
"""

from __future__ import annotations

import numpy as np

from .bootstrap import (
    iter_cluster_weights,
    iter_pigeonhole_weights,
    source_codes_from_lists,
)


def coverage_simulation(n_rep: int = 300, n_boot: int = 400,
                        L_old: int = 15, L_new: int = 15, L_bg: int = 8,
                        sigma_old: float = 1.0, sigma_new: float = 1.0,
                        sigma_bg: float = 1.0, sigma_eps: float = 0.5,
                        seed: int = 0, chunk: int = 100):
    rng = np.random.default_rng(seed)
    cells = [(i, j) for i in range(L_old) for j in range(L_new)]
    F = len(cells)
    source_lists = []
    for k, (i, j) in enumerate(cells):
        source_lists.append([f"o:{i}", f"n:{j}", f"bg:{k % L_bg}"])
    codes, n_levels = source_codes_from_lists(source_lists)
    group_codes = np.arange(F, dtype=np.intp)  # original key o|n = unique family
    old_cover = 0
    new_cover = 0
    old_widths = []
    new_widths = []
    for _rep in range(n_rep):
        a = rng.standard_normal(L_old) * sigma_old
        b = rng.standard_normal(L_new) * sigma_new
        c = rng.standard_normal(L_bg) * sigma_bg
        e = rng.standard_normal(F) * sigma_eps
        y = np.array([a[i] + b[j] + c[k % L_bg] + e[k]
                      for k, (i, j) in enumerate(cells)])
        true_mu = 0.0

        old_vals = np.empty(n_boot)
        new_vals = np.empty(n_boot)
        for start, W in iter_cluster_weights(group_codes, n_boot, rng,
                                             chunk=chunk):
            nb = W.shape[0]
            old_vals[start:start + nb] = (W @ y) / W.sum(axis=1)
        for start, W in iter_pigeonhole_weights(codes, n_levels, n_boot, rng,
                                                chunk=chunk):
            nb = W.shape[0]
            new_vals[start:start + nb] = (W @ y) / W.sum(axis=1)

        lo, hi = np.percentile(old_vals, [2.5, 97.5])
        old_cover += int(lo <= true_mu <= hi)
        old_widths.append(float(hi - lo))
        lo, hi = np.percentile(new_vals, [2.5, 97.5])
        new_cover += int(lo <= true_mu <= hi)
        new_widths.append(float(hi - lo))

    return {
        "n_rep": int(n_rep),
        "n_boot": int(n_boot),
        "n_families": int(F),
        "L_old": int(L_old),
        "L_new": int(L_new),
        "L_bg": int(L_bg),
        "sigma": {"old": sigma_old, "new": sigma_new, "bg": sigma_bg,
                  "eps": sigma_eps},
        "true_mean": 0.0,
        "old_cluster_coverage95": old_cover / n_rep,
        "new_multiway_coverage95": new_cover / n_rep,
        "old_mean_ci_width": float(np.mean(old_widths)),
        "new_mean_ci_width": float(np.mean(new_widths)),
        "seed": int(seed),
    }
