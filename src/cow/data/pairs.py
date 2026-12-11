"""Fixed class-pair quartiles (overlapping / separable).

Overlapping pairs are those above the 75th percentile of all base x inc1 pair
scores; separable pairs are those below the 25th (spec A "Class pairs").
"""

from __future__ import annotations

import numpy as np


def pair_quartiles(scores: dict[tuple, float | None]) -> dict:
    """Return ``{"q25", "q75", "overlapping", "separable", "defined", "undefined"}``.

    Pairs with a ``None`` score (e.g. no image contains both classes) are excluded
    from the percentile and from the overlapping/separable lists.
    """
    defined = {k: v for k, v in scores.items() if v is not None}
    undefined = [k for k, v in scores.items() if v is None]
    vals = np.asarray(list(defined.values()), dtype=np.float64)
    q25 = float(np.percentile(vals, 25)) if vals.size else float("nan")
    q75 = float(np.percentile(vals, 75)) if vals.size else float("nan")
    overlapping = [k for k, v in defined.items() if v > q75]
    # Separable includes ties at q25 (research-lead decision 2026-12-11: "ties
    # included"), so that a zero-inflated score distribution still yields the
    # bottom-quartile pairs.
    separable = [k for k, v in defined.items() if v <= q25]
    return {
        "q25": q25,
        "q75": q75,
        "overlapping": overlapping,
        "separable": separable,
        "defined": list(defined),
        "undefined": undefined,
    }
