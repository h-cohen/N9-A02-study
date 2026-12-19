"""Dependence-aware statistics for N9-A02 (S1 audit).

- multiway source-level bootstrap weights (pigeonhole / Bayesian-bootstrap form)
- weighted class-balanced Brier and macro AP, recomputed inside each replicate
- source/family dependence graph helpers
- manifest role-ID guard
"""

from .bootstrap import (
    class_balanced_brier_from_weighted,
    iter_cluster_weights,
    iter_pigeonhole_weights,
    prepare_ap,
    source_codes_from_lists,
    weighted_class_balanced_brier,
    weighted_macro_ap,
    weighted_macro_ap_from_pre,
)
from .coverage_sim import coverage_simulation
from .dependence import graph_components, source_reuse_stats
from .manifest_guard import invalid_role_rows, validate_manifest_csv, validate_manifest_rows

__all__ = [
    "class_balanced_brier_from_weighted",
    "iter_cluster_weights",
    "iter_pigeonhole_weights",
    "prepare_ap",
    "source_codes_from_lists",
    "weighted_class_balanced_brier",
    "weighted_macro_ap",
    "weighted_macro_ap_from_pre",
    "coverage_simulation",
    "graph_components",
    "source_reuse_stats",
    "invalid_role_rows",
    "validate_manifest_csv",
    "validate_manifest_rows",
]
