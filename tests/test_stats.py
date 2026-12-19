import numpy as np

from cow.train.metrics import class_balanced_brier, macro_map
from cow.stats import (
    coverage_simulation,
    graph_components,
    invalid_role_rows,
    iter_cluster_weights,
    iter_pigeonhole_weights,
    prepare_ap,
    source_codes_from_lists,
    source_reuse_stats,
    validate_manifest_rows,
    weighted_class_balanced_brier,
    weighted_macro_ap,
    weighted_macro_ap_from_pre,
)


def test_source_codes_collapse_duplicate_ids():
    codes, n = source_codes_from_lists([["a", "b"], ["a", "a"], ["c"]])
    assert n == 3
    assert codes.shape == (3, 2)
    assert codes[0].tolist() == [0, 1]
    assert codes[1].tolist() == [0, -1]
    assert codes[2].tolist() == [2, -1]


def test_pigeonhole_weights_positive_and_dependent_on_source():
    codes, n_levels = source_codes_from_lists([["a", "b"], ["a", "c"], ["d", "e"]])
    rng = np.random.default_rng(0)
    chunks = list(iter_pigeonhole_weights(codes, n_levels, 8, rng, chunk=3))
    assert [s for s, _ in chunks] == [0, 3, 6]
    W = np.concatenate([w for _, w in chunks], axis=0)
    assert W.shape == (8, 3)
    assert np.all(W > 0)
    # observations 0 and 1 share source "a": their weights remain correlated
    ratio = W[:, 0] / W[:, 1]
    assert np.std(ratio) > 0


def test_cluster_weights_match_group_bootstrap():
    groups = np.array([0, 0, 1, 2, 2, 2])
    rng = np.random.default_rng(1)
    W = np.concatenate(
        [w for _, w in iter_cluster_weights(groups, 50, rng, chunk=10)], axis=0)
    assert W.shape == (50, 6)
    assert np.allclose(W[:, 0], W[:, 1])
    assert np.allclose(W[:, 0] + W[:, 2] + W[:, 3], 3.0)


def test_weighted_class_balanced_brier_unit_weights_and_integer_weights():
    rng = np.random.default_rng(2)
    N, C = 40, 5
    logits = rng.normal(size=(N, C))
    labels = (rng.random((N, C)) < 0.4).astype(float)
    labels[:, 0] = 1
    labels[0, 0] = 0
    ref = class_balanced_brier(logits, labels)
    got = weighted_class_balanced_brier(logits, labels, np.ones((1, N)))[0]
    assert np.isclose(got, ref, atol=1e-12)
    w = np.array([3, 1, 2, 1, 5] * (N // 5), dtype=float)
    rep_idx = np.repeat(np.arange(N), w.astype(int))
    ref_rep = class_balanced_brier(logits[rep_idx], labels[rep_idx])
    got_rep = weighted_class_balanced_brier(logits, labels, w[None, :])[0]
    assert np.isclose(got_rep, ref_rep, atol=1e-12)


def test_weighted_macro_ap_unit_weights_and_scale_invariance():
    rng = np.random.default_rng(3)
    N, C = 60, 4
    scores = rng.normal(size=(N, C))
    labels = (rng.random((N, C)) < 0.3).astype(float)
    labels[:, 0] = 0
    labels[0, 0] = 1
    labels[:, 1] = 1
    labels[0, 1] = 0
    ref = macro_map(scores, labels)
    got = weighted_macro_ap(scores, labels, np.ones((1, N)))[0]
    assert np.isclose(got, ref, atol=1e-12)
    w = rng.exponential(1.0, size=(3, N))
    ap = weighted_macro_ap(scores, labels, w)
    ap_scaled = weighted_macro_ap(scores, labels, w * 7.0)
    assert np.allclose(ap, ap_scaled, atol=1e-12)
    pre = prepare_ap(scores, labels)
    assert np.allclose(ap, weighted_macro_ap_from_pre(pre, w), atol=1e-12)
    # unit weight for a class with only positives is undefined -> excluded
    labels2 = labels.copy()
    labels2[:, 3] = 1
    got2 = weighted_macro_ap(scores, labels2, np.ones((1, N)))[0]
    ref2 = macro_map(scores, labels2)
    assert np.isclose(got2, ref2, atol=1e-12)


def test_graph_components_and_source_reuse():
    fam = [("f1", ["o1", "n1", "b1"]),
           ("f2", ["o1", "n2", "b2"]),
           ("f3", ["o2", "n2", "b2"]),
           ("f4", ["o3", "n3", "b3"])]
    g = graph_components(fam)
    assert g["n_families"] == 4
    assert g["n_sources"] == 9
    assert g["n_components"] == 2
    assert g["largest_component_families"] == 3
    assert abs(g["largest_component_family_fraction"] - 0.75) < 1e-12
    assert g["n_singleton_family_components"] == 1
    s = source_reuse_stats({
        "old": ["o1", "o1", "o2", "o3"],
        "new": ["n1", "n2", "n2", "n3"],
    })
    assert s["old"]["n_distinct"] == 3
    assert s["old"]["max_families_per_source"] == 2
    assert abs(s["new"]["mean_families_per_source"] - 4 / 3) < 1e-12


def test_manifest_guard_detects_blank_role_ids():
    audio_rows = [
        {"split": "dev", "family_id": "f1", "o_source": "1", "n_source": "2",
         "bg_source": "3"},
        {"split": "dev", "family_id": "f2", "o_source": "1", "n_source": "",
         "bg_source": "3"},
    ]
    assert validate_manifest_rows(audio_rows, "audio", split="dev")["ok"] is False
    issues = invalid_role_rows(audio_rows, "audio")
    assert len(issues) == 1 and issues[0]["missing"] == ["n_source"]
    vision_rows = [
        {"split": "test", "family_id": "v1", "kind": "occ0",
         "donor_image": "9", "target_image": "8", "absent_image": ""},
        {"split": "test", "family_id": "v1", "kind": "old_absent",
         "donor_image": "9", "target_image": "8", "absent_image": ""},
    ]
    issues = invalid_role_rows(vision_rows, "vision")
    assert len(issues) == 1 and issues[0]["kind"] == "old_absent"
    assert issues[0]["missing"] == ["absent_image"]
    good = [vision_rows[0]]
    assert validate_manifest_rows(good, "vision", split="test")["ok"] is True


def test_synthetic_coverage_simulation_multiway_vs_old():
    res = coverage_simulation(n_rep=250, n_boot=300, seed=0)
    assert res["old_cluster_coverage95"] < 0.70
    assert 0.90 <= res["new_multiway_coverage95"] <= 0.995
    assert res["new_mean_ci_width"] > 2.0 * res["old_mean_ci_width"]
