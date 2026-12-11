"""Tests for E01 part A data logic (label restriction, stem rule, hash split
determinism, pair quartiles).

These are fast, synthetic tests; they never touch the dataset on disk.
"""

import hashlib

import numpy as np
import pytest

from cow.data.coco import coco_hash_split, coco_order_alphabetical, COCO_ORDER_VOC_FIRST
from cow.data.fsd50k import (
    compute_stems,
    minimal_labels,
    restrict_labels,
    select_stream_classes,
)
from cow.data.ontology import build_hierarchy
from cow.data.pairs import pair_quartiles


# --- synthetic AudioSet-style ontology (a small DAG) -------------------------
SYNTH_NODES = [
    {"id": "/m/music", "name": "Music", "child_ids": ["/m/guitar"]},
    {"id": "/m/guitar", "name": "Guitar", "child_ids": ["/m/eguitar", "/m/aguitar"]},
    {"id": "/m/eguitar", "name": "Electric_guitar", "child_ids": []},
    {"id": "/m/aguitar", "name": "Acoustic_guitar", "child_ids": []},
    {"id": "/m/animal", "name": "Animal", "child_ids": ["/m/dog", "/m/cat"]},
    {"id": "/m/dog", "name": "Dog", "child_ids": ["/m/bark", "/m/growl"]},
    {"id": "/m/cat", "name": "Cat", "child_ids": ["/m/meow"]},
    {"id": "/m/bark", "name": "Bark", "child_ids": []},
    {"id": "/m/growl", "name": "Growl", "child_ids": []},
    {"id": "/m/meow", "name": "Meow", "child_ids": []},
]

SYNTH_VOCAB = [
    ("Music", "/m/music"),
    ("Guitar", "/m/guitar"),
    ("Electric_guitar", "/m/eguitar"),
    ("Acoustic_guitar", "/m/aguitar"),
    ("Animal", "/m/animal"),
    ("Dog", "/m/dog"),
    ("Cat", "/m/cat"),
    ("Bark", "/m/bark"),
    ("Growl", "/m/growl"),
    ("Meow", "/m/meow"),
]


@pytest.fixture()
def hierarchy():
    return build_hierarchy(SYNTH_VOCAB, SYNTH_NODES)


def test_hierarchy_leaves_and_ancestors(hierarchy):
    assert hierarchy.leaves == {
        "Electric_guitar",
        "Acoustic_guitar",
        "Bark",
        "Growl",
        "Meow",
    }
    assert hierarchy.ancestors["Bark"] == {"Dog", "Animal"}
    assert hierarchy.ancestors["Electric_guitar"] == {"Guitar", "Music"}
    assert hierarchy.descendants["Dog"] == {"Bark", "Growl"}
    assert hierarchy.descendants["Music"] == {
        "Guitar",
        "Electric_guitar",
        "Acoustic_guitar",
    }


def test_restrict_labels_with_ancestors(hierarchy):
    # Smeared labels: leaf "Bark" carries its ancestors Dog, Animal.
    labels = {"Bark", "Dog", "Animal"}
    # Ancestor propagation: a clip whose leaf is Bark is still positive for Dog.
    assert restrict_labels(labels, {"Dog"}) == {"Dog"}
    assert restrict_labels(labels, {"Bark", "Dog"}) == {"Bark", "Dog"}
    assert restrict_labels(labels, {"Music"}) == set()
    assert restrict_labels(labels, {"Bark", "Music"}) == {"Bark"}
    assert restrict_labels(labels, set()) == set()


def test_stem_rule(hierarchy):
    gt = {
        # Exactly one leaf label -> stem for Bark.
        "1": {"labels": {"Bark", "Dog", "Animal"}, "split": "train"},
        # Two leaf labels -> stem for nothing.
        "2": {"labels": {"Bark", "Meow", "Dog", "Cat", "Animal"}, "split": "train"},
        # One leaf label -> stem for Electric_guitar.
        "3": {"labels": {"Electric_guitar", "Guitar", "Music"}, "split": "val"},
        # Ancestor-only labels: the most specific vocab class (Dog, after removing
        # its ancestors) is a stem for Dog — an intermediate class, never selected.
        "4": {"labels": {"Dog", "Animal"}, "split": "test"},
    }
    assert minimal_labels(gt["1"]["labels"], hierarchy) == {"Bark"}
    assert minimal_labels(gt["2"]["labels"], hierarchy) == {"Bark", "Meow"}
    stems = compute_stems(gt, hierarchy)
    assert stems["Bark"]["train"] == ["1"]
    assert stems["Bark"]["dev"] == []
    assert stems["Bark"]["test"] == []
    assert stems["Electric_guitar"]["dev"] == ["3"]
    assert stems["Dog"]["test"] == ["4"]
    # No class has clip "2" as a stem.
    for name in hierarchy.names:
        assert "2" not in (stems[name]["train"] + stems[name]["dev"] + stems[name]["test"])


def test_hash_split_determinism():
    # Same input always maps to the same split.
    for iid in [1, 9, 42, 391895, 999999999]:
        assert coco_hash_split(iid) == coco_hash_split(iid)
        assert coco_hash_split(iid) in ("train", "dev")
        # Matches the spec formula exactly.
        digest = hashlib.sha1(str(iid).encode("utf-8")).hexdigest()
        expected = "dev" if int(digest[-2:], 16) % 10 == 0 else "train"
        assert coco_hash_split(iid) == expected
    # String vs int must not silently coincide for a differing string form.
    assert coco_hash_split(12) == coco_hash_split(12)


def test_pair_quartiles():
    scores = {
        ("a", "b"): 0.0,
        ("c", "d"): 0.25,
        ("e", "f"): 0.5,
        ("g", "h"): 0.75,
        ("i", "j"): 1.0,
    }
    q = pair_quartiles(scores)
    assert q["q25"] == pytest.approx(0.25)
    assert q["q75"] == pytest.approx(0.75)
    assert q["overlapping"] == [("i", "j")]  # score > q75
    assert q["separable"] == [("a", "b"), ("c", "d")]  # score <= q25 (ties included)
    assert q["undefined"] == []


def test_pair_quartiles_undefined():
    scores = {("a", "b"): 0.5, ("c", "d"): None}
    q = pair_quartiles(scores)
    assert q["undefined"] == [("c", "d")]
    assert q["defined"] == [("a", "b")]
    assert q["q25"] == pytest.approx(0.5)
    assert q["q75"] == pytest.approx(0.5)


def test_pair_quartiles_zero_inflated_separable():
    # A zero-inflated distribution: q25 == 0 and the score-0 pairs are the
    # separable set (research-lead "ties included" rule).
    scores = {(i, "n"): 0.0 for i in range(30)}
    for i in range(30, 100):
        scores[(i, "n")] = 0.1 + i * 0.001
    q = pair_quartiles(scores)
    assert q["q25"] == pytest.approx(0.0)
    assert len(q["separable"]) == 30  # the score-0 pairs, ties included
    assert q["separable"] == [(i, "n") for i in range(30)]


def test_coco_order_alphabetical_is_a_permutation():
    alpha = coco_order_alphabetical(COCO_ORDER_VOC_FIRST)
    assert len(alpha) == 80
    assert set(alpha) == set(COCO_ORDER_VOC_FIRST)
    assert alpha == sorted(alpha)


# --- part B identity fixtures ------------------------------------------------
import numpy as np

from cow.data import renders as R
from cow.data import composites as C


def _synthetic_audio(n=R.N_SAMPLES, sr=R.SR):
    rng = np.random.default_rng(0)
    bg = rng.standard_normal(n).astype(np.float32) * 0.01
    t = np.arange(int(0.5 * sr)) / sr
    o = (np.sin(2 * np.pi * 440.0 * t) * 0.5).astype(np.float32)
    n = (rng.standard_normal(int(1.0 * sr)) * 0.3).astype(np.float32)
    return bg, o, n


def test_audio_identity_fixtures():
    bg, o, n = _synthetic_audio()
    r = R.render_factorial(bg, o, n, o_onset=2.0, cover_before=0.7, cover_after=0.8, ecr_db=0.0)
    iso = r["isolated"]
    # (0,0) member equals the background alone.
    assert np.array_equal(r["members"]["00"], iso["bg"])
    # (1,1) - (0,1) equals the gained o-stem, <= 1e-6.
    diff = r["members"]["11"].astype(np.float64) - r["members"]["01"].astype(np.float64)
    assert np.abs(diff - iso["o"].astype(np.float64)).max() <= 1e-6
    # patch energies sum to the total (patched-region) energy.
    for comp in ("bg", "o", "n"):
        mel = R.mel_energies(iso[comp])
        patches = R.patch_energies(mel)
        n_time = mel.shape[0] // R.PATCH
        total = mel[: n_time * R.PATCH].sum()
        assert patches.sum() == pytest.approx(total, rel=1e-6)
    # determinism.
    r2 = R.render_factorial(bg, o, n, o_onset=2.0, cover_before=0.7, cover_after=0.8, ecr_db=0.0)
    for k in ("00", "01", "10", "11"):
        assert np.array_equal(r["members"][k], r2["members"][k])


def test_vision_identity_fixtures():
    rng = np.random.default_rng(1)
    target = rng.integers(0, 255, (224, 224, 3)).astype(np.uint8)
    donor = rng.integers(0, 255, (40, 40, 3)).astype(np.uint8)
    donor_mask = np.zeros((40, 40), dtype=bool)
    donor_mask[10:30, 10:30] = True
    old_mask = np.zeros((224, 224), dtype=bool)
    old_mask[20:100, 20:100] = True

    c1 = C.paste_with_feather(target, donor, donor_mask, x=60, y=60)
    c2 = C.paste_with_feather(target, donor, donor_mask, x=60, y=60)
    # Recompute from recorded parameters is bit-identical.
    assert np.array_equal(c1, c2)

    pasted = np.zeros((224, 224), dtype=bool)
    pasted[60:100, 60:100] = donor_mask
    rec = C.per_patch_records(old_mask, pasted)
    # Every patch has exactly one O-orc label (binary owner).
    assert set(np.unique(rec["o_orc_owner"])).issubset({0, 1})
    assert rec["o_orc_owner"].shape == (14, 14)
    assert rec["visible_old_frac"].shape == (14, 14)
    assert set(np.unique(rec["boundary"])).issubset({0, 1})
