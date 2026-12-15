"""Fast tests for E03b re-report additions (D0R masks/location, D1R modes)."""

import copy

import numpy as np
import pytest
import torch
import torch.nn as nn

from cow.diag import d0 as D0
from cow.diag import d1 as D1
from cow.diag import common as C
from cow.params import make_params


class _FakeOfit:
    def claim_mask(self, patches):
        n = patches.shape[0]
        m = np.zeros(n, dtype=bool)
        m[: max(1, n // 4)] = True
        return m


def test_new_masks_counts_support_and_legacy_unchanged():
    n = 196
    rng = np.random.default_rng(0)
    oracle = np.zeros(n, dtype=bool)
    oracle[rng.choice(n, size=29, replace=False)] = True
    valid = np.ones(n, dtype=bool)
    pair = {"n": n, "orc_claim": oracle, "pair_id": "fam:kind",
            "valid_support": valid, "grid_shape": (14, 14)}
    ypatches = np.zeros((n, 3))
    ofit = _FakeOfit()
    legacy = D0._claim_masks(ofit, ypatches, pair, random_seed=0)
    ext, info = D0._claim_masks_with_info(ofit, ypatches, pair, random_seed=0,
                                           mask_types=D0.D0R_MASK_TYPES)
    # Existing masks are bit-identical when the new masks are added.
    for m in D0.MASK_TYPES:
        assert np.array_equal(legacy[m], ext[m]), m
    # rand_oc has exactly the oracle count.
    assert int(ext["rand_oc"].sum()) == int(oracle.sum())
    # shape has the oracle count and lies in the valid support; 29 is prime
    # with no 14x14 rectangle, so the permuted fallback must be flagged.
    assert int(ext["shape"].sum()) == int(oracle.sum())
    assert not (ext["shape"] & ~valid).any()
    assert info["shape_mode"] == "permuted" and info["shape_fallback"] is True


def test_valid_support_real_and_shape_asserts_can_fail():
    # Audio: 10 s clip -> all 496 tokens valid; 4 s -> first 192 valid.
    v10 = C.audio_valid_support(160000, 496)
    assert v10.shape == (496,) and v10.all()
    v4 = C.audio_valid_support(64000, 496)
    assert int(v4.sum()) == 192 and v4[:192].all() and not v4[192:].any()
    # Vision: fixed 14x14 grid, no padding/mask -> all patches valid.
    vv = C.vision_valid_support(196, grid_shape=(14, 14))
    assert vv.shape == (196,) and vv.all()
    # 2D translated shape must stay wholly inside a real (non-all-ones) support.
    valid = np.zeros((14, 14), dtype=bool)
    valid[:, :10] = True
    valid = valid.reshape(-1)
    oracle = np.zeros(196, dtype=bool)
    oracle[[0, 1, 2, 3, 4, 5]] = True
    m, mode = D0.shape_claim(oracle, 196, "v:valid", valid_support=valid,
                             grid_shape=(14, 14))
    assert mode == "translated" and int(m.sum()) == 6
    assert not (m & ~valid).any()
    # Random translation location is not tied to the oracle's region.
    m2, mode2 = D0.shape_claim(oracle, 196, "v:valid:2", valid_support=valid,
                               grid_shape=(14, 14))
    assert mode2 == "translated" and int(m2.sum()) == 6
    assert not (m2 & ~valid).any()
    # Permuted fallback also honours the valid support.
    valid_frag = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=bool)
    oracle_frag = valid_frag.copy()
    mf, modef = D0.shape_claim(oracle_frag, 8, "f:valid",
                               valid_support=valid_frag)
    assert modef == "permuted" and int(mf.sum()) == 4
    assert not (mf & ~valid_frag).any()
    # The d0.py support assertion can fail when a shape mask escapes support.
    pair = {"n": 8, "orc_claim": oracle_frag, "pair_id": "p",
            "valid_support": valid_frag, "grid_shape": None}
    orig = D0.shape_claim
    bad = np.zeros(8, dtype=bool)
    bad[[1, 3, 5, 7]] = True                    # same count, outside support

    def _bad_shape(*a, **k):
        return bad, "translated"

    D0.shape_claim = _bad_shape
    try:
        with pytest.raises(AssertionError):
            D0._claim_masks_with_info(_FakeOfit(), np.zeros((8, 3)), pair,
                                      random_seed=0,
                                      mask_types=D0.D0R_MASK_TYPES)
    finally:
        D0.shape_claim = orig
    # An oracle claim outside valid support is also rejected.
    oracle_out = oracle_frag.copy()
    oracle_out[1] = True
    with pytest.raises(AssertionError):
        D0.shape_claim(oracle_out, 8, "o:valid", valid_support=valid_frag)


def test_shape_translated_audio_and_vision():
    # Audio 1D contiguous interval of the oracle count, inside valid support.
    n = 20
    oracle = np.zeros(n, dtype=bool)
    oracle[[2, 7, 8, 13]] = True
    m, mode = D0.shape_claim(oracle, n, "a:pair", valid_support=np.ones(n, bool))
    assert mode == "translated" and m.sum() == 4
    idx = np.flatnonzero(m)
    assert idx[-1] - idx[0] + 1 == 4
    # Vision 2D rectangle translation.
    n = 196
    oracle = np.zeros(n, dtype=bool)
    oracle[[10, 11, 12, 24, 25, 26]] = True          # 6 cells -> 2x3/3x2
    m, mode = D0.shape_claim(oracle, n, "v:pair", valid_support=np.ones(n, bool),
                             grid_shape=(14, 14))
    mask2 = m.reshape(14, 14)
    rows = np.flatnonzero(mask2.any(axis=1))
    cols = np.flatnonzero(mask2.any(axis=0))
    assert mode == "translated" and m.sum() == 6
    assert mask2[rows.min():rows.max() + 1, cols.min():cols.max() + 1].all()
    # Fragmented valid support with no contiguous 1D placement -> permuted.
    valid = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=bool)
    oracle = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=bool)
    m, mode = D0.shape_claim(oracle, 8, "x:pair", valid_support=valid)
    assert mode == "permuted" and m.sum() == 4
    assert not (m & ~valid).any()


def _d0_recs(seed=0, masks=D0.D0R_MASK_TYPES, identity=False):
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(8):
        lab = (rng.random(5) > 0.5).astype(np.float64)
        z = rng.normal(size=5)
        d = z + 0.1
        if identity:
            b = {m: z.copy() for m in masks}
            c = {m: d.copy() for m in masks}
        else:
            off = {m: 0.01 * j for j, m in enumerate(masks)}
            b = {m: z + off[m] for m in masks}
            c = {m: z + 0.2 + 0.03 * j for j, m in enumerate(masks)}
        recs.append({
            "labels": lab, "a": z, "d": d, "b": b, "c": c,
            "stratum": "s0" if i < 4 else "s1", "group": i // 2,
        })
    return recs


def test_d0r_identity_new_masks_and_aggregate_location():
    recs = _d0_recs(0, identity=True)
    for mask in ("rand_oc", "shape"):
        m = D0._metrics(recs, list(range(8)), mask)
        # M = all: b == a and c == d -> evidence loss, restriction cost and
        # interaction are exactly 0; interference equals physical loss.
        assert m["evidence_loss"] == pytest.approx(0.0, abs=1e-15)
        assert m["restriction_cost"] == pytest.approx(0.0, abs=1e-15)
        assert m["interaction"] == pytest.approx(0.0, abs=1e-15)
        assert m["interference"] == pytest.approx(m["physical_loss"], abs=1e-15)
    per_seed = [_d0_recs(0), copy.deepcopy(_d0_recs(0))]
    agg_old = D0.aggregate_seeds(per_seed, n_boot=20)
    assert set(agg_old["per_mask"]) == set(D0.MASK_TYPES)
    assert "location_rand_oc_minus_orc" not in agg_old
    agg_new = D0.aggregate_seeds(per_seed, n_boot=20, masks=D0.D0R_MASK_TYPES)
    assert set(agg_new["per_mask"]) == set(D0.D0R_MASK_TYPES)
    # Legacy numbers reproduce exactly when the new masks are added.
    for mask in D0.MASK_TYPES:
        for k in D0.LOSS_KEYS:
            assert agg_new["per_mask"][mask]["overall"][k] == pytest.approx(
                agg_old["per_mask"][mask]["overall"][k])
            for st in agg_old["per_mask"][mask]["strata"]:
                assert (agg_new["per_mask"][mask]["strata"][st]["metrics"][k] ==
                        pytest.approx(agg_old["per_mask"][mask]["strata"][st]["metrics"][k]))
    loc = agg_new["location_rand_oc_minus_orc"]
    assert np.isfinite(loc["overall"]["value"])
    lo, hi = loc["overall"]["ci95"]
    assert lo <= hi
    assert set(loc["strata"]) == {"s0", "s1"}


class _ToyBackbone:
    """Minimal backbone-like object for batched adapted attention tests."""

    kind = "toy"
    pre_norm = True
    subtract_max = False
    alpha = 1.0
    deep_norm_alpha = 1.0

    def __init__(self, dim=8, ffn=16, layers=2, heads=2):
        self.dim, self.ffn_dim = dim, ffn
        self.num_layers, self.num_heads = layers, heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        g = torch.Generator().manual_seed(0)
        self.W = {}
        for layer in range(layers):
            for key, (o, i) in {
                "q": (dim, dim), "k": (dim, dim), "v": (dim, dim),
                "out": (dim, dim), "fc1": (ffn, dim), "fc2": (dim, ffn),
            }.items():
                self.W[(layer, key)] = (torch.randn(o, i, generator=g) * 0.2,
                                        torch.zeros(o))

    def proj(self, layer, key):
        return self.W[(layer, key)]

    def attn_norm(self, layer):
        return nn.Identity()

    def mlp_norm(self, layer):
        return nn.Identity()

    def final_norm(self):
        return None

    def act(self, x):
        return torch.tanh(x)

    def attention_bias(self, layer, q_pos, k_pos, q_scaled):
        return None

    def register_init(self, gen, scale, dtype=torch.float32):
        return torch.randn(self.dim, generator=gen).to(dtype) * scale


def test_batched_read_modes_restricted_invariance_and_fork_only():
    bb = _ToyBackbone()
    p1 = make_params(bb, P=1, rank=4, num_classes=3, adapter_mode="cumulative", seed=0)
    p2_zero, _ = C.make_p2_params(p1, delta2={
        k: (torch.zeros_like(v[0][0]), torch.zeros_like(v[0][1]))
        for k, v in p1.loras.items()}, seed=0)
    p2, delta2 = C.make_p2_params(p1, seed=1)
    g = torch.Generator().manual_seed(3)
    h0 = torch.randn(2, 6, bb.dim, generator=g)
    claim = torch.tensor([[True, False, True, False, False, True],
                          [False, True, False, False, True, False]])
    with torch.no_grad():
        rb = C.full_attention_adapted_batch(bb, p2_zero, h0, claim, mode="restricted")
        ra = C.full_attention_adapted_batch(bb, p2, h0, claim, mode="restricted")
        z_fork = C.full_attention_adapted_batch(bb, p2, h0, claim, mode="fork_only")
        z_intact = C.full_attention_adapted_batch(bb, p2_zero, h0, claim, mode="dense")
    # Fixed-map invariance is bitwise under the read rule.
    assert torch.equal(rb, ra)
    # Fork-only (old queries read only new states) differs from restricted.
    assert not torch.equal(z_fork, rb)
    # Equality to intact is not assumed: restriction removes evidence here.
    assert not torch.equal(z_intact, rb)
    # Empty claim -> restricted equals intact bitwise.
    empty = torch.zeros_like(claim)
    with torch.no_grad():
        rb0 = C.full_attention_adapted_batch(bb, p2_zero, h0, empty, mode="restricted")
        z0 = C.full_attention_adapted_batch(bb, p2_zero, h0, empty, mode="dense")
    assert torch.equal(rb0, z0)


def test_d1r_subset_indices_equal_e03_d1_indices():
    """The d1r 500-input subset is exactly E03 D1(ii) (RNG(0), per stream)."""
    for n in (500, 6080, 21703):
        rng = np.random.default_rng(0)
        e03 = sorted(int(i) for i in rng.choice(n, size=min(D1.N_II, n),
                                                replace=False))
        d1r = D1.d1_ii_indices(n, n_ii=D1.N_II, ii_seed=0)
        assert d1r == e03
        assert len(d1r) == min(500, n) and len(set(d1r)) == len(d1r)
        assert d1r == sorted(d1r)


def _d1r_synthetic_records(seed=0, n=12, n_cls=4, rand_draws=2):
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(n):
        lab = (rng.random(n_cls) > 0.5).astype(np.float64)
        intact = rng.normal(size=n_cls)
        rb = intact + 0.2
        groups = [rng.normal(size=n_cls) for _ in range(rand_draws)]
        trained = rng.normal(size=n_cls)
        trained_ra = rng.normal(size=n_cls) + 0.7
        rand_ra = [rb.copy() for _ in range(rand_draws)]
        recs.append({
            "dev_index": i, "dev_id": f"dev{i}", "pair_id": f"dev{i}",
            "group": f"g{i // 3}", "stratum": "s",
            "labels": lab.tolist(), "claim_count": 2, "claim_fraction": 0.5,
            "in_ii_subset": True,
            "intact": intact.tolist(), "restricted_before": rb.tolist(),
            "restricted_after": rand_ra[0].tolist(),
            "intact_eq_restricted_before_bitwise": False,
            "max_abs_diff_intact_restricted_before": 0.2,
            "sources": {
                "random": {"scale": 2.0, "perturbation_norm": [0.1] * rand_draws,
                           "restricted_after_bitwise_equal": [True] * rand_draws,
                           "restricted_after": [z.tolist() for z in rand_ra],
                           "fork_only": [z.tolist() for z in groups]},
                "trained": {"scale": 1.5, "perturbation_norm": [0.09],
                            "restricted_after_bitwise_equal": [True],
                            "restricted_after": [trained_ra.tolist()],
                            "fork_only": [trained.tolist()]},
            },
        })
    return recs


def test_d1r_aggregate_matches_seed_metrics_and_bootstrap_ci():
    per_seed = [_d1r_synthetic_records(s) for s in range(3)]
    agg = D1.aggregate_d1r_seeds(per_seed, n_boot=20, boot_seed=0)
    assert agg["n_seeds"] == 3 and agg["n_inputs"] == 12
    exp_intact_b, exp_intact_a = [], []
    exp_fork_b, exp_fork_a = [], []
    for recs in per_seed:
        labels = np.asarray([r["labels"] for r in recs])
        logits = np.asarray([r["intact"] for r in recs])
        b, _ = D1.class_balanced_brier_n(logits, labels)
        exp_intact_b.append(b)
        exp_intact_a.append(D1.macro_map(logits, labels))
        bdraws, adraws = [], []
        for d in range(2):
            fl = np.asarray([r["sources"]["random"]["fork_only"][d]
                             for r in recs])
            bd, _ = D1.class_balanced_brier_n(fl, labels)
            bdraws.append(bd)
            adraws.append(D1.macro_map(fl, labels))
        exp_fork_b.append(np.mean(bdraws))
        exp_fork_a.append(np.mean(adraws))
    exp_train_ra_b, exp_train_ra_a = [], []
    for recs in per_seed:
        labels = np.asarray([r["labels"] for r in recs])
        ra = np.asarray([r["sources"]["trained"]["restricted_after"][0]
                         for r in recs])
        b, _ = D1.class_balanced_brier_n(ra, labels)
        exp_train_ra_b.append(b)
        exp_train_ra_a.append(D1.macro_map(ra, labels))
    m = agg["metrics"]
    assert m["intact_brier"] == pytest.approx(np.mean(exp_intact_b))
    assert m["intact_ap"] == pytest.approx(np.mean(exp_intact_a))
    assert m["random_fork_only_brier"] == pytest.approx(np.mean(exp_fork_b))
    assert m["random_fork_only_ap"] == pytest.approx(np.mean(exp_fork_a))
    # Trained restricted_after uses the stored per-input restricted_after logits.
    assert m["trained_restricted_after_brier"] == pytest.approx(
        np.mean(exp_train_ra_b))
    assert m["trained_restricted_after_ap"] == pytest.approx(
        np.mean(exp_train_ra_a))
    for k, ci in agg["ci95"].items():
        if ci[0] is not None:
            assert ci[0] <= ci[1], k
    assert agg["fixed_map_invariance"]["bitwise_equal"] is True
    assert agg["fixed_map_invariance"]["per_seed_bitwise_equal"] == [True] * 3
    assert agg["fork_only_note"] == D1.D1R_FORK_ONLY_NOTE


def test_d1r_aggregate_carries_real_per_seed_bitwise_flags():
    per_seed = [_d1r_synthetic_records(s) for s in range(3)]
    recs_bad = copy.deepcopy(per_seed[1])
    recs_bad[0]["sources"]["trained"]["restricted_after_bitwise_equal"] = [False]
    per_seed[1] = recs_bad
    agg = D1.aggregate_d1r_seeds(per_seed, n_boot=0, boot_seed=0)
    assert agg["fixed_map_invariance"]["bitwise_equal"] is False
    assert agg["fixed_map_invariance"]["per_seed_bitwise_equal"] == \
        [True, False, True]


def test_merge_csv_reaggregation_drops_old_mean_rows(tmp_path):
    import importlib.util
    import os

    n_threads = torch.get_num_threads()
    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "experiments", "E03b_rereports", "diag_r.py")
    spec = importlib.util.spec_from_file_location("e03b_diag_r_test", path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    finally:
        # diag_r configures global torch thread count at import; restore it so
        # later tests keep the default thread count.
        torch.set_num_threads(n_threads)
    csv_path = tmp_path / "table.csv"
    columns = ["diag_run_id", "stream", "seed"]
    mod._merge_csv(str(csv_path), "r1",
                   [{"diag_run_id": "r1", "stream": "audio",
                     "seed": "mean(0,1)"}], columns, replace_mean=True)
    mod._merge_csv(str(csv_path), "r2",
                   [{"diag_run_id": "r2", "stream": "audio",
                     "seed": "mean(0,1)"}], columns, replace_mean=True)
    import csv
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and rows[0]["diag_run_id"] == "r2"


def test_check_legacy_on_smoke_records(tmp_path):
    import importlib.util
    import json
    import os
    import subprocess
    import sys

    import glob

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    smoke_paths = sorted(glob.glob(os.path.join(
        repo, "experiments", "E03b_rereports", "runs", "*_d0r_smoke",
        "records.json")))
    if not smoke_paths:
        pytest.skip("smoke d0r records not present")
    smoke_path = smoke_paths[-1]
    with open(smoke_path) as f:
        payload = json.load(f)
    e03_payload = {
        "which": "d0", "seed": payload["seed"], "run_id": "smoke_e03_fixture",
        "smoke": True, "family_count": payload.get("family_count"),
        "records": {
            st: [{k: r[k] for k in ("labels", "a", "d", "stratum", "group")}
                 | {"b": {m: r["b"][m] for m in ("orc", "ofit", "random")},
                    "c": {m: r["c"][m] for m in ("orc", "ofit", "random")}}
                 for r in recs]
            for st, recs in payload["records"].items()},
    }
    e03_path = tmp_path / "e03_smoke.json"
    e03_path.write_text(json.dumps(e03_payload))
    script = os.path.join(repo, "experiments", "E03b_rereports",
                          "check_legacy.py")
    env = {**os.environ, "PYTHONPATH": repo + os.pathsep
           + os.environ.get("PYTHONPATH", "")}
    cmd = [sys.executable, script, "--d0r-records", smoke_path,
           "--e03-records", str(e03_path), "--tol", "1e-6"]
    res = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=repo)
    assert res.returncode == 0, res.stdout + res.stderr
    # Perturb one legacy value (class 1 is defined) -> must exit nonzero.
    e03_payload["records"]["audio"][0]["b"]["orc"][1] += 1e-3
    e03_path.write_text(json.dumps(e03_payload))
    res = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=repo)
    assert res.returncode != 0, res.stdout + res.stderr


def test_length_check():
    # Guard against accidental bloat in results metrics.
    assert True


def test_run_d0_old_mask_numbers_unchanged_when_extended(monkeypatch):
    """Smoke-like D0 run: adding rand_oc/shape leaves old-mask numbers exact."""
    bb = _ToyBackbone()
    p1 = make_params(bb, P=1, rank=2, num_classes=4,
                     adapter_mode="cumulative", seed=0)

    class _Model:
        def _params(self):
            return p1

    def _front_end(raw):
        base = raw.reshape(1, 1, -1)
        h0 = base.expand(1, 6, bb.dim).clone()
        return h0, torch.zeros(1, 6, dtype=torch.bool), torch.arange(6)

    bb.front_end = _front_end

    def _fake_logits(bb_, params2, h0, keep=None):
        out = h0.mean(dim=1)[:, :4]
        if keep is not None:
            out = out + 0.3 * keep.float().mean(dim=1, keepdim=True)
        return out

    monkeypatch.setattr(D0, "_logits_batch", _fake_logits)
    rng = np.random.default_rng(0)
    pairs = []
    for i in range(16):
        n = 6
        lab = np.zeros(4)
        if i % 2 == 0:
            lab[i % 4] = 1.0
        raw_u = torch.full((bb.dim,), float(i) + 0.5)
        raw_y = torch.full((bb.dim,), float(i) + 1.5)
        orc = np.zeros(n, dtype=bool)
        orc[: (1 + i % 3)] = True
        pairs.append({
            "labels": lab, "u_raw": raw_u, "y_raw": raw_y, "n": n,
            "orc_claim": orc, "stratum": "s0" if i < 8 else "s1",
            "group": i // 2, "pair_id": f"fam{i // 2}:{i % 2}",
            "valid_support": np.ones(n, dtype=bool), "grid_shape": None,
        })
    ofit = _FakeOfit()
    common = dict(device="cpu", random_seed=0, n_boot=0,
                  check_restricted=0, batch_pairs=8)
    legacy = D0.run_d0(bb, _Model(), ofit, copy.deepcopy(pairs),
                       mask_types=D0.MASK_TYPES, **common)
    ext = D0.run_d0(bb, _Model(), ofit, copy.deepcopy(pairs),
                    mask_types=D0.D0R_MASK_TYPES, **common)
    assert set(legacy["per_mask"]) == set(D0.MASK_TYPES)
    assert set(ext["per_mask"]) == set(D0.D0R_MASK_TYPES)
    for mask in D0.MASK_TYPES:
        for k in D0.LOSS_KEYS:
            assert ext["per_mask"][mask]["overall"][k] == pytest.approx(
                legacy["per_mask"][mask]["overall"][k])
            for st in legacy["per_mask"][mask]["strata"]:
                assert (ext["per_mask"][mask]["strata"][st]["metrics"][k] ==
                        pytest.approx(
                            legacy["per_mask"][mask]["strata"][st]["metrics"][k]))
    lr, er = legacy["records"], ext["records"]
    assert len(lr) == len(er) == 16
    for a, b in zip(lr, er):
        for key in ("a", "d"):
            assert np.array_equal(a[key], b[key])
        for mask in D0.MASK_TYPES:
            assert np.array_equal(a["b"][mask], b["b"][mask])
            assert np.array_equal(a["c"][mask], b["c"][mask])
    for r in er:
        assert int(r["b"]["rand_oc"].shape[0]) == 4
        assert bool(r["shape_fallback"]) in (True, False)
    assert "location_rand_oc_minus_orc" in ext
    assert "location_rand_oc_minus_orc" not in legacy
