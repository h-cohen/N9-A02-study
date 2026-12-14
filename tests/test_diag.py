"""Tests for E03 diagnostics (D0 identity, D1 read-rule exactness, O-fit GMM)."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TIMM_FUSED_ATTN", "0")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

from cow.backbones import wrap_backbone  # noqa: E402
from cow.loaders import load_beats, load_vit  # noqa: E402
from cow.maps import init_version_map  # noqa: E402
from cow.params import make_params  # noqa: E402
from cow.versioned import versioned_forward  # noqa: E402
from cow.refs import ref_full_pass  # noqa: E402
from cow import fixtures  # noqa: E402
from cow.train.model import Phase1CowModel  # noqa: E402
from cow.diag.ofit import DiagonalGMM, OfitModel  # noqa: E402
from cow.diag import common as C  # noqa: E402
from cow.diag.common import make_p2_params, make_version_map, full_attention_adapted  # noqa: E402
from cow.diag import d0 as D0  # noqa: E402
from cow.diag import d1 as D1  # noqa: E402


@pytest.fixture(scope="session", params=["beats", "vit"])
def bb(request):
    torch.manual_seed(0)
    np.random.seed(0)
    if request.param == "beats":
        model, _, _ = load_beats("cpu")
    else:
        model, _ = load_vit("cpu")
    return wrap_backbone(model)


@pytest.fixture(scope="session")
def raw(bb):
    return fixtures.make_input(bb, 0, short=True)


# ---------------------------------------------------------------- pure tests


def test_diagonal_gmm_fit_and_score():
    """O-fit uses sklearn's diagonal GaussianMixture(K=16, random_state=0)."""
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(0.0, 0.1, (500, 8)),
                        rng.normal(5.0, 0.1, (500, 8))], axis=0)
    gmm = DiagonalGMM(K=4, seed=0).fit(X)
    assert gmm.model.covariance_type == "diag"
    assert gmm.model.random_state == 0
    ld = gmm.log_density(X)
    assert ld.shape == (1000,)
    assert np.all(np.isfinite(ld))
    assert gmm.means.shape == (4, 8)
    # a point near the second cluster scores higher than one in the gap
    s = gmm.log_density(np.array([[5.0] * 8, [2.5] * 8]))
    assert s[0] > s[1]


def test_ofit_claim_mask():
    rng = np.random.default_rng(0)
    pos = DiagonalGMM(K=2, seed=0).fit(rng.normal(1.0, 0.1, (300, 4)))
    neg = DiagonalGMM(K=2, seed=0).fit(rng.normal(-1.0, 0.1, (300, 4)))
    m = OfitModel(pos, neg)
    s = m.score(rng.normal(1.0, 0.1, (50, 4)))
    assert s.shape == (50,)
    assert (m.claim_mask(rng.normal(1.0, 0.1, (50, 4)))).mean() > 0.5


def test_make_version_map_all_true_is_all_reuse():
    V = make_version_map(8, np.ones(8, dtype=bool))
    assert torch.equal(V, init_version_map(1, 8, 2))
    m = np.ones(8, dtype=bool)
    m[3] = False
    V = make_version_map(8, m)
    assert not V[0, 3, 0] and V[0, 3, 1]       # claimed -> version 2
    assert V[0, 0, 0] and not V[0, 0, 1]        # visible -> version 1


# -------------------------------------------------------------- backbone tests


def test_d0_identity_restricted_equals_full(bb, raw):
    """M = all patches: the P=2 all-reuse versioned pass matches the independent
    full phase-1 model (ref_full_pass p=1) to the F2 tolerance.

    (The bitwise D0 identity ``b == a`` / ``c == d`` is between two versioned
    passes at the same packed length N, so it is exact; the P=1 vs P=2 logits
    here differ only by ~1e-7 from GEMM non-associativity at different N.)"""
    raw0, n = raw
    p1 = make_params(bb, P=1, rank=16, num_classes=4, adapter_mode="cumulative", seed=0)
    p2, _ = make_p2_params(p1, seed=0)
    V_all = init_version_map(1, n, 2)
    with torch.no_grad():
        z_restricted = versioned_forward(bb, p2, raw0, V_all, head_mode="register")[0]
        z_full = ref_full_pass(bb, p1, raw0, 1, head_mode="register")
    assert torch.allclose(z_restricted, z_full, atol=1e-5, rtol=1e-5)


def test_d1_read_rule_exact(bb, raw):
    """CoW read rule: randomizing Delta_2 leaves phase-1 logits bitwise unchanged."""
    raw0, n = raw
    p1 = make_params(bb, P=1, rank=16, num_classes=4, adapter_mode="cumulative", seed=0)
    V = init_version_map(1, n, 2)
    claim = torch.arange(n) % 2 == 0
    V[0, claim, 0] = False
    V[0, claim, 1] = True
    p2a, _ = make_p2_params(p1, seed=0)
    p2b, _ = make_p2_params(p1, seed=7)
    with torch.no_grad():
        za = versioned_forward(bb, p2a, raw0, V, head_mode="register")[0]
        zb = versioned_forward(bb, p2b, raw0, V, head_mode="register")[0]
    assert torch.equal(za, zb)


def test_full_attention_zero_delta_equals_full(bb, raw):
    """Full attention with a zero phase-2 LoRA equals the full phase-1 model."""
    raw0, n = raw
    p1 = make_params(bb, P=1, rank=16, num_classes=4, adapter_mode="cumulative", seed=0)
    delta0 = {k: (torch.zeros_like(v[0][0]), torch.zeros_like(v[0][1]))
              for k, v in p1.loras.items()}
    p2z, _ = make_p2_params(p1, delta2=delta0, seed=0)
    claim = torch.arange(n) % 2 == 0
    with torch.no_grad():
        z_adapted = full_attention_adapted(bb, p2z, raw0, claim)
        z_full = ref_full_pass(bb, p1, raw0, 1, head_mode="register")
    assert torch.equal(z_adapted, z_full)


def test_full_attention_leaks(bb, raw):
    """A nonzero phase-2 LoRA on claimed patches changes phase-1 logits under full
    attention (the leak that D1 (i) quantifies)."""
    raw0, n = raw
    p1 = make_params(bb, P=1, rank=16, num_classes=4, adapter_mode="cumulative", seed=0)
    delta0 = {k: (torch.zeros_like(v[0][0]), torch.zeros_like(v[0][1]))
              for k, v in p1.loras.items()}
    p2z, _ = make_p2_params(p1, delta2=delta0, seed=0)
    # a large, deterministic phase-2 delta
    big = {k: (v[0][0].clone(), v[0][1].clone()) for k, v in make_p2_params(p1, seed=0)[1].items()}
    p2b, _ = make_p2_params(p1, delta2=big, seed=0)
    claim = torch.arange(n) % 2 == 0
    with torch.no_grad():
        z0 = full_attention_adapted(bb, p2z, raw0, claim)
        z1 = full_attention_adapted(bb, p2b, raw0, claim)
    assert not torch.equal(z0, z1)


# ---------------------------------------------------------- D0 / D1 end-to-end

class _ClaimOfit:
    """Stand-in O-fit: claims the first quarter of the patches."""

    def claim_mask(self, patches):
        n = patches.shape[0]
        m = np.zeros(n, dtype=bool)
        m[: max(1, n // 4)] = True
        return m


def test_d0_metrics_zero_effect_and_bootstrap():
    """D0 bookkeeping: with M = all (b == a, c == d) every effect is exactly 0."""
    rng = np.random.default_rng(0)
    recs = []
    for i in range(12):
        lab = (rng.random(6) > 0.5).astype(np.float64)
        z = rng.normal(size=6)
        recs.append({
            "labels": lab, "a": z, "d": z.copy(),
            "b": {"orc": z.copy(), "ofit": z.copy(), "random": z.copy()},
            "c": {"orc": z.copy(), "ofit": z.copy(), "random": z.copy()},
            "stratum": "s0" if i < 6 else "s1", "group": i // 2,
        })
    m = D0._metrics(recs, list(range(12)), "orc")
    for k in ("evidence_loss", "interference", "restriction_cost",
              "interaction", "physical_loss"):
        assert m[k] == 0.0
    ci, n_valid = D0._bootstrap(recs, list(range(12)), "orc", n_boot=20, seed=0)
    assert set(ci) == set(D0.LOSS_KEYS) == set(n_valid)
    for lo, hi in ci.values():
        assert lo <= hi


def test_random_claim_differs_per_pair():
    """The third D0 mask must be a genuine per-pair random control (item a)."""
    masks = [D0.random_claim(7, 40, f"fam{i}:old") for i in range(12)]
    for m in masks:
        assert m.sum() == 7
    rows = {tuple(np.nonzero(m)[0]) for m in masks}
    assert len(rows) > 1, "random mask is identical across pairs"
    # same pair id -> reproducible
    assert np.array_equal(D0.random_claim(7, 40, "fam3:old"), masks[3])


def test_random_claim_is_stable_across_processes():
    """The mask seed must not depend on PYTHONHASHSEED (review R2 item 1)."""
    import json
    import os
    import subprocess
    import sys

    code = (
        "import numpy as np, json;"
        "from cow.diag.d0 import random_claim;"
        "out = [np.nonzero(random_claim(7, 40, pid))[0].tolist()"
        " for pid in ('fam0:old', 'fam1:absent', 'fam2:occ1')];"
        "print(json.dumps(out))"
    )
    outs = []
    repo = str(__import__("pathlib").Path(__file__).resolve().parents[1])
    for hashseed in ("0", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": hashseed,
               "PYTHONPATH": repo + os.pathsep + os.environ.get("PYTHONPATH", "")}
        res = subprocess.run([sys.executable, "-c", code], capture_output=True,
                             text=True, env=env, cwd=repo, check=True)
        outs.append(res.stdout.strip().splitlines()[-1])
    assert outs[0] == outs[1], (outs[0], outs[1])
    parsed = json.loads(outs[0])
    assert len({tuple(r) for r in parsed}) == 3      # per-pair masks differ


def test_masked_plain_forward_matches_ref_restricted(bb, raw):
    """D0 restriction (masked plain forward) == the E02 restricted reference."""
    from cow.refs import ref_restricted
    from cow.train.model import plain_forward

    raw0, n = raw
    p1 = make_params(bb, P=1, rank=8, num_classes=4, adapter_mode="cumulative", seed=0)
    rng = np.random.default_rng(0)
    keep = rng.random(n) > 0.5
    V = make_version_map(n, keep)
    with torch.no_grad():
        got = plain_forward(bb, p1, raw0, keep=torch.as_tensor(keep)[None])
        ref = ref_restricted(bb, p1, raw0, V, 1, head_mode="register")
    diff = float((got - ref).abs().max())
    assert diff <= 1e-5, f"masked plain forward vs ref_restricted: {diff:.3e}"


def test_adapted_batch_matches_per_input(bb, raw):
    """Batched D1 (i) equals the per-input full-attention path."""
    raw0, n = raw
    p1 = make_params(bb, P=1, rank=8, num_classes=4, adapter_mode="cumulative", seed=0)
    p2, _ = make_p2_params(p1, seed=0)
    rng = np.random.default_rng(1)
    with torch.no_grad():
        h0 = torch.cat([bb.front_end(raw0)[0]] * 3, dim=0)
    claim = torch.as_tensor(rng.random((3, n)) > 0.4)
    with torch.no_grad():
        batch = C.full_attention_adapted_batch(bb, p2, h0, claim)
        single = torch.cat([p2.heads[0](C.full_attention_states(
            bb, p2, claim[i], h0[i:i + 1])[n].unsqueeze(0)) for i in range(3)], 0)
    assert float((batch - single).abs().max()) <= 1e-5


def test_undefined_pool_returns_nan():
    """An undefined class pool returns NaN (never a silent 0.0)."""
    from cow.train.metrics import class_balanced_brier, class_balanced_brier_n

    scores = np.array([[0.1, 0.2], [0.3, 0.4]])
    labels = np.zeros((2, 2))            # no positives -> undefined
    assert np.isnan(class_balanced_brier(scores, labels))
    val, n_def = class_balanced_brier_n(scores, labels)
    assert np.isnan(val) and n_def == 0
    # one defined class out of two
    labels2 = np.array([[1.0, 0.0], [0.0, 0.0]])
    val2, n_def2 = class_balanced_brier_n(scores, labels2)
    assert n_def2 == 1 and np.isfinite(val2)


def test_d1_calibration_hits_target(bb, raw):
    """The calibrated phase-2 LoRA changes claimed-patch block outputs by 10%."""
    raw0, n = raw
    model = Phase1CowModel(bb, 4, rank=8, seed=0)
    h0, claim_t, claims = D1.claimed_inputs(bb, _ClaimOfit(),
                                           [{"y_raw": raw0[0], "n": n}], "cpu")
    p1 = D1.phase1_cow_params(model)
    s = D1.calibrate_scale(bb, p1, h0, claims, "cpu")
    p2_zero, _ = C.make_p2_params(p1, delta2=D1._zero_delta(p1), seed=0)
    _, delta = C.make_p2_params(p1, seed=0)
    p2d, _ = C.make_p2_params(p1, delta2=C.scale_delta2(delta, s), seed=0)
    base = C.full_attention_states(bb, p2_zero, claim_t[0], h0[:1], return_layers=True)
    adapt = C.full_attention_states(bb, p2d, claim_t[0], h0[:1], return_layers=True)
    rel = D1._rel_change(base, adapt, claim_t[0])
    assert abs(rel - D1.TARGET_REL) < 0.02, rel


def test_d0_cross_seed_aggregate():
    """``aggregate_seeds`` = mean over seeds with a family-clustered CI."""
    import copy
    rng = np.random.default_rng(1)
    recs = []
    for i in range(8):
        lab = (rng.random(5) > 0.5).astype(np.float64)
        z = rng.normal(size=5)
        recs.append({"labels": lab, "a": z, "d": z + 0.1,
                     "b": {m: z for m in D0.MASK_TYPES},
                     "c": {m: z + 0.2 for m in D0.MASK_TYPES},
                     "stratum": "s0" if i < 4 else "s1", "group": i // 2})
    per_seed = [recs, copy.deepcopy(recs)]     # identical seeds -> mean is exact
    agg = D0.aggregate_seeds(per_seed, n_boot=20)
    assert agg["n_seeds"] == 2 and agg["n_pairs"] == 8
    for mask in D0.MASK_TYPES:
        block = agg["per_mask"][mask]
        # mean over seeds of each seed's own metric (identical here)
        single = D0._metrics(per_seed[0], list(range(8)), mask)
        for k in D0.LOSS_KEYS:
            assert block["overall"][k] == pytest.approx(single[k])
            lo, hi = block["overall_ci95"][k]
            assert lo <= hi
        assert set(block["strata"]) == {"s0", "s1"}


def test_d1_cross_seed_aggregate():
    per_seed = [[{"group": i // 2, "i_mean": 0.1 * (s + 1), "i_max": 0.2,
                  "ii_mean": 0.0, "ii_max": 0.0} for i in range(4)]
                for s in range(3)]
    agg = D1.aggregate_seeds(per_seed, n_boot=20)
    assert agg["n_seeds"] == 3 and agg["n_inputs"] == 4
    assert agg["metrics"]["i_mean"] == pytest.approx(0.2)   # mean of 0.1,0.2,0.3
    assert agg["metrics"]["ii_mean"] == 0.0
    assert agg["ii_exact_zero"] is True
    assert agg["ci95"]["i_mean"][0] <= agg["ci95"]["i_mean"][1]


def test_d1_end_to_end_exact_zero(bb, raw):
    """D1 on a real phase-1 model: (ii) is bitwise 0 while (i) leaks."""
    raw0, n = raw
    model = Phase1CowModel(bb, 4, rank=8, seed=0)
    rep = D1.run_d1(bb, model, _ClaimOfit(), [{"y_raw": raw0[0], "n": n}],
                    device="cpu", n_draws=1, calibrate=True)
    assert rep["ii_exact_zero"] is True
    assert rep["ii_max"] == 0.0
    assert rep["i_max"] > 0.0
    assert np.isfinite(rep["scale"]) and rep["scale"] > 0.0
    assert rep["n_ii_inputs"] == 1
    assert rep["per_input"][0]["ii_mean"] == 0.0


# ------------------------------------------------- R3: chunking and fp64 check


def test_d1_i_chunking_preserves_values(bb, raw):
    """D1 (i) values are unchanged by chunking (max diff <= 1e-6)."""
    raw0, n = raw
    model = Phase1CowModel(bb, 4, rank=8, seed=0)
    pairs = [{"y_raw": raw0[0], "n": n, "group": 0, "pair_id": f"p{i}"}
             for i in range(8)]
    common = dict(device="cpu", n_draws=1, n_ii=2, calibrate=False)
    a = D1.run_d1(bb, model, _ClaimOfit(), pairs, chunk=8, **common)
    b = D1.run_d1(bb, model, _ClaimOfit(), pairs, chunk=2, **common)
    assert a["n_inputs"] == b["n_inputs"] == 8
    assert abs(a["i_mean"] - b["i_mean"]) <= 1e-6
    assert abs(a["i_max"] - b["i_max"]) <= 1e-6
    for ra, rb in zip(a["per_input"], b["per_input"]):
        assert abs(ra["i_mean"] - rb["i_mean"]) <= 1e-6
        assert abs(ra["i_max"] - rb["i_max"]) <= 1e-6


def test_d0_restriction_check_is_exact_in_fp64(bb, raw):
    """The masked plain forward == ref_restricted in fp64 (tol 1e-9)."""
    from cow.diag import d0 as D0
    from cow.train.model import Phase1CowModel

    raw0, n = raw
    model = Phase1CowModel(bb, 4, rank=8, seed=0)
    p1 = model._params()
    p2, _ = C.make_p2_params(p1, seed=0)
    claim = (np.arange(n) % 3 == 0)
    pairs = [{"u_raw": raw0[0], "y_raw": raw0[0], "n": n,
              "check_mask": claim, "pair_id": "test:pair"}]
    rep = D0.check_restriction(bb, p2, None, pairs, "cpu")
    assert rep["fp64_max_diff"] <= 1e-9, rep
    assert rep["fp32_max_diff"] >= rep["fp64_max_diff"]
