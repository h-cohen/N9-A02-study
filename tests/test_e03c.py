"""Fast tests for E03c snapshot-validation helpers (CPU, short inputs)."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TIMM_FUSED_ATTN", "0")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from cow.backbones import wrap_backbone  # noqa: E402
from cow.loaders import load_beats, load_vit  # noqa: E402
from cow import fixtures  # noqa: E402
from cow.params import make_params  # noqa: E402
from cow.train.model import plain_forward  # noqa: E402
from cow.diag import e03c as E  # noqa: E402
from cow.maps import rho_map  # noqa: E402


def test_fork_only_map_is_genuine_extension():
    n = 24
    for P in (1, 2, 5):
        V = E.fork_only_map(n, P, "zero", 0, seed=0)
        assert V.shape == (1, n, P) and V[0, :, 0].all()
        assert int(V.sum()) == n
    for P in (2, 5):
        for kind in ("random", "clustered"):
            for F in (1, 4, 8):
                V = E.fork_only_map(n, P, kind, F, seed=123 + F)
                assert V[0, :, 0].all(), "base version 1 must stay live"
                extra = V[0, :, 1:].sum(dim=1)
                assert int(extra.sum()) == F
                assert int((extra > 0).sum()) == F
                assert set(extra.unique().tolist()) <= {0, 1}
                if P == 2:
                    assert int(V[0, :, 1].sum()) == F
    # deterministic per seed, different per seed
    a = E.fork_only_map(n, 5, "random", 6, seed=7)
    b = E.fork_only_map(n, 5, "random", 6, seed=7)
    c = E.fork_only_map(n, 5, "random", 6, seed=8)
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_read_maps_genuine_base_and_later_choices():
    n = 20
    V = E.fork_only_map(n, 5, "random", 8, seed=3)
    base = E.build_reads_map(V, "forced_base", seed=0)
    latest = E.build_reads_map(V, "forced_latest", seed=0)
    rand = E.build_reads_map(V, "forced_random", seed=0)
    for r in (base, latest, rand):
        assert r.shape == (5, n)
        assert (r[0] == 1).all(), "phase-1 reader reads base version 1 only"
        assert (r >= 1).all() and (r <= torch.arange(1, 6)[:, None]).all()
    assert (base[1:] == 1).all()
    rho = rho_map(V)[0].transpose(0, 1)          # [P, n]
    assert torch.equal(latest, rho)
    # every random selection is an available producer <= reader
    for r_idx in range(2, 6):
        for k in range(n):
            ch = int(rand[r_idx - 1, k])
            assert bool(V[0, k, ch - 1]) and ch <= r_idx
    r2 = E.build_reads_map(V, "forced_random", seed=0)
    assert torch.equal(rand, r2)


def test_audit_d1_fork_only_is_read_removal():
    a = E.audit_d1_fork_only(n=12, P=2)
    assert a["d1_fork_only_old_query_reads_base_v1"] is False
    assert a["d1_fork_only_old_query_reads_fork_v2"] is True
    assert a["d1_fork_only_old_query_reads_register"] is True
    assert a["d1_fork_only_old_query_visible_patch_count"] == a["d1_claim_count"]
    assert a["genuine_old_query_reads_all_base_v1"] is True
    assert a["genuine_old_query_count"] == 12


def test_cell_metrics_basic():
    labels = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=float)
    A = np.array([[0.2, -0.1], [0.3, 0.4], [-0.5, 0.1], [0.0, 0.2]])
    m = E.cell_metrics(A, A.copy(), A.copy(), labels)
    assert m["max_abs_diff"] == 0.0
    assert m["ref_packed"]["max_abs_on_D"] == 0.0
    assert m["ref"]["bitwise_equal_rate"] == 1.0
    assert m["metrics_A"]["brier"] == m["metrics_D_ref"]["brier"]
    assert m["delta_ref"]["ap"] == 0.0
    D = A.copy()
    D[0, 1] += 0.5
    m2 = E.cell_metrics(A, D, A.copy(), labels)
    assert m2["ref"]["max_abs_diff"] == pytest.approx(0.5)
    assert m2["ref"]["bitwise_equal_inputs"] == 3
    assert m2["ref"]["bitwise_equal_rate"] == pytest.approx(0.75)
    assert m2["ref_packed"]["max_abs_on_D"] == pytest.approx(0.5)


@pytest.fixture(scope="module", params=["beats", "vit"])
def bb(request):
    torch.manual_seed(0)
    np.random.seed(0)
    if request.param == "beats":
        model, _, _ = load_beats("cpu")
    else:
        model, _ = load_vit("cpu")
    return wrap_backbone(model)


def test_genuine_extension_preserves_phase1_fp64_and_fp32(bb):
    """A vs D on a short synthetic input, P=5 fork-only, fp64 and fp32."""
    raw0, n = fixtures.make_input(bb, 0, short=True)
    p1 = make_params(bb, P=1, rank=8, num_classes=4,
                     adapter_mode="cumulative", seed=0)
    # fp64: pass/fail tolerance <= 1e-6 relative to A plain forward.
    model_dtype = next(bb.model.parameters()).dtype
    try:
        bb.model.double()
        raw64 = raw0.double()
        with fixtures.fp64_gelu_override(bb):
            with torch.no_grad():
                h0 = bb.front_end(raw64)[0]
            p1_64 = E.copy_params(p1, device="cpu", dtype=torch.float64)
            with torch.no_grad():
                A64 = plain_forward(bb, p1_64, None, h0=h0)
            params = E.make_later_params(
                bb, p1_64, "vision", 0, 5, "synthetic_later_params",
                1.0, 1.0, device="cpu", dtype=torch.float64)
            V = E.fork_only_map(n, 5, "random", 16, seed=11)
            reads = E.build_reads_map(V, "forced_random", seed=5)
            w = E.build_packed_weights_for(bb, params)
            with torch.no_grad(), fixtures.fp64_gelu_override(bb):
                zv = E.versioned_phase1(bb, params, h0, V)
                zp = E.packed_phase1(bb, params, h0, V, reads, weights=w)
        dr = float((zv - A64).abs().max())
        dp = float((zp - A64).abs().max())
        rp = float((zv - zp).abs().max())
        assert dr <= E.TOL_FP64_INV, dr
        assert dp <= E.TOL_FP64_INV, dp
        assert rp <= E.TOL_FP64_T1, rp
    finally:
        bb.model.to(model_dtype)

    # fp32 deployment: packed should be at/below fp32 path noise.
    # (Pure dtype self-check; no checkpoint involved.)
    bb.model.float()
    raw32 = raw0.float()
    p1_32 = E.copy_params(p1, device="cpu", dtype=torch.float32)
    with torch.no_grad():
        h0 = bb.front_end(raw32)[0]
        A32 = plain_forward(bb, p1_32, None, h0=h0).numpy()
    params32 = E.make_later_params(
        bb, p1_32, "vision", 0, 5, "synthetic_later_params",
        1.0, 1.0, device="cpu", dtype=torch.float32)
    V = E.fork_only_map(n, 5, "clustered", 8, seed=2)
    reads = E.build_reads_map(V, "forced_base", seed=1)
    w = E.build_packed_weights_for(bb, params32)
    with torch.no_grad():
        zv = E.versioned_phase1(bb, params32, h0, V).numpy()
        zp = E.packed_phase1(bb, params32, h0, V, reads, weights=w).numpy()
    assert float(np.abs(zp - A32).max()) <= 1e-5
    assert float(np.abs(zv - A32).max()) <= 1e-4
