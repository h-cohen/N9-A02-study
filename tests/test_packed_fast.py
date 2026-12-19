"""Correctness tests for the G1b optimised packed paths.

``src/cow/packed_fast.py`` provides:

* the specialised zero-fork path (``packed_fast_forward``) — the optimised
  register-only exact baseline;
* the optimised general packed path (``packed_opt_forward``) and its
  graph-capturable prepared context (``prepare_*_context`` /
  ``*_forward_ctx``).

Both must reproduce ``src/cow/packed.py`` within the E02b tolerances:
float64 fixtures are the pass/fail check (F2/all-reuse <= 1e-6, F1/F3/F4/R2
<= 1e-5; exact 0 for determinism / masked-position perturbations) and fp32
deployment equivalence is checked at <= 1e-5.  Existing ``tests/test_packed.py``
still covers the unchanged general path (F0-F10 + R2 incl. slow).
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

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
from cow.params import make_params  # noqa: E402
from cow import fixtures  # noqa: E402
from cow.packed import packed_forward, fixed_reads  # noqa: E402
from cow.packed_fast import (  # noqa: E402
    build_fast_weights,
    can_use_fast,
    packed_fast_forward,
    packed_opt_forward,
    prepare_fast_context,
    prepare_opt_context,
    packed_fast_forward_ctx,
    packed_fast_forward_batch,
    packed_opt_forward_ctx,
)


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


def _max_diff(a, b):
    return max((x - y).abs().max().item() for x, y in zip(a, b))


class _fp64:
    def __init__(self, bb):
        self.bb = bb

    def __enter__(self):
        self.bb.model.double()
        self.ctx = fixtures.fp64_gelu_override(self.bb)
        self.ctx.__enter__()
        return self.bb

    def __exit__(self, *exc):
        self.ctx.__exit__(*exc)
        self.bb.model.float()


def _params(bb, dtype, adapter_mode="cumulative", P=5):
    return make_params(bb, P=P, rank=16, num_classes=4,
                       adapter_mode=adapter_mode, seed=0, dtype=dtype)


# ----------------------------------------------------------- zero-fork fast

@pytest.mark.parametrize("adapter_mode", ["cumulative", "own"])
@pytest.mark.parametrize("head_mode", ["register", "pool"])
def test_fast_equivalence_all_reuse_fp64(bb, raw, adapter_mode, head_mode):
    raw0, n = raw
    with _fp64(bb):
        params = _params(bb, torch.float64, adapter_mode)
        V = fixtures.all_reuse_map(n, 5)
        r = raw0.double()
        with torch.no_grad():
            z = packed_forward(bb, params, r, V, head_mode=head_mode)
            zf = packed_fast_forward(bb, params, r, V, head_mode=head_mode,
                                     weight_mode="hybrid")
        assert _max_diff(z, zf) <= 1e-6


@pytest.mark.parametrize("weight_mode",
                         ["merged", "shared", "grouped", "hybrid"])
def test_fast_all_weight_modes_fp64(bb, raw, weight_mode):
    raw0, n = raw
    with _fp64(bb):
        params = _params(bb, torch.float64)
        V = fixtures.all_reuse_map(n, 5)
        r = raw0.double()
        w = build_fast_weights(bb, params, weight_mode)
        with torch.no_grad():
            z = packed_forward(bb, params, r, V)
            zf = packed_fast_forward(bb, params, r, V, weights=w,
                                     weight_mode=weight_mode)
        assert _max_diff(z, zf) <= 1e-6


def test_fast_padding_n_reg_exclude_fp64(bb, raw):
    raw0, n = raw
    with _fp64(bb):
        params = _params(bb, torch.float64)
        V = fixtures.all_reuse_map(n, 5)
        pad = torch.zeros(1, n, dtype=torch.bool)
        pad[0, int(n * 0.7):] = True
        r = raw0.double()
        with torch.no_grad():
            for n_reg, head in ((5, "register"), (5, "pool"),
                                (3, "pool"), (0, "pool")):
                z = packed_forward(bb, params, r, V, pad=pad,
                                   head_mode=head, n_reg=n_reg)
                zf = packed_fast_forward(bb, params, r, V, pad=pad,
                                         head_mode=head, n_reg=n_reg,
                                         weight_mode="hybrid")
                assert _max_diff(z, zf) <= 1e-6
            z = packed_forward(bb, params, r, V, pad=pad,
                               exclude_registers=True)
            zf = packed_fast_forward(bb, params, r, V, pad=pad,
                                     exclude_registers=True,
                                     weight_mode="hybrid")
            assert _max_diff(z, zf) <= 1e-6
            # reads = latest must be accepted and equal reads=None
            reads = fixed_reads(V[0], "latest")
            zr = packed_fast_forward(bb, params, r, V, pad=pad, reads=reads,
                                     weight_mode="hybrid")
            zrn = packed_fast_forward(bb, params, r, V, pad=pad,
                                      weight_mode="hybrid")
            assert _max_diff(zrn, zr) == 0.0


def test_fast_p_1_2_3_5_fp64(bb, raw):
    raw0, n = raw
    with _fp64(bb):
        r = raw0.double()
        for P in (1, 2, 3, 5):
            params = _params(bb, torch.float64, P=P)
            V = fixtures.all_reuse_map(n, P)
            with torch.no_grad():
                z = packed_forward(bb, params, r, V)
                zf = packed_fast_forward(bb, params, r, V,
                                         weight_mode="hybrid")
            assert _max_diff(z, zf) <= 1e-6


def test_fast_determinism_and_perturbation_exact(bb, raw):
    raw0, n = raw
    with _fp64(bb):
        params = _params(bb, torch.float64)
        V = fixtures.all_reuse_map(n, 5)
        pad = torch.zeros(1, n, dtype=torch.bool)
        pad[0, int(n * 0.8):] = True
        r = raw0.double()
        with torch.no_grad():
            h0, pad_auto, _ = bb.front_end(r)
            z1 = packed_fast_forward(bb, params, r, V, pad=pad, h0=h0,
                                     weight_mode="hybrid")
            z2 = packed_fast_forward(bb, params, r, V, pad=pad, h0=h0,
                                     weight_mode="hybrid")
            assert _max_diff(z1, z2) == 0.0
            # perturbing padded positions leaves every output exactly equal
            pert = torch.zeros_like(h0)
            if bool(pad.any()):
                pert[0, pad[0]] = torch.randn_like(
                    h0[0, pad[0]]) * 0.1
                z3 = packed_fast_forward(bb, params, r, V, pad=pad,
                                         perturb=pert, weight_mode="hybrid")
                assert _max_diff(z1, z3) == 0.0
            # changing later phases' registers/LoRA/heads leaves phase 1 exact
            p2 = fixtures._rerandomize(bb, params, [1, 2, 3, 4], 777)
            z5 = packed_fast_forward(bb, p2, r, V, pad=pad, h0=h0,
                                     weight_mode="hybrid")
            assert (z1[0] - z5[0]).abs().max().item() == 0.0


def test_fast_batch_matches_batch1_fp64(bb, raw):
    raw0, n = raw
    with _fp64(bb):
        params = _params(bb, torch.float64)
        V = fixtures.all_reuse_map(n, 5)
        B = 2
        r = raw0.double()
        rb = r.repeat(B, *([1] * (r.dim() - 1)))
        with torch.no_grad():
            h0, pad, _ = bb.front_end(rb)
            z = packed_fast_forward_batch(
                bb, params, rb, V.repeat(B, 1, 1), pad=pad, h0=h0,
                weight_mode="hybrid")
            z1 = [packed_fast_forward(
                bb, params, rb[b:b + 1], V, pad=pad[b:b + 1],
                h0=h0[b:b + 1], weight_mode="hybrid") for b in range(B)]
        for s in range(params.P):
            for b in range(B):
                assert (z[s][b] - z1[b][s][0]).abs().max().item() <= 1e-6


def test_fast_rejects_non_zero_fork(bb, raw):
    raw0, n = raw
    params = _params(bb, torch.float32)
    V_stream = fixtures.build_stream(n, 5, 0)
    V_fork = fixtures.fork_everywhere_map(n, 5)
    V_nofork_claims = fixtures.no_fork_map(n, 5, 0)
    V0 = fixtures.all_reuse_map(n, 5)
    assert not can_use_fast(V_stream, None, params)
    assert not can_use_fast(V_fork, None, params)
    assert not can_use_fast(V_nofork_claims, None, params)
    bad_reads = fixed_reads(V0[0], "latest").clone()
    bad_reads[1, 0] = -1          # missing selection is not latest-everywhere
    assert not can_use_fast(V0, None, params, reads=bad_reads)
    assert not can_use_fast(V0, None, params, permute_seed=1)
    assert can_use_fast(V0, None, params)
    with pytest.raises(ValueError):
        packed_fast_forward(bb, params, raw0, V_stream)


def test_fast_context_matches_forward_fp64(bb, raw):
    raw0, n = raw
    with _fp64(bb):
        params = _params(bb, torch.float64)
        V = fixtures.all_reuse_map(n, 5)
        r = raw0.double()
        with torch.no_grad():
            h0, pad, _ = bb.front_end(r)
            ctx = prepare_fast_context(
                bb, params, V, pad=pad, device=h0.device, dtype=h0.dtype,
                weight_mode="hybrid")
            zf = packed_fast_forward(bb, params, r, V, pad=pad, h0=h0,
                                     weight_mode="hybrid")
            zc = packed_fast_forward_ctx(bb, params, ctx, h0)
        assert _max_diff(zf, zc) == 0.0


# ---------------------------------------------- optimised general packed path

@pytest.mark.parametrize("adapter_mode", ["cumulative", "own"])
def test_opt_equivalence_stream_fp64(bb, raw, adapter_mode):
    raw0, n = raw
    with _fp64(bb):
        params = _params(bb, torch.float64, adapter_mode)
        V = fixtures.build_stream(n, 5, 0)
        r = raw0.double()
        with torch.no_grad():
            z = packed_forward(bb, params, r, V, head_mode="register")
            zo = packed_opt_forward(bb, params, r, V, head_mode="register",
                                    weight_mode="hybrid")
            zb = packed_forward(bb, params, r, V,
                                reads=fixed_reads(V[0], "base"),
                                head_mode="pool")
            zob = packed_opt_forward(bb, params, r, V,
                                     reads=fixed_reads(V[0], "base"),
                                     head_mode="pool", weight_mode="hybrid")
        assert _max_diff(z, zo) <= 1e-5
        assert _max_diff(zb, zob) <= 1e-5


def test_opt_all_weight_modes_fp64(bb, raw):
    raw0, n = raw
    with _fp64(bb):
        params = _params(bb, torch.float64)
        V = fixtures.build_stream(n, 5, 0)
        r = raw0.double()
        with torch.no_grad():
            z = packed_forward(bb, params, r, V)
            for wm in ("merged", "shared", "grouped", "hybrid"):
                w = build_fast_weights(bb, params, wm)
                zo = packed_opt_forward(bb, params, r, V, weights=w,
                                        weight_mode=wm)
                assert _max_diff(z, zo) <= 1e-5, wm


def test_opt_other_maps_reads_pad_fp64(bb, raw):
    raw0, n = raw
    with _fp64(bb):
        params = _params(bb, torch.float64)
        r = raw0.double()
        V_stream = fixtures.build_stream(n, 5, 0)
        V_no = fixtures.no_fork_map(n, 5, 0)
        V_fork = fixtures.fork_everywhere_map(n, 5)
        reads_missing = fixed_reads(V_stream[0], "latest").clone()
        reads_missing[3, :] = -1
        pad = torch.zeros(1, n, dtype=torch.bool)
        pad[0, int(n * 0.75):] = True
        cases = [
            (V_no, None, "register", None),
            (V_fork, None, "pool", None),
            (V_stream, reads_missing, "register", None),
            (fixtures.all_reuse_map(n, 5), None, "register", pad if bb.kind == "beats" else None),
        ]
        with torch.no_grad():
            for V, reads, head, pd in cases:
                z = packed_forward(bb, params, r, V, reads=reads, pad=pd,
                                   head_mode=head)
                zo = packed_opt_forward(bb, params, r, V, reads=reads,
                                        pad=pd, head_mode=head,
                                        weight_mode="hybrid")
                assert _max_diff(z, zo) <= 1e-5


def test_opt_non_sdpa_and_context_fp64(bb, raw):
    raw0, n = raw
    with _fp64(bb):
        params = _params(bb, torch.float64)
        V = fixtures.build_stream(n, 5, 0)
        r = raw0.double()
        with torch.no_grad():
            z = packed_forward(bb, params, r, V)
            zns = packed_opt_forward(bb, params, r, V, use_sdpa=False,
                                     weight_mode="hybrid")
            ctx = prepare_opt_context(bb, params, V,
                                      weights=build_fast_weights(
                                          bb, params, "hybrid"),
                                      weight_mode="hybrid")
            h0, _, _ = bb.front_end(r)
            zc = packed_opt_forward_ctx(bb, params, ctx, h0)
        assert _max_diff(z, zns) <= 1e-5
        assert _max_diff(z, zc) <= 1e-5


# ------------------------------------------------------ fp32 deployment check

def test_fp32_deployment_equivalence(bb, raw):
    raw0, n = raw
    params = _params(bb, torch.float32)
    V0 = fixtures.all_reuse_map(n, 5)
    Vs = fixtures.build_stream(n, 5, 0)
    with torch.no_grad():
        z0 = packed_forward(bb, params, raw0, V0)
        zf = packed_fast_forward(bb, params, raw0, V0, weight_mode="hybrid")
        zo = packed_opt_forward(bb, params, raw0, Vs, weight_mode="hybrid")
        zs = packed_forward(bb, params, raw0, Vs)
    assert _max_diff(z0, zf) <= 1e-5
    assert _max_diff(zs, zo) <= 1e-5
