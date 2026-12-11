"""Fixtures F0-F10 + padding on both backbones.

Equality fixtures pass/fail in float64 in their primary mode (cumulative +
register); all their (adapter_mode, head_mode) combos are then checked in
float32 (the exhaustive fp64 sweep runs in ``run.py``).  F7/F8/F10/PAD run in
fp32.  Small inputs, one draw.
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


def _run(fn, bb, raw, n, seed, mode, head, dtype):
    params = make_params(bb, P=5, rank=16, num_classes=4, adapter_mode=mode,
                         seed=seed, dtype=dtype)
    if head is None:
        return fixtures.FIXTURES[fn](bb, params, raw, n, seed)
    return fixtures.FIXTURES[fn](bb, params, raw, n, seed, head_mode=head)


@pytest.mark.parametrize("fid", sorted(fixtures.FP64_FIXTURES))
def test_equality_fp64(bb, raw, fid):
    """Pass/fail at float64 (primary mode = first FIXTURE_MODES entry)."""
    raw0, n = raw
    mode, head = fixtures.FIXTURE_MODES[fid][0]
    model = bb.model
    model.double()
    try:
        with fixtures.fp64_gelu_override(bb):
            r = _run(fid, bb, raw0.double(), n, 1, mode, head, torch.float64)
    finally:
        model.float()
    assert r["pass"], (fid, r)


@pytest.mark.parametrize("fid", ["F0", "F1", "F2", "F3", "F4", "F5", "F6", "F9"])
def test_own_and_pool_modes(bb, raw, fid):
    """All (adapter_mode, head_mode) combos in fp32."""
    raw0, n = raw
    for (mode, head) in fixtures.FIXTURE_MODES[fid]:
        r = _run(fid, bb, raw0, n, 1, mode, head, torch.float32)
        assert r["pass"], (fid, mode, head, r)


@pytest.mark.parametrize("fid", ["F0", "F2", "F3", "F4"])
def test_beats_fp64_tight_with_override(bb, raw, fid):
    """The dtype-preserving GELU override (review R2 note 2) should bring BEATs
    fp64 diffs to ~1e-15 (the vendored GELU leaves ~1e-9 by rounding in fp32)."""
    if bb.kind != "beats":
        pytest.skip("BEATs-only fp64 GELU override check")
    raw0, n = raw
    mode, head = fixtures.FIXTURE_MODES[fid][0]
    model = bb.model
    model.double()
    try:
        with fixtures.fp64_gelu_override(bb):
            r = _run(fid, bb, raw0.double(), n, 1, mode, head, torch.float64)
    finally:
        model.float()
    assert r["max_diff"] < 1e-10, (fid, r)


@pytest.mark.parametrize("fid", ["F7", "F8", "F10", "PAD"])
def test_exact_recorded(bb, raw, fid):
    raw0, n = raw
    r = _run(fid, bb, raw0, n, 1, "cumulative", None, torch.float32)
    assert r["pass"], (fid, r)
