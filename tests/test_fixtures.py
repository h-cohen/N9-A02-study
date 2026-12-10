"""Fixtures F0-F10 on both backbones.

Uses small inputs (short waveform / 224 image) and a single draw so the suite
stays fast.  The same checks run at full size and 3 draws via
``experiments/E02_fixtures/run.py``.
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
def params(bb):
    return make_params(bb, P=5, rank=16, num_classes=4, adapter_mode="cumulative", seed=0)


@pytest.fixture(scope="session")
def raw(bb):
    return fixtures.make_input(bb, 0, short=True)


@pytest.mark.parametrize("fid", ["F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7",
                                 "F8", "F9", "F10"])
def test_fixture(bb, params, raw, fid):
    r, n = raw
    out = fixtures.FIXTURES[fid](bb, params, r, n, seed=1)
    assert out["pass"], out
