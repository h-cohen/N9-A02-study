"""E00_setup backbone checks: BEATs and ViT-B/16 load and forward, determinism.

Both backbones must load their frozen pretrained checkpoints, run a forward pass
on a dummy input with deterministic kernels, and give bitwise-identical outputs
across two identical calls (spec E00 VERIFY items 1-3). A GPU variant runs only
when an idle GPU is available (AGENTS.md GPU policy).
"""

import os

# Must be set before any CUDA init (cublas workspace for deterministic matmuls).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import subprocess  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from cow.beats import BEATsConfig  # noqa: E402
from cow.loaders import beats_n_tokens, load_beats, load_vit  # noqa: E402

# Strict determinism everywhere.
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


def _idle_gpus():
    """Idle GPUs per AGENTS.md: ~0% util and < 1 GiB in use."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    idle = []
    for line in out.strip().splitlines():
        idx, util, mem = (x.strip() for x in line.split(","))
        if int(util) == 0 and int(mem) < 1024:
            idle.append(int(idx))
    return idle


_IDLE = _idle_gpus()
# Use the lowest idle GPU only when at least 2 are idle, so at least one other
# idle GPU is always left free for others (AGENTS.md GPU policy).
_GPU = _IDLE[0] if len(_IDLE) >= 2 else None
if _GPU is not None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(_GPU))

GPU_AVAILABLE = torch.cuda.is_available() and _GPU is not None

DEVICE_PARAMS = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not GPU_AVAILABLE, reason="no idle GPU available")),
]


@pytest.fixture(scope="session", params=DEVICE_PARAMS)
def device(request):
    return request.param


@pytest.fixture(scope="session")
def beats(device):
    torch.manual_seed(0)
    np.random.seed(0)
    return load_beats(device)


@pytest.fixture(scope="session")
def vit(device):
    torch.manual_seed(0)
    np.random.seed(0)
    return load_vit(device)


def test_beats_n_tokens_formula():
    cfg = BEATsConfig()
    cfg.input_patch_size = 16
    # kaldi frames = 1 + (n_samples - 400)//160, then 16x16 patching.
    for seconds, expected in [(4, 192), (8, 392), (10, 496), (16, 792)]:
        assert beats_n_tokens(seconds, cfg) == expected, (seconds, expected)


def test_beats_loads_and_forwards(beats):
    model, cfg, meta = beats

    assert cfg.input_patch_size == 16, f"input_patch_size={cfg.input_patch_size}"
    assert cfg.embed_dim == 512
    assert cfg.encoder_embed_dim == 768
    assert cfg.encoder_layers == 12

    src = torch.randn(1, 10 * 16000, device=model.patch_embedding.weight.device)
    with torch.no_grad():
        x1, _ = model.extract_features(src)
        x2, _ = model.extract_features(src)

    n = x1.shape[1]
    assert n == 496, f"n={n}"
    assert x1.shape[0] == 1 and x1.shape[2] == 768
    assert torch.equal(x1, x2), "BEATs forward is not bitwise deterministic"
    assert meta["n_params"] > 0


def test_beats_eval_does_not_consume_numpy_rng(beats):
    model, _, _ = beats
    dev = model.patch_embedding.weight.device
    np.random.seed(12345)
    state_before = np.random.get_state()
    with torch.no_grad():
        model.extract_features(torch.randn(1, 16000, device=dev))
    state_after = np.random.get_state()
    assert state_before[0] == state_after[0]
    assert np.array_equal(state_before[1], state_after[1])
    assert state_before[2] == state_after[2]


def test_vit_loads_and_forwards(vit):
    model, tag = vit

    assert tag == "vit_base_patch16_224.augreg_in21k"
    dev = model.cls_token.device
    x = torch.randn(1, 3, 224, 224, device=dev)
    with torch.no_grad():
        out1 = model.forward_features(x)
        out2 = model.forward_features(x)

    assert out1.shape == (1, 197, 768), f"shape={tuple(out1.shape)}"
    assert torch.equal(out1, out2), "ViT forward is not bitwise deterministic"
