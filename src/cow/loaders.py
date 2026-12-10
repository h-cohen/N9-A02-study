"""Backbone loaders for E00_setup: frozen W0 audio (BEATs) and vision (ViT-B/16).

Both loaders are training-free: they download/load a pretrained checkpoint, put
the model in eval mode, and return it together with the small metadata the
VERIFY items need.
"""

from __future__ import annotations

import torch

from .beats import BEATs, BEATsConfig

# Official BEATs checkpoints are hosted on OneDrive (no direct non-interactive
# download). This HF repo is a byte-for-byte community mirror of the official
# iter3+ (AS2M) file; see experiments/E00_setup/verify.md item 1.
BEATS_REPO = "lpepino/beats_ckpts"
BEATS_FILE = "BEATs_iter3_plus_AS2M.pt"

# timm tag for ViT-B/16 ImageNet-21k AugReg (the spec default; exact tag recorded
# in verify.md). Weights come from HF hub under HF_HOME.
VIT_TAG = "vit_base_patch16_224.augreg_in21k"

BEATS_SAMPLE_RATE = 16000
BEATS_FBANK_BINS = 128
BEATS_FRAME_MS = 25
BEATS_HOP_MS = 10  # -> 100 frames/s
BEATS_FRAME_LEN = int(BEATS_SAMPLE_RATE * BEATS_FRAME_MS / 1000)  # 400 samples
BEATS_FRAME_SHIFT = int(BEATS_SAMPLE_RATE * BEATS_HOP_MS / 1000)  # 160 samples


def load_beats(device: str | torch.device = "cpu") -> tuple[BEATs, BEATsConfig, dict]:
    """Load the frozen BEATs iter3+ (AS2M) backbone.

    Returns ``(model, cfg, meta)`` with ``model`` in eval mode on ``device``.
    """
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=BEATS_REPO, filename=BEATS_FILE)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = BEATsConfig(checkpoint["cfg"])
    model = BEATs(cfg)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    model.to(device)
    meta = {
        "checkpoint_path": path,
        "repo_id": BEATS_REPO,
        "filename": BEATS_FILE,
        "n_params": sum(p.numel() for p in model.parameters()),
    }
    return model, cfg, meta


def beats_n_tokens(seconds: float, cfg: BEATsConfig) -> int:
    """Number of patch tokens for a clip of ``seconds`` (16 kHz).

    Matches kaldi's frame count in ``BEATs.preprocess``
    (``torchaudio.compliance.kaldi.fbank``, frame_length=400, frame_shift=160):
    ``frames = 1 + (n_samples - frame_length) // frame_shift``. The patch grid is
    then ``frames // patch_size`` time positions times ``128 // patch_size`` freq
    positions (16x16 patches).
    """
    n_samples = int(round(seconds * BEATS_SAMPLE_RATE))
    frames = 1 + (n_samples - BEATS_FRAME_LEN) // BEATS_FRAME_SHIFT
    time_patches = frames // cfg.input_patch_size
    freq_patches = BEATS_FBANK_BINS // cfg.input_patch_size
    return time_patches * freq_patches


def load_vit(device: str | torch.device = "cpu"):
    """Load the frozen ViT-B/16 ImageNet-21k AugReg backbone.

    Returns ``(model, tag)`` with ``model`` in eval mode on ``device``.
    """
    import timm

    model = timm.create_model(VIT_TAG, pretrained=True)
    model.eval()
    model.to(device)
    return model, VIT_TAG
