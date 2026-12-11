"""Audio loading and feature helpers for E01 (CPU only).

FSD50K clips are PCM 16-bit mono 44.1 kHz. BEATs operates at 16 kHz on a
128-bin log-mel fbank (25 ms window / 10 ms hop), per E00 verify.md. These
helpers read WAV with the stdlib (no libsndfile dependency), resample with
``torchaudio.functional.resample`` and compute the log-mel with
``torchaudio.compliance.kaldi.fbank`` (the exact BEATs fbank settings).
"""

from __future__ import annotations

import wave

import numpy as np
import torch
import torchaudio.compliance.kaldi as kaldi
import torchaudio.functional as F

TARGET_SR = 16000
N_MELS = 128
FRAME_MS = 25
HOP_MS = 10


def load_wav_mono(path: str) -> tuple[torch.Tensor, int]:
    """Load a PCM WAV as a float32 mono tensor ``(n_samples,)`` and its rate."""
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        width = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    data = np.frombuffer(raw, dtype="<i2" if width == 2 else "u1")
    if width == 2:
        data = data.astype(np.float32) / 32768.0
    else:
        data = data.astype(np.float32) / 255.0
    if nch > 1:
        data = data.reshape(-1, nch).mean(axis=1)
    return torch.from_numpy(data.astype(np.float32)), sr


def resample(samples: torch.Tensor, orig_sr: int, target_sr: int = TARGET_SR) -> torch.Tensor:
    if orig_sr == target_sr:
        return samples
    return F.resample(samples, orig_sr, target_sr)


def trim_active(
    samples: torch.Tensor,
    sr: int,
    threshold_db: float = -40.0,
    pad_ms: float = 50.0,
    frame_ms: float = FRAME_MS,
    hop_ms: float = HOP_MS,
) -> torch.Tensor:
    """Trim to the active region: frames whose RMS exceeds ``threshold_db`` re the
    clip peak, padded by ``pad_ms`` on each side.

    A clip with no active frame is returned unchanged.
    """
    n = samples.shape[0]
    frame_len = max(1, int(sr * frame_ms / 1000))
    hop = max(1, int(sr * hop_ms / 1000))
    if n < frame_len:
        return samples
    peak = samples.abs().max()
    threshold = peak * (10.0 ** (threshold_db / 20.0))
    # Sliding RMS via unfold (frames x frame_len).
    num_frames = 1 + (n - frame_len) // hop
    frames = samples[: num_frames * hop + (frame_len - hop)].unfold(0, frame_len, hop)
    rms = (frames.square().mean(dim=1)).sqrt()
    active = rms > threshold
    idx = active.nonzero(as_tuple=False).flatten()
    if idx.numel() == 0:
        return samples
    start_frame = int(idx.min())
    end_frame = int(idx.max())
    pad = int(sr * pad_ms / 1000)
    start = max(0, start_frame * hop - pad)
    end = min(n, end_frame * hop + frame_len + pad)
    return samples[start:end]


def log_mel(samples: torch.Tensor, sr: int = TARGET_SR) -> np.ndarray:
    """128-bin log-mel fbank (BEATs settings) as a float32 ``(T, 128)`` array.

    ``samples`` must already be at 16 kHz. Raw (unstandardized) log-mel is
    returned, as the spec asks for "class-average log-mel spectra".
    """
    if sr != TARGET_SR:
        samples = resample(samples, sr, TARGET_SR)
    fb = kaldi.fbank(
        samples.unsqueeze(0),
        num_mel_bins=N_MELS,
        sample_frequency=TARGET_SR,
        frame_length=FRAME_MS,
        frame_shift=HOP_MS,
    )
    return fb.squeeze(0).numpy()


# BEATs preprocessing normalization constants (E00 verify.md / BEATs.py).
BEATS_FBANK_MEAN = 15.41663
BEATS_FBANK_STD = 6.55582


def beats_spectrum(samples: torch.Tensor, sr: int = TARGET_SR) -> np.ndarray:
    """The exact BEATs input representation: ``(T, 128)`` fbank after ``x * 2**15``
    scaling, kaldi fbank (128 mel, 16 kHz, 25/10 ms) and the BEATs normalization
    ``(fbank - fbank_mean) / (2 * fbank_std)`` (review R1)."""
    if sr != TARGET_SR:
        samples = resample(samples, sr, TARGET_SR)
    t = samples * (2.0 ** 15)
    fb = kaldi.fbank(
        t.unsqueeze(0),
        num_mel_bins=N_MELS,
        sample_frequency=TARGET_SR,
        frame_length=FRAME_MS,
        frame_shift=HOP_MS,
    )
    fb = (fb - BEATS_FBANK_MEAN) / (2.0 * BEATS_FBANK_STD)
    return fb.squeeze(0).numpy()
