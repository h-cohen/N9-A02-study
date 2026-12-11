"""Audio factorial + overhang renders for E01 part B (CPU only).

Implements spec A/B "Audio factorial renders" and §4.3 "Audio overhang renders"
exactly, with the binding gap-filling rules from RESEARCH.md. Key conventions
(documented, deterministic):

- Render rate 16 kHz, 10 s = 160,000 samples (BEATs input rate).
- Background normalized to a fixed RMS of -30 dBFS.
- o-stem onset uniform in [1, 4] s; the o-stem duration is capped at 4 s.
- n-stem covers the o-event from 0.5-1.0 s before onset to 0.5-1.0 s after the
  o-event end; both stems get a 50 ms raised-cosine fade at their boundaries.
- ECR (new-to-rest) uniform in [-10, +10] dB: the n-stem gain is set so that
  energy(n) = energy(background + o) * 10**(ECR/10).
- One common peak scale: the (1,1) mix is scaled to a peak of 1.0 (0 dBFS), and
  the same scale is applied to all four members.
- "Isolated energy in a patch footprint" = the sum of the component's *linear*
  mel-band energies (exp of the BEATs log-mel fbank) over the 16x16 patch; the
  patch grid is 62 time x 8 freq (BEATs n=496), flattened index ``t*8+f``.
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch
import torchaudio.compliance.kaldi as kaldi

SR = 16000
RENDER_SEC = 10.0
N_SAMPLES = int(SR * RENDER_SEC)
BG_RMS_DB = -30.0
O_ONSET = (1.0, 4.0)
O_DUR_CAP = 4.0
COVER_BEFORE = (0.5, 1.0)
COVER_AFTER = (0.5, 1.0)
ECR_DB = (-10.0, 10.0)
FADE_MS = 50.0
PEAK_TARGET = 1.0
N_MEL = 128
PATCH = 16
N_FREQ_PATCHES = N_MEL // PATCH  # 8


def family_seed(pair: tuple[str, str], split: str, index: int) -> int:
    """Deterministic seed derived from (pair, split, family index)."""
    key = f"{pair[0]}|{pair[1]}|{split}|{index}"
    return int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16)


def rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


def normalize_rms_db(x: np.ndarray, target_db: float) -> np.ndarray:
    """Scale ``x`` so its RMS equals ``target_db`` dBFS."""
    r = rms(x)
    if r == 0.0:
        return x.astype(np.float32).copy()
    gain = 10.0 ** (target_db / 20.0) / r
    return (x.astype(np.float64) * gain).astype(np.float32)


def raised_cosine_fade(x: np.ndarray, n_fade: int) -> np.ndarray:
    """Apply a raised-cosine fade-in/out over ``n_fade`` samples (in place)."""
    if n_fade <= 0 or x.size == 0:
        return x
    n = min(n_fade, x.size // 2)
    if n == 0:
        return x
    t = np.arange(n) / n
    win = 0.5 * (1.0 - np.cos(np.pi * t)).astype(np.float64)
    x[:n] = (x[:n].astype(np.float64) * win).astype(x.dtype)
    x[-n:] = (x[-n:].astype(np.float64) * win[::-1]).astype(x.dtype)
    return x


def mel_energies(signal: np.ndarray) -> np.ndarray:
    """Linear mel-band energies (T x 128) of a 16 kHz signal."""
    t = torch.from_numpy(np.ascontiguousarray(signal, dtype=np.float32))
    fb = kaldi.fbank(
        t.unsqueeze(0),
        num_mel_bins=N_MEL,
        sample_frequency=SR,
        frame_length=25,
        frame_shift=10,
    )
    return np.exp(fb.squeeze(0).numpy())


def patch_energies(mel: np.ndarray) -> np.ndarray:
    """Sum of mel energies per 16x16 patch (length n_time_patches * 8)."""
    T = mel.shape[0]
    n_time = T // PATCH
    out = np.zeros(n_time * N_FREQ_PATCHES, dtype=np.float64)
    for t in range(n_time):
        for f in range(N_FREQ_PATCHES):
            out[t * N_FREQ_PATCHES + f] = mel[
                t * PATCH:(t + 1) * PATCH, f * PATCH:(f + 1) * PATCH
            ].sum()
    return out


def render_factorial(
    bg: np.ndarray,
    o_stem: np.ndarray,
    n_stem: np.ndarray,
    o_onset: float,
    cover_before: float,
    cover_after: float,
    ecr_db: float,
) -> dict:
    """Render one audio factorial family.

    ``bg``, ``o_stem``, ``n_stem`` are 16 kHz float32 signals at natural
    amplitude. Returns the four members, the isolated (scaled/placed/faded)
    component signals, and the render parameters.
    """
    fade = int(FADE_MS * SR / 1000.0)
    o_start = int(round(o_onset * SR))
    o_dur_samples = int(min(O_DUR_CAP * SR, len(o_stem), N_SAMPLES - o_start))
    o_samples = o_stem[:o_dur_samples].astype(np.float32).copy()
    o_signal = np.zeros(N_SAMPLES, dtype=np.float32)
    if o_dur_samples > 0:
        o_signal[o_start:o_start + o_dur_samples] = raised_cosine_fade(o_samples, fade)

    # n-stem covers the o-event: start cover_before before o_start, end
    # cover_after after the o-event end.
    n_start = o_start - int(round(cover_before * SR))
    n_end = o_start + o_dur_samples + int(round(cover_after * SR))
    n_window = max(0, min(N_SAMPLES - n_start, n_end - n_start))
    n_samples = n_stem[:n_window].astype(np.float32).copy()
    n_signal = np.zeros(N_SAMPLES, dtype=np.float32)
    if n_samples.size > 0 and n_start >= 0:
        n_signal[n_start:n_start + n_samples.size] = raised_cosine_fade(n_samples, fade)

    # Background at fixed RMS -30 dBFS.
    bg_norm = normalize_rms_db(bg.astype(np.float32), BG_RMS_DB)
    bg_signal = np.zeros(N_SAMPLES, dtype=np.float32)
    bg_signal[: min(len(bg_norm), N_SAMPLES)] = bg_norm[:N_SAMPLES]

    # ECR: new energy = energy(rest) * 10^(ECR/20) in amplitude domain (energy
    # ratio in dB -> amplitude ratio sqrt).  rest = background + o.
    rest = bg_signal.astype(np.float64) + o_signal.astype(np.float64)
    e_rest = float(np.sum(rest ** 2))
    e_new_raw = float(np.sum(n_signal.astype(np.float64) ** 2))
    target = e_rest * (10.0 ** (ecr_db / 10.0))
    gain_n = float(np.sqrt(target / e_new_raw)) if e_new_raw > 0.0 else 0.0

    mix11 = bg_signal.astype(np.float64) + o_signal.astype(np.float64) + gain_n * n_signal.astype(np.float64)
    peak = float(np.abs(mix11).max())
    scale = PEAK_TARGET / peak if peak > 0.0 else 1.0

    iso_bg = (bg_signal.astype(np.float64) * scale).astype(np.float32)
    iso_o = (o_signal.astype(np.float64) * scale).astype(np.float32)
    iso_n = (n_signal.astype(np.float64) * scale * gain_n).astype(np.float32)

    members = {
        "00": iso_bg,
        "10": (iso_bg.astype(np.float64) + iso_o.astype(np.float64)).astype(np.float32),
        "01": (iso_bg.astype(np.float64) + iso_n.astype(np.float64)).astype(np.float32),
        "11": (iso_bg.astype(np.float64) + iso_o.astype(np.float64) + iso_n.astype(np.float64)).astype(np.float32),
    }
    return {
        "members": members,
        "isolated": {"bg": iso_bg, "o": iso_o, "n": iso_n},
        "peak_scale": scale,
        "gain_n": gain_n,
        "o_onset_samples": o_start,
        "o_duration_samples": o_dur_samples,
        "n_start_samples": n_start,
        "n_duration_samples": int(n_samples.size),
        "ecr_db": ecr_db,
    }


def isolated_patch_energies(isolated: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-patch (496) linear-mel energies for each isolated component."""
    return {k: patch_energies(mel_energies(v)) for k, v in isolated.items()}


def frame_rms_cv(signal: np.ndarray, sr: int, frame_ms: float = 25.0, hop_ms: float = 10.0) -> float:
    """Coefficient of variation (std/mean) of the frame RMS sequence."""
    frame_len = max(1, int(sr * frame_ms / 1000.0))
    hop = max(1, int(sr * hop_ms / 1000.0))
    n = signal.shape[0]
    if n < frame_len:
        return 0.0
    num_frames = 1 + (n - frame_len) // hop
    idx = np.arange(0, num_frames) * hop
    fr = np.stack([signal[i:i + frame_len] for i in idx])
    rms_seq = np.sqrt(np.mean(fr.astype(np.float64) ** 2, axis=1))
    if rms_seq.mean() == 0.0:
        return 0.0
    return float(rms_seq.std() / rms_seq.mean())


def render_overhang(o_stem: np.ndarray, n_stem: np.ndarray, t_o: float, d: float) -> dict:
    """Render one overhang member pair (with-o / without-o) for a given d.

    The old stem's onset is ``t_o`` (its natural length, truncated at 10 s); the
    new stem starts at ``t_o - 2`` s and is truncated to end at ``t_o + d`` s,
    with a 50 ms raised-cosine fade at its boundaries. Both variants share one
    common peak scale (peak -> 1.0).
    """
    fade = int(FADE_MS * SR / 1000.0)

    o_start = int(round(t_o * SR))
    o_dur = min(len(o_stem), N_SAMPLES - o_start)
    o_signal = np.zeros(N_SAMPLES, dtype=np.float32)
    if o_dur > 0:
        o_signal[o_start:o_start + o_dur] = raised_cosine_fade(
            o_stem[:o_dur].astype(np.float32).copy(), fade
        )

    n_start = int(round((t_o - 2.0) * SR))
    n_end = int(round((t_o + d) * SR))
    n_window = max(0, min(N_SAMPLES - n_start, n_end - n_start))
    n_signal = np.zeros(N_SAMPLES, dtype=np.float32)
    n_samples = n_stem[:n_window].astype(np.float32).copy()
    actual = int(n_samples.size)
    if actual > 0 and n_start >= 0:
        n_signal[n_start:n_start + actual] = raised_cosine_fade(n_samples, fade)

    with_o = o_signal.astype(np.float64) + n_signal.astype(np.float64)
    peak = float(np.abs(with_o).max())
    scale = PEAK_TARGET / peak if peak > 0.0 else 1.0
    return {
        "with_o": (with_o * scale).astype(np.float32),
        "without_o": (n_signal.astype(np.float64) * scale).astype(np.float32),
        "o_onset_samples": o_start,
        "n_start_samples": n_start,
        "n_duration_samples": actual,
        "d": d,
        "peak_scale": scale,
    }
