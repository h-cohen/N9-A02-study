"""Phase-1 data loaders for E03 (audio FSD50K / vision COCO B40-C10).

Leakage control (spec Data): nothing here reads the **test** split.  Audio reads
only ``FSD50K.ground_truth/dev.csv`` (train+val) and ``FSD50K.dev_audio``;
vision reads only ``instances_train2017.json`` and ``train2017/`` images.  The
test split (``eval.csv`` / ``FSD50K.eval_audio`` / ``instances_val2017.json`` /
``val2017/``) is never opened.  ``_guard_path`` enforces this at every file
access so a test can assert it (tests/test_train.py::test_no_test_split_access).

Audio input is fixed 10 s at 16 kHz: the 44.1 kHz WAV is resampled once to
16 kHz with ``torchaudio.functional.resample`` (the E01 ``resample``) and cached
under ``$N9_DATA/derived/E03/audio16k/``; shorter clips are zero-padded, longer
clips are cropped (random offset in train, center in eval).  Vision uses the E01
transform (shorter side 224, center crop) then the timm ViT normalization
(mean=std=0.5).
"""

from __future__ import annotations

import csv
import json
import os

import numpy as np
import torch

from cow.data.audio import load_wav_mono, resample
from cow.data.composites import transform_to_224

# Paths that would touch the test split.  Any file access whose path contains
# one of these is a leakage violation.
_TEST_PATH_MARKERS = (
    "eval.csv", "eval_audio", "FSD50K.eval", "instances_val2017", "val2017",
)

AUDIO_TARGET_SR = 16000
AUDIO_TARGET_SEC = 10.0
VIT_MEAN = 0.5
VIT_STD = 0.5


def _guard_path(path) -> None:
    """Refuse to open any path that could read the test split."""
    p = os.fspath(path)
    for marker in _TEST_PATH_MARKERS:
        if marker in p:
            raise RuntimeError(f"test-split access attempted: {p!r}")


def _open_text(path, **kwargs):
    _guard_path(path)
    return open(path, **kwargs)


def read_streams(exp_dir) -> dict:
    path = os.path.join(exp_dir, "E01_compositions", "streams.json")
    with _open_text(path) as f:
        return json.load(f)


def audio_base_classes(streams: dict) -> list[str]:
    return [c["name"] for c in streams["audio"]["classes"] if c["role"] == "base"]


def vision_base_classes(streams: dict) -> list[str]:
    return [c["name"] for c in streams["vision"]["classes"] if c["role"] == "base"]


def audio_inc1_train_fnames(streams: dict) -> list[str]:
    """inc1 (phase-2) train stems — the positive pool for O-fit."""
    out = []
    for c in streams["audio"]["classes"]:
        if c["role"] == "inc1":
            out.extend(streams["audio"]["stems"][c["name"]]["train"])
    return sorted(set(out))


def _read_dev_gt(fsd_root: str) -> dict:
    """FSD50K dev.csv only (train + val).  Never reads eval.csv (test)."""
    path = os.path.join(fsd_root, "FSD50K.ground_truth", "dev.csv")
    gt = {}
    with _open_text(path, newline="") as f:
        for row in csv.DictReader(f):
            gt[row["fname"]] = {
                "labels": set(row["labels"].split(",")),
                "split": row["split"],
            }
    return gt


def _label_vec(names: list[str], present: set) -> np.ndarray:
    idx = {c: i for i, c in enumerate(names)}
    vec = np.zeros(len(names), dtype=np.float32)
    for l in present:
        if l in idx:
            vec[idx[l]] = 1.0
    return vec


def audio_phase1_items(streams: dict, split: str, fsd_root: str | None = None):
    """Return ``[(fname, label_vec), ...]`` for phase-1 audio train/dev.

    ``train`` comes from E01 ``phase_clips`` (labels already restricted to base);
    ``dev`` is the **whole** FSD50K val split with labels restricted to base, so
    val clips with no base label are all-zero (negative) examples (§review R1
    item c).
    """
    base = audio_base_classes(streams)
    base_set = set(base)
    if split == "train":
        clips = streams["phase_clips"]["0"]["clips"]
        return [(fname, _label_vec(base, set(labels))) for fname, labels in clips.items()]
    gt = _read_dev_gt(fsd_root)
    items = []
    for fname, row in gt.items():
        if row["split"] != "val":
            continue
        items.append((fname, _label_vec(base, row["labels"] & base_set)))
    return items


# ---------------------------------------------------------------- audio io


def _audio_cache_dir(data_root: str) -> str:
    return os.path.join(data_root, "derived", "E03", "audio16k")


def load_audio_16k(fname: str, fsd_root: str, data_root: str) -> np.ndarray:
    """Resample-once cached 16 kHz mono waveform (full length, float32)."""
    cache_dir = _audio_cache_dir(data_root)
    cache_path = os.path.join(cache_dir, fname + ".npy")
    if os.path.exists(cache_path):
        _guard_path(cache_path)
        return np.load(cache_path)
    wav_path = os.path.join(fsd_root, "FSD50K.dev_audio", fname + ".wav")
    _guard_path(wav_path)
    samples, sr = load_wav_mono(wav_path)
    samples = resample(samples, sr, AUDIO_TARGET_SR)
    arr = samples.numpy().astype(np.float32)
    os.makedirs(cache_dir, exist_ok=True)
    np.save(cache_path, arr)  # cache dir is derived/E03, not test data
    return arr


def load_audio_target(fname: str, fsd_root: str, data_root: str,
                      target_seconds: float = AUDIO_TARGET_SEC,
                      crop: str = "center", rng=None) -> torch.Tensor:
    """Fixed-length audio input ``[target_samples]`` float32 (pad short, crop long)."""
    arr = load_audio_16k(fname, fsd_root, data_root)
    target = int(round(target_seconds * AUDIO_TARGET_SR))
    if arr.shape[0] < target:
        out = np.zeros(target, dtype=np.float32)
        out[: arr.shape[0]] = arr
    elif arr.shape[0] == target:
        out = arr
    else:
        if crop == "random" and rng is not None:
            off = int(rng.integers(0, arr.shape[0] - target + 1))
        else:
            off = (arr.shape[0] - target) // 2
        out = arr[off:off + target]
    return torch.from_numpy(np.ascontiguousarray(out))


# ---------------------------------------------------------------- vision io


def load_coco_base_labels(coco_root: str, streams: dict):
    """Map ``{image_id: {base_names}}`` and ``{image_id: file_name}`` from
    ``instances_train2017.json`` only (train + dev share this file)."""
    ann = os.path.join(coco_root, "annotations", "instances_train2017.json")
    with _open_text(ann) as f:
        data = json.load(f)
    base = vision_base_classes(streams)
    name2id = {c["name"]: c["id"] for c in data["categories"]}
    id2name = {v: k for k, v in name2id.items()}
    base_ids = {name2id[n] for n in base}
    file_names = {img["id"]: img["file_name"] for img in data["images"]}
    img2cats = {}
    for a in data["annotations"]:
        if a["category_id"] in base_ids:
            img2cats.setdefault(a["image_id"], set()).add(id2name[a["category_id"]])
    return img2cats, file_names


def vision_phase1_items(streams: dict, split: str, coco_root: str,
                        img2cats=None, file_names=None):
    """Return ``[(image_id, label_vec), ...]`` for phase-1 vision train/dev.

    ``train`` keeps images with >=1 base class (labels restricted to base,
    matching the audio train rule).  ``dev`` covers **all** dev-split images,
    so images without a base class are all-zero (negative) examples
    (§review R1 item c).
    """
    base = vision_base_classes(streams)
    if img2cats is None or file_names is None:
        img2cats, file_names = load_coco_base_labels(coco_root, streams)
    ids = streams["vision"]["splits"][split]
    items = []
    for iid in ids:
        cats = img2cats.get(iid)
        if split != "dev" and not cats:
            continue
        items.append((iid, _label_vec(base, cats or set())))
    return items


def load_vision_tensor(image_id: int, coco_root: str, file_name: str) -> torch.Tensor:
    """E01 transform (shorter side 224, center crop) + timm normalization.

    Returns a float32 ``[3, 224, 224]`` tensor in the ViT input domain.
    """
    from PIL import Image

    img_path = os.path.join(coco_root, "train2017", file_name)
    _guard_path(img_path)
    img = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    img224, _ = transform_to_224(img, None)
    x = torch.from_numpy(np.ascontiguousarray(img224)).permute(2, 0, 1).float() / 255.0
    x = (x - VIT_MEAN) / VIT_STD
    return x
