"""Preprocessed input caches + DataLoader sources for E03 phase-1 training.

Two caches, both deterministic and built once on CPU:

- **vision**: uint8 ``[N, 224, 224, 3]`` after the E01 transform (shorter side
  224, center crop), one memmap ``.npy`` plus a JSON index of item keys under
  ``$N9_DATA/derived/E03/cache/``.  Normalization (``/255``, mean=std=0.5) is
  applied after reading, exactly as ``data.load_vision_tensor`` does.
- **audio**: the resample-once 16 kHz waveform cache
  (``$N9_DATA/derived/E03/audio16k/<fname>.npy``, already used by
  ``data.load_audio_16k``); this module only guarantees it is complete.

``BatchSource`` implementations feed the trainer through a ``torch``
``DataLoader`` (``num_workers=8``, ``pin_memory``, prefetch) while preserving
the epoch order and, for audio, the exact random-crop offsets: the shuffle and
the crop draws happen in the main process with the same ``numpy`` generator and
the same call order as the synchronous path, so batches are numerically
unchanged.
"""

from __future__ import annotations

import json
import os
import shutil

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

CACHE_VERSION = 1
VIT_MEAN = 0.5
VIT_STD = 0.5
AUDIO_TARGET_SR = 16000


def cache_root(data_root: str) -> str:
    return os.path.join(data_root, "derived", "E03", "cache")


# ------------------------------------------------------------------ vision


def vision_cache_paths(data_root: str, split: str) -> tuple[str, str]:
    root = cache_root(data_root)
    return (os.path.join(root, f"vision_{split}.npy"),
            os.path.join(root, f"vision_{split}.json"))


def _vision_init_worker(path, shape):
    global _VIS_MM, _VIS_SHAPE
    _VIS_MM = np.memmap(path, mode="r+", dtype=np.uint8, shape=shape)
    _VIS_SHAPE = shape


def _vision_write(task):
    """Worker: decode + E01 transform one image and write it into the memmap."""
    import numpy as _np
    from PIL import Image

    idx, img_path = task
    img = _np.asarray(Image.open(img_path).convert("RGB"), dtype=_np.uint8)
    from cow.data.composites import transform_to_224

    img224, _ = transform_to_224(img, None)
    if img224.shape != (224, 224, 3):
        raise RuntimeError(f"unexpected preprocessed shape {img224.shape} for {img_path}")
    _VIS_MM[idx] = img224
    return idx


def build_vision_cache(data_root: str, split: str, keys, file_names, coco_root: str,
                       workers: int = 16) -> dict:
    """Build the uint8 memmap for ``keys`` (image ids); returns the index dict."""
    assert workers <= 16, "cache build must use at most 16 processes"
    mm_path, idx_path = vision_cache_paths(data_root, split)
    os.makedirs(os.path.dirname(mm_path), exist_ok=True)
    shape = (len(keys), 224, 224, 3)
    tmp_mm = mm_path + ".tmp"
    mm = np.lib.format.open_memmap(tmp_mm, mode="w+", dtype=np.uint8, shape=shape)
    del mm
    def _fname(k):
        fn = file_names[k]
        return fn[0] if isinstance(fn, (tuple, list)) else fn

    tasks = [(i, os.path.join(coco_root, "train2017", _fname(k)))
             for i, k in enumerate(keys)]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(processes=workers,
                                     initializer=_vision_init_worker,
                                     initargs=(tmp_mm, shape)) as pool:
        done = 0
        for _ in pool.imap_unordered(_vision_write, tasks, chunksize=32):
            done += 1
            if done % 5000 == 0:
                print(f"[cache {split}] {done}/{len(tasks)}", flush=True)
    index = {"version": CACHE_VERSION, "split": split, "dtype": "uint8",
             "shape": list(shape), "keys": [int(k) for k in keys],
             "transform": "E01 transform_to_224 (shorter 224, center crop), uint8 RGB"}
    with open(idx_path + ".tmp", "w") as f:
        json.dump(index, f)
    os.replace(tmp_mm, mm_path)
    os.replace(idx_path + ".tmp", idx_path)
    return index


def load_vision_cache(data_root: str, split: str, keys) -> tuple[np.memmap, dict]:
    """Open the memmap and assert its key order matches ``keys``."""
    mm_path, idx_path = vision_cache_paths(data_root, split)
    if not (os.path.exists(mm_path) and os.path.exists(idx_path)):
        raise FileNotFoundError(f"vision cache missing for {split}: {mm_path}")
    with open(idx_path) as f:
        index = json.load(f)
    assert index["version"] == CACHE_VERSION, index["version"]
    assert [int(k) for k in keys] == index["keys"], (
        f"vision cache key order mismatch for {split} "
        f"({len(keys)} items vs {len(index['keys'])})")
    mm = np.memmap(mm_path, mode="r", dtype=np.uint8,
                   shape=tuple(index["shape"]))
    return mm, index


class VisionDataset(Dataset):
    """Reads cached uint8 images and applies the training normalization."""

    def __init__(self, mm_path: str, shape, labels: np.ndarray):
        self.mm_path = mm_path
        self.shape = tuple(shape)
        self.labels = labels                     # [N, C] float32
        self._mm = None

    def _mmap(self):
        if self._mm is None:
            self._mm = np.memmap(self.mm_path, mode="r", dtype=np.uint8,
                                 shape=self.shape)
        return self._mm

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, i):
        img = np.asarray(self._mmap()[i])            # [224, 224, 3] uint8
        x = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        x = (x - VIT_MEAN) / VIT_STD
        return x, torch.from_numpy(self.labels[i])


def vision_labels(items, num_classes: int) -> np.ndarray:
    return np.stack([np.asarray(v, dtype=np.float32) for _, v in items])


# ------------------------------------------------------------------- audio


def ensure_audio_cache(fnames, fsd_root: str, data_root: str, workers: int = 16,
                       target_seconds: float = 10.0) -> dict:
    """Resample every clip to 16 kHz once (the loader's existing cache)."""
    assert workers <= 16
    cdir = os.path.join(data_root, "derived", "E03", "audio16k")
    os.makedirs(cdir, exist_ok=True)
    missing = [f for f in fnames if not os.path.exists(os.path.join(cdir, f + ".npy"))]
    total = 0
    if missing:
        import multiprocessing as mp
        tasks = [(f, fsd_root, cdir) for f in missing]
        with mp.get_context("fork").Pool(processes=workers) as pool:
            for k, n in enumerate(pool.imap_unordered(_audio_one, tasks, chunksize=16), 1):
                total += n
                if k % 1000 == 0:
                    print(f"[cache audio] {k}/{len(missing)}", flush=True)
    return {"dir": cdir, "n_cached": len(fnames), "n_built": len(missing),
            "bytes_built": total * 4}


def _audio_one(task):
    """Worker: resample one clip to 16 kHz and cache it (float32 .npy)."""
    from cow.data.audio import load_wav_mono, resample

    fname, fsd_root, cdir = task
    path = os.path.join(fsd_root, "FSD50K.dev_audio", fname + ".wav")
    samples, sr = load_wav_mono(path)
    samples = resample(samples, sr, AUDIO_TARGET_SR)
    arr = samples.numpy().astype(np.float32)
    np.save(os.path.join(cdir, fname + ".npy"), arr)
    return int(arr.shape[0])


def audio_cache_lengths(fnames, data_root: str) -> np.ndarray:
    cdir = os.path.join(data_root, "derived", "E03", "audio16k")
    out = np.zeros(len(fnames), dtype=np.int64)
    for i, f in enumerate(fnames):
        out[i] = np.load(os.path.join(cdir, f + ".npy"), mmap_mode="r").shape[0]
    return out


class AudioDataset(Dataset):
    """Reads cached 16 kHz waveforms; crops with a precomputed offset."""

    def __init__(self, fnames, labels: np.ndarray, data_root: str,
                 target_samples: int, offsets: np.ndarray | None):
        self.fnames = list(fnames)
        self.labels = labels
        self.dir = os.path.join(data_root, "derived", "E03", "audio16k")
        self.target = int(target_samples)
        self.offsets = offsets

    def __len__(self):
        return len(self.fnames)

    def __getitem__(self, i):
        arr = np.load(os.path.join(self.dir, self.fnames[i] + ".npy"))
        target = self.target
        if arr.shape[0] < target:
            out = np.zeros(target, dtype=np.float32)
            out[: arr.shape[0]] = arr
        elif arr.shape[0] == target:
            out = arr
        else:
            # dev (no offsets): center crop, as data.load_audio_target
            off = (arr.shape[0] - target) // 2 if self.offsets is None \
                else int(self.offsets[i])
            out = arr[off:off + target]
        return (torch.from_numpy(np.ascontiguousarray(out)),
                torch.from_numpy(self.labels[i]))


# ----------------------------------------------------------------- sources


def _loader(dataset, order, batch_size, workers, pin_memory):
    return DataLoader(dataset, batch_size=batch_size, sampler=list(order),
                      num_workers=workers, pin_memory=pin_memory,
                      drop_last=False, persistent_workers=workers > 0,
                      prefetch_factor=4 if workers > 0 else None)


class VisionSource:
    """Cached vision batches (uint8 memmap + DataLoader workers)."""

    kind = "vision"

    def __init__(self, data_root, split, items, file_names, num_classes,
                 batch_size, workers=8, device="cpu", dev_batch_size=32):
        mm, index = load_vision_cache(data_root, split, [k for k, _ in items])
        self.keys = [k for k, _ in items]        # item ids in dataset order
        mm_path, _ = vision_cache_paths(data_root, split)
        self.dataset = VisionDataset(mm_path, index["shape"],
                                     vision_labels(items, num_classes))
        self.batch_size = batch_size
        self.dev_batch_size = dev_batch_size
        self.workers = workers
        self.pin = torch.device(device).type == "cuda"
        self.split = split
        self.n = len(items)

    def epoch(self, order):
        return _loader(self.dataset, order, self.batch_size, self.workers, self.pin)

    def dev(self):
        """Dev batches: 32 per batch, exactly as the synchronous evaluator."""
        return _loader(self.dataset, range(self.n), self.dev_batch_size,
                       self.workers, self.pin)

    def dev_ids(self):
        """Item ids in the order ``dev()`` yields them."""
        return list(self.keys)

    def __len__(self):
        return self.n


class AudioSource:
    """Cached 16 kHz waveforms; epochs reproduce the synchronous crop draws."""

    kind = "audio"

    def __init__(self, data_root, split, items, num_classes, batch_size,
                 target_seconds, workers=8, device="cpu", dev_batch_size=32):
        self.data_root = data_root
        self.fnames = [k for k, _ in items]
        self.keys = list(self.fnames)            # item ids in dataset order
        self.lengths = audio_cache_lengths(self.fnames, data_root)
        self.dataset = AudioDataset(self.fnames, vision_labels(items, num_classes),
                                    data_root, int(round(target_seconds * AUDIO_TARGET_SR)),
                                    offsets=None)
        self.batch_size = batch_size
        self.dev_batch_size = dev_batch_size
        self.workers = workers
        self.pin = torch.device(device).type == "cuda"
        self.split = split
        self.n = len(items)
        self.target = int(round(target_seconds * AUDIO_TARGET_SR))

    def _offsets(self, order, rng):
        """Crop offsets drawn in the synchronous path's order (train only)."""
        offsets = np.zeros(self.n, dtype=np.int64)
        for i in order:
            extra = int(self.lengths[i]) - self.target
            if extra > 0:
                offsets[i] = int(rng.integers(0, extra + 1))
        return offsets

    def epoch(self, order, rng=None):
        if rng is None:                       # dev: center crop, deterministic
            ds = AudioDataset(self.fnames, self.dataset.labels, self.data_root,
                              self.target, offsets=None)
        else:
            ds = AudioDataset(self.fnames, self.dataset.labels, self.data_root,
                              self.target, offsets=self._offsets(order, rng))
        return _loader(ds, order, self.batch_size, self.workers, self.pin)

    def dev(self):
        """Dev batches: 32 per batch, center crop (as the synchronous path)."""
        ds = AudioDataset(self.fnames, self.dataset.labels, self.data_root,
                          self.target, offsets=None)
        return _loader(ds, range(self.n), self.dev_batch_size, self.workers,
                       self.pin)

    def dev_ids(self):
        """Item ids in the order ``dev()`` yields them."""
        return list(self.keys)

    def __len__(self):
        return self.n
