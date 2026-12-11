"""FSD50K ground truth, vocabulary, metadata and stream construction.

The spec's gap-filling rules (RESEARCH.md 2026-12-11) are implemented here and
are binding:

- **Stem** for class c: a clip whose label set, after removing the ancestors of
  c in the FSD50K vocabulary hierarchy, is exactly {c}. Equivalently, the clip's
  label set has exactly one leaf label and that leaf is c.
- **Splits**: train = FSD50K dev ``train``, dev = FSD50K dev ``val``, test =
  FSD50K eval (never re-split).
- **Class selection**: eligible = leaf classes with >=30 train / >=10 dev / >=10
  test stems; ranked by train stem count, top 50, then randomly ordered with
  numpy seed 0 into base (30) + 4 increments of 5.
- **Backgrounds**: clips >=10 s whose smeared label set shares nothing with the
  50 stream classes, their ancestors or their descendants.
"""

from __future__ import annotations

import csv
import json
import os
import wave

import numpy as np

from .ontology import Hierarchy

# Eligibility thresholds (spec A "Class selection (50 classes)").
MIN_TRAIN_STEMS = 30
MIN_DEV_STEMS = 10
MIN_TEST_STEMS = 10
N_CLASSES = 50
N_BASE = 30
N_INC = 5
RNG_SEED = 0


def load_vocabulary(root: str) -> list[tuple[str, str]]:
    """Return ``[(name, mid), ...]`` for the 200 FSD50K classes (index order)."""
    path = os.path.join(root, "FSD50K.ground_truth", "vocabulary.csv")
    rows = []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            rows.append((row[1], row[2]))
    return rows


def load_ground_truth(root: str) -> dict[str, dict]:
    """Return ``{fname: {"labels": set[str], "mids": set[str], "split": str}}``.

    ``split`` is ``"train"`` / ``"val"`` for dev clips and ``"test"`` for eval
    clips (eval.csv has no split column).
    """
    gt: dict[str, dict] = {}
    dev = os.path.join(root, "FSD50K.ground_truth", "dev.csv")
    with open(dev, newline="") as f:
        for row in csv.DictReader(f):
            gt[row["fname"]] = {
                "labels": set(row["labels"].split(",")),
                "mids": set(row["mids"].split(",")),
                "split": row["split"],
            }
    evl = os.path.join(root, "FSD50K.ground_truth", "eval.csv")
    with open(evl, newline="") as f:
        for row in csv.DictReader(f):
            gt[row["fname"]] = {
                "labels": set(row["labels"].split(",")),
                "mids": set(row["mids"].split(",")),
                "split": "test",
            }
    return gt


def load_clip_info(root: str, split: str) -> dict[str, dict]:
    """Return ``{fname: {"uploader": str, "license": str, ...}}``.

    ``split`` is ``"dev"`` or ``"eval"``.
    """
    name = "dev_clips_info_FSD50K.json" if split == "dev" else "eval_clips_info_FSD50K.json"
    with open(os.path.join(root, "FSD50K.metadata", name)) as f:
        return json.load(f)


def _wav_duration(path: str) -> float:
    with wave.open(path, "rb") as w:
        return w.getnframes() / w.getframerate()


def read_durations(root: str, fnames: list[str], audio_dir: str, workers: int = 16) -> dict[str, float]:
    """Return ``{fname: seconds}`` by reading WAV headers only (no audio decode)."""
    import multiprocessing as mp

    paths = [(fname, os.path.join(root, audio_dir, fname + ".wav")) for fname in fnames]
    with mp.Pool(processes=workers) as pool:
        durations = pool.map(_wav_duration, [p for _, p in paths])
    return {fname: d for (fname, _), d in zip(paths, durations)}


def minimal_labels(labels: set[str], hierarchy: Hierarchy) -> set[str]:
    """The leaf labels present in a clip's smeared label set."""
    mins = set()
    for l in labels:
        kids = hierarchy.children[l] & labels
        if not kids:
            mins.add(l)
    return mins


def compute_stems(gt: dict[str, dict], hierarchy: Hierarchy) -> dict[str, dict[str, list[str]]]:
    """Return ``{class_name: {"train": [fnames], "dev": [fnames], "test": [fnames]}}``.

    A clip is a stem for c iff its minimal (leaf) label set is exactly {c}.
    """
    stems: dict[str, dict[str, list[str]]] = {}
    for name in hierarchy.names:
        stems[name] = {"train": [], "dev": [], "test": []}
    for fname, row in gt.items():
        mins = minimal_labels(row["labels"], hierarchy)
        if len(mins) == 1:
            c = next(iter(mins))
            bucket = {"train": "train", "val": "dev", "test": "test"}[row["split"]]
            stems[c][bucket].append(fname)
    for name in hierarchy.names:
        for bucket in ("train", "dev", "test"):
            stems[name][bucket].sort()
    return stems


def select_stream_classes(
    stems: dict[str, dict[str, list[str]]],
    hierarchy: Hierarchy,
    n_classes: int = N_CLASSES,
    n_base: int = N_BASE,
    n_inc: int = N_INC,
    seed: int = RNG_SEED,
) -> tuple[list[str], list[str]]:
    """Return ``(ordered_classes, eligible_classes)``.

    ``ordered_classes`` has ``n_classes`` classes shuffled with ``numpy`` seed
    ``seed``: the first ``n_base`` are the base, then 4 increments of ``n_inc``.
    """
    eligible = [
        name
        for name in hierarchy.leaves
        if len(stems[name]["train"]) >= MIN_TRAIN_STEMS
        and len(stems[name]["dev"]) >= MIN_DEV_STEMS
        and len(stems[name]["test"]) >= MIN_TEST_STEMS
    ]
    eligible.sort(key=lambda name: (-len(stems[name]["train"]), name))
    top = eligible[:n_classes]
    rng = np.random.default_rng(seed)
    order = list(top)
    rng.shuffle(order)
    return order, eligible


def restrict_labels(labels: set[str], classes: set[str]) -> set[str]:
    """Restrict a smeared label set to ``classes``.

    Labels are already ancestor-propagated (smeared) by FSD50K, so restricting a
    clip's labels to the phase class set is an intersection: a clip whose leaf is
    an ancestor of a class in ``classes`` keeps that ancestor label.
    """
    return labels & classes


def background_pool(
    gt: dict[str, dict],
    durations: dict[str, float],
    hierarchy: Hierarchy,
    stream_classes: list[str],
    min_duration: float = 10.0,
) -> dict[str, list[str]]:
    """Return ``{"train": [fnames], "dev": [fnames], "test": [fnames]}`` of clips
    >= ``min_duration`` s whose smeared label set shares nothing with the stream
    classes, their ancestors or their descendants."""
    forbidden: set[str] = set(stream_classes)
    for c in stream_classes:
        forbidden |= hierarchy.ancestors[c]
        forbidden |= hierarchy.descendants[c]

    pools = {"train": [], "dev": [], "test": []}
    for fname, row in gt.items():
        if durations.get(fname, 0.0) < min_duration:
            continue
        if row["labels"] & forbidden:
            continue
        bucket = {"train": "train", "val": "dev", "test": "test"}[row["split"]]
        pools[bucket].append(fname)
    for bucket in pools:
        pools[bucket].sort()
    return pools


def source_disjointness(gt: dict[str, dict], clip_info: dict[str, dict]) -> dict:
    """Report uploader and Freesound-ID overlap between the three splits.

    ``clip_info`` must map every fname to a dict with an ``uploader`` key. The
    uploader lookup must already be joined for dev and eval clips (see
    ``build.py``).
    """
    buckets = {"train": set(), "val": set(), "test": set()}
    uploader_buckets = {"train": set(), "val": set(), "test": set()}
    for fname, row in gt.items():
        buckets[row["split"]].add(fname)
        info = clip_info.get(fname)
        if info is not None and info.get("uploader"):
            uploader_buckets[row["split"]].add(info["uploader"])

    def overlap(a: set, b: set) -> int:
        return len(a & b)

    return {
        "n_train": len(buckets["train"]),
        "n_dev": len(buckets["val"]),
        "n_test": len(buckets["test"]),
        # Freesound IDs (filenames) are unique per clip, hence 0 by construction.
        "freesound_id_overlap_train_dev": overlap(buckets["train"], buckets["val"]),
        "freesound_id_overlap_dev_test": overlap(buckets["train"] | buckets["val"], buckets["test"]),
        "uploader_overlap_train_dev": overlap(uploader_buckets["train"], uploader_buckets["val"]),
        "uploader_overlap_dev_test": overlap(
            uploader_buckets["train"] | uploader_buckets["val"], uploader_buckets["test"]
        ),
    }
