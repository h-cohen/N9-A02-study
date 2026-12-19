"""Phase-2 stream loaders for G2 (current-phase labels only, dev-only).

COCO B40-C10 phase 2 = inc1 (10 new classes); FSD50K phase 2 = inc1 (5 new
classes).  Training items follow the phase-1 rule: an input is in the phase
train list iff it carries at least one current-phase label; labels are
restricted to the current phase (old objects remain in the image/clip but are
unlabelled and never enter the loss).  Dev uses the whole dev split with labels
restricted to the current phase (all-zero vectors are negatives), exactly like
phase-1 dev.  The test split is never opened: all annotation reads go through
``cow.train.data._guard_path`` (instances_train2017.json / train2017 and
FSD50K dev.csv / dev_audio only).
"""

from __future__ import annotations

import json
import os

from cow.train import data as td


def new_classes(streams: dict, stream: str, phase: int = 1) -> list[str]:
    role = f"inc{phase}"
    return [c["name"] for c in streams[stream]["classes"] if c["role"] == role]


def vision_new_classes(streams: dict, phase: int = 1) -> list[str]:
    return new_classes(streams, "vision", phase)


def audio_new_classes(streams: dict, phase: int = 1) -> list[str]:
    return new_classes(streams, "audio", phase)


def load_coco_new_labels(coco_root: str, streams: dict, phase: int = 1):
    """``({image_id: {new_class_names}}, {image_id: file_name})`` from train2017 only."""
    img2new, _, file_names = load_coco_labels(coco_root, streams, phase)
    return img2new, file_names


def load_coco_labels(coco_root: str, streams: dict, phase: int = 1):
    """Load new- and base-class image labels and file names in one train2017 read.

    Returns ``(img2new, img2base, file_names)``; never opens the val/test files.
    """
    ann = os.path.join(coco_root, "annotations", "instances_train2017.json")
    with td._open_text(ann) as f:
        data = json.load(f)
    new = set(vision_new_classes(streams, phase))
    base = set(td.vision_base_classes(streams))
    wanted = new | base
    name2id = {c["name"]: c["id"] for c in data["categories"]}
    id2name = {v: k for k, v in name2id.items()}
    wanted_ids = {name2id[n] for n in wanted}
    file_names = {img["id"]: img["file_name"] for img in data["images"]}
    img2new: dict[int, set] = {}
    img2base: dict[int, set] = {}
    for a in data["annotations"]:
        cid = a["category_id"]
        if cid not in wanted_ids:
            continue
        nm = id2name[cid]
        if nm in new:
            img2new.setdefault(a["image_id"], set()).add(nm)
        if nm in base:
            img2base.setdefault(a["image_id"], set()).add(nm)
    return img2new, img2base, file_names


def vision_phase2_items(streams: dict, split: str, coco_root: str,
                        img2cats=None, file_names=None, phase: int = 1):
    """``[(image_id, label_vec), ...]`` for phase-2 train/dev (new classes only)."""
    new = vision_new_classes(streams, phase)
    if img2cats is None or file_names is None:
        img2cats, file_names = load_coco_new_labels(coco_root, streams, phase)
    ids = streams["vision"]["splits"][split]
    items = []
    for iid in ids:
        cats = img2cats.get(iid)
        if split != "dev" and not cats:
            continue
        items.append((iid, td._label_vec(new, cats or set())))
    return items


def audio_phase2_items(streams: dict, split: str, fsd_root: str | None = None,
                       phase: int = 1):
    """``[(fname, label_vec), ...]`` for phase-2 audio train/dev (new classes)."""
    new = audio_new_classes(streams, phase)
    new_set = set(new)
    if split == "train":
        clips = streams["phase_clips"][str(phase)]["clips"]
        out = []
        for fname, labels in clips.items():
            out.append((fname, td._label_vec(new, set(labels) & new_set)))
        return out
    gt = td._read_dev_gt(fsd_root)
    items = []
    for fname, row in gt.items():
        if row["split"] != "val":
            continue
        items.append((fname, td._label_vec(new, row["labels"] & new_set)))
    return items
