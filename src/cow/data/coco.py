"""COCO 2017 splits and mask co-occurrence statistics (CPU only).

Class order (spec A "V-coco"): L3A VOC-first (``scut-zx/L3A@1067bbd``,
``coco_loader.py:14-32``), recorded in E00 verify.md. Base = first 40, then
4 increments of 10. A second (alphabetical) order is computed now but only used
in Stage 3.

Splits by image ID: train2017 is split 90/10 into train/dev by sha1 of the
image ID (last 2 hex digits mod 10 == 0 -> dev); val2017 is test.

Mask co-occurrence: for each base x inc1 pair, the fraction of train-split
images containing both classes in which their masks overlap or touch (binary
dilation 3 px with a 7x7 square structuring element).
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import torch
from PIL import Image, ImageDraw

COCO_VOC_CATS = [
    "airplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "dining table", "dog", "horse", "motorcycle", "person",
    "potted plant", "sheep", "couch", "train", "tv",
]

COCO_NONVOC_CATS = [
    "apple", "backpack", "banana", "baseball bat", "baseball glove", "bear",
    "bed", "bench", "book", "bowl", "broccoli", "cake", "carrot", "cell phone",
    "clock", "cup", "donut", "elephant", "fire hydrant", "fork", "frisbee",
    "giraffe", "hair drier", "handbag", "hot dog", "keyboard", "kite", "knife",
    "laptop", "microwave", "mouse", "orange", "oven", "parking meter", "pizza",
    "refrigerator", "remote", "sandwich", "scissors", "sink", "skateboard",
    "skis", "snowboard", "spoon", "sports ball", "stop sign", "suitcase",
    "surfboard", "teddy bear", "tennis racket", "tie", "toaster", "toilet",
    "toothbrush", "traffic light", "truck", "umbrella", "vase", "wine glass",
    "zebra",
]

COCO_ORDER_VOC_FIRST = COCO_VOC_CATS + COCO_NONVOC_CATS

DILATION_PX = 3


def coco_order_alphabetical(order: list[str] | None = None) -> list[str]:
    names = order if order is not None else COCO_ORDER_VOC_FIRST
    return sorted(names)


def coco_hash_split(image_id: int) -> str:
    """Return ``"dev"`` or ``"train"`` for a train2017 image id.

    sha1 of the decimal image-id string; last 2 hex digits mod 10 == 0 -> dev.
    """
    digest = hashlib.sha1(str(image_id).encode("utf-8")).hexdigest()
    return "dev" if int(digest[-2:], 16) % 10 == 0 else "train"


def load_coco_instances(ann_file: str, category_ids: set[int] | None = None) -> dict:
    """Load COCO instance annotations, optionally filtering to ``category_ids``.

    Returns ``{"cat_id2name", "name2cat_id", "image_sizes", "annotations",
    "images"}`` where ``image_sizes`` maps image id -> (h, w) and ``annotations``
    is the (filtered) list of raw annotation dicts.
    """
    with open(ann_file) as f:
        data = json.load(f)
    cat_id2name = {c["id"]: c["name"] for c in data["categories"]}
    name2cat_id = {c["name"]: c["id"] for c in data["categories"]}
    image_sizes = {img["id"]: (img["height"], img["width"]) for img in data["images"]}
    annotations = data["annotations"]
    if category_ids is not None:
        annotations = [a for a in annotations if a["category_id"] in category_ids]
    return {
        "cat_id2name": cat_id2name,
        "name2cat_id": name2cat_id,
        "image_sizes": image_sizes,
        "annotations": annotations,
        "images": data["images"],
    }


def polygons_to_mask(polygons: list, h: int, w: int) -> np.ndarray:
    """Rasterize a COCO polygon segmentation (list of polygons) to a bool mask."""
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)
    for poly in polygons:
        if len(poly) < 6:
            continue
        pts = [(poly[i], poly[i + 1]) for i in range(0, len(poly), 2)]
        d.polygon(pts, fill=255)
    return np.asarray(img, dtype=bool)


def rle_to_mask(counts: list[int], size: list[int]) -> np.ndarray:
    """Decode an uncompressed COCO RLE ``counts`` with ``size=[h, w]``."""
    h, w = size
    flat = np.zeros(h * w, dtype=np.uint8)
    pos = 0
    val = 0
    for c in counts:
        flat[pos:pos + c] = val
        pos += c
        val = 1 - val
    return flat.reshape((h, w), order="F").astype(bool)


def ann_to_mask(ann: dict, h: int, w: int) -> np.ndarray:
    seg = ann["segmentation"]
    if isinstance(seg, dict):
        return rle_to_mask(seg["counts"], seg["size"])
    if not seg:
        return np.zeros((h, w), dtype=bool)
    return polygons_to_mask(seg, h, w)


def _dilate(mask: np.ndarray, radius: int = DILATION_PX) -> np.ndarray:
    if not mask.any():
        return mask.copy()
    t = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    k = 2 * radius + 1
    out = torch.nn.functional.max_pool2d(t, kernel_size=k, stride=1, padding=radius)
    return out.squeeze().numpy() > 0


def compute_mask_cooccurrence(
    data: dict,
    base_names: list[str],
    inc_names: list[str],
    train_image_ids: set[int],
    limit_images: int | None = None,
    workers: int = 16,
) -> dict:
    """Mask co-occurrence scores for base x inc1 pairs on COCO train.

    ``data`` is the parsed ``instances_train2017.json`` dict. Returns a dict with
    ``counts`` (images containing both), ``touches`` (images where masks
    overlap/touch) and ``scores`` per ``(base, inc)`` pair.
    """
    import multiprocessing as mp

    name2cat_id = {c["name"]: c["id"] for c in data["categories"]}
    base_ids = {name2cat_id[n] for n in base_names}
    inc_ids = {name2cat_id[n] for n in inc_names}
    relevant = base_ids | inc_ids
    image_sizes = {img["id"]: (img["height"], img["width"]) for img in data["images"]}

    img2cats: dict[int, set[int]] = {}
    for a in data["annotations"]:
        if a["category_id"] not in relevant:
            continue
        img2cats.setdefault(a["image_id"], set()).add(a["category_id"])

    # Images containing at least one base and one inc1 class (qualifying), in the
    # train split only.
    qualifying = [
        iid for iid, cats in img2cats.items()
        if (cats & base_ids) and (cats & inc_ids) and iid in train_image_ids
    ]
    qualifying.sort()
    if limit_images is not None:
        qualifying = qualifying[:limit_images]
    qset = set(qualifying)

    # Store annotations (masks) only for qualifying images, to bound memory.
    img2anns: dict[int, list[dict]] = {}
    for a in data["annotations"]:
        if a["category_id"] not in relevant:
            continue
        iid = a["image_id"]
        if iid in qset:
            img2anns.setdefault(iid, []).append(a)
    del data

    # Pair -> image counts (independent of mask processing).
    cat2imgs: dict[int, set[int]] = {}
    for iid, cats in img2cats.items():
        if iid not in train_image_ids:
            continue
        for c in cats:
            if c in relevant:
                cat2imgs.setdefault(c, set()).add(iid)

    ctx = {
        "image_sizes": image_sizes,
        "img2anns": img2anns,
        "img2cats": img2cats,
        "base_ids": base_ids,
        "inc_ids": inc_ids,
    }

    if workers and workers > 1 and len(qualifying) > 200:
        chunks = np.array_split(np.asarray(qualifying, dtype=object), workers)
        with mp.get_context("fork").Pool(processes=workers, initializer=_init_worker, initargs=(ctx,)) as pool:
            touch_lists = pool.map(_process_images, [list(c) for c in chunks])
    else:
        _init_worker(ctx)
        touch_lists = [_process_images(qualifying)]

    touch_count: dict[tuple[int, int], int] = {}
    for lst in touch_lists:
        for (o, n) in lst:
            touch_count[(o, n)] = touch_count.get((o, n), 0) + 1

    counts: dict[tuple[int, int], int] = {}
    scores: dict[tuple[int, int], float | None] = {}
    id2name = {v: k for k, v in name2cat_id.items()}
    for o in sorted(base_ids):
        for n in sorted(inc_ids):
            both = len(cat2imgs.get(o, set()) & cat2imgs.get(n, set()))
            counts[(o, n)] = both
            if both > 0:
                scores[(o, n)] = touch_count.get((o, n), 0) / both
            else:
                scores[(o, n)] = None
    return {
        "counts": counts,
        "touches": touch_count,
        "scores": scores,
        "n_qualifying_images": len(img2cats),
        "name_to_id": name2cat_id,
        "id_to_name": id2name,
    }


_CTX: dict | None = None


def _init_worker(ctx: dict) -> None:
    global _CTX
    _CTX = ctx
    torch.set_num_threads(1)


def _process_images(image_ids: list[int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    ctx = _CTX
    for iid in image_ids:
        h, w = ctx["image_sizes"][iid]
        anns = ctx["img2anns"].get(iid, [])
        # Per-category union masks (dilated).
        dil: dict[int, np.ndarray] = {}
        raw: dict[int, np.ndarray] = {}
        for a in anns:
            cid = a["category_id"]
            if cid not in ctx["base_ids"] and cid not in ctx["inc_ids"]:
                continue
            m = ann_to_mask(a, h, w)
            if cid not in raw:
                raw[cid] = m
            else:
                raw[cid] = raw[cid] | m
        for cid in raw:
            dil[cid] = _dilate(raw[cid])
        base_present = [b for b in ctx["base_ids"] if b in raw]
        inc_present = [n for n in ctx["inc_ids"] if n in raw]
        for b in base_present:
            for n in inc_present:
                if (dil[b] & raw[n]).any() or (dil[n] & raw[b]).any():
                    out.append((b, n))
    return out
