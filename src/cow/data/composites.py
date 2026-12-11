"""Vision composite generation for E01 part B (CPU only).

Implements spec B "Vision composites" / §4.3: a new-class (inc1) instance is
pasted with its COCO mask (3-pixel feather) onto an image containing an old
(base) instance, at 5-40% coverage, with occlusion binned 0% / 1-30% / 30-60%,
plus old-absent composites. The input is resized to 224 on the shorter side and
center-cropped (the exact transform is recorded). Per 16x16 patch we record the
visible-old-pixel fraction, a boundary/interior label (residual old evidence
above 10% of the patch area) and the O-orc owner (pasted mask above 50% of the
patch).

All operations are deterministic functions of recorded parameters, so a
composite can be recomputed bit-identically (the part B identity fixture).
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

RES = 224
PATCH = 16
FEATHER_PX = 3
COVERAGE = (0.05, 0.40)
OCCLUSION_BINS = [(0.0, 0.0), (0.01, 0.30), (0.30, 0.60)]


def resize_array(arr: np.ndarray, size: tuple[int, int], interp) -> np.ndarray:
    mode = "L" if arr.ndim == 2 else "RGB"
    img = Image.fromarray(arr.astype(np.uint8), mode=mode)
    return np.asarray(img.resize(size, interp))


def transform_to_224(image: np.ndarray, mask: np.ndarray | None = None) -> tuple:
    """Resize shorter side to 224 and center-crop.

    ``image`` is HxWx3 uint8; ``mask`` is HxW bool (optional). Returns the
    transformed image (and mask) plus the exact transform ``(scale, crop_y,
    crop_x, orig_h, orig_w)``.
    """
    h, w = image.shape[:2]
    scale = RES / float(min(h, w))
    hs, ws = int(round(h * scale)), int(round(w * scale))
    img_r = resize_array(image, (ws, hs), Image.BILINEAR)
    cy = (hs - RES) // 2
    cx = (ws - RES) // 2
    img_c = img_r[cy:cy + RES, cx:cx + RES]
    if mask is not None:
        m_r = resize_array(mask.astype(np.uint8) * 255, (ws, hs), Image.NEAREST)
        m_c = (m_r[cy:cy + RES, cx:cx + RES] > 127).astype(bool)
        return img_c, (scale, cy, cx, h, w), m_c
    return img_c, (scale, cy, cx, h, w)


def feather_mask(mask: np.ndarray, feather_px: int = FEATHER_PX) -> np.ndarray:
    """Return a float alpha mask in [0, 1] feathered over ``feather_px``."""
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.float32)
    m = (mask.astype(np.uint8) * 255)
    blurred = Image.fromarray(m, mode="L").filter(ImageFilter.GaussianBlur(feather_px))
    return np.asarray(blurred).astype(np.float32) / 255.0


def paste_with_feather(
    target: np.ndarray, donor: np.ndarray, mask: np.ndarray, x: int, y: int, feather_px: int = FEATHER_PX
) -> np.ndarray:
    """Paste ``donor`` onto ``target`` at ``(x, y)`` using a feathered ``mask``.

    Deterministic: recomputing with the same arguments is bit-identical.
    """
    ht, wt = target.shape[:2]
    hd, wd = donor.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(wt, x + wd), min(ht, y + hd)
    out = target.copy().astype(np.float32)
    if x2 <= x1 or y2 <= y1:
        return out.astype(np.uint8)
    alpha = feather_mask(mask, feather_px)[y1 - y:y1 - y + (y2 - y1), x1 - x:x1 - x + (x2 - x1)][..., None]
    region = donor[y1 - y:y1 - y + (y2 - y1), x1 - x:x1 - x + (x2 - x1)]
    out[y1:y2, x1:x2] = out[y1:y2, x1:x2] * (1.0 - alpha) + region * alpha
    return np.rint(out).clip(0, 255).astype(np.uint8)


def per_patch_records(
    old_mask: np.ndarray, pasted_mask: np.ndarray, res: int = RES, patch: int = PATCH
) -> dict:
    """Per 16x16 patch records for a composite.

    Returns arrays over the (res//patch) x (res//patch) grid: visible-old
    fraction, boundary flag (visible old > 10% of patch area), O-orc owner
    (pasted mask > 50% of patch).
    """
    n = res // patch
    old = old_mask.astype(bool)
    pasted = pasted_mask.astype(bool)
    visible_old = old & (~pasted)
    vis = np.zeros((n, n), dtype=np.float32)
    owner = np.zeros((n, n), dtype=np.uint8)
    for i in range(n):
        for j in range(n):
            pm = pasted[i * patch:(i + 1) * patch, j * patch:(j + 1) * patch]
            vo = visible_old[i * patch:(i + 1) * patch, j * patch:(j + 1) * patch]
            area = patch * patch
            vis[i, j] = float(vo.sum()) / area
            owner[i, j] = 1 if (float(pm.sum()) / area) > 0.5 else 0
    boundary = (vis > 0.10).astype(np.uint8)
    return {"visible_old_frac": vis, "boundary": boundary, "o_orc_owner": owner}


def _occlusion(old_mask: np.ndarray, pasted_mask: np.ndarray) -> float:
    old_area = int(old_mask.sum())
    if old_area == 0:
        return 0.0
    return float((old_mask & pasted_mask).sum()) / old_area


def place_donor(
    old_mask: np.ndarray,
    donor_mask: np.ndarray,
    coverage: float,
    occlusion_bin: tuple[float, float],
    rng: np.random.Generator,
    max_attempts: int = 200,
) -> tuple[int, int, np.ndarray, float] | None:
    """Resize donor mask to ``coverage`` and search a paste position whose
    occlusion of the old instance falls in ``occlusion_bin``.

    Returns ``(x, y, resized_donor_mask, actual_occlusion)`` or ``None``.
    """
    res = old_mask.shape[0]
    target_area = res * res
    scale = np.sqrt(coverage * target_area / max(1, int(donor_mask.sum())))
    # Resize donor mask (nearest) to hit coverage; also its bbox for crop.
    hd, wd = donor_mask.shape
    scale = min(scale, (res - 1) / max(1, hd), (res - 1) / max(1, wd))
    hnew, wnew = max(1, int(round(hd * scale))), max(1, int(round(wd * scale)))
    dm = resize_array(donor_mask.astype(np.uint8) * 255, (wnew, hnew), Image.NEAREST) > 127
    lo, hi = occlusion_bin
    for _ in range(max_attempts):
        x = int(rng.integers(0, max(1, res - wnew + 1)))
        y = int(rng.integers(0, max(1, res - hnew + 1)))
        pm = np.zeros((res, res), dtype=bool)
        pm[y:y + hnew, x:x + wnew] = dm
        occ = _occlusion(old_mask, pm)
        if lo <= occ <= hi:
            return x, y, dm, occ
    return None


def make_composite(
    target_224: np.ndarray,
    old_mask_224: np.ndarray,
    donor_rgb: np.ndarray,
    donor_mask: np.ndarray,
    coverage: float,
    occlusion_bin: tuple[float, float],
    rng: np.random.Generator,
    max_attempts: int = 200,
) -> dict | None:
    """Build one composite by pasting a resized donor instance onto ``target_224``.

    Returns ``{"composite", "pasted_mask", "x", "y", "size", "occlusion"}`` or
    ``None`` if no position satisfied the occlusion bin.
    """
    res = target_224.shape[0]
    area = max(1, int(donor_mask.sum()))
    scale = np.sqrt(coverage * res * res / area)
    hd, wd = donor_mask.shape
    # Cap so the resized instance still fits within the 224 canvas.
    scale = min(scale, (res - 1) / max(1, hd), (res - 1) / max(1, wd))
    hnew, wnew = max(1, int(round(hd * scale))), max(1, int(round(wd * scale)))
    donor_r = resize_array(donor_rgb, (wnew, hnew), Image.BILINEAR)
    mask_r = resize_array(donor_mask.astype(np.uint8) * 255, (wnew, hnew), Image.NEAREST) > 127
    lo, hi = occlusion_bin
    for _ in range(max_attempts):
        x = int(rng.integers(0, max(1, res - wnew + 1)))
        y = int(rng.integers(0, max(1, res - hnew + 1)))
        pm = np.zeros((res, res), dtype=bool)
        pm[y:y + hnew, x:x + wnew] = mask_r
        occ = _occlusion(old_mask_224, pm)
        if lo <= occ <= hi:
            comp = paste_with_feather(target_224, donor_r, mask_r, x, y)
            return {"composite": comp, "pasted_mask": pm, "x": x, "y": y,
                    "size": (wnew, hnew), "occlusion": occ, "coverage": coverage}
    return None
