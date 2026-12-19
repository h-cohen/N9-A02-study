"""Role-ID guard for E01 composition manifests.

Fails when any role's source ID is blank on any checked row (future
confirmatory experiments must record old source, new source, background/host,
donor, etc.).  Reads manifest CSV metadata only; never opens audio/image
content or test annotations.
"""

from __future__ import annotations

import csv


AUDIO_FACTORIAL_REQUIRED = ("family_id", "o_source", "n_source", "bg_source")
AUDIO_OVERHANG_REQUIRED = ("family_id", "o_source", "n_source")
VISION_REQUIRED = ("family_id", "kind", "donor_image", "target_image")


def _blank(v):
    return v is None or str(v).strip() == ""


def invalid_role_rows(rows, modality):
    """Return issue dicts for rows with a blank required role/source ID."""
    issues = []
    if modality == "audio":
        required = AUDIO_FACTORIAL_REQUIRED
    elif modality == "audio_overhang":
        required = AUDIO_OVERHANG_REQUIRED
    elif modality == "vision":
        required = VISION_REQUIRED
    else:
        raise ValueError(f"unknown modality {modality!r}")
    for i, row in enumerate(rows):
        req = list(required)
        if modality == "vision" and row.get("kind") == "old_absent":
            # host/background image of the old-absent composite
            req = req + ["absent_image"]
        missing = [c for c in req if _blank(row.get(c))]
        if missing:
            issues.append({
                "row": int(i),
                "split": row.get("split", ""),
                "family_id": row.get("family_id", ""),
                "kind": row.get("kind", ""),
                "missing": missing,
            })
    return issues


def validate_manifest_rows(rows, modality, split=None):
    """Validate rows, optionally restricted to one split (e.g. 'dev')."""
    if split is not None:
        rows = [r for r in rows if r.get("split") == split]
    issues = invalid_role_rows(rows, modality)
    return {
        "modality": modality,
        "split": split or "all",
        "n_rows": int(len(rows)),
        "n_issues": int(len(issues)),
        "ok": bool(not issues),
        "examples": issues[:5],
        "missing_counts": _missing_counts(issues),
    }


def _missing_counts(issues):
    out = {}
    for it in issues:
        key = (it.get("split", ""), it.get("kind", ""))
        for col in it["missing"]:
            d = out.setdefault(f"{key[0]}|{key[1]}", {})
            d[col] = d.get(col, 0) + 1
    return out


def validate_manifest_csv(path, modality, split=None):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return validate_manifest_rows(rows, modality, split=split)
