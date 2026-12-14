"""Re-render the **dev** vision families of E01 part B to record the old-absent
host image id (``vision_families.csv`` gains an ``absent_image`` column).

Manifest-only change: the composited pixels must not change.  The script
re-renders the dev vision families exactly as ``build.run_part_b`` does (same
seeds, pools and order), hashing a sample of 200 composites before/after and
asserting the bytes match.  ``test``-split rows are copied verbatim (with an
empty ``absent_image``) and val2017 is never opened.

Usage:
    uv run --env-file .env python experiments/E03_phase1_diag/rerecord_absent_hosts.py \
        [--sample 200] [--workers 16]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys

import numpy as np

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.dirname(EXP_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments", "E01_compositions"))
sys.path.insert(0, REPO_ROOT)

import build as B  # noqa: E402  (experiments/E01_compositions/build.py)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sample", type=int, default=200)
    p.add_argument("--workers", type=int, default=16)
    return p.parse_args()


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dev_pools(coco_root, streams):
    """COCO pools restricted to the dev split (train2017 only)."""
    data = json.load(open(os.path.join(coco_root, "annotations",
                                       "instances_train2017.json")))
    dev_ids = set(streams["vision"]["splits"]["dev"])
    name2id = {c["name"]: c["id"] for c in data["categories"]}
    relevant = set(name2id.values())
    cat2imgs, img2anns = {}, {}
    image_sizes, file_names = {}, {}
    for img in data["images"]:
        if img["id"] in dev_ids:
            image_sizes[img["id"]] = (img["height"], img["width"])
            file_names[img["id"]] = (img["file_name"],)
    for a in data["annotations"]:
        if a["image_id"] not in dev_ids or a["category_id"] not in relevant:
            continue
        cat2imgs.setdefault(a["category_id"], set()).add(a["image_id"])
        img2anns.setdefault(a["image_id"], []).append(a)
    return {"cat2imgs": {"dev": cat2imgs}, "name2id": name2id,
            "img2anns": {"dev": img2anns}, "image_sizes": {"dev": image_sizes},
            "file_names": {"dev": file_names}, "all_ids": {"dev": dev_ids}}


def main():
    args = parse_args()
    data_root = os.environ["N9_DATA"]
    coco_root = os.path.join(data_root, "coco")
    derived = os.path.join(data_root, "derived", "E01")
    streams = json.load(open(os.path.join(EXP_ROOT, "E01_compositions", "streams.json")))
    pairs = json.load(open(os.path.join(EXP_ROOT, "E01_compositions", "pairs.json")))
    csv_path = os.path.join(EXP_ROOT, "E01_compositions", "vision_families.csv")

    with open(csv_path, newline="") as f:
        old_rows = list(csv.DictReader(f))
    old_cols = list(old_rows[0].keys())
    n_dev = 40  # run_part_b's non-smoke dev family count

    vc = _dev_pools(coco_root, streams)
    imgdir = os.path.join(coco_root, "train2017")
    vision_sel = [tuple(x.split("|")) for x in
                  pairs["vision"]["overlapping"] + pairs["vision"]["separable"]]

    def pools_for(o, n):
        seed = B.R.family_seed((o, n), "dev", -1)
        donor = B._seeded_shuffle(sorted(vc["cat2imgs"]["dev"].get(vc["name2id"][n], set())), seed)
        host = B._seeded_shuffle(sorted(vc["cat2imgs"]["dev"].get(vc["name2id"][o], set())), seed)
        o_imgs = vc["cat2imgs"]["dev"].get(vc["name2id"][o], set())
        absent = B._seeded_shuffle(sorted(vc["all_ids"]["dev"] - o_imgs), seed)
        return donor, host, absent

    tasks = []
    for (o, n) in vision_sel:
        donor, host, absent = pools_for(o, n)
        if not donor or not host or len(donor) * len(host) < n_dev:
            print(f"skip pair {o}|{n} (pools too small: donor={len(donor)} "
                  f"host={len(host)})")
            continue
        for idx in range(n_dev):
            tasks.append((o, n, "dev", idx, donor[idx % len(donor)],
                          host[idx % len(host)],
                          absent[idx % len(absent)] if absent else None, imgdir))
    print(f"re-rendering {len(tasks)} dev vision families")

    # Hash the composites we are about to overwrite (sample + every old_absent).
    before = {}
    for row in old_rows:
        if row["split"] != "dev":
            continue
        for suffix in (".png", "_patches.npz"):
            p = os.path.join(row["out_dir"], row["kind"] + suffix)
            before[p] = _sha(p)

    import multiprocessing as mp
    B._vision_init(vc, derived)
    rows = []
    with mp.get_context("fork").Pool(processes=args.workers,
                                    initializer=B._vision_init,
                                    initargs=(vc, derived)) as pool:
        for chunk in pool.imap_unordered(B._vision_worker, tasks, chunksize=4):
            rows.extend(chunk)
    print(f"rendered {len(rows)} rows")

    after = {p: _sha(p) for p in before}
    changed = [p for p in before if before[p] != after[p]]
    assert not changed, f"{len(changed)} composites changed, e.g. {changed[:3]}"

    old_by_key = {(r["family_id"], r["kind"]): r for r in old_rows if r["split"] == "dev"}
    assert len(old_by_key) == len(rows), (len(old_by_key), len(rows))
    new_cols = old_cols + ["absent_image"]
    rows_by_key = {(r["family_id"], r["kind"]): r for r in rows}
    assert len(rows_by_key) == len(rows), "duplicate (family_id, kind) rows"
    assert len(old_by_key) == len(rows), (len(old_by_key), len(rows))
    # Preserve the original CSV row order (multiprocessing returns unordered).
    new_rows = []
    for r in old_rows:
        if r["split"] != "dev":
            new_rows.append({**{c: r[c] for c in old_cols}, "absent_image": ""})
            continue
        fresh = rows_by_key[(r["family_id"], r["kind"])]
        for c in old_cols:
            assert str(r[c]) == str(fresh[c]), (c, r[c], fresh[c], r["family_id"])
        new_rows.append({c: fresh[c] for c in new_cols})

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=new_cols)
        w.writeheader()
        w.writerows(new_rows)

    n_absent = sum(1 for r in new_rows if r["kind"] == "old_absent")
    n_with_host = sum(1 for r in new_rows if r["kind"] == "old_absent" and r["absent_image"])
    print(json.dumps({
        "rows": len(new_rows), "dev_rows": len(rows),
        "hashed_files": len(before), "changed_files": len(changed),
        "old_absent_rows": n_absent, "old_absent_with_host": n_with_host,
        "columns": new_cols,
    }, indent=2))


if __name__ == "__main__":
    main()
