"""Build the E03 input caches (CPU only, <=16 processes).

Vision: uint8 ``[N, 224, 224, 3]`` memmap per split under
``$N9_DATA/derived/E03/cache/`` (E01 transform applied once).
Audio: complete the resample-once 16 kHz waveform cache.

Usage (separate CPU job; do not run on a GPU):
    uv run --env-file .env python experiments/E03_phase1_diag/build_caches.py \
        --streams vision audio --workers 16
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.dirname(EXP_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))

import numpy as np  # noqa: E402

from cow.train import data as td  # noqa: E402
from cow.train import cache as tc  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--streams", nargs="+", default=["vision", "audio"],
                   choices=["vision", "audio"])
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--target-seconds", type=float, default=10.0)
    return p.parse_args()


def main():
    args = parse_args()
    assert args.workers <= 16, "cache build must use at most 16 processes"
    data_root = os.environ["N9_DATA"]
    streams = td.read_streams(EXP_ROOT)
    out = {}
    t_all = time.time()

    if "vision" in args.streams:
        coco_root = os.path.join(data_root, "coco")
        _img2cats, file_names = td.load_coco_base_labels(coco_root, streams)
        for split in ("train", "dev"):
            items = td.vision_phase1_items(streams, split, coco_root)
            keys = [k for k, _ in items]
            t0 = time.time()
            index = tc.build_vision_cache(data_root, split, keys, file_names,
                                          coco_root, workers=args.workers)
            mm_path, _ = tc.vision_cache_paths(data_root, split)
            size = os.path.getsize(mm_path)
            out[f"vision_{split}"] = {
                "path": mm_path, "n": len(keys),
                "bytes": size, "gb": round(size / 1e9, 2),
                "build_seconds": round(time.time() - t0, 1),
            }
            print(json.dumps({f"vision_{split}": out[f"vision_{split}"]}), flush=True)

    if "audio" in args.streams:
        fsd_root = os.path.join(data_root, "fsd50k")
        fnames = []
        for split in ("train", "dev"):
            items = td.audio_phase1_items(
                streams, split, fsd_root=fsd_root if split == "dev" else None)
            fnames.extend([k for k, _ in items])
        fnames = list(dict.fromkeys(fnames))
        t0 = time.time()
        rec = tc.ensure_audio_cache(fnames, fsd_root, data_root,
                                    workers=args.workers,
                                    target_seconds=args.target_seconds)
        total = sum(os.path.getsize(os.path.join(rec["dir"], f + ".npy"))
                    for f in fnames)
        out["audio"] = {"dir": rec["dir"], "n": len(fnames),
                        "n_built": rec["n_built"],
                        "gb": round(total / 1e9, 2),
                        "build_seconds": round(time.time() - t0, 1)}
        print(json.dumps({"audio": out["audio"]}), flush=True)

    out["total_seconds"] = round(time.time() - t_all, 1)
    path = os.path.join(EXP_DIR, "cache_manifest.json")
    old = {}
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
    old.update(out)
    with open(path + ".tmp", "w") as f:
        json.dump(old, f, indent=2)
    os.replace(path + ".tmp", path)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    sys.exit(main())
