"""Build phase-2 train caches for G2 timing/training (CPU, idempotent).

- vision: uint8 memmap cache under $N9_DATA/derived/E03/cache/vision_p2_train.*
  for the 21,934 phase-2 train images (inc1 >=1 label, train split only).
- audio: ensure 16 kHz cached waveforms for the 1,195 phase-2 train clips
  (reuses the E03 audio16k cache directory; only missing clips are resampled).
"""

from __future__ import annotations

import json
import os
import time

from cow.train import cache as tc
from cow.train import data as td
from cow.train import phase2_data as p2d

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.dirname(EXP_DIR)


def main():
    streams = td.read_streams(EXP_ROOT)
    data_root = os.environ["N9_DATA"]
    t0 = time.time()
    # vision
    coco_root = os.path.join(data_root, "coco")
    img2new, _, file_names = p2d.load_coco_labels(coco_root, streams, 1)
    train_items = p2d.vision_phase2_items(streams, "train", coco_root,
                                          img2new, file_names, 1)
    keys = [k for k, _ in train_items]
    mm_path, idx_path = tc.vision_cache_paths(data_root, "p2_train")
    need = True
    if os.path.exists(mm_path) and os.path.exists(idx_path):
        with open(idx_path) as f:
            idx = json.load(f)
        need = idx.get("keys") != [int(k) for k in keys]
    if need:
        print(f"building vision_p2_train ({len(keys)} items)...", flush=True)
        tc.build_vision_cache(data_root, "p2_train", keys, file_names,
                              coco_root, workers=16)
    else:
        print("vision_p2_train cache already present")
    # audio
    fsd_root = os.path.join(data_root, "fsd50k")
    atrain = p2d.audio_phase2_items(streams, "train")
    fnames = [k for k, _ in atrain]
    info = tc.ensure_audio_cache(fnames, fsd_root, data_root, workers=16)
    print("audio cache:", json.dumps(info))
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
