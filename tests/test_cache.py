"""Cache-vs-loader bitwise equality and batch-source ordering (E03).

The preprocessed caches must reproduce the synchronous loaders exactly: for 200
random items the cached vision tensor (after normalization) and the cached audio
waveform must be bitwise equal to ``data.load_vision_tensor`` /
``data.load_audio_target``.
"""

import json
import os

import numpy as np
import pytest
import torch

from cow.train import cache as tc
from cow.train import data as td

pytestmark = pytest.mark.skipif(not os.environ.get("N9_DATA"),
                                reason="needs N9_DATA (E03 data root)")


def _repo_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def streams():
    return td.read_streams(os.path.join(_repo_root(), "experiments"))


def test_vision_cache_bitwise_equal_to_loader(streams, tmp_path):
    data_root = os.environ["N9_DATA"]
    coco_root = os.path.join(data_root, "coco")
    _img2cats, file_names = td.load_coco_base_labels(coco_root, streams)
    items = td.vision_phase1_items(streams, "dev", coco_root)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(items), size=200, replace=False)

    mm_path, _idx_path = tc.vision_cache_paths(data_root, "dev")
    if os.path.exists(mm_path):
        mm, index = tc.load_vision_cache(data_root, "dev", [k for k, _ in items])
        keys = index["keys"]
        pos_of = {k: p for p, k in enumerate(keys)}
        mm_src = mm
    else:  # small local build keeps the test self-contained
        keys = [items[i][0] for i in idx]
        meta = tc.build_vision_cache(str(tmp_path), "dev", keys, file_names,
                                     coco_root, workers=8)
        mm_src = np.memmap(
            os.path.join(str(tmp_path), "derived", "E03", "cache", "vision_dev.npy"),
            mode="r", dtype=np.uint8, shape=tuple(meta["shape"]))
        pos_of = {k: p for p, k in enumerate(keys)}

    n_checked = 0
    for i in idx:
        iid = items[i][0]
        if iid not in pos_of:
            continue
        cached = torch.from_numpy(np.asarray(mm_src[pos_of[iid]]))
        cached = cached.permute(2, 0, 1).float() / 255.0
        cached = (cached - tc.VIT_MEAN) / tc.VIT_STD
        live = td.load_vision_tensor(iid, coco_root, file_names[iid])
        assert cached.shape == live.shape == (3, 224, 224)
        assert torch.equal(cached, live), f"image {iid} not bitwise equal"
        n_checked += 1
    assert n_checked >= 100, n_checked


def test_audio_cache_bitwise_equal_to_loader(streams):
    data_root = os.environ["N9_DATA"]
    fsd_root = os.path.join(data_root, "fsd50k")
    items = td.audio_phase1_items(streams, "dev", fsd_root=fsd_root)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(items), size=200, replace=False)
    for i in idx:
        fname = items[i][0]
        cached = np.load(os.path.join(data_root, "derived", "E03", "audio16k",
                                      fname + ".npy"))
        live = td.load_audio_16k(fname, fsd_root, data_root)
        assert cached.dtype == live.dtype == np.float32
        assert np.array_equal(cached, live), f"clip {fname} not bitwise equal"
        # center-cropped waveform, as the dev loader builds it
        a = td.load_audio_target(fname, fsd_root, data_root, crop="center")
        b = _cached_audio_target(cached, a.shape[0])
        assert torch.equal(a, b), f"clip {fname} cropped waveform differs"


def _cached_audio_target(arr, target):
    """The AudioDataset logic for a fixed target (center crop / pad)."""
    if arr.shape[0] < target:
        out = np.zeros(target, dtype=np.float32)
        out[: arr.shape[0]] = arr
    elif arr.shape[0] == target:
        out = arr
    else:
        off = (arr.shape[0] - target) // 2
        out = arr[off:off + target]
    return torch.from_numpy(np.ascontiguousarray(out))


def test_vision_source_batches_follow_order(streams, tmp_path):
    """DataLoader batches == the synchronous stack of the same items."""
    data_root = os.environ["N9_DATA"]
    coco_root = os.path.join(data_root, "coco")
    _img2cats, file_names = td.load_coco_base_labels(coco_root, streams)
    items = td.vision_phase1_items(streams, "dev", coco_root)
    mm_path, _ = tc.vision_cache_paths(data_root, "dev")
    if not os.path.exists(mm_path):
        pytest.skip("vision cache not built")
    src = tc.VisionSource(data_root, "dev", items, file_names, 40, batch_size=16,
                          workers=2, device="cpu")
    order = list(range(32))
    got = []
    for raw, lab in src.epoch(order):
        got.append((raw, lab))
    assert len(got) == 2
    for b, (raw, lab) in enumerate(got):
        idxs = order[b * 16:(b + 1) * 16]
        want = torch.stack([td.load_vision_tensor(items[j][0], coco_root,
                                                  file_names[items[j][0]])
                            for j in idxs])
        assert torch.equal(raw, want)
        assert torch.equal(lab, torch.stack([torch.from_numpy(items[j][1])
                                             for j in idxs]))


def test_audio_source_crop_offsets_match_loader(streams):
    """The source's precomputed crop offsets equal the loader's rng draws."""
    data_root = os.environ["N9_DATA"]
    fsd_root = os.path.join(data_root, "fsd50k")
    items = td.audio_phase1_items(streams, "train")[:24]
    fnames = [k for k, _ in items]
    target = 10.0
    # synchronous reference: the same rng, same call order
    rng_ref = np.random.default_rng(0)
    order = list(range(len(items)))
    rng_ref.shuffle(order)
    ref = [td.load_audio_target(k, fsd_root, data_root, target_seconds=target,
                                crop="random", rng=rng_ref) for k in
           [fnames[j] for j in order]]
    src = tc.AudioSource(data_root, "train", items, 30, 8, target, workers=2,
                         device="cpu")
    rng_src = np.random.default_rng(0)
    order2 = list(range(len(items)))
    rng_src.shuffle(order2)
    got = []
    for w, _ in src.epoch(order2, rng=rng_src):
        got.extend([w[i] for i in range(w.shape[0])])
    assert order == order2
    assert len(got) == len(ref)
    for k, (a, b) in enumerate(zip(ref, got)):
        assert torch.equal(a, b), f"item {k} waveform differs"


# ------------------------------------------------- dev-evaluation regression


def test_dev_evaluation_uses_dev_items(streams, tmp_path, monkeypatch):
    """Regression: dev eval must iterate the DEV items, not the train source.

    Uses a miniature vision cache for 32 val images and a stubbed forward, so
    only the item routing / label plumbing is under test.
    """
    import torch as _t

    import cow.train.trainer as TR

    data_root = os.environ["N9_DATA"]
    coco_root = os.path.join(data_root, "coco")
    _img2cats, file_names = td.load_coco_base_labels(coco_root, streams)
    dev = td.vision_phase1_items(streams, "dev", coco_root)[:32]
    train = td.vision_phase1_items(streams, "train", coco_root)[:32]
    tc.build_vision_cache(str(tmp_path), "dev", [k for k, _ in dev], file_names,
                          coco_root, workers=4)

    src = tc.VisionSource(str(tmp_path), "dev", dev, file_names, 40, 8, workers=0)
    assert src.dev_ids() == [k for k, _ in dev]

    class _BB:
        def front_end(self, raw):
            return _t.zeros(raw.shape[0], 4, 3), None, None

    monkeypatch.setattr(TR, "plain_forward",
                        lambda bb, p, raw, h0=None, keep=None: _t.zeros(raw.shape[0], 40))
    class _Model(_t.nn.Module):
        def _params(self):
            return object()
    ids = []
    model = _Model()
    scores, labels = TR._evaluate(model, _BB(), dev, lambda k: None, 4, "cpu", "A",
                                  amp=False, source=src, ids_out=ids)
    assert ids == [k for k, _ in dev]
    assert len(ids) == len(dev)
    assert len(set(ids) & {k for k, _ in train}) == 0
    base = td.vision_base_classes(streams)
    dev_split = set(streams["vision"]["splits"]["dev"])
    train_split = set(streams["vision"]["splits"]["train"])
    for i, (k, lab) in enumerate(dev[:8]):
        assert k in dev_split and k not in train_split
        want = td._label_vec(base, _img2cats.get(k, set()))
        assert np.array_equal(labels[i], want)
    assert scores.shape == (len(dev), 40)

    # A source built on the train list must be rejected for dev evaluation.
    tc.build_vision_cache(str(tmp_path), "train", [k for k, _ in train],
                          file_names, coco_root, workers=4)
    train_src = tc.VisionSource(str(tmp_path), "train", train, file_names, 40, 8,
                                workers=0)
    with pytest.raises(AssertionError):
        TR._evaluate(model, _BB(), dev, lambda k: None, 4, "cpu", "A",
                     amp=False, source=train_src)


def test_audio_dev_source_ids_and_labels(streams):
    """Audio dev source yields val clips with dev.csv labels (no train leak)."""
    data_root = os.environ["N9_DATA"]
    fsd_root = os.path.join(data_root, "fsd50k")
    dev = td.audio_phase1_items(streams, "dev", fsd_root=fsd_root)[:32]
    train = td.audio_phase1_items(streams, "train")
    src = tc.AudioSource(data_root, "dev", dev, 30, 8, 10.0, workers=0)
    assert src.dev_ids() == [k for k, _ in dev]
    assert len(set(src.dev_ids()) & {k for k, _ in train}) == 0
    gt = td._read_dev_gt(fsd_root)
    base = td.audio_base_classes(streams)
    for k, lab in dev[:16]:
        assert gt[k]["split"] == "val"
        assert np.array_equal(lab, td._label_vec(base, gt[k]["labels"] & set(base)))
