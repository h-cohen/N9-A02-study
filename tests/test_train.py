"""Tests for E03 phase-1 training logic (metrics, leakage guard, plain forward)."""

import numpy as np
import pytest
import torch

from cow.train.metrics import average_precision, macro_map, class_balanced_brier
from cow.train import data as td


def test_average_precision_perfect_and_random():
    assert average_precision([1, 0], [0.9, 0.1]) == 1.0
    # perfectly ranked positives above negatives -> AP = 1.0
    assert average_precision([1, 0, 1, 0], [0.9, 0.1, 0.7, 0.3]) == 1.0
    # interleaved ranking -> AP = mean precision at each positive
    assert average_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.6]) == pytest.approx(0.8333333)
    # no positives -> 0
    assert average_precision([0, 0, 0], [0.9, 0.5, 0.1]) == 0.0


def test_macro_map_skips_undefined_classes():
    scores = np.array([[0.9, 0.1], [0.1, 0.9]])
    labels = np.array([[1, 0], [0, 1]])
    assert macro_map(scores, labels) == 1.0
    # a third class with no positives is skipped, not counted as 0.
    scores3 = np.array([[0.9, 0.1, 0.5], [0.1, 0.9, 0.5]])
    labels3 = np.array([[1, 0, 0], [0, 1, 0]])
    assert macro_map(scores3, labels3) == 1.0


def test_class_balanced_brier_bounds():
    # perfect predictions -> brier ~ 0
    scores = np.array([[10.0, -10.0], [-10.0, 10.0]])
    labels = np.array([[1, 0], [0, 1]])
    assert class_balanced_brier(scores, labels) < 1e-4
    # all-zero logits, one positive and one negative per class -> ~0.25
    scores = np.array([[0.0, 0.0], [0.0, 0.0]])
    labels = np.array([[1, 0], [0, 1]])
    assert class_balanced_brier(scores, labels) == pytest.approx(0.25, abs=1e-4)


def test_label_vec():
    vec = td._label_vec(["a", "b", "c"], {"a", "c"})
    assert vec.tolist() == [1.0, 0.0, 1.0]
    assert td._label_vec(["a"], set()).tolist() == [0.0]


def test_guard_path_rejects_test_markers(tmp_path):
    for marker in ("eval.csv", "eval_audio", "FSD50K.eval",
                   "instances_val2017", "val2017"):
        with pytest.raises(RuntimeError):
            td._guard_path(f"/data/x/{marker}/file")
    # train/dev paths pass.
    td._guard_path("/data/x/FSD50K.ground_truth/dev.csv")
    td._guard_path("/data/x/FSD50K.dev_audio/a.wav")
    td._guard_path("/data/x/coco/annotations/instances_train2017.json")
    td._guard_path("/data/x/coco/train2017/000.jpg")


def test_no_test_split_access(monkeypatch, tmp_path):
    """Building train+dev item lists must never open a test-split file."""
    import builtins

    bad = ["eval.csv", "eval_audio", "FSD50K.eval", "instances_val2017", "val2017"]
    real_open = builtins.open

    def guarded(fn, *a, **k):
        p = str(a[0]) if a else str(k.get("file", ""))
        assert not any(b in p for b in bad), f"test-split access: {p}"
        return real_open(fn, *a, **k)

    monkeypatch.setattr(builtins, "open", guarded)

    streams = {
        "phase_clips": {"0": {"clips": {"a": ["Organ"]}}},
        "audio": {"classes": [{"name": "Organ", "role": "base"}],
                  "stems": {"Organ": {"train": ["a"]}}},
        "vision": {"classes": [{"name": "airplane", "role": "base"}],
                   "splits": {"train": [], "dev": []}},
    }
    items = td.audio_phase1_items(streams, "train")
    assert items[0][0] == "a"
    assert items[0][1].tolist() == [1.0]

    fsd = tmp_path / "fsd"
    (fsd / "FSD50K.ground_truth").mkdir(parents=True)
    (fsd / "FSD50K.ground_truth" / "dev.csv").write_text(
        "fname,labels,mids,split\nx,Organ,,val\n")
    items = td.audio_phase1_items(streams, "dev", fsd_root=str(fsd))
    assert [k for k, _ in items] == ["x"]


def test_dev_sets_keep_all_negative_inputs():
    """Dev item lists include inputs with no base label (all-zero vectors)."""
    from cow.train.data import audio_phase1_items, vision_phase1_items

    streams = {
        "phase_clips": {"0": {"clips": {}}},
        "audio": {"classes": [{"name": "Organ", "role": "base"}],
                  "stems": {"Organ": {"train": []}}},
        "vision": {"classes": [{"name": "airplane", "role": "base"}],
                   "splits": {"train": [1], "dev": [2, 3]}},
    }
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "FSD50K.ground_truth"
        p.mkdir(parents=True)
        (p / "dev.csv").write_text(
            "fname,labels,mids,split\na,Organ,,val\nb,Other,,val\n")
        items = audio_phase1_items(streams, "dev", fsd_root=d)
    assert len(items) == 2
    assert [k for k, _ in items] == ["a", "b"]
    assert items[1][1].tolist() == [0.0]

    vitems = vision_phase1_items(streams, "dev", "/unused",
                                 img2cats={2: {"airplane"}}, file_names={})
    assert [i for i, _ in vitems] == [2, 3]
    assert vitems[1][1].tolist() == [0.0]


def test_assert_tokens_rejects_wrong_count():
    """The token-count assertion fires instead of silently truncating."""
    import torch as _torch
    from cow.diag.common import assert_tokens

    class _BB:
        def front_end(self, x):
            n = 7
            return _torch.zeros(1, n, 4), None, None

    with pytest.raises(AssertionError):
        assert_tokens(_BB(), "vision", None)


# ------------------------------------------------ plain forward == versioned


@pytest.fixture(scope="module", params=["beats", "vit"])
def trained_bb(request):
    """A Variant-A model after 2 real training steps (a smoke checkpoint)."""
    from cow import fixtures
    from cow.backbones import wrap_backbone
    from cow.loaders import load_beats, load_vit
    from cow.train.trainer import train

    torch.manual_seed(0)
    np.random.seed(0)
    if request.param == "beats":
        model, _, _ = load_beats("cpu")
    else:
        model, _ = load_vit("cpu")
    bb = wrap_backbone(model)
    raw, n = fixtures.make_input(bb, 0, short=True)
    raw = raw.expand(4, *raw.shape[1:]).clone()
    labels = (torch.arange(4)[:, None] % 3 == torch.arange(6)[None, :]).float()

    def load_input(_i):
        return raw[_i]

    items = [(i, labels[i].numpy()) for i in range(4)]
    res = train({
        "bb": bb, "device": "cpu", "variant": "A", "seed": 0,
        "train_items": items, "dev_items": items, "load_input": load_input,
        "num_classes": 6, "n_tokens": n, "epochs": 1, "batch_size": 2,
        "rank": 8, "lr_lora": 1e-3, "lr_head": 1e-3, "weight_decay": 1e-2,
        "smoke": True, "amp": False,
    })
    return bb, res["model"], raw, n


def test_plain_forward_matches_versioned_fp64(trained_bb):
    """The plain training forward equals the P=1 versioned pass in fp64 (1e-6)."""
    from cow.maps import init_version_map
    from cow.train.model import plain_forward
    from cow.versioned import versioned_forward

    bb, model, raw, n = trained_bb
    model = model.double()
    bb.model.double()
    raw = raw.double()
    V = init_version_map(1, n, 1, device="cpu")
    with torch.no_grad():
        plain = plain_forward(bb, model._params(), raw)
        vers = torch.cat([versioned_forward(bb, model._params(), None, V,
                                            head_mode="register",
                                            h0=bb.front_end(raw[i:i + 1])[0])[0]
                          for i in range(raw.shape[0])], dim=0)
    assert plain.shape == vers.shape == (4, model.num_classes)
    diff = float((plain - vers).abs().max())
    assert diff < 1e-6, f"plain vs versioned max |diff| = {diff:.3e}"


def test_plain_forward_batched_equals_per_item(trained_bb):
    """Batched plain forward == per-item plain forward (fp32 training path)."""
    from cow.train.model import plain_forward

    bb, model, raw, n = trained_bb
    bb.model.float()
    model.float()
    raw = raw.float()
    with torch.no_grad():
        batched = plain_forward(bb, model._params(), raw)
        single = torch.cat([plain_forward(bb, model._params(), raw[i:i + 1])
                            for i in range(raw.shape[0])], dim=0)
    assert torch.allclose(batched, single, atol=1e-5)


def test_dev_eval_front_end_is_fp32(trained_bb, monkeypatch):
    """Dev-eval features come from an fp32 front end, exactly as in training."""
    from cow.train.trainer import _evaluate

    bb, model, raw, n = trained_bb
    bb.model.float()
    model.float()
    seen = []
    real_front_end = bb.front_end

    def spy(x, *a, **k):
        seen.append((x.dtype, torch.is_autocast_enabled()))
        return real_front_end(x, *a, **k)

    monkeypatch.setattr(bb, "front_end", spy)
    items = [(i, np.zeros(6, dtype=np.float32)) for i in range(4)]
    _evaluate(model, bb, items, lambda i: raw[i], n, "cpu", "A", amp=True)
    assert seen, "front end was not called"
    for dtype, autocast in seen:
        assert dtype == torch.float32
        assert not autocast, "front end ran inside bf16 autocast"
