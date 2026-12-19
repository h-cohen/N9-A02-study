"""Fast G2 phase-2 tests (arm maths, masks, metrics, data helpers).

Uses tiny synthetic backbones on CPU (no backbone downloads); the full
packed/versioned equivalence on the real backbones is exercised by the B5
and retention scripts/smoke runs.
"""

import os
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.use_deterministic_algorithms(True)

from cow.arms import masks as M  # noqa: E402
from cow.arms.phase2_model import (  # noqa: E402
    base_forward_states, b5_forward, init_adapter, phase2_forward,
    precompute_phase1_weights,
)
from cow.backbones import BeatsBackbone  # noqa: E402
from cow.maps import init_version_map, apply_action, FORK  # noqa: E402
from cow.params import make_params, precompute_lora, PROJ_KEYS, proj_dims  # noqa: E402
from cow.versioned import versioned_forward  # noqa: E402


class _TinyAttn(nn.Module):
    def __init__(self, hd, H):
        super().__init__()
        self.grep_linear = nn.Linear(hd, 8)
        self.grep_a = nn.Parameter(torch.ones(1, H, 1, 1))


class _TinyLayer(nn.Module):
    def __init__(self, hd, H):
        super().__init__()
        self.self_attn = _TinyAttn(hd, H)


class _TinyEncoder(nn.Module):
    def __init__(self, n_layers, hd, H):
        super().__init__()
        self.layers = nn.ModuleList([_TinyLayer(hd, H) for _ in range(n_layers)])


class TinyBackbone(nn.Module):
    def __init__(self, kind="vit", dim=8, ffn=16, layers=2, heads=2):
        super().__init__()
        self.kind = kind
        self.dim = dim
        self.ffn_dim = ffn
        self.num_layers = layers
        self.num_heads = heads
        self.head_dim = dim // heads
        self.pre_norm = (kind == "vit")
        self.deep_norm_alpha = 1.0
        self.subtract_max = (kind == "beats")
        self.alpha = 32.0 if kind == "beats" else 1.0
        self.scale = self.head_dim ** -0.5
        self.W = nn.ParameterDict()
        self.b = nn.ParameterDict()
        for l in range(layers):
            for key in PROJ_KEYS:
                out_d, in_d = proj_dims(key, dim, ffn)
                name = f"{l}_{key}"
                self.W[name] = nn.Parameter(torch.randn(out_d, in_d) * 0.1)
                self.b[name] = nn.Parameter(torch.randn(out_d) * 0.01)
        self.an = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])
        self.mn = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])
        self.fn = nn.LayerNorm(dim)
        self.encoder = _TinyEncoder(layers, self.head_dim, heads)
        self.rel_bias_weight = nn.Parameter(torch.randn(32, heads) * 0.01)
        self.num_buckets = 32
        self.max_distance = 128
        self.model = SimpleNamespace(encoder=self.encoder)

    def proj(self, layer, key):
        name = f"{layer}_{key}"
        return self.W[name], self.b[name]

    def attn_norm(self, layer):
        return self.an[layer]

    def mlp_norm(self, layer):
        return self.mn[layer]

    def final_norm(self):
        return self.fn

    def act(self, x):
        return F.gelu(x)

    def register_init(self, gen, scale, dtype=torch.float32):
        return torch.randn(self.dim, generator=gen, dtype=dtype) * scale

    # BEATs helpers (used when kind == "beats")
    _bucket = BeatsBackbone._bucket

    def raw_relative_bias(self, q_pos, k_pos):
        return BeatsBackbone.raw_relative_bias(self, q_pos, k_pos)

    def attention_bias(self, layer, q_pos, k_pos, q_scaled):
        if self.kind != "beats":
            return None
        return BeatsBackbone.attention_bias(self, layer, q_pos, k_pos, q_scaled)


def _setup(kind, seed=0, dtype=torch.float64):
    torch.manual_seed(seed)
    np.random.seed(seed)
    bb = TinyBackbone(kind).to(dtype)
    p1 = make_params(bb, P=1, rank=4, num_classes=3, adapter_mode="cumulative",
                     seed=seed, dtype=dtype)
    return bb, p1


def _adapter(bb, num_new=5, seed=0, dtype=torch.float64):
    a = init_adapter(bb, dim=bb.dim, num_classes=num_new, rank=4, seed=seed,
                     use_lora=True, use_register=True, n_memory=0,
                     use_policy=False)
    a = a.to(dtype)
    # deterministic non-trivial phase-2 register/head values
    g = torch.Generator().manual_seed(seed + 99)
    with torch.no_grad():
        a.register.copy_(torch.randn(a.register.shape, generator=g, dtype=dtype) * 0.02)
        for p in a.head.parameters():
            p.copy_(torch.randn(p.shape, generator=g, dtype=dtype) * 0.02)
    return a


def _move_params(p1, device):
    for k in list(p1.loras):
        p1.loras[k] = [(A.to(device), B.to(device)) for A, B in p1.loras[k]]
    p1.registers = [r.to(device) for r in p1.registers]
    p1.heads = p1.heads.to(device)
    return p1


def _p2_cow_params(p1, adapter):
    loras = {}
    for key in PROJ_KEYS:
        A1, B1 = p1.loras[key][0]
        A2, B2 = adapter.lora_A[key], adapter.lora_B[key]
        loras[key] = [(A1, B1), (A2, B2)]
    regs = [p1.registers[0], adapter.register.to(p1.registers[0].dtype)]
    return loras, regs


@pytest.mark.parametrize("kind", ["vit", "beats"])
def test_cow_forward_matches_versioned_fp64(kind):
    bb, p1 = _setup(kind, seed=0)
    adapter = _adapter(bb, seed=1)
    fw = precompute_phase1_weights(bb, p1)
    B, n = 2, 6
    g = torch.Generator().manual_seed(42)
    h0 = torch.randn(B, n, bb.dim, generator=g, dtype=torch.float64)
    mask = torch.zeros(B, n, dtype=torch.bool)
    mask[0, [0, 3, 4]] = True
    mask[1, [1, 5]] = True
    z = phase2_forward(bb, fw, p1, adapter, h0, mask=mask, mode="cow")
    from cow.params import CowParams
    loras, regs = _p2_cow_params(p1, adapter)
    heads = torch.nn.ModuleList([p1.heads[0], adapter.head])
    params2 = CowParams(2, 4, bb.dim, bb.ffn_dim, adapter.num_classes,
                        "cumulative", loras, regs, heads)
    for b in range(B):
        V = init_version_map(1, n, 2)
        pos = torch.nonzero(mask[b], as_tuple=False).squeeze(-1)
        apply_action(V[0], pos, phase=2, action=FORK)
        ref = versioned_forward(bb, params2, None, V, head_mode="register",
                                h0=h0[b:b + 1])[1]
        diff = float((z[b:b + 1] - ref).abs().max())
        assert diff < 1e-6, (kind, b, diff)


@pytest.mark.parametrize("kind", ["vit", "beats"])
def test_zero_fork_and_b5_packed_versioned(kind):
    bb, p1 = _setup(kind, seed=2)
    adapter = _adapter(bb, seed=3)
    fw = precompute_phase1_weights(bb, p1)
    B, n = 1, 5
    h0 = torch.randn(B, n, bb.dim, generator=torch.Generator().manual_seed(7),
                     dtype=torch.float64)
    mask = torch.tensor([[False, True, False, False, True]])
    z_cow = phase2_forward(bb, fw, p1, adapter, h0, mask=mask, mode="cow")
    z_v = b5_forward(bb, p1, adapter, h0, mask=mask, path="versioned")
    z_p = b5_forward(bb, p1, adapter, h0, mask=mask, path="packed")
    assert float((z_cow - z_v).abs().max()) < 1e-6
    assert float((z_cow - z_p).abs().max()) < 1e-6
    # zero forks: B2/B4 F=0 coincide
    z0 = phase2_forward(bb, fw, p1, adapter, h0,
                        mask=torch.zeros(B, n, dtype=torch.bool), mode="zero")
    z4 = phase2_forward(bb, fw, p1, adapter, h0,
                        mask=torch.zeros(B, n, dtype=torch.bool), mode="append")
    assert float((z0 - z4).abs().max()) < 1e-10


def test_base_path_matches_intact_phase1_fp64():
    """The frozen base path + phase-1 head equals the P=1 versioned pass."""
    bb, p1 = _setup("vit", seed=4)
    fw = precompute_phase1_weights(bb, p1)
    n = 5
    h0 = torch.randn(2, n, bb.dim, generator=torch.Generator().manual_seed(8),
                     dtype=torch.float64)
    st = base_forward_states(bb, fw, p1, h0)
    head = p1.heads[0]
    z = head(st[:, -1, :].to(head.fc1_weight.dtype))
    V = init_version_map(1, n, 1)
    ref = torch.cat([versioned_forward(bb, p1, None, V, head_mode="register",
                                       h0=h0[b:b + 1])[0] for b in range(2)], dim=0)
    assert float((z - ref).abs().max()) < 1e-6


def test_memory_mode_forward_and_grad():
    """B3 memory tokens are trainable keys; forward is finite with gradients."""
    bb, p1 = _setup("vit", seed=5)
    adapter = init_adapter(bb, dim=bb.dim, num_classes=5, rank=4, seed=6,
                           use_lora=True, use_register=True, n_memory=3,
                           use_policy=False).to(torch.float64)
    with torch.no_grad():
        for p in adapter.parameters():
            p.add_(torch.randn_like(p) * 0.01)
    fw = precompute_phase1_weights(bb, p1)
    h0 = torch.randn(2, 5, bb.dim, generator=torch.Generator().manual_seed(9),
                     dtype=torch.float64)
    z = phase2_forward(bb, fw, p1, adapter, h0, mode="memory")
    assert z.shape == (2, 5) and torch.isfinite(z).all()
    z.sum().backward()
    assert adapter.memory.grad is not None
    assert float(adapter.memory.grad.abs().sum()) > 0.0


def test_append_mode_with_forks_forward_and_grad():
    """B4 appended private copies: forward finite and private states trainable."""
    bb, p1 = _setup("vit", seed=5)
    adapter = _adapter(bb, seed=6)
    fw = precompute_phase1_weights(bb, p1)
    h0 = torch.randn(2, 5, bb.dim, generator=torch.Generator().manual_seed(9),
                     dtype=torch.float64)
    mask = torch.tensor([[True, False, True, False, False],
                         [False, True, False, False, True]])
    z = phase2_forward(bb, fw, p1, adapter, h0, mask=mask, mode="append")
    assert z.shape == (2, 5) and torch.isfinite(z).all()
    z.sum().backward()
    assert adapter.register.grad is not None


def test_masks_are_stable_paired_and_policy_avoids_nonpositive():
    a = M.random_action_mask(0, "img-1", 20, [0, 1, 2, 4, 8, 16], epoch=3)
    b = M.random_action_mask(0, "img-1", 20, [0, 1, 2, 4, 8, 16], epoch=3)
    assert np.array_equal(a, b)
    c = M.eval_mask(0, "img-1", 20, 8)
    assert c.sum() == 8
    assert np.array_equal(c, M.eval_mask(0, "img-1", 20, 8))
    # different item -> different mask (with overwhelming probability)
    d = M.eval_mask(0, "img-2", 20, 8)
    assert not np.array_equal(c, d)
    scores = np.array([0.1, -1.0, 0.5, 0.0, 0.5])
    pm = M.policy_mask(scores, 4)
    # only positive entries, top-4 budget is not filled with non-positive scores
    assert pm.tolist() == [True, False, True, False, True]
    assert M.policy_mask(np.array([-1.0, 0.0]), 2).sum() == 0


def test_policy_features_shape_and_finite():
    from cow.arms.phase2_model import policy_features
    bb = TinyBackbone("vit", dim=8)
    h0 = torch.randn(2, 9, 8)
    f = policy_features(bb, h0, (3, 3))
    assert f.shape == (2, 9, 16)
    assert torch.isfinite(f).all()
    # mean neighbourhood of a constant field equals the constant
    const = torch.ones(1, 9, 8)
    f2 = policy_features(bb, const, (3, 3))
    assert torch.allclose(f2[..., 8:], torch.ones(1, 9, 8))


def test_new_and_history_metrics():
    from cow.train.phase2 import new_class_metrics, history_metrics
    scores = np.array([[2.0, -2.0], [-2.0, 2.0]])
    labels = np.array([[1, 0], [0, 1]])
    m = new_class_metrics(scores, labels)
    assert m["new_macro_map"] == pytest.approx(1.0)
    assert m["new_brier"] < 0.05
    assert m["new_brier_class_balanced_n"] == 2
    h = history_metrics(scores, scores.copy(), labels)
    assert h["hist_logit_drift_max_abs"] == 0.0
    assert h["hist_equality_rate_bitwise"] == 1.0
    assert h["hist_pred_agreement"] == 1.0
    assert h["hist_pred_topk_agreement"] == 1.0
    assert h["hist_equality_rate_noisefloor"] == 1.0
    assert h["hist_macro_map_deployed"] == pytest.approx(1.0)
    # prediction agreement is thresholded cell-wise, independent of logit drift
    h2 = history_metrics(np.array([[0.01, -2.0]]), np.array([[2.0, -2.0]]),
                         np.array([[1, 0]]))
    assert h2["hist_pred_agreement"] == 1.0
    assert h2["hist_equality_rate_noisefloor"] == 0.0


def test_phase2_label_restriction_synthetic():
    from cow.train import phase2_data as p2d
    streams = {
        "audio": {"classes": [
            {"name": "a", "role": "base"}, {"name": "b", "role": "inc1"}]},
        "phase_clips": {"1": {"clips": {"f1": ["b"], "f2": []}}},
        "vision": {"classes": [
            {"name": "cat", "role": "base"}, {"name": "kite", "role": "inc1"}],
            "splits": {"train": [1, 2], "dev": [2, 3]}},
    }
    items = p2d.audio_phase2_items(streams, "train")
    assert items[0][0] == "f1" and items[0][1].tolist() == [1.0]
    vitems = p2d.vision_phase2_items(
        streams, "train", "/unused", img2cats={1: {"kite"}}, file_names={})
    assert [i for i, _ in vitems] == [1]
    assert vitems[0][1].tolist() == [1.0]
    dv = p2d.vision_phase2_items(
        streams, "dev", "/unused", img2cats={2: {"kite"}}, file_names={})
    assert [i for i, _ in dv] == [2, 3]
    assert dv[1][1].tolist() == [0.0]


@pytest.mark.parametrize("arm", ["B0", "B1", "B2", "B3", "B4", "B6", "B7", "B8"])
def test_history_metrics_no_drift_all_arms(arm, monkeypatch):
    """Historical mAP/drift/equality are produced with the phase-1 head and
    equal 'no drift' (within fp32 implementation noise) for all arms B0-B8 on
    a tiny model (B3 includes memory tokens; B4 includes appended forks)."""
    from cow.arms.registry import arm_info
    from cow.maps import init_version_map
    from cow.train import phase2 as P2
    from cow.versioned import versioned_forward

    bb, p1 = _setup("vit", seed=10, dtype=torch.float32)
    fw = precompute_phase1_weights(bb, p1)
    info = arm_info(arm)
    adapter = init_adapter(
        bb, dim=bb.dim, num_classes=2, rank=4, seed=11,
        use_lora=bool(info["lora"]), use_register=bool(info["register"]),
        n_memory=(2 if arm == "B3" else 0),
        use_policy=bool(info["policy"])).to(torch.float32)
    g = torch.Generator().manual_seed(12)
    with torch.no_grad():
        for p in adapter.parameters():
            p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.02)
    # tiny front end: raw input already holds [B, n, d] token features
    bb.front_end = lambda raw: (raw, None, None)

    def _ref_plain(bb_, p1_, raw, p=1, h0=None, keep=None):
        assert p == 1
        n = h0.shape[1]
        V = init_version_map(1, n, 1, device=h0.device)
        return torch.cat([
            versioned_forward(bb_, p1_, None, V, head_mode="register",
                              h0=h0[b:b + 1])[0]
            for b in range(h0.shape[0])], dim=0)

    monkeypatch.setattr(P2, "plain_forward", _ref_plain)

    B, n = 4, 5
    raws = torch.randn(B, n, bb.dim, generator=torch.Generator().manual_seed(13),
                       dtype=torch.float32)
    dev_items = [(f"item{i}", np.array([1.0, 0.0])) for i in range(B)]
    old_dev_items = [
        (f"item{i}", np.array([1.0, 0.0, 0.0]) if i % 2 == 0
         else np.array([0.0, 1.0, 1.0])) for i in range(B)]
    raw_map = {f"item{i}": raws[i] for i in range(B)}

    def _load_dev_input(k):
        return raw_map[k]

    cfg = {"seed": 0, "budgets": [0, 1, 2, 4, 8, 16], "selection_F": 4,
           "amp": False, "workers": 0, "history_batch_size": 2,
           "grid_shape": [1, n], "policy_exploration": 0.2}
    hist, hinfo = P2.compute_history_subset(
        arm, info, bb, fw, p1, adapter, cfg, dev_items, old_dev_items,
        None, _load_dev_input, "cpu", n_sub=B, eval_f=4)
    for key in ("hist_macro_map_deployed", "hist_macro_map_intact",
                "hist_logit_drift_mean_abs", "hist_logit_drift_max_abs",
                "hist_pred_agreement", "hist_pred_topk_agreement",
                "hist_equality_rate_noisefloor",
                "hist_equality_rate_bitwise", "hist_equality_rate_numeric"):
        assert key in hist, key
    assert np.isfinite(hist["hist_macro_map_deployed"])
    assert hist["hist_macro_map_deployed"] == pytest.approx(
        hist["hist_macro_map_intact"])
    assert hist["hist_logit_drift_max_abs"] < 1e-4
    assert hist["hist_pred_agreement"] == 1.0
    assert hist["hist_pred_topk_agreement"] == 1.0
    assert hist["hist_equality_rate_noisefloor"] == 1.0
    assert hist["hist_equality_rate_noisefloor_tol"] == 1e-3
    assert hinfo["history_n_inputs"] == B


def test_flops_counters_and_b8_single_pass():
    """FLOPs convention: MA*2, attention included; B8 is one pass over n+1
    states with M_2 (no base+extra double count)."""
    from cow.train.phase2 import state_metrics
    cfg = {"dim": 768, "ffn_dim": 3072, "num_layers": 12}
    d, ffn, L = cfg["dim"], cfg["ffn_dim"], cfg["num_layers"]
    n = 196
    S = n + 1
    base = 8 * S * d * d + 4 * S * d * ffn + 4 * S * S * d
    adapter = SimpleNamespace(n_memory=3)

    full = state_metrics("B8", {"mode": "full"}, cfg, adapter, n, n)
    assert full["flops_forward_per_input"] == pytest.approx(L * base)
    # not the double-counted base + extra pass
    assert full["flops_forward_per_input"] != pytest.approx(2 * L * base)
    # single-pass n+1 convention: total n+1, no additional states on top
    assert full["total_states_per_layer"] == float(n + 1)
    assert full["additional_live_states_per_layer"] == 0.0

    b2 = state_metrics("B2", {"mode": "zero"}, cfg, adapter, 0, n)
    assert b2["flops_forward_per_input"] == pytest.approx(
        L * (base + 8 * d * d + 4 * d * ffn + 4 * S * d))

    b6 = state_metrics("B6", {"mode": "cow"}, cfg, adapter, 8, n)
    assert b6["flops_forward_per_input"] == pytest.approx(
        L * (base + 8 * 9 * d * d + 4 * 9 * d * ffn + 4 * 9 * S * d))

    b4 = state_metrics("B4", {"mode": "append"}, cfg, adapter, 8, n)
    assert b4["flops_forward_per_input"] == pytest.approx(
        L * (base + 8 * 9 * d * d + 4 * 9 * d * ffn + 4 * 9 * (S + 8) * d))

    b3 = state_metrics("B3", {"mode": "memory"}, cfg, adapter, 0, n)
    assert b3["flops_forward_per_input"] == pytest.approx(
        L * (base + 8 * d * d + 4 * d * ffn + 4 * 1 * (S + 3) * d
             + 4 * 3 * d * d))


def test_select_window_symmetric_and_warmup_eval_mask():
    """Default `all` selects over every epoch for every arm; `main_only`
    excludes warm-up epochs symmetrically. B7 warm-up dev eval (unfitted
    policy) uses the same fixed random eval mask as B6 rather than the
    untrained policy mask."""
    from cow.arms.registry import arm_info
    from cow.train.phase2 import _batch_masks, _epoch_selectable
    epochs, warmup = 5, 2
    dev_maps = [0.90, 0.80, 0.30, 0.50, 0.40]  # warm-up epochs would win
    # default `all`: warm-up epochs are selectable for B7 too
    best_map, best_epoch = -1.0, -1
    for epoch, dev_map in enumerate(dev_maps):
        if _epoch_selectable("B7", epoch, warmup) and dev_map > best_map:
            best_map, best_epoch = dev_map, epoch
    assert best_epoch == 0
    assert best_map == 0.90
    # `main_only`: warm-up epochs excluded, symmetrically for any arm
    best_map, best_epoch = -1.0, -1
    for epoch, dev_map in enumerate(dev_maps):
        if _epoch_selectable("B7", epoch, warmup, "main_only") and dev_map > best_map:
            best_map, best_epoch = dev_map, epoch
    assert best_epoch == 3
    assert best_map == 0.50
    assert all(_epoch_selectable("B6", e, warmup, "all") for e in range(epochs))
    assert not _epoch_selectable("B6", 0, warmup, "main_only")
    assert not _epoch_selectable("B6", 1, warmup, "main_only")
    assert _epoch_selectable("B6", 2, warmup, "main_only")
    cfg = {"seed": 0, "budgets": [0, 1, 2, 4, 8, 16], "selection_F": 4}
    ids = ["item-1", "item-2"]
    n, f = 20, 4
    for arm in ("B6", "B7"):
        m = _batch_masks(arm, arm_info(arm), cfg, ids, n, None, False, f,
                         policy_scores=None)
        expected = np.stack([M.eval_mask(0, k, n, f) for k in ids])
        assert np.array_equal(m.numpy(), expected)


def test_param_metrics_policy_split():
    from cow.arms.phase2_model import init_adapter
    from cow.train.phase2 import param_metrics
    bb, p1 = _setup("vit", seed=14, dtype=torch.float32)
    bb.model = bb.encoder  # nn.Module with parameters() for param_metrics
    a = init_adapter(bb, dim=bb.dim, num_classes=2, rank=4, seed=0,
                     use_lora=True, use_register=True, use_policy=True)
    m = param_metrics(bb, p1, a, "B7")
    assert m["policy_params"] > 0
    assert (m["trainable_params"] - m["trainable_params_without_policy"]
            == m["policy_params"])


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_b0_pooled_and_history_bf16(monkeypatch):
    """GPU smoke: B0 CPU-pooled gather on CUDA and the history block in fp32
    with bf16 autocast configured (amp=True)."""
    from cow.arms.registry import arm_info
    from cow.train import phase2 as P2
    from cow.maps import init_version_map
    from cow.versioned import versioned_forward

    device = "cuda"
    # ---- B0: CPU-pooled features indexed by CUDA batch indices
    bb, p1 = _setup("vit", seed=20, dtype=torch.float32)
    bb = bb.to(device)
    _move_params(p1, device)
    bb.front_end = lambda raw: (raw, None, None)
    bb.model = nn.Module()
    n = 5
    g = torch.Generator().manual_seed(21)

    def _load_input(_k):
        return torch.randn(n, bb.dim, generator=g, dtype=torch.float32)

    labels = [np.array([1.0, 0.0] if i % 2 == 0 else [0.0, 1.0],
                       dtype=np.float32) for i in range(4)]
    train_items = [(f"tr{i}", labels[i]) for i in range(4)]
    dev_items = [(f"dv{i}", labels[i]) for i in range(4)]
    cfg0 = {
        "arm": "B0", "stream": "vision", "bb": bb, "p1": p1,
        "device": device, "seed": 0, "run_id": "gpu_test_b0",
        "n_new_classes": 2, "rank": 4,
        "lr_lora": 1e-4, "lr_head": 1e-3, "weight_decay": 1e-2,
        "train_items": train_items, "dev_items": dev_items,
        "source": None, "dev_source": None,
        "load_input": _load_input, "load_dev_input": _load_input,
        "n_tokens": n, "epochs": 1, "batch_size": 2, "workers": 0,
        "amp": True, "selection_F": 2, "eval_F": [2],
        "history_subset": 0, "old_dev_items": None,
        "max_train_batches": 1, "measure_latency": False, "ckpt_dir": None,
        "log": lambda _m: None,
    }
    res = P2.train_phase2(cfg0)
    assert np.isfinite(res["metrics"]["best_dev_map"])

    # ---- history block on CUDA with amp=True: fp32, autocast disabled
    info6 = arm_info("B6")
    bb2, p1_2 = _setup("vit", seed=22, dtype=torch.float32)
    bb2 = bb2.to(device)
    _move_params(p1_2, device)
    adapter6 = init_adapter(
        bb2, dim=bb2.dim, num_classes=2, rank=4, seed=23,
        use_lora=True, use_register=True, n_memory=0,
        use_policy=False).to(device)
    g2 = torch.Generator().manual_seed(24)
    with torch.no_grad():
        for p in adapter6.parameters():
            p.add_(torch.randn(p.shape, generator=g2, dtype=p.dtype).to(device) * 0.02)
    bb2.front_end = lambda raw: (raw, None, None)
    bb2.model = nn.Module()

    def _ref_plain(bb_, p1_, raw, p=1, h0=None, keep=None):
        assert p == 1
        assert not torch.is_autocast_enabled()
        V = init_version_map(1, h0.shape[1], 1, device=h0.device)
        return torch.cat([
            versioned_forward(bb_, p1_, None, V, head_mode="register",
                              h0=h0[b:b + 1])[0]
            for b in range(h0.shape[0])], dim=0)

    monkeypatch.setattr(P2, "plain_forward", _ref_plain)
    B, n2 = 4, 5
    raws = torch.randn(B, n2, bb2.dim,
                       generator=torch.Generator().manual_seed(25),
                       dtype=torch.float32)
    dev_items2 = [(f"h{i}", np.array([1.0, 0.0], dtype=np.float32))
                  for i in range(B)]
    old_dev2 = [
        (f"h{i}", np.array([1.0, 0.0, 0.0] if i % 2 == 0 else [0.0, 1.0, 1.0],
                           dtype=np.float32)) for i in range(B)]
    raw_map = {f"h{i}": raws[i] for i in range(B)}
    cfg6 = {"seed": 0, "budgets": [0, 1, 2, 4, 8, 16], "selection_F": 4,
            "amp": True, "workers": 0, "history_batch_size": 2,
            "grid_shape": [1, n2], "policy_exploration": 0.2}
    hist, hinfo = P2.compute_history_subset(
        "B6", info6, bb2, None, p1_2, adapter6, cfg6, dev_items2, old_dev2,
        None, lambda k: raw_map[k], device, n_sub=B, eval_f=4)
    assert hinfo["history_n_inputs"] == B
    assert hist["hist_logit_drift_max_abs"] < 1e-4
    assert hist["hist_pred_agreement"] == 1.0
    assert hist["hist_equality_rate_noisefloor"] == 1.0
