"""Fast G3 phase-3 tests (H0-H5 reads, forward equivalence, retention, exposure).

Uses tiny synthetic backbones on CPU (no downloads); packed P=3 is the
independent oracle for the batched phase-3 forward.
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

from cow.arms import history as H  # noqa: E402
from cow.arms.phase2_model import (  # noqa: E402
    init_adapter, phase2_forward, precompute_phase1_weights,
)
from cow.backbones import BeatsBackbone  # noqa: E402
from cow.params import make_params, PROJ_KEYS, proj_dims  # noqa: E402


class _TinyAttn(nn.Module):
    def __init__(self, hd, heads):
        super().__init__()
        self.grep_linear = nn.Linear(hd, 8)
        self.grep_a = nn.Parameter(torch.ones(1, heads, 1, 1))


class _TinyLayer(nn.Module):
    def __init__(self, hd, heads):
        super().__init__()
        self.self_attn = _TinyAttn(hd, heads)


class _TinyEncoder(nn.Module):
    def __init__(self, layers, hd, heads):
        super().__init__()
        self.layers = nn.ModuleList([_TinyLayer(hd, heads) for _ in range(layers)])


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
                self.W[f"{l}_{key}"] = nn.Parameter(torch.randn(out_d, in_d) * 0.1)
                self.b[f"{l}_{key}"] = nn.Parameter(torch.randn(out_d) * 0.01)
        self.an = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])
        self.mn = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])
        self.fn = nn.LayerNorm(dim)
        self.encoder = _TinyEncoder(layers, self.head_dim, heads)
        self.rel_bias_weight = nn.Parameter(torch.randn(32, heads) * 0.01)
        self.num_buckets = 32
        self.max_distance = 128
        self.model = SimpleNamespace(encoder=self.encoder)

    def proj(self, layer, key):
        return self.W[f"{layer}_{key}"], self.b[f"{layer}_{key}"]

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

    _bucket = BeatsBackbone._bucket

    def raw_relative_bias(self, q_pos, k_pos):
        return BeatsBackbone.raw_relative_bias(self, q_pos, k_pos)

    def attention_bias(self, layer, q_pos, k_pos, q_scaled):
        if self.kind != "beats":
            return None
        return BeatsBackbone.attention_bias(self, layer, q_pos, k_pos, q_scaled)


def _setup(kind="vit", seed=0):
    torch.manual_seed(seed)
    bb = TinyBackbone(kind).to(torch.float64)
    p1 = make_params(bb, P=1, rank=4, num_classes=3,
                     adapter_mode="cumulative", seed=seed, dtype=torch.float64)
    return bb, p1


def _adapter(bb, num_classes, seed, dtype=torch.float64, use_policy=False,
             policy_hidden=8):
    a = init_adapter(bb, dim=bb.dim, num_classes=num_classes, rank=4, seed=seed,
                     use_lora=True, use_register=True, n_memory=0,
                     use_policy=use_policy, policy_hidden=policy_hidden)
    a = a.to(dtype)
    g = torch.Generator().manual_seed(seed + 99)
    with torch.no_grad():
        a.register.copy_(torch.randn(a.register.shape, generator=g, dtype=dtype) * 0.02)
        for p in a.head.parameters():
            p.copy_(torch.randn(p.shape, generator=g, dtype=dtype) * 0.02)
        if use_policy:
            for p in a.policy.parameters():
                p.copy_(torch.randn(p.shape, generator=g, dtype=dtype) * 0.05)
    return a


@pytest.mark.parametrize("kind", ["vit", "beats"])
def test_phase3_forward_matches_packed_fp64(kind):
    bb, p1 = _setup(kind, seed=0)
    adapter2 = _adapter(bb, 5, seed=1)
    adapter3 = _adapter(bb, 4, seed=2)
    fw = precompute_phase1_weights(bb, p1)
    B, n = 2, 6
    g = torch.Generator().manual_seed(42)
    h0 = torch.randn(B, n, bb.dim, generator=g, dtype=torch.float64)
    p2_mask = torch.tensor([[True, False, True, False, True, False],
                            [False, True, False, True, False, True]])
    hist = torch.tensor([[True, False, False, False, False, False],
                         [False, True, False, True, False, False]])
    wz = hist.to(torch.float64)
    z1, z2, z3 = H.phase3_forward(bb, fw, p1, adapter2, adapter3, h0,
                                  wz, p2_mask, return_all=True)
    V = H.version_map_phase3(p2_mask)
    reads = H.build_reads(p2_mask, hist)
    pz = H.packed_phase3_forward(bb, p1, adapter2, adapter3, h0, V, reads)
    for i, z in enumerate((z1, z2, z3)):
        diff = float((z - pz[i]).abs().max())
        assert diff < 1e-6, (kind, i, diff)
    # diagnostic phase-3 fork route also matches the packed path
    fork3 = torch.zeros(B, n, dtype=torch.bool)
    fork3[0, 3] = True
    fork3[1, 0] = True
    zf = H.phase3_forward(bb, fw, p1, adapter2, adapter3, h0, wz, p2_mask,
                          fork3_mask=fork3, return_all=True)
    reads_f = H.build_reads(p2_mask, hist, fork3_mask=fork3)
    pzf = H.packed_phase3_forward(bb, p1, adapter2, adapter3, h0,
                                  H.version_map_phase3(p2_mask, fork3),
                                  reads_f)
    for i in range(3):
        assert float((zf[i] - pzf[i]).abs().max()) < 1e-6


def test_phase3_prefix_logits_and_retention():
    bb, p1 = _setup("vit", seed=4)
    adapter2 = _adapter(bb, 5, seed=5)
    adapter3 = _adapter(bb, 4, seed=6)
    fw = precompute_phase1_weights(bb, p1)
    B, n = 2, 5
    g = torch.Generator().manual_seed(7)
    h0 = torch.randn(B, n, bb.dim, generator=g, dtype=torch.float64)
    p2_mask = torch.tensor([[True, False, True, False, False],
                            [False, True, True, False, True]])
    wz = torch.zeros(B, n, dtype=torch.float64)
    z1, z2, z3 = H.phase3_forward(bb, fw, p1, adapter2, adapter3, h0,
                                  wz, p2_mask, return_all=True)
    # prefix phase-1 matches the P=1 versioned pass; phase-2 matches B6 CoW
    from cow.maps import init_version_map
    from cow.versioned import versioned_forward
    V1 = init_version_map(1, n, 1)
    z1_ref = torch.cat([versioned_forward(bb, p1, None, V1,
                                          head_mode="register",
                                          h0=h0[b:b + 1])[0]
                        for b in range(B)], dim=0)
    assert float((z1 - z1_ref).abs().max()) < 1e-6
    z2_cow = phase2_forward(bb, fw, p1, adapter2, h0, mask=p2_mask, mode="cow")
    assert float((z2 - z2_cow).abs().max()) < 1e-6
    # packed P=1/P=2 intact prefix agrees
    p1z, p2z = H.packed_prefix_forward(bb, p1, adapter2, h0, p2_mask)
    assert float((z1 - p1z).abs().max()) < 1e-6
    assert float((z2 - p2z).abs().max()) < 1e-6
    # phase-3 training step must not move phase-1 or phase-2 logits
    labels = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]],
                          dtype=torch.float64)
    opt = torch.optim.AdamW([p for p in adapter3.parameters()], lr=1e-2)
    loss = F.binary_cross_entropy_with_logits(
        H.phase3_forward(bb, fw, p1, adapter2, adapter3, h0, wz, p2_mask).float(),
        labels.float())
    loss.backward()
    opt.step()
    q1, q2, q3 = H.phase3_forward(bb, fw, p1, adapter2, adapter3, h0,
                                  wz, p2_mask, return_all=True)
    assert float((q1 - z1).abs().max()) == 0.0
    assert float((q2 - z2).abs().max()) == 0.0
    assert float((q3 - z3).abs().max()) > 0.0


def test_reads_controls_and_selectors():
    p2 = torch.tensor([[True, False, True, True, False],
                       [False, True, False, True, True]])
    # H0/H1 operate without a model
    w0, _ = H.selector_weight("H0", None, torch.zeros(2, 5, 4), p2, (1, 5))
    w1, _ = H.selector_weight("H1", None, torch.zeros(2, 5, 4), p2, (1, 5))
    assert torch.count_nonzero(w0) == 0
    assert torch.equal(w1.bool(), p2)
    # H4 preserves per-input reference counts among eligible positions
    ref_counts = [1, 2]
    h4 = H.forced_mask_for_arm("H4", ["a", "b"], p2, ref_counts,
                               None, seed=0)
    assert h4.sum(dim=1).tolist() == ref_counts
    assert not bool((h4 & ~p2).any())
    # H5 random subset at matched exposure (rate 0 = none, rate 1 = all)
    h5 = H.forced_mask_for_arm("H5", ["a", "b"], p2, None, 0.4, seed=0)
    assert 0 <= int(h5.sum()) <= int(p2.sum())
    assert not bool((h5 & ~p2).any())
    h5_all = H.forced_mask_for_arm("H5", ["a", "b"], p2, None, 1.0, seed=0)
    assert torch.equal(h5_all, p2)
    h5_none = H.forced_mask_for_arm("H5", ["a", "b"], p2, None, 0.0, seed=0)
    assert int(h5_none.sum()) == 0
    # H5 per-batch exact realised-exposure matching: total count equals the
    # H3 reference total for the batch, only eligible positions are selected.
    b5 = H.random_mask_matched_batch(["a", "b"], p2, target_total=4, seed=0)
    assert int(b5.sum()) == 4
    assert not bool((b5 & ~p2).any())
    assert torch.equal(b5, H.random_mask_matched_batch(["a", "b"], p2, target_total=4, seed=0))
    assert int(H.random_mask_matched_batch(["a", "b"], p2, target_total=0, seed=0).sum()) == 0
    assert torch.equal(
        H.random_mask_matched_batch(["a", "b"], p2, target_total=99, seed=0), p2)
    ref = {"counts_train": {"a": 1, "b": 2}}
    from cow.train import phase3 as P3mod
    forced = P3mod._forced_batch("H5", ["a", "b"], p2, ref, "train", 0)
    assert int(forced.sum()) == 3
    assert not bool((forced & ~p2).any())
    with pytest.raises(ValueError):
        H.selector_weight("H4", None, torch.zeros(1, 5, 4), p2[:1], (1, 5))
    # H2/H3 learned selectors: binary forward value and gradient flows
    bb, p1 = _setup("vit", seed=9)
    a3 = _adapter(bb, 4, seed=10, dtype=torch.float32, use_policy=True,
                  policy_hidden=8)
    h0 = torch.randn(2, 9, bb.dim, dtype=torch.float32)
    el = torch.tensor([[True] * 4 + [False] * 5, [False, True, True] + [False] * 6])
    for arm in ("H2", "H3"):
        w, aux = H.selector_weight(arm, a3, h0, el, (3, 3))
        hard = (w.detach() > 0.5)
        assert not bool((hard & ~el).any())            # only eligible positions
        if arm == "H3":
            assert float((w.detach() - hard.float()).abs().max()) < 1e-6
        else:
            # global gate -> all eligible positions of an input share the value
            for b in range(2):
                vals = w.detach()[b][el[b]]
                assert float((vals - vals[:1]).abs().max()) < 1e-6
        w.sum().backward()
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
                   for p in a3.policy.parameters())
        a3.zero_grad(set_to_none=True)


def test_exposure_summary_fields():
    N, n = 4, 10
    eligible = np.zeros((N, n), dtype=bool)
    eligible[:, :2] = True
    history = np.zeros((N, n), dtype=bool)
    history[0, 0] = True
    labels = np.zeros((N, 3), dtype=np.float32)
    labels[0, 0] = 1
    labels[1, 0] = labels[1, 1] = 1
    labels[2, 2] = 1
    V = np.zeros((N, n, 3), dtype=bool)
    V[:, :, 0] = True
    V[:, :, 1] = eligible
    fork3 = np.zeros((N, n), dtype=bool)
    fork3[0, 2] = True
    s = H.exposure_summary(eligible, history, labels=labels, V=V,
                           fork3=fork3)
    assert s["eligible_positions_total"] == 8
    assert s["eligible_fraction_pooled"] == pytest.approx(8 / 40)
    assert s["history_positions_total"] == 1
    assert s["fraction_actually_reading_intermediate_among_eligible"] == pytest.approx(1 / 8)
    assert s["fraction_actually_reading_intermediate_all_positions"] == pytest.approx(1 / 40)
    assert s["fraction_with_multiple_distinct_historical_alternatives"] == pytest.approx(8 / 40)
    assert s["fraction_old_fork_positions_overwritten_by_current_forks"] == 0.0
    assert s["low_exposure_transition"] is True
    assert "per_class_exposure" in s and "exposure_by_composition_type" in s
    assert s["per_class_exposure"]["0"]["positive_inputs"] == 2
    assert set(s["exposure_by_composition_type"]) == {"zero_class", "single_class", "multi_class"}
    s2 = H.exposure_summary(eligible, eligible, labels=labels, V=V)
    assert s2["low_exposure_transition"] is False


def test_negative_transfer_analysis_fields():
    bb, p1 = _setup("vit", seed=20)
    adapter2 = _adapter(bb, 5, seed=21)
    adapter3 = _adapter(bb, 4, seed=22)
    fw = precompute_phase1_weights(bb, p1)
    B, n = 2, 6
    g = torch.Generator().manual_seed(23)
    h0 = torch.randn(B, n, bb.dim, generator=g, dtype=torch.float64)
    labels = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
                          dtype=torch.float64)
    p2_mask = torch.tensor([[True, False, True, False, False, False],
                            [False, True, False, True, False, False]])
    res = H.negative_transfer_analysis(bb, fw, p1, adapter2, adapter3, h0,
                                       labels, p2_mask)
    assert res["eligible_positions_tested"] == 4
    assert (res["history_better"] + res["base_better"] +
            res["approx_equal"] == 4)


def test_phase3_train_tiny_smoke(tmp_path):
    from cow.train import phase3 as P3
    bb, p1 = _setup("vit", seed=30)
    bb = bb.float()
    p1 = make_params(bb, P=1, rank=4, num_classes=3,
                     adapter_mode="cumulative", seed=30, dtype=torch.float32)
    adapter2 = init_adapter(bb, dim=bb.dim, num_classes=3, rank=4, seed=31,
                            use_lora=True, use_register=True, n_memory=0,
                            use_policy=False).float()
    bb.front_end = lambda raw: (raw, None, None)
    g = torch.Generator().manual_seed(32)
    raw_map = {}
    for split, N in (("t", 8), ("d", 4)):
        for i in range(N):
            key = f"{split}{i}"
            raw_map[key] = torch.randn(5, bb.dim, generator=g) * 0.5
    train_items = [(f"t{i}", np.eye(3, dtype=np.float32)[i % 3]) for i in range(8)]
    dev_items = [(f"d{i}", np.eye(3, dtype=np.float32)[i % 3]) for i in range(4)]
    cfg = P3.phase3_config(
        "vision", "H3", seed=0, epochs=1, batch_size=4, smoke=True,
        device=torch.device("cpu"), amp=False, workers=0,
        n_tokens=5, grid_shape=[1, 5], n_new_classes=3, f2=2,
        rank=4, selector_hidden=8, max_train_batches=1, max_dev_batches=1,
        retention_subset=2, exposure_subset=4, negative_transfer=True,
        negative_transfer_inputs=1, negative_transfer_positions=2,
        route_swap=True, ckpt_dir=str(tmp_path / "ckpt"),
        reference_out=str(tmp_path / "reference.json"),
        phase2_ckpt="tiny", phase2_ckpt_sha256="tiny", phase1_ckpt="tiny")
    cfg.update({"bb": bb, "p1": p1, "adapter2": adapter2,
                "train_items": train_items, "dev_items": dev_items,
                "load_input": lambda k: raw_map[k],
                "load_dev_input": lambda k: raw_map[k],
                "source": None, "dev_source": None,
                "log": lambda m: None})
    res = P3.train_phase3(cfg)
    m = res["metrics"]
    for key in ("best_dev_map", "new_macro_map", "phase1_retention_max_abs",
                "phase2_retention_max_abs", "phase1_equality_rate_noisefloor",
                "phase1_pred_agreement", "phase2_pred_agreement",
                "exposure", "selector_stats", "negative_transfer",
                "route_swap_base_new_macro_map",
                "route_swap_latest_new_macro_map", "best_ckpt", "best_ckpt_sha256",
                "trainable_params", "trainable_params_without_policy",
                "train_realised_history_fraction_among_eligible",
                "train_realised_history_reads_total", "select_window"):
        assert key in m, key
    assert m["select_window"] == "all"
    assert "loss_delta_histogram" in m["negative_transfer"]
    assert "dev_scores" in res and "dev_item_ids" in res
    assert len(res["dev_item_ids"]) == res["dev_scores"].shape[0]
    assert m["retention_n_inputs"] == 2
    assert os.path.exists(m["best_ckpt"])
    assert os.path.exists(str(tmp_path / "reference.json"))
    with open(str(tmp_path / "reference.json")) as f:
        ref = __import__("json").load(f)
    assert "counts_train" in ref and "rate_dev" in ref
    assert "reference_rate_dev" in m
    assert m["phase1_retention_max_abs"] < 1e-4
    assert m["phase2_retention_max_abs"] < 1e-4
    # deployed batched/autocast path retention is reported alongside packed
    for key in ("deployed_phase1_retention_max_abs",
                "deployed_phase1_pred_agreement",
                "deployed_phase2_retention_max_abs",
                "deployed_phase2_pred_agreement",
                "deployed_retention_n_inputs", "deployed_retention_pass",
                "packed_retention_pass", "retention_thresholds"):
        assert key in m, key
    assert m["deployed_retention_n_inputs"] == 2
    assert m["deployed_phase1_pred_agreement"] == 1.0
    assert m["deployed_phase2_pred_agreement"] == 1.0
    assert m["deployed_phase1_retention_max_abs"] <= 5e-4
    assert m["deployed_phase2_retention_max_abs"] <= 5e-4
    assert m["packed_retention_pass"] is True
    assert m["deployed_retention_pass"] is True
    assert m["retention_thresholds"]["max_abs_drift_fp32"] == 5e-4


def test_prefix_selection_meta_matches_phase3_config(tmp_path):
    from cow.train import phase3 as P3
    bb, _ = _setup("vit", seed=50)
    bb = bb.float()
    a2 = init_adapter(bb, dim=bb.dim, num_classes=3, rank=4, seed=51,
                      use_lora=True, use_register=True, n_memory=0,
                      use_policy=False).float()
    path = tmp_path / "prefix.pt"
    torch.save({
        "arm": "B6", "stream": "vision",
        "adapter": a2.state_dict(),
        "cfg": {"rank": 4, "seed": 7, "selection_F": 16,
                "n_tokens": 5, "grid_shape": [1, 5]},
        "extra": {},
    }, path)
    _, meta = P3.load_phase2_prefix(bb, str(path), torch.device("cpu"))
    assert meta["selection_F"] == 16 and meta["seed"] == 7
    P3.assert_prefix_config(meta, 16, 7)
    with pytest.raises(ValueError):
        P3.assert_prefix_config(meta, 16, 0)
    with pytest.raises(ValueError):
        P3.assert_prefix_config(meta, 8, 7)
    # extra-only metadata is also accepted (checkpoint extra route)
    torch.save({
        "arm": "B6", "stream": "vision",
        "adapter": a2.state_dict(),
        "cfg": {"rank": 4},
        "extra": {"selection_F": 16, "seed": 7},
    }, path)
    _, meta2 = P3.load_phase2_prefix(bb, str(path), torch.device("cpu"))
    assert meta2["selection_F"] == 16 and meta2["seed"] == 7
    P3.assert_prefix_config(meta2, 16, 7)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_phase3_forward_autocast_bf16_matches_fp32():
    from cow.params import CowParams
    device = torch.device("cuda")
    bb, _ = _setup("vit", seed=60)
    bb = bb.float().to(device)
    p1 = make_params(bb, P=1, rank=4, num_classes=3,
                     adapter_mode="cumulative", seed=60, dtype=torch.float32)
    loras = {k: [(A.to(device), B.to(device)) for A, B in v]
             for k, v in p1.loras.items()}
    p1 = CowParams(p1.P, p1.rank, p1.dim, p1.ffn_dim, p1.num_classes,
                   p1.adapter_mode, loras,
                   [r.to(device) for r in p1.registers],
                   p1.heads.to(device))
    adapter2 = _adapter(bb, 5, seed=61, dtype=torch.float32).float().to(device)
    adapter3 = _adapter(bb, 4, seed=62, dtype=torch.float32).float().to(device)
    fw = precompute_phase1_weights(bb, p1)
    B, n = 2, 6
    g = torch.Generator().manual_seed(63)
    h0 = torch.randn(B, n, bb.dim, generator=g, dtype=torch.float32).to(device)
    p2_mask = torch.tensor([[True, False, True, False, True, False],
                            [False, True, False, True, False, True]],
                           device=device)
    hist = torch.tensor([[True, False, False, False, False, False],
                         [False, True, False, True, False, False]],
                        device=device)
    w = hist.to(torch.float32)
    with torch.no_grad():
        z32 = H.phase3_forward(bb, fw, p1, adapter2, adapter3, h0, w,
                               p2_mask, return_all=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z16 = H.phase3_forward(bb, fw, p1, adapter2, adapter3, h0, w,
                                   p2_mask, return_all=True)
    for name, a, b in zip(("z1", "z2", "z3"), z16, z32):
        diff = float((a.float() - b.float()).abs().max())
        scale = max(1.0, float(b.float().abs().max()))
        assert diff <= 2e-2 * scale, (name, diff, scale)


def test_stop_rule_verdict_logic(tmp_path):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "experiments" / "G3_prep" / "analyze_g3.py"
    spec = importlib.util.spec_from_file_location("analyze_g3", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def comps(**lo):
        return {k.replace("_", "-"): {"ci_lo_pp": v} for k, v in lo.items()}

    assert mod.evaluate_stop_rule({})["verdict"] == "STOP"
    assert mod.evaluate_stop_rule(comps(H1_H0=0.01))["verdict"] == "CONTINUE"
    assert mod.evaluate_stop_rule(comps(H3_H0=0.01))["verdict"] == "CONTINUE"
    assert mod.evaluate_stop_rule(comps(H3_H4=0.1))["verdict"] == "STOP"
    # H3 > H4 with CI excluding 0, but H3 > H5 CI includes 0 -> STOP
    assert mod.evaluate_stop_rule(
        comps(H3_H4=0.1, H3_H5=-0.02))["verdict"] == "STOP"
    assert mod.evaluate_stop_rule(
        comps(H3_H4=0.1, H3_H5=0.05))["verdict"] == "CONTINUE"
    # CI excluding 0 in the negative direction does not satisfy > with CI>0
    assert mod.evaluate_stop_rule(comps(H1_H0=-0.1))["verdict"] == "STOP"
    assert mod.STOP_RULE_TEXT.startswith("CONTINUE only if")
