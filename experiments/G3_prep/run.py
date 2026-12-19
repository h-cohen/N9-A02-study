"""G3_prep runner: phase-3 arms H0-H5 smoke/train, exposure, timing.

Usage:
    uv run --env-file .env python experiments/G3_prep/run.py --arm H0 --smoke --device cpu
    uv run --env-file .env python experiments/G3_prep/run.py --exposure-only --stream vision
    CUDA_VISIBLE_DEVICES=6 uv run --env-file .env python experiments/G3_prep/run.py --time --device cuda

No G3 training is authorised: the real-data path is implemented and exposed
for the future decision, but for G3_prep only CPU tiny smokes, exposure
statistics, and a few-batch timing run are executed.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TIMM_FUSED_ATTN", "0")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(16)

from cow.arms import history as H  # noqa: E402
from cow.arms.phase2_model import init_adapter  # noqa: E402
from cow.backbones import wrap_backbone  # noqa: E402
from cow.loaders import load_beats, load_vit  # noqa: E402
from cow.params import make_params, proj_dims, PROJ_KEYS  # noqa: E402
from cow.train import data as td  # noqa: E402
from cow.train import phase3 as P3  # noqa: E402
from cow.train.model import load_checkpoint  # noqa: E402

EXP_ID = "G3_prep"
EXP_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.dirname(EXP_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))

VISION_PREFIXES = [
    "/data/hadar/n9-cow/ckpt/G2/"
    "G2_headroom_20261219-1014_stageB_q2_02b_visionB6_fixedF16_s0/best.pt",
    "/data/hadar/n9-cow/ckpt/G2/"
    "G2_headroom_20261219-0924_stageB_q2_02_visionB6_fixedF16_s0/best.pt",
    "/data/hadar/n9-cow/ckpt/G2/"
    "G2_headroom_20261219-0741_review2fix_visionB6_smoke/best.pt",
]
AUDIO_PREFIXES = [
    "/data/hadar/n9-cow/ckpt/G2/"
    "G2_headroom_20261219-0526_reviewfix_audioB6_smoke/best.pt",
]


def default_prefix_ckpt(stream: str) -> str | None:
    for p in (VISION_PREFIXES if stream == "vision" else AUDIO_PREFIXES):
        if os.path.exists(p):
            return p
    return None


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=H.H_ARM_IDS, default=None)
    p.add_argument("--stream", choices=["vision", "audio"], default="vision")
    p.add_argument("--device", default="cpu")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--n-train", type=int, default=None)
    p.add_argument("--n-dev", type=int, default=None)
    p.add_argument("--f2", type=int, default=16)
    p.add_argument("--phase2-seed", type=int, default=0)
    p.add_argument("--phase2-ckpt", default=None)
    p.add_argument("--reference", default=None, help="H3 reference.json for H4/H5")
    p.add_argument("--reference-out", default=None)
    p.add_argument("--max-train-batches", type=int, default=None)
    p.add_argument("--max-dev-batches", type=int, default=None)
    p.add_argument("--exposure-only", action="store_true")
    p.add_argument("--time", action="store_true")
    p.add_argument("--time-batches", type=int, default=3)
    p.add_argument("--time-warmup", type=int, default=1)
    p.add_argument("--time-inputs", type=int, default=64)
    p.add_argument("--tag", default=None)
    return p.parse_args()


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _append_results(run_id, status, cfg_params, metrics, duration, notes=""):
    record = {
        "run_id": run_id, "exp_id": EXP_ID,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "git_commit": _git_commit(), "status": status,
        "params": cfg_params, "metrics": metrics,
        "seeds": [cfg_params.get("seed", 0)],
        "hardware": cfg_params.get("device", "cpu"),
        "duration_sec": round(float(duration), 1), "notes": notes,
    }
    path = os.path.join(REPO_ROOT, "experiments", "results.jsonl")
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(json.dumps(record) + "\n")
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    return record


# --------------------------------------------------------------- tiny fixture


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
    def __init__(self, dim=16, ffn=32, layers=2, heads=2, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(int(seed))
        self.kind = "vit"
        self.dim = int(dim)
        self.ffn_dim = int(ffn)
        self.num_layers = int(layers)
        self.num_heads = int(heads)
        self.head_dim = self.dim // self.num_heads
        self.pre_norm = True
        self.deep_norm_alpha = 1.0
        self.subtract_max = False
        self.alpha = 1.0
        self.scale = self.head_dim ** -0.5
        self.W = nn.ParameterDict()
        self.b = nn.ParameterDict()
        for l in range(self.num_layers):
            for key in PROJ_KEYS:
                out_d, in_d = proj_dims(key, self.dim, self.ffn_dim)
                self.W[f"{l}_{key}"] = nn.Parameter(
                    torch.randn(out_d, in_d, generator=g) * 0.1)
                self.b[f"{l}_{key}"] = nn.Parameter(
                    torch.randn(out_d, generator=g) * 0.01)
        self.an = nn.ModuleList([nn.LayerNorm(self.dim) for _ in range(self.num_layers)])
        self.mn = nn.ModuleList([nn.LayerNorm(self.dim) for _ in range(self.num_layers)])
        self.fn = nn.LayerNorm(self.dim)
        self.encoder = _TinyEncoder(self.num_layers, self.head_dim, self.num_heads)
        self.rel_bias_weight = nn.Parameter(torch.randn(32, self.num_heads) * 0.01)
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

    def front_end(self, raw):
        return raw, torch.zeros(raw.shape[0], raw.shape[1], dtype=torch.bool,
                                device=raw.device), None

    def attention_bias(self, layer, q_pos, k_pos, q_scaled):
        return None


TINY_N = 9
TINY_GRID = [3, 3]
TINY_DIM = 16
TINY_BASE_CLASSES = 5
TINY_P2_CLASSES = 3
TINY_P3_CLASSES = 3
TINY_N_TRAIN = 12
TINY_N_DEV = 12


def _tiny_items(n, classes, seed, prefix):
    items = []
    for i in range(n):
        vec = np.zeros(classes, dtype=np.float32)
        vec[i % classes] = 1.0
        if i % 4 == 0:
            vec[(i + 1) % classes] = 1.0
        items.append((f"{prefix}{i}", vec))
    return items


def build_tiny_fixture():
    """Deterministic tiny backbone, phase-1 params, phase-2 prefix ckpt, data."""
    bb = TinyBackbone(dim=TINY_DIM, seed=0).eval()
    p1 = make_params(bb, P=1, rank=4, num_classes=TINY_BASE_CLASSES,
                     adapter_mode="cumulative", seed=0)
    fix_dir = os.path.join(EXP_DIR, "tiny_fixture")
    os.makedirs(fix_dir, exist_ok=True)
    prefix_path = os.path.join(fix_dir, "phase2_prefix_best.pt")
    if not os.path.exists(prefix_path):
        torch.manual_seed(0)
        a2 = init_adapter(bb, dim=bb.dim, num_classes=TINY_P2_CLASSES,
                          rank=4, seed=0, use_lora=True, use_register=True,
                          n_memory=0, use_policy=False)
        g = torch.Generator().manual_seed(7)
        with torch.no_grad():
            for p in a2.parameters():
                p.add_(torch.randn(p.shape, generator=g) * 0.02)
        state = {"arm": "B6", "stream": "vision",
                 "adapter": {k: v.detach().cpu().clone()
                             for k, v in a2.state_dict().items()},
                 "cfg": {"n_new_classes": TINY_P2_CLASSES, "rank": 4,
                         "seed": 0, "grid_shape": TINY_GRID,
                         "n_tokens": TINY_N},
                 "extra": {"smoke_fixture": True}}
        torch.save(state, prefix_path)

    g = torch.Generator().manual_seed(123)
    raw_map = {}
    for split, n in (("train", TINY_N_TRAIN), ("dev", TINY_N_DEV)):
        for i in range(n):
            raw_map[f"{split}{i}"] = torch.randn(TINY_N, TINY_DIM, generator=g) * 0.5
    train_items = _tiny_items(TINY_N_TRAIN, TINY_P3_CLASSES, 0, "train")
    dev_items = _tiny_items(TINY_N_DEV, TINY_P3_CLASSES, 1, "dev")
    return {
        "bb": bb, "p1": p1, "prefix_path": prefix_path,
        "train_items": train_items, "dev_items": dev_items,
        "load_input": lambda k: raw_map[k],
        "load_dev_input": lambda k: raw_map[k],
    }


def _run_smoke(args):
    fix = build_tiny_fixture()
    bb, p1 = fix["bb"], fix["p1"]
    device = torch.device(args.device)
    bb.to(device)
    prefix_path = fix["prefix_path"]
    adapter2, prefix_meta = P3.load_phase2_prefix(bb, prefix_path, device)
    arm = args.arm or "H0"
    smoke_prefix = os.path.join(EXP_DIR, "tiny_fixture", "ckpt")
    run_id = f"{EXP_ID}_{_dt.datetime.now():%Y%m%d-%H%M}_{args.tag or ('smoke_' + arm)}"
    run_dir = os.path.join(EXP_DIR, "runs", run_id)
    os.makedirs(run_dir, exist_ok=True)
    ckpt_dir = os.path.join(smoke_prefix, run_id)
    reference = None
    if args.reference:
        with open(args.reference) as f:
            reference = json.load(f)
    elif H.arm_info(arm)["mode"] in ("shuffled", "random"):
        raise SystemExit(f"{arm} smoke requires --reference from an H3 smoke run")
    reference_out = args.reference_out
    if arm == "H3" and reference_out is None:
        reference_out = os.path.join(run_dir, "reference.json")
    cfg = P3.phase3_config(
        "vision", arm, seed=args.seed, epochs=1, batch_size=4,
        smoke=True, device=device, amp=False, workers=0,
        n_tokens=TINY_N, grid_shape=TINY_GRID,
        n_new_classes=TINY_P3_CLASSES, f2=min(int(args.f2), TINY_N),
        phase2_seed=int(args.phase2_seed), rank=4, selector_hidden=8,
        max_train_batches=args.max_train_batches or 2,
        max_dev_batches=args.max_dev_batches or 3,
        retention_subset=4, exposure_subset=8, negative_transfer=True,
        negative_transfer_inputs=2, negative_transfer_positions=3,
        route_swap=True, reference=reference, reference_out=reference_out,
        ckpt_dir=ckpt_dir, run_id=run_id, phase2_ckpt=prefix_path,
        phase2_ckpt_sha256=prefix_meta["phase2_ckpt_sha256"],
        phase1_ckpt="tiny_phase1",
    )
    cfg.update({"bb": bb, "p1": p1, "adapter2": adapter2,
                "train_items": fix["train_items"], "dev_items": fix["dev_items"],
                "load_input": fix["load_input"],
                "load_dev_input": fix["load_dev_input"],
                "source": None, "dev_source": None})
    log_path = os.path.join(run_dir, "log.txt")
    with open(log_path, "w") as lf:
        cfg["log"] = lambda m: (print(f"[{run_id}] {m}", flush=True),
                                lf.write(f"[{run_id}] {m}\n"), lf.flush())
        t0 = time.time()
        res = P3.train_phase3(cfg)
        duration = time.time() - t0
        metrics = res["metrics"]
        with open(os.path.join(run_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        params = {
            "arm": arm, "stream": "vision", "seed": args.seed, "smoke": True,
            "tiny_fixture": True, "device": args.device, "f2": cfg["f2"],
            "phase2_ckpt": prefix_path, "n_train": len(fix["train_items"]),
            "n_dev": len(fix["dev_items"]), "n_new_classes": TINY_P3_CLASSES,
        }
        _append_results(run_id, "ok", params, metrics, duration,
                        notes="G3 tiny CPU smoke")
    print(json.dumps({"run_id": run_id, "status": "ok",
                      "best_dev_map": metrics.get("best_dev_map"),
                      "retention_phase1_max": metrics.get("phase1_retention_max_abs"),
                      "retention_phase2_max": metrics.get("phase2_retention_max_abs"),
                      "reference_path": (reference_out if arm == "H3" else None),
                      "duration_sec": round(duration, 1)}, indent=2))


# ------------------------------------------------------- exposure-only mode


def _load_real_items(args, streams):
    data_root = os.environ["N9_DATA"]
    items, meta = P3.phase3_items(streams, args.stream, "dev", data_root)
    if args.n_dev:
        items = items[:int(args.n_dev)]
    if args.stream == "vision":
        coco_root = meta["coco_root"]
        file_names = meta["file_names"]
        load_dev = lambda k: td.load_vision_tensor(k, coco_root, file_names[k])
    else:
        fsd_root = meta["fsd_root"]
        rng = np.random.default_rng(args.seed)
        load_dev = lambda k: td.load_audio_target(k, fsd_root, data_root,
                                                   target_seconds=10.0,
                                                   crop="random", rng=rng)
    return items, load_dev


def _run_exposure_only(args):
    streams = td.read_streams(EXP_ROOT)
    n = H.H_STREAM_DEFAULTS[args.stream]["n_tokens"]
    grid = H.H_STREAM_DEFAULTS[args.stream]["grid_shape"]
    items, _ = _load_real_items(args, streams)
    keys = [k for k, _ in items]
    labels = np.stack([np.asarray(v, dtype=np.float32) for _, v in items])
    eligible = H.common_prefix_mask(keys, n, int(args.phase2_seed), int(args.f2)).numpy()
    V = H.version_map_phase3(torch.from_numpy(eligible)).numpy()
    hist_all = eligible.copy()
    zero = np.zeros_like(eligible)
    rep_latest = H.exposure_summary(eligible, hist_all, labels=labels, V=V,
                                    fork3=None, n_transition=3)
    rep_base = H.exposure_summary(eligible, zero, labels=labels, V=V,
                                  fork3=None, n_transition=3)
    prefix = default_prefix_ckpt(args.stream)
    out = {
        "stream": args.stream,
        "n_dev_items": len(items),
        "n_tokens": n,
        "f2": int(args.f2),
        "phase2_seed": int(args.phase2_seed),
        "prefix_ckpt_used_for_structure": prefix,
        "prefix_note": ("eligibility and phase-2 masks depend only on the common "
                        "frozen structure (item key, seed, F2), not checkpoint weights"),
        "structural_common_reference": rep_latest,
        "H0_base_fallback_structural": rep_base,
        "H1_fixed_latest_structural": rep_latest,
    }
    path = os.path.join(EXP_DIR, f"exposure_prefix_{args.stream}_f2{int(args.f2)}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    run_id = f"{EXP_ID}_{_dt.datetime.now():%Y%m%d-%H%M}_exposure_prefix_{args.stream}_f2{int(args.f2)}"
    params = {"stream": args.stream, "f2": int(args.f2),
              "phase2_seed": int(args.phase2_seed), "n_dev": len(items),
              "n_tokens": n, "mode": "exposure_only"}
    metrics = {
        "eligible_fraction_pooled": rep_latest["eligible_fraction_pooled"],
        "eligible_positions_mean_per_input": rep_latest["eligible_positions_mean_per_input"],
        "multiple_alternatives_fraction": rep_latest[
            "fraction_with_multiple_distinct_historical_alternatives"],
        "H1_history_fraction_among_eligible": rep_latest[
            "fraction_actually_reading_intermediate_among_eligible"],
        "H1_history_fraction_all_positions": rep_latest[
            "fraction_actually_reading_intermediate_all_positions"],
        "H0_low_exposure_transition": rep_base["low_exposure_transition"],
        "H1_low_exposure_transition": rep_latest["low_exposure_transition"],
        "overwritten_old_forks_fraction": rep_latest[
            "fraction_old_fork_positions_overwritten_by_current_forks"],
        "per_class_exposure": rep_latest.get("per_class_exposure"),
        "exposure_by_composition_type": rep_latest.get("exposure_by_composition_type"),
        "output_json": path,
    }
    _append_results(run_id, "ok", params, metrics, 0.0,
                    notes="G3 exposure statistics on phase-2 prefix structure")
    print(json.dumps({"run_id": run_id,
                      "eligible_fraction": metrics["eligible_fraction_pooled"],
                      "H1_history_fraction_all_positions": metrics[
                          "H1_history_fraction_all_positions"],
                      "low_exposure_H0": metrics["H0_low_exposure_transition"],
                      "output": path}, indent=2))


# --------------------------------------------------------------- timing mode


def _run_timing(args):
    from cow.train.trainer import _amp_ctx
    device = torch.device(args.device)
    streams = td.read_streams(EXP_ROOT)
    data_root = os.environ["N9_DATA"]
    train_items, meta = P3.phase3_items(streams, args.stream, "train", data_root)
    n_take = int(args.time_inputs)
    train_items = train_items[:n_take]
    batch_size = int(args.batch_size or H.H_STREAM_DEFAULTS[args.stream]["batch_size"])
    n_tokens = H.H_STREAM_DEFAULTS[args.stream]["n_tokens"]
    grid = H.H_STREAM_DEFAULTS[args.stream]["grid_shape"]
    n_cls = P3.phase3_num_classes(streams, args.stream)
    if args.stream == "vision":
        model, _ = load_vit("cpu")
        bb = wrap_backbone(model)
        coco_root = meta["coco_root"]
        file_names = meta["file_names"]
        load_fn = lambda k: td.load_vision_tensor(k, coco_root, file_names[k])
    else:
        model, _, _ = load_beats("cpu")
        bb = wrap_backbone(model)
        fsd_root = meta["fsd_root"]
        rng = np.random.default_rng(int(args.seed))
        load_fn = lambda k: td.load_audio_target(k, fsd_root, data_root,
                                                 target_seconds=10.0,
                                                 crop="random", rng=rng)
    if hasattr(bb, "to") and isinstance(bb, torch.nn.Module):
        bb.to(device)
    else:
        bb.model.to(device)
    prefix_path = args.phase2_ckpt or default_prefix_ckpt(args.stream)
    if prefix_path is None:
        raise SystemExit("no phase-2 prefix checkpoint available")
    adapter2, prefix_meta = P3.load_phase2_prefix(bb, prefix_path, device)
    p1_path = prefix_meta.get("phase1_ckpt")
    if not p1_path or not os.path.exists(p1_path):
        p1_path = H.H_STREAM_DEFAULTS.get(args.stream, {}).get("phase1_ckpt")
    if args.stream == "vision" and (not p1_path or not os.path.exists(p1_path)):
        p1_path = ("/data/hadar/n9-cow/ckpt/E03/"
                   "E03_phase1_diag_20261211-2011_visionA_s0/best.pt")
    p1_model = load_checkpoint(bb, p1_path)
    p1 = p1_model._params()
    from cow.arms.phase2_model import precompute_phase1_weights
    fw = precompute_phase1_weights(bb, p1)
    raw = torch.stack([load_fn(k) for k, _ in train_items]).to(device)
    labels = torch.stack([torch.from_numpy(np.asarray(v, dtype=np.float32))
                          for _, v in train_items]).to(device)
    with torch.no_grad():
        h0 = bb.front_end(raw)[0].float()
    item_ids = [k for k, _ in train_items]
    eligible = H.common_prefix_mask(item_ids, h0.shape[1],
                                    int(args.phase2_seed), int(args.f2)).to(device)
    # paired forced masks for H4/H5 timing (half the eligible positions)
    counts = (eligible.sum(dim=1) // 2).tolist()
    forced_h4 = H.masked_from_counts(item_ids, eligible.cpu(), counts,
                                     int(args.seed), "H4_shuffle").to(device)
    forced_h5 = H.random_mask_matched_rate(item_ids, eligible.cpu(), 0.5,
                                           int(args.seed)).to(device)

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    results = {}
    for arm in H.H_ARM_IDS:
        torch.manual_seed(int(args.seed))
        adapter3 = init_adapter(
            bb, dim=bb.dim, num_classes=n_cls, rank=int(H.H_COMMON_DEFAULTS["rank"]),
            seed=int(args.seed), use_lora=True, use_register=True, n_memory=0,
            use_policy=(H.arm_info(arm)["selector"] is not None),
            policy_hidden=int(H.H_COMMON_DEFAULTS["selector_hidden"]))
        adapter3.to(device)
        adapter3.train()
        opt = torch.optim.AdamW(P3._param_groups(adapter3, {
            "lr_lora": 1e-4, "lr_head": 1e-3, "selector_lr": 1e-3,
            "weight_decay": 1e-2}))
        loss_fn = nn.BCEWithLogitsLoss()
        nb = max(1, h0.shape[0] // batch_size)
        times = []
        for it in range(int(args.time_warmup) + int(args.time_batches)):
            i = (it % nb) * batch_size
            hb = h0[i:i + batch_size]
            lb = labels[i:i + batch_size]
            eb = eligible[i:i + batch_size]
            if arm == "H4":
                fm = forced_h4[i:i + batch_size]
            elif arm == "H5":
                fm = forced_h5[i:i + batch_size]
            else:
                fm = None
            t0 = time.perf_counter()
            w, _ = H.selector_weight(arm, adapter3, hb, eb, grid, forced_mask=fm)
            opt.zero_grad(set_to_none=True)
            with _amp_ctx(device, bool(args.device == "cuda")):
                logits = H.phase3_forward(bb, fw, p1, adapter2, adapter3,
                                          hb, w, eb)
                loss = loss_fn(logits.float(), lb)
            loss.backward()
            opt.step()
            _sync()
            dt = time.perf_counter() - t0
            if it >= int(args.time_warmup):
                times.append(dt)
        # eval forward time (no grad)
        adapter3.eval()
        ev_times = []
        with torch.no_grad():
            for _ in range(2):
                t0 = time.perf_counter()
                with _amp_ctx(device, bool(args.device == "cuda")):
                    logits = H.phase3_forward(bb, fw, p1, adapter2, adapter3,
                                              h0[:batch_size], eligible[:batch_size]
                                              .to(h0.dtype), eligible[:batch_size])
                _sync()
                ev_times.append(time.perf_counter() - t0)
        peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        results[arm] = {
            "train_s_per_batch_mean": float(np.mean(times)),
            "train_s_per_batch_min": float(np.min(times)),
            "eval_s_per_batch_mean": float(np.mean(ev_times)),
            "peak_memory_bytes": peak,
        }
        print(f"[timing] {arm} train {results[arm]['train_s_per_batch_mean']:.4f}s "
              f"eval {results[arm]['eval_s_per_batch_mean']:.4f}s", flush=True)
    # diagnostic F3=16 timing (phase-3 fork states are not used in G3 F3=0)
    from cow.arms import masks as _M
    k3 = min(16, h0.shape[1])
    f3_rows = []
    for key in item_ids:
        f3_rows.append(_M.eval_mask(int(args.seed), key, int(h0.shape[1]), k3))
    f3_mask = torch.from_numpy(np.stack(f3_rows, axis=0)).to(device)
    torch.manual_seed(int(args.seed))
    adapter3 = init_adapter(
        bb, dim=bb.dim, num_classes=n_cls, rank=int(H.H_COMMON_DEFAULTS["rank"]),
        seed=int(args.seed), use_lora=True, use_register=True, n_memory=0,
        use_policy=False, policy_hidden=int(H.H_COMMON_DEFAULTS["selector_hidden"]))
    adapter3.to(device)
    adapter3.train()
    opt = torch.optim.AdamW(P3._param_groups(adapter3, {
        "lr_lora": 1e-4, "lr_head": 1e-3, "selector_lr": 1e-3,
        "weight_decay": 1e-2}))
    loss_fn = nn.BCEWithLogitsLoss()
    t3 = []
    for it in range(int(args.time_warmup) + int(args.time_batches)):
        i = (it % max(1, h0.shape[0] // batch_size)) * batch_size
        hb = h0[i:i + batch_size]; lb = labels[i:i + batch_size]
        eb = eligible[i:i + batch_size]; fb = f3_mask[i:i + batch_size]
        w = eb.to(hb.dtype)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with _amp_ctx(device, bool(args.device == "cuda")):
            logits = H.phase3_forward(bb, fw, p1, adapter2, adapter3,
                                      hb, w, eb, fork3_mask=fb)
            loss = loss_fn(logits.float(), lb)
        loss.backward(); opt.step(); _sync()
        dt = time.perf_counter() - t0
        if it >= int(args.time_warmup):
            t3.append(dt)
    results["H1_F3_16"] = {
        "train_s_per_batch_mean": float(np.mean(t3)),
        "train_s_per_batch_min": float(np.min(t3)),
        "note": "diagnostic phase-3 fork path timing (F3=16), not a training arm",
    }
    print(f"[timing] H1_F3_16 train {results['H1_F3_16']['train_s_per_batch_mean']:.4f}s",
          flush=True)
    out = {
        "stream": args.stream, "device": str(device), "batch_size": batch_size,
        "n_inputs_preloaded": int(h0.shape[0]), "n_tokens": n_tokens,
        "prefix_ckpt": prefix_path, "p1_ckpt": p1_path,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "arms": results,
        "note": ("few-batch forward+backward+step timing on preloaded real "
                 "phase-3 train inputs; excludes data loader/IO and per-epoch "
                 "dev eval; amp=bf16 on CUDA"),
    }
    path = os.path.join(EXP_DIR, f"timing_{args.stream}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    run_id = f"{EXP_ID}_{_dt.datetime.now():%Y%m%d-%H%M}_timing_{args.stream}"
    params = {"stream": args.stream, "device": str(device), "batch_size": batch_size,
              "prefix_ckpt": prefix_path, "seed": args.seed,
              "time_batches": args.time_batches, "time_inputs": n_take}
    _append_results(run_id, "ok", params, out, 0.0,
                    notes="G3 few-batch timing (no training)")
    print(json.dumps({"run_id": run_id, "out": path}, indent=2))


def main():
    args = parse_args()
    if args.exposure_only:
        _run_exposure_only(args)
        return
    if args.time:
        _run_timing(args)
        return
    if args.arm is None:
        raise SystemExit("--arm is required unless --exposure-only/--time")
    if args.smoke:
        _run_smoke(args)
        return
    # Real-data training path is implemented for the future G3 decision; this
    # prep brief does not authorise running it.
    raise SystemExit("G3_prep: real G3 training is NOT authorised; use --smoke")


if __name__ == "__main__":
    main()
