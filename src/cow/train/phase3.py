"""G3 phase-3 historical-read trainer (v2.5 P7 / v2.4 R3-C, S3).

Trains one phase-3 arm H0-H5 on top of a **common trained phase-2 prefix**
(phase-2 forks fixed before outcomes; phase 3 creates no new forks, F3=0).
Every arm learns only its phase-3 register ``r_3``, head ``H_3`` and LoRA
``Delta_3`` under the cumulative shared-adapter convention (v2.4 §R), with the
same data, schedule, optimiser and seed, selecting the best epoch on new-class
(phase-3 inc2) dev mAP only.  No old data/labels, no future phases, no test.

H4/H5 use the per-input history counts / realised exposure rate produced by a
trained H3 reference (``reference.json``); this is the matched count/exposure
control required by the protocol.  Fixed-checkpoint route-swap evaluation is
recorded as a clearly labelled secondary diagnostic, never as a trained arm.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

from cow.arms import history as H
from cow.arms.phase2_model import (
    Phase2Adapter, init_adapter, precompute_phase1_weights,
)
from cow.train import phase2_data as p2d
from cow.train.metrics import macro_map
from cow.train.phase2 import new_class_metrics
from cow.train.trainer import _make_scheduler


class _Tee:
    def __init__(self, *ss):
        self.ss = ss

    def write(self, s):
        for st in self.ss:
            st.write(s)

    def flush(self):
        for st in self.ss:
            st.flush()


def _seed_all(seed: int) -> None:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    random.seed(int(seed))


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _model_state(module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


# ------------------------------------------------------------- data helpers


def phase3_items(streams: dict, stream: str, split: str, data_root: str):
    """Phase-3 (inc2) items: ``[(key, label_vec), ...]`` (current-phase only)."""
    if stream == "vision":
        coco_root = os.path.join(data_root, "coco")
        img2new, img2base, file_names = p2d.load_coco_labels(coco_root, streams, 2)
        items = p2d.vision_phase2_items(streams, split, coco_root, img2new,
                                        file_names, phase=2)
        return items, {"coco_root": coco_root, "file_names": file_names}
    fsd_root = os.path.join(data_root, "fsd50k")
    items = p2d.audio_phase2_items(streams, split, fsd_root=fsd_root, phase=2)
    return items, {"fsd_root": fsd_root}


def phase3_num_classes(streams: dict, stream: str) -> int:
    if stream == "vision":
        return len(p2d.vision_new_classes(streams, phase=2))
    return len(p2d.audio_new_classes(streams, phase=2))


def _prefix_meta_value(state: dict, ckpt_path: str, key: str):
    """Read a prefix-run config field from checkpoint cfg/extra or run record."""
    for src in (state.get("cfg") or {}, state.get("extra") or {}):
        if src.get(key) is not None:
            return src.get(key)
    cfg = state.get("cfg") or {}
    extra = state.get("extra") or {}
    run_id = state.get("run_id") or cfg.get("run_id") or extra.get("run_id")
    if run_id is not None:
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))))
        run_cfg = os.path.join(repo_root, "experiments", "G2_headroom",
                               "runs", str(run_id), "config.json")
        if os.path.exists(run_cfg):
            try:
                with open(run_cfg) as f:
                    rec = json.load(f)
                for src in (rec, rec.get("resolved_cfg") or {},
                            rec.get("params") or {}):
                    if src.get(key) is not None:
                        return src.get(key)
            except Exception:
                pass
        res_path = os.path.join(repo_root, "experiments", "results.jsonl")
        if os.path.exists(res_path):
            try:
                with open(res_path) as f:
                    for line in f:
                        try:
                            rec = json.loads(line)
                        except Exception:
                            continue
                        if rec.get("run_id") != str(run_id):
                            continue
                        for src in (rec.get("params") or {},
                                    rec.get("metrics") or {}):
                            if src.get(key) is not None:
                                return src.get(key)
            except Exception:
                pass
    raise ValueError(
        f"phase-2 prefix checkpoint {ckpt_path} missing {key!r} in cfg/extra "
        "and no matching run record was found")


def _prefix_selection_from_state(state: dict, ckpt_path: str):
    selection_F = _prefix_meta_value(state, ckpt_path, "selection_F")
    seed = _prefix_meta_value(state, ckpt_path, "seed")
    return int(selection_F), int(seed)


def read_prefix_selection_meta(ckpt_path: str) -> dict:
    """Read ``selection_F`` and ``seed`` from a prefix checkpoint/run record."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sel_F, seed = _prefix_selection_from_state(state, ckpt_path)
    return {"selection_F": sel_F, "seed": seed}


def assert_prefix_config(prefix_meta: dict, f2: int, phase2_seed: int) -> None:
    """Assert phase-3 eligibility config matches the prefix's own F2/seed."""
    if not isinstance(prefix_meta, dict):
        raise ValueError("prefix metadata must be a dict")
    ps = prefix_meta.get("selection_F")
    pseed = prefix_meta.get("seed")
    if ps is None or pseed is None:
        raise ValueError(f"prefix metadata missing selection_F/seed: {prefix_meta!r}")
    if int(f2) != int(ps) or int(phase2_seed) != int(pseed):
        raise ValueError(
            f"phase-3 f2={int(f2)} / phase2_seed={int(phase2_seed)} must equal "
            f"prefix checkpoint selection_F={int(ps)} / seed={int(pseed)} "
            f"({prefix_meta.get('phase2_ckpt', 'unknown prefix')})")


def load_phase2_prefix(bb, ckpt_path: str, device):
    """Reconstruct the frozen phase-2 adapter from a G2 ``best.pt`` checkpoint."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ad_state = state["adapter"]
    cfg = state.get("cfg", {}) or {}
    selection_F, seed = _prefix_selection_from_state(state, ckpt_path)
    n_cls = int(ad_state["head.fc2_bias"].shape[0])
    use_lora = any(k.startswith("lora_A.") for k in ad_state)
    use_register = "register" in ad_state
    use_policy = any(k.startswith("policy.") for k in ad_state)
    rank = int(cfg.get("rank", ad_state["lora_A.q"].shape[0] if use_lora else 16))
    n_memory = 0
    adapter2 = init_adapter(
        bb, dim=bb.dim, num_classes=n_cls, rank=rank, seed=seed,
        use_lora=use_lora, use_register=use_register, n_memory=n_memory,
        use_policy=use_policy, policy_hidden=int(cfg.get("policy_hidden", 128)))
    adapter2.load_state_dict(ad_state, strict=True)
    adapter2.to(device)
    adapter2.eval()
    for p in adapter2.parameters():
        p.requires_grad_(False)
    meta = {
        "phase2_ckpt": ckpt_path,
        "phase2_ckpt_sha256": _sha256_file(ckpt_path),
        "phase2_arm": state.get("arm"), "phase2_cfg": cfg,
        "selection_F": selection_F, "seed": seed,
        "phase1_ckpt": cfg.get("phase1_ckpt"),
        "n_classes_phase2": n_cls, "rank": rank,
        "use_lora": use_lora, "use_register": use_register,
    }
    return adapter2, meta


# --------------------------------------------------------------- config


def phase3_config(stream: str, arm: str, **overrides) -> dict:
    if arm not in H.H_ARM_IDS:
        raise ValueError(f"unknown arm {arm!r}")
    if stream not in H.H_STREAM_DEFAULTS:
        raise ValueError(f"unknown stream {stream!r}")
    cfg = dict(H.H_COMMON_DEFAULTS)
    cfg.update(H.H_STREAM_DEFAULTS[stream])
    cfg.update({"arm": arm, "stream": stream, "exp_id": "G3_prep",
                "select_window": "all"})
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    if str(cfg.get("select_window", "all")) not in ("all", "main_only"):
        raise ValueError(f"unknown select_window {cfg.get('select_window')!r}; "
                         "expected 'all' or 'main_only'")
    if (cfg.get("prefix_selection_F") is not None
            or cfg.get("prefix_seed") is not None):
        assert_prefix_config(
            {"selection_F": cfg.get("prefix_selection_F"),
             "seed": cfg.get("prefix_seed"),
             "phase2_ckpt": cfg.get("phase2_ckpt")},
            cfg["f2"], cfg["phase2_seed"])
    return cfg


# --------------------------------------------------------------- optimizer


def _param_groups(adapter3: Phase2Adapter, cfg: dict):
    groups = []
    if adapter3.use_lora:
        groups.append({"params": adapter3.lora_params(),
                       "lr": float(cfg["lr_lora"]),
                       "weight_decay": float(cfg["weight_decay"])})
    tok = []
    if adapter3.register is not None:
        tok.append(adapter3.register)
    if adapter3.head is not None:
        tok.extend(list(adapter3.head.parameters()))
    if tok:
        groups.append({"params": tok, "lr": float(cfg["lr_head"]),
                       "weight_decay": float(cfg["weight_decay"])})
    if adapter3.policy is not None:
        groups.append({"params": list(adapter3.policy.parameters()),
                       "lr": float(cfg["selector_lr"]),
                       "weight_decay": 0.0})
    return groups


# ------------------------------------------------------------- mask helpers


def _forced_batch(arm: str, item_ids, eligible_cpu: torch.Tensor,
                  reference: dict | None, split: str, seed: int):
    mode = H.arm_info(arm)["mode"]
    if mode not in ("shuffled", "random"):
        return None
    if reference is None:
        raise ValueError(f"{arm} requires --reference (H3 reference.json)")
    if mode == "shuffled":
        counts = reference.get(f"counts_{split}")
        if counts is None:
            raise ValueError(f"reference missing counts_{split} for H4")
        cnt = [int(counts[str(k)]) for k in item_ids]
        return H.masked_from_counts(item_ids, eligible_cpu, cnt, seed, "H4_shuffle")
    counts = reference.get(f"counts_{split}")
    if counts is not None:
        # H5 matched realised exposure per batch: exact H3 total reads in this batch
        target = int(sum(int(counts[str(k)]) for k in item_ids))
        return H.random_mask_matched_batch(
            item_ids, eligible_cpu, target_total=target, seed=seed,
            tag="H5_random_batch")
    rate = reference.get(f"rate_{split}", reference.get("rate_train"))
    if rate is None:
        raise ValueError(f"reference missing counts_{split}/rate_{split}/rate_train for H5")
    return H.random_mask_matched_batch(
        item_ids, eligible_cpu, rate=float(rate), seed=seed,
        tag="H5_random_batch")


def _batch_weights(arm: str, adapter3, h0, eligible, grid_shape, item_ids,
                   reference, split, seed):
    forced = None
    if H.arm_info(arm)["mode"] in ("shuffled", "random"):
        forced = _forced_batch(arm, item_ids, eligible.detach().cpu(),
                               reference, split, seed).to(h0.device)
    return H.selector_weight(arm, adapter3, h0, eligible, grid_shape,
                             forced_mask=forced)


# ----------------------------------------------------------------- train/eval


def _iter_batches(cfg, items, order, split: str, rng):
    source = cfg.get("source") if split == "train" else cfg.get("dev_source")
    batch_size = int(cfg["batch_size"])
    workers = int(cfg.get("workers", 0))
    device = cfg["device"]
    if source is not None:
        from cow.train.phase2 import iter_source_batches
        it = iter_source_batches(source, items, order, batch_size, workers,
                                 device, rng=rng, train=(split == "train"))
        for raw, lab, idxs in it:
            yield raw, lab, idxs.tolist()
    else:
        load_fn = cfg["load_input"] if split == "train" else cfg["load_dev_input"]
        for i in range(0, len(order), batch_size):
            idxs = order[i:i + batch_size]
            raw = torch.stack([load_fn(items[j][0]) for j in idxs])
            lab = torch.stack([torch.from_numpy(np.asarray(items[j][1], dtype=np.float32))
                               for j in idxs])
            yield raw, lab, idxs


def evaluate_dev_phase3(cfg, bb, fw, p1, adapter2, adapter3,
                        dev_items, reference, max_batches=None):
    adapter3.eval()
    device = cfg["device"]
    amp = bool(cfg.get("amp", True))
    from cow.train.trainer import _amp_ctx
    scores, labels, hist_counts, elig_counts = [], [], [], []
    n_batches = 0
    n_tokens_seen = 0
    order = list(range(len(dev_items)))
    rng = np.random.default_rng(int(cfg["seed"]))
    with torch.no_grad():
        for raw, lab, idxs in _iter_batches(cfg, dev_items, order, "dev", rng):
            if max_batches and n_batches >= int(max_batches):
                break
            raw = raw.to(device)
            h0 = bb.front_end(raw)[0].float()
            B, n, _ = h0.shape
            item_ids = [dev_items[j][0] for j in idxs]
            eligible = H.common_prefix_mask(item_ids, n, int(cfg["phase2_seed"]),
                                            int(cfg["f2"])).to(device)
            w, _ = _batch_weights(cfg["arm"], adapter3, h0, eligible,
                                  cfg["grid_shape"], item_ids, reference,
                                  "dev", int(cfg["seed"]))
            w_det = (w.detach() > 0.5).to(h0.dtype) * eligible.to(h0.dtype)
            with _amp_ctx(device, amp):
                logits = H.phase3_forward(bb, fw, p1, adapter2, adapter3, h0,
                                          w_det, eligible)
            scores.append(logits.float().cpu().numpy())
            labels.append(lab.numpy())
            hist_counts.extend(w_det.sum(dim=1).cpu().tolist())
            elig_counts.extend(eligible.sum(dim=1).cpu().tolist())
            n_tokens_seen = int(n)
            n_batches += 1
    scores = np.concatenate(scores, axis=0)
    labels = np.concatenate(labels, axis=0)
    total_hist = float(np.sum(hist_counts))
    total_elig = float(np.sum(elig_counts))
    total_pos = float(scores.shape[0] * n_tokens_seen)
    stats = {
        "realised_history_read_count_mean": float(np.mean(hist_counts)),
        "realised_history_read_count_max": int(np.max(hist_counts)),
        "eligible_count_mean": float(np.mean(elig_counts)),
        "eligible_count_max": int(np.max(elig_counts)),
        "realised_history_reads_total": int(total_hist),
        "eligible_positions_total": int(total_elig),
        "realised_history_fraction_among_eligible": (
            total_hist / total_elig if total_elig else 0.0),
        "realised_history_fraction_all_positions": (
            total_hist / total_pos if total_pos else 0.0),
        "n_batches_eval": int(n_batches),
        "n_inputs_eval": int(scores.shape[0]),
    }
    return scores, labels, stats


def _prepare_dev_arrays(cfg, bb, dev_items, max_inputs=None):
    """Front-end states + labels for exposure/retention/negative transfer."""
    device = cfg["device"]
    order = list(range(len(dev_items)))
    if max_inputs is not None:
        order = order[:int(max_inputs)]
    rng = np.random.default_rng(int(cfg["seed"]))
    hs, ls, keys, raws = [], [], [], []
    with torch.no_grad():
        for raw, lab, idxs in _iter_batches(cfg, dev_items, order, "dev", rng):
            raw = raw.to(device)
            h0 = bb.front_end(raw)[0].float()
            hs.append(h0)
            ls.append(lab.to(device))
            keys.extend([dev_items[j][0] for j in idxs])
            raws.append(raw)
    return (torch.cat(hs, 0) if hs else None,
            torch.cat(ls, 0) if ls else None,
            keys, torch.cat(raws, 0) if raws else None)


def compute_reference_assignments(cfg, adapter3, items, split: str):
    """Per-item H3 hard history counts + realised exposure rate."""
    device = cfg["device"]
    order = list(range(len(items)))
    rng = np.random.default_rng(int(cfg["seed"]))
    counts, total_hist, total_elig = {}, 0, 0
    for raw, lab, idxs in _iter_batches(cfg, items, order, split, rng):
        raw = raw.to(device)
        with torch.no_grad():
            h0 = cfg["bb"].front_end(raw)[0].float()
        n = h0.shape[1]
        item_ids = [items[j][0] for j in idxs]
        eligible = H.common_prefix_mask(item_ids, n, int(cfg["phase2_seed"]),
                                        int(cfg["f2"])).to(device)
        w, _ = H.selector_weight("H3", adapter3, h0, eligible,
                                 cfg["grid_shape"])
        cnt = H.reference_counts_from_weights(eligible, w)
        for key, c in zip(item_ids, cnt):
            counts[str(key)] = int(c)
        total_hist += int(sum(cnt))
        total_elig += int(eligible.sum().item())
    return {"counts": counts, "rate": float(total_hist / total_elig)
            if total_elig else 0.0,
            "total_history_reads": int(total_hist),
            "total_eligible_positions": int(total_elig)}


RETENTION_PRED_AGREEMENT = 1.0
RETENTION_FP32_MAX_ABS = 5e-4
RETENTION_FP64_MAX_ABS = 1e-9


def _retention_stats(z1, z2, z1_ref, z2_ref, tol: float):
    d1 = (z1.float() - z1_ref.float()).abs()
    d2 = (z2.float() - z2_ref.float()).abs()
    pa1 = float(((z1 > 0) == (z1_ref > 0)).float().mean().item()) \
        if z1.numel() else 1.0
    pa2 = float(((z2 > 0) == (z2_ref > 0)).float().mean().item()) \
        if z2.numel() else 1.0
    max1 = float(d1.max().item()) if z1.numel() else 0.0
    max2 = float(d2.max().item()) if z2.numel() else 0.0
    return {
        "phase1_retention_max_abs": max1,
        "phase1_retention_mean_abs": float(d1.mean().item()) if z1.numel() else 0.0,
        "phase1_pred_agreement": pa1,
        "phase1_equality_rate_noisefloor": float(
            (d1.max(dim=1).values <= tol).float().mean().item()) if z1.numel() else 1.0,
        "phase1_bitwise_rate": float(
            (d1.max(dim=1).values == 0).float().mean().item()) if z1.numel() else 1.0,
        "phase2_retention_max_abs": max2,
        "phase2_retention_mean_abs": float(d2.mean().item()) if z2.numel() else 0.0,
        "phase2_pred_agreement": pa2,
        "phase2_equality_rate_noisefloor": float(
            (d2.max(dim=1).values <= tol).float().mean().item()) if z2.numel() else 1.0,
        "phase2_bitwise_rate": float(
            (d2.max(dim=1).values == 0).float().mean().item()) if z2.numel() else 1.0,
        "pass": bool(pa1 == RETENTION_PRED_AGREEMENT
                     and pa2 == RETENTION_PRED_AGREEMENT
                     and max1 <= tol and max2 <= tol),
    }


def retention_metrics_items(cfg, bb, p1, adapter2, adapter3, dev_items,
                            reference, max_inputs: int = 500):
    """Phase-1/2 retention on dev: packed fp32 AND deployed batched/amp path."""
    device = cfg["device"]
    amp = bool(cfg.get("amp", True))
    fw = precompute_phase1_weights(bb, p1)
    order = list(range(min(int(max_inputs), len(dev_items))))
    rng = np.random.default_rng(int(cfg["seed"]))
    adapter3.eval()
    z1_list, z2_list, z1p_list, z2p_list = [], [], [], []
    z1d_list, z2d_list, z1i_list, z2i_list = [], [], [], []
    from cow.train.trainer import _amp_ctx
    from cow.train.model import plain_forward
    from cow.arms.phase2_model import phase2_forward
    from cow.maps import init_version_map
    from cow.versioned import versioned_forward
    with torch.no_grad():
        for raw, lab, idxs in _iter_batches(cfg, dev_items, order, "dev", rng):
            raw = raw.to(device)
            h0 = bb.front_end(raw)[0].float()
            n = h0.shape[1]
            item_ids = [dev_items[j][0] for j in idxs]
            eligible = H.common_prefix_mask(item_ids, n, int(cfg["phase2_seed"]),
                                            int(cfg["f2"])).to(device)
            w, _ = _batch_weights(cfg["arm"], adapter3, h0, eligible,
                                  cfg["grid_shape"], item_ids, reference,
                                  "dev", int(cfg["seed"]))
            w_det = (w.detach() > 0.5).to(h0.dtype) * eligible.to(h0.dtype)
            V = H.version_map_phase3(eligible)
            reads = H.build_reads(eligible, w_det > 0.5)
            z1p, z2p = H.packed_prefix_forward(bb, p1, adapter2, h0, eligible)
            zs = H.packed_phase3_forward(bb, p1, adapter2, adapter3, h0, V, reads)
            z1_list.append(zs[0].detach().cpu())
            z2_list.append(zs[1].detach().cpu())
            z1p_list.append(z1p.detach().cpu())
            z2p_list.append(z2p.detach().cpu())
            with _amp_ctx(device, amp):
                z1d, z2d, _ = H.phase3_forward(
                    bb, fw, p1, adapter2, adapter3, h0, w_det, eligible,
                    return_all=True)
                z2i = phase2_forward(bb, fw, p1, adapter2, h0,
                                     mask=eligible, mode="cow")
                if bb.kind == "beats" or hasattr(bb.model, "blocks"):
                    z1i = plain_forward(bb, p1, raw, p=1, h0=h0)
                else:
                    z1i = None
            if z1i is None:
                # minimal synthetic test backbone without model.blocks:
                # independent versioned P=1 oracle (fp32)
                V1 = init_version_map(1, n, 1, device=device)
                z1i = torch.cat([
                    versioned_forward(bb, p1, None, V1,
                                      head_mode="register",
                                      h0=h0[b:b + 1])[0]
                    for b in range(h0.shape[0])], dim=0)
            z1d_list.append(z1d.detach().cpu())
            z2d_list.append(z2d.detach().cpu())
            z1i_list.append(z1i.detach().cpu())
            z2i_list.append(z2i.detach().cpu())
    tol = RETENTION_FP64_MAX_ABS if h0.dtype == torch.float64 \
        else RETENTION_FP32_MAX_ABS
    base = {
        "retention_thresholds": {
            "pred_agreement": RETENTION_PRED_AGREEMENT,
            "max_abs_drift_fp32": RETENTION_FP32_MAX_ABS,
            "max_abs_drift_fp64": RETENTION_FP64_MAX_ABS,
        },
        "retention_noisefloor_tol": float(tol),
        "deployed_retention_noisefloor_tol": float(tol),
        "deployed_retention_amp": bool(amp),
        "deployed_retention_precision": (
            "bf16 autocast" if amp and torch.device(device).type == "cuda"
            else "fp32"),
    }
    if not z1_list:
        return {**base, "retention_path": "packed+deployed_batched",
                "retention_n_inputs": 0, "deployed_retention_n_inputs": 0,
                "packed_retention_pass": False,
                "deployed_retention_pass": False}
    z1 = torch.cat(z1_list); z2 = torch.cat(z2_list)
    z1p = torch.cat(z1p_list); z2p = torch.cat(z2p_list)
    z1d = torch.cat(z1d_list); z2d = torch.cat(z2d_list)
    z1i = torch.cat(z1i_list); z2i = torch.cat(z2i_list)
    packed = _retention_stats(z1, z2, z1p, z2p, tol)
    deployed = _retention_stats(z1d, z2d, z1i, z2i, tol)
    packed_pass = bool(packed.pop("pass"))
    deployed_pass = bool(deployed.pop("pass"))
    out = {
        **base,
        "retention_path": "packed+deployed_batched",
        "retention_n_inputs": int(z1.shape[0]),
        "deployed_retention_n_inputs": int(z1d.shape[0]),
        "note": "phase-1/2 logits vs intact prefix: packed P=3/P=1/P=2 fp32 "
                "and deployed batched phase3_forward vs intact under the same "
                "autocast setting that produced the dev scores",
        "packed_retention_pass": packed_pass,
        "deployed_retention_pass": deployed_pass,
        "retention_pass": bool(packed_pass and deployed_pass),
    }
    out.update(packed)
    for k, v in deployed.items():
        out[f"deployed_{k}"] = v
    return out


def _save_ckpt(adapter3, path: str, cfg: dict, extra: dict):
    state = {
        "arm": cfg["arm"], "stream": cfg["stream"],
        "adapter": _model_state(adapter3),
        "cfg": {k: v for k, v in cfg.items()
                if k not in ("bb", "p1", "adapter2", "train_items", "dev_items",
                             "load_input", "load_dev_input", "source",
                             "dev_source", "log", "reference")},
        "extra": extra,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)
    return _sha256_file(path)


# ------------------------------------------------------------------ trainer


def train_phase3(cfg: dict) -> dict:
    """Run one phase-3 arm on the common phase-2 prefix; no new forks (F3=0)."""
    arm = cfg["arm"]
    H.arm_info(arm)
    if ("prefix_selection_F" in cfg or "prefix_seed" in cfg):
        assert_prefix_config(
            {"selection_F": cfg.get("prefix_selection_F"),
             "seed": cfg.get("prefix_seed"),
             "phase2_ckpt": cfg.get("phase2_ckpt")},
            cfg["f2"], cfg["phase2_seed"])
    bb = cfg["bb"]
    p1 = cfg["p1"]
    adapter2 = cfg["adapter2"]
    device = cfg["device"]
    seed = int(cfg["seed"])
    _seed_all(seed)
    tag = cfg.get("run_id", "")
    log = cfg.get("log", lambda m: print(f"[{tag}] {m}", flush=True))
    cfg.setdefault("workers", 0)
    reference = cfg.get("reference")
    fw = precompute_phase1_weights(bb, p1)
    adapter3 = init_adapter(
        bb, dim=bb.dim, num_classes=int(cfg["n_new_classes"]),
        rank=int(cfg["rank"]), seed=seed, use_lora=True, use_register=True,
        n_memory=0, use_policy=(H.arm_info(arm)["selector"] is not None),
        policy_hidden=int(cfg.get("selector_hidden", 128)))
    adapter3.to(device)
    adapter3.train()

    train_items = cfg["train_items"]
    dev_items = cfg["dev_items"]
    epochs = int(cfg["epochs"])
    if cfg.get("smoke"):
        epochs = int(cfg.get("smoke_epochs", 1))
    batch_size = int(cfg["batch_size"])
    amp = bool(cfg.get("amp", True))
    from cow.train.trainer import _amp_ctx
    steps_per_epoch = max(1, math.ceil(len(train_items) / batch_size))
    optimizer = torch.optim.AdamW(_param_groups(adapter3, cfg))
    scheduler = _make_scheduler(optimizer, epochs, steps_per_epoch)
    loss_fn = nn.BCEWithLogitsLoss()
    select_window = str(cfg.get("select_window", "all"))
    if select_window not in ("all", "main_only"):
        raise ValueError(f"unknown select_window {select_window!r}")
    # Phase 3 has no arm-specific warm-up epochs; main_only excludes the
    # generic first 40% epoch window symmetrically for every arm if requested.
    warmup_epochs = (int(round(epochs * 0.4))
                     if select_window == "main_only" else 0)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    log(f"start arm={arm} stream={cfg['stream']} epochs={epochs} "
        f"steps/epoch={steps_per_epoch} n_train={len(train_items)} "
        f"n_dev={len(dev_items)} f2={cfg['f2']} select_window={select_window} "
        f"smoke={bool(cfg.get('smoke'))}")

    dev_map_per_epoch, train_loss_per_epoch = [], []
    wall_per_epoch, eval_wall_per_epoch = [], []
    best_map, best_epoch, best_state = -1.0, -1, None
    best_scores = best_labels = best_eval_stats = None
    last_scores = last_labels = last_eval_stats = None
    sel_soft_per_epoch = []
    train_hist_reads_total = 0.0
    train_elig_positions_total = 0.0
    train_inputs_seen = 0
    train_selector_soft_sum = 0.0
    train_selector_soft_n = 0.0

    for epoch in range(epochs):
        te0 = time.time()
        adapter3.train()
        order = list(range(len(train_items)))
        rng.shuffle(order)
        total_loss, n_batches = 0.0, 0
        max_tr = cfg.get("max_train_batches")
        for raw, lab, idxs in _iter_batches(cfg, train_items, order, "train", rng):
            if max_tr and n_batches >= int(max_tr):
                break
            raw = raw.to(device, non_blocking=True)
            lab_dev = lab.to(device).float()
            with torch.no_grad():
                h0 = bb.front_end(raw)[0].float()
            B, n, _ = h0.shape
            item_ids = [train_items[j][0] for j in idxs]
            eligible = H.common_prefix_mask(item_ids, n, int(cfg["phase2_seed"]),
                                            int(cfg["f2"])).to(device)
            w, aux = _batch_weights(arm, adapter3, h0, eligible,
                                    cfg["grid_shape"], item_ids, reference,
                                    "train", seed)
            hard_train = (w.detach() > 0.5) & eligible
            train_hist_reads_total += float(hard_train.sum().item())
            train_elig_positions_total += float(eligible.sum().item())
            train_inputs_seen += int(B)
            if aux.get("selector_soft_mean") is not None and eligible.any():
                n_el = float(eligible.sum().item())
                train_selector_soft_sum += float(aux["selector_soft_mean"]) * n_el
                train_selector_soft_n += n_el
            optimizer.zero_grad(set_to_none=True)
            with _amp_ctx(device, amp):
                logits = H.phase3_forward(bb, fw, p1, adapter2, adapter3, h0,
                                          w, eligible)
                loss = loss_fn(logits.float(), lab_dev)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.detach().item())
            n_batches += 1
        wall_per_epoch.append(time.time() - te0)
        train_loss_per_epoch.append(total_loss / max(1, n_batches))

        tev0 = time.time()
        scores, labels, estats = evaluate_dev_phase3(
            cfg, bb, fw, p1, adapter2, adapter3, dev_items, reference,
            max_batches=cfg.get("max_dev_batches"))
        eval_wall_per_epoch.append(time.time() - tev0)
        last_scores, last_labels, last_eval_stats = scores, labels, estats
        nm = new_class_metrics(scores, labels)
        dev_map = nm["new_macro_map"]
        dev_map_per_epoch.append(dev_map)
        selectable = (select_window == "all") or (epoch >= warmup_epochs)
        if selectable and np.isfinite(dev_map) and dev_map > best_map:
            best_map = float(dev_map)
            best_epoch = epoch
            best_state = copy.deepcopy(adapter3.state_dict())
            best_scores = scores.copy()
            best_labels = labels.copy()
            best_eval_stats = estats
        log(f"epoch {epoch + 1}/{epochs} loss {train_loss_per_epoch[-1]:.4f} "
            f"new_dev_mAP {dev_map:.4f} wall {wall_per_epoch[-1]:.1f}s "
            f"eval {eval_wall_per_epoch[-1]:.1f}s best {best_map:.4f}"
            f"@{best_epoch + 1}")

    best_fallback_last = False
    if best_state is None:
        if last_scores is None:
            raise RuntimeError("no dev evaluation produced")
        best_fallback_last = True
        best_epoch = epochs - 1
        best_state = copy.deepcopy(adapter3.state_dict())
        best_scores, best_labels, best_eval_stats = last_scores, last_labels, last_eval_stats
        best_map = float(dev_map_per_epoch[-1]) if dev_map_per_epoch else float("nan")
        log("WARNING: no finite dev mAP; best_fallback_last=true")
    adapter3.load_state_dict(best_state, strict=True)
    adapter3.eval()

    # ---- final metrics on best state
    final_new = new_class_metrics(best_scores, best_labels)
    final_new["selection_metric"] = "new_class_dev_macro_map"

    # ---- retention check (packed path) on dev subset
    ret = retention_metrics_items(
        cfg, bb, p1, adapter2, adapter3, dev_items, reference,
        max_inputs=int(cfg.get("retention_subset", 16)))

    # ---- exposure report on dev (current-phase labels)
    exp = _exposure_from_dev(cfg, bb, adapter3, dev_items, reference,
                             max_inputs=cfg.get("exposure_subset"))
    selector_stats = exp.pop("selector_stats", {})

    # ---- secondary fixed-checkpoint route swap (same trained adapter3)
    route_swap = {}
    if bool(cfg.get("route_swap", True)):
        if not cfg.get("skip_route_swap_smoke", False):
            route_swap = _route_swap_eval(cfg, bb, fw, p1, adapter2, adapter3,
                                          dev_items, reference,
                                          max_batches=cfg.get("max_dev_batches"))
            route_swap["route_swap_label"] = (
                "fixed-checkpoint route swap (evaluation-only, NOT a trained arm)")

    # ---- negative-transfer diagnostic on dev subset
    neg = {}
    if bool(cfg.get("negative_transfer", True)):
        neg = _negative_transfer_from_dev(
            cfg, bb, fw, p1, adapter2, adapter3, dev_items, reference,
            max_inputs=int(cfg.get("negative_transfer_inputs", 4)),
            max_positions=int(cfg.get("negative_transfer_positions", 16)))

    # ---- H3 reference assignments for H4/H5
    ref_info = {}
    if arm == "H3" and bool(cfg.get("write_reference", True)):
        ref_train = compute_reference_assignments(cfg, adapter3, train_items, "train")
        ref_dev = compute_reference_assignments(cfg, adapter3, dev_items, "dev")
        reference_out = {
            "source_arm": "H3",
            "source_run_id": tag,
            "counts_train": ref_train["counts"],
            "counts_dev": ref_dev["counts"],
            "rate_train": ref_train["rate"],
            "rate_dev": ref_dev["rate"],
            "total_history_reads_train": ref_train["total_history_reads"],
            "total_eligible_positions_train": ref_train["total_eligible_positions"],
            "total_history_reads_dev": ref_dev["total_history_reads"],
            "total_eligible_positions_dev": ref_dev["total_eligible_positions"],
        }
        ref_path = cfg.get("reference_out")
        if ref_path:
            os.makedirs(os.path.dirname(ref_path), exist_ok=True)
            with open(ref_path, "w") as f:
                json.dump(reference_out, f, indent=2)
            ref_info = {"reference_path": ref_path,
                        "reference_rate_train": ref_train["rate"],
                        "reference_rate_dev": ref_dev["rate"]}
        else:
            ref_info = reference_out

    total_wall = time.time() - t0
    ckpt_info = {}
    ckpt_dir = cfg.get("ckpt_dir")
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
        best_path = os.path.join(ckpt_dir, "best.pt")
        extra = {
            "best_epoch": best_epoch, "best_dev_map": best_map,
            "best_fallback_last": bool(best_fallback_last),
            "phase2_ckpt": cfg.get("phase2_ckpt"),
            "phase2_ckpt_sha256": cfg.get("phase2_ckpt_sha256"),
            "phase1_ckpt": cfg.get("phase1_ckpt"),
            "eligibility_path": cfg.get("eligibility_path"),
            "eligibility_sha256": cfg.get("eligibility_sha256"),
            "f2": int(cfg["f2"]), "f3": 0,
            "select_window": select_window,
        }
        sha = _save_ckpt(adapter3, best_path, cfg, extra)
        ckpt_info = {"best_ckpt": best_path, "best_ckpt_sha256": sha}

    trainable_params = int(sum(p.numel() for p in adapter3.parameters()
                               if p.requires_grad))
    policy_params = int(sum(p.numel() for p in adapter3.policy.parameters())
                         if adapter3.policy is not None else 0)
    trainable_by_group = {}
    if adapter3.use_lora:
        trainable_by_group["lora"] = int(sum(p.numel() for p in adapter3.lora_params()))
    if adapter3.register is not None:
        trainable_by_group["register"] = int(adapter3.register.numel())
    if adapter3.head is not None:
        trainable_by_group["head"] = int(sum(p.numel() for p in adapter3.head.parameters()))
    if adapter3.policy is not None:
        trainable_by_group["policy"] = policy_params
    train_realised_fraction = (train_hist_reads_total / train_elig_positions_total
                               if train_elig_positions_total else 0.0)
    train_realised_all = (train_hist_reads_total /
                          (train_inputs_seen * int(cfg["n_tokens"]))
                          if train_inputs_seen else 0.0)
    train_reads_per_input = (train_hist_reads_total / train_inputs_seen
                             if train_inputs_seen else 0.0)
    train_selector_soft_mean = (train_selector_soft_sum / train_selector_soft_n
                                if train_selector_soft_n else None)

    metrics = {
        "dev_map_per_epoch": dev_map_per_epoch,
        "train_loss_per_epoch": train_loss_per_epoch,
        "wall_per_epoch_s": wall_per_epoch,
        "eval_wall_per_epoch_s": eval_wall_per_epoch,
        "best_dev_map": best_map,
        "best_epoch": best_epoch,
        "best_fallback_last": bool(best_fallback_last),
        "best_eval_stats": best_eval_stats,
        **final_new,
        **ret,
        "exposure": exp,
        "selector_stats": selector_stats,
        "negative_transfer": neg,
        **route_swap,
        "select_window": select_window,
        "selection_warmup_epochs": int(warmup_epochs),
        "selected_epochs": [int(e) for e in range(epochs)
                            if (select_window == "all") or (e >= warmup_epochs)],
        "train_realised_history_reads_total": int(train_hist_reads_total),
        "train_eligible_positions_total": int(train_elig_positions_total),
        "train_realised_history_fraction_among_eligible": float(train_realised_fraction),
        "train_realised_history_fraction_all_positions": float(train_realised_all),
        "train_realised_history_reads_mean_per_input": float(train_reads_per_input),
        "train_selector_soft_mean": train_selector_soft_mean,
        "trainable_params": trainable_params,
        "trainable_params_without_policy": int(trainable_params - policy_params),
        "policy_params": policy_params,
        "trainable_params_by_group": trainable_by_group,
        "training_wall_s": float(total_wall),
        "train_s_per_batch": (float(sum(wall_per_epoch) /
                                     max(1, len(wall_per_epoch) * steps_per_epoch))),
        "n_train": len(train_items),
        "n_dev": len(dev_items),
        "n_tokens": int(cfg["n_tokens"]),
        "epochs": epochs,
        "steps_per_epoch": steps_per_epoch,
        "f2": int(cfg["f2"]),
        "f3": 0,
        "precision": ("bf16 autocast (transformer), fp32 front end + head"
                      if amp and torch.device(device).type == "cuda" else "fp32"),
        **ckpt_info,
        **ref_info,
        "phase2_ckpt": cfg.get("phase2_ckpt"),
        "phase2_ckpt_sha256": cfg.get("phase2_ckpt_sha256"),
        "phase1_ckpt": cfg.get("phase1_ckpt"),
        "eligibility_path": cfg.get("eligibility_path"),
        "eligibility_sha256": cfg.get("eligibility_sha256"),
    }
    eval_item_ids = [dev_items[j][0] for j in range(int(best_scores.shape[0]))]
    return {"metrics": metrics, "adapter": adapter3,
            "dev_scores": best_scores, "dev_labels": best_labels,
            "dev_item_ids": eval_item_ids}


# ---------------------------------------------------- diagnostics from dev


def _exposure_from_dev(cfg, bb, adapter3, dev_items, reference,
                       max_inputs=None):
    device = cfg["device"]
    order = list(range(len(dev_items)))
    if max_inputs is not None:
        order = order[:int(max_inputs)]
    rng = np.random.default_rng(int(cfg["seed"]))
    el_list, hi_list, lab_list = [], [], []
    soft_vals = []
    arm = cfg["arm"]
    adapter3.eval()
    with torch.no_grad():
        for raw, lab, idxs in _iter_batches(cfg, dev_items, order, "dev", rng):
            raw = raw.to(device)
            h0 = bb.front_end(raw)[0].float()
            n = h0.shape[1]
            item_ids = [dev_items[j][0] for j in idxs]
            eligible = H.common_prefix_mask(item_ids, n, int(cfg["phase2_seed"]),
                                            int(cfg["f2"])).to(device)
            w, aux = _batch_weights(arm, adapter3, h0, eligible,
                                    cfg["grid_shape"], item_ids, reference,
                                    "dev", int(cfg["seed"]))
            hi = (w.detach() > 0.5) & eligible
            el_list.append(eligible.cpu().numpy())
            hi_list.append(hi.cpu().numpy())
            lab_list.append(lab.numpy())
            ps = aux.get("selector_soft")
            if ps is not None:
                ps = ps.detach().float()
                if ps.dim() == 1:
                    ps = ps[:, None].expand_as(eligible)
                if eligible.any():
                    soft_vals.append(ps[eligible].cpu().numpy().reshape(-1))
    if not el_list:
        return {}
    el = np.concatenate(el_list, 0)
    hi = np.concatenate(hi_list, 0)
    lab = np.concatenate(lab_list, 0)
    V = np.asarray(H.version_map_phase3(torch.from_numpy(el)).numpy())
    exp = H.exposure_summary(el, hi, labels=lab, V=V, fork3=None,
                             n_transition=3)
    sel = {
        "arm": arm,
        "selector": H.arm_info(arm)["selector"],
        "mode": H.arm_info(arm)["mode"],
        "hard_fraction_among_eligible": float(
            exp["fraction_actually_reading_intermediate_among_eligible"]),
        "hard_fraction_all_positions": float(
            exp["fraction_actually_reading_intermediate_all_positions"]),
        "fraction_inputs_with_any_history_read": float(
            exp["fraction_inputs_with_any_history_read"]),
        "soft_mean": None, "soft_std": None,
        "soft_min": None, "soft_max": None,
        "n_eligible": int(exp["eligible_positions_total"]),
    }
    if soft_vals:
        all_soft = np.concatenate(soft_vals, axis=0)
        if all_soft.size:
            sel.update({
                "soft_mean": float(np.mean(all_soft)),
                "soft_std": float(np.std(all_soft, ddof=1)) if all_soft.size > 1 else 0.0,
                "soft_min": float(np.min(all_soft)),
                "soft_max": float(np.max(all_soft)),
            })
    if reference is not None and H.arm_info(arm)["mode"] in ("shuffled", "random"):
        sel.update({
            "reference_source_arm": reference.get("source_arm"),
            "reference_source_run_id": reference.get("source_run_id"),
            "reference_rate_train": reference.get("rate_train"),
            "reference_rate_dev": reference.get("rate_dev"),
            "exposure_matching": ("per-input count-preserving random subset "
                                  "of eligible positions (matches H3 per-input "
                                  "count; does not use H3 selected positions)"
                                  if arm == "H4" else
                                  "per-batch exact total matching H3 realised "
                                  "history-read count summed over the batch"),
        })
    exp["selector_stats"] = sel
    return exp


def _route_swap_eval(cfg, bb, fw, p1, adapter2, adapter3, dev_items,
                     reference, max_batches=None):
    """Same trained checkpoint evaluated under forced H0/H1 read rules."""
    out = {}
    for arm_name, key in (("H0", "route_swap_base"), ("H1", "route_swap_latest")):
        cfg2 = dict(cfg)
        cfg2["arm"] = arm_name
        # H4/H5 reference irrelevant under forced H0/H1
        sc, lb, st = evaluate_dev_phase3(cfg2, bb, fw, p1, adapter2, adapter3,
                                         dev_items, reference,
                                         max_batches=max_batches)
        nm = new_class_metrics(sc, lb)
        out[f"{key}_new_macro_map"] = nm["new_macro_map"]
        out[f"{key}_new_bce"] = nm["new_bce"]
        out[f"{key}_roles"] = ("same trained checkpoint forced to "
                               + ("base fallback (H0)" if arm_name == "H0"
                                  else "fixed latest (H1)"))
    return out


def _negative_transfer_from_dev(cfg, bb, fw, p1, adapter2, adapter3,
                                dev_items, reference, max_inputs=4,
                                max_positions=16):
    device = cfg["device"]
    dev_source = cfg.get("dev_source")
    if dev_source is not None:
        # use the synchronous loader for a tiny diagnostic subset even if a
        # cache source is configured, to keep the diagnostic bounded
        load_fn = cfg["load_dev_input"]
    else:
        load_fn = cfg["load_dev_input"]
    n_take = min(int(max_inputs), len(dev_items))
    if n_take <= 0:
        return {}
    raw = torch.stack([load_fn(dev_items[j][0]) for j in range(n_take)]).to(device)
    lab = torch.stack([torch.from_numpy(np.asarray(dev_items[j][1], dtype=np.float32))
                       for j in range(n_take)]).to(device)
    adapter3.eval()
    with torch.no_grad():
        h0 = bb.front_end(raw)[0].float()
        n = h0.shape[1]
        item_ids = [dev_items[j][0] for j in range(n_take)]
        eligible = H.common_prefix_mask(item_ids, n, int(cfg["phase2_seed"]),
                                        int(cfg["f2"])).to(device)
        # cap positions per input to keep diagnostic bounded
        if max_positions < n:
            el_np = eligible.cpu().numpy().copy()
            for b in range(el_np.shape[0]):
                idx = np.flatnonzero(el_np[b])
                if idx.size > max_positions:
                    el_np[b, idx[max_positions:]] = False
            eligible = torch.from_numpy(el_np).to(device)
        w, _ = _batch_weights(cfg["arm"], adapter3, h0, eligible,
                              cfg["grid_shape"], item_ids, reference,
                              "dev", int(cfg["seed"]))
        ref_w = (w.detach() > 0.5).to(torch.float32) * eligible.to(torch.float32)
        res = H.negative_transfer_analysis(bb, fw, p1, adapter2, adapter3,
                                           h0, lab, eligible,
                                           reference_weight=ref_w)
    res["n_inputs"] = int(n_take)
    return res
