"""G2 phase-2 trainer (v2.5 §5-6).

Trains one adaptation arm B0-B8 on the phase-2 stream increment with
current-phase labels only, selecting the best epoch on new-class dev mAP.
Phase 1 is the frozen E03 Variant-A checkpoint (W0 + Delta_1, r_1, H_1).
Arms share data, schedule (40/60 warm-up/main where applicable), optimiser,
LoRA rank/placement, register/head design, init and seed.  B5 is the
independent sparse-replacement representation (equals B6 fixed-latest at
phase 2) and is verified, not trained twice.
"""

from __future__ import annotations

import hashlib
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from cow.arms import masks as M
from cow.arms import policy as POL
from cow.arms.phase2_model import (
    Phase2Adapter, base_forward_states, init_adapter, phase1_pooled_features,
    phase2_forward, phase2_full_logits, precompute_phase1_weights,
)
from cow.arms.registry import arm_info, stream_config
from cow.train.metrics import (
    average_precision, class_balanced_brier_n, macro_map, sigmoid,
)
from cow.train.model import plain_forward
from cow.train.trainer import LOG_EVERY, _amp_ctx, _make_scheduler

LOG_EVERY = LOG_EVERY


class HistoryMetricsError(RuntimeError):
    """Raised when historical (phase-1) metric computation fails.

    The failure is never swallowed: the run is recorded as failed with
    ``history_error`` in the record.
    """


# --------------------------------------------------------------------- utils


def _seed_all(seed: int) -> None:
    import random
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


class _Indexed(Dataset):
    """Wrap a (x, label) dataset to also return the dataset index."""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        return x, y, i


def _loader(dataset, order, batch_size, workers, pin):
    return DataLoader(dataset, batch_size=batch_size, sampler=list(order),
                      num_workers=workers, pin_memory=pin, drop_last=False,
                      persistent_workers=workers > 0,
                      prefetch_factor=4 if workers > 0 else None)


def iter_source_batches(source, items, order, batch_size, workers, device,
                        rng=None, train=False):
    """Yield ``(raw_cpu, labels_cpu, idx_list)`` in ``order`` with exact crops."""
    from cow.train import cache as tc
    if source.kind == "vision":
        base = source.dataset
    elif source.kind == "audio":
        if train:
            offsets = source._offsets(order, rng)
        else:
            offsets = None
        base = tc.AudioDataset(source.fnames, source.dataset.labels,
                               source.data_root, source.target, offsets=offsets)
    else:
        raise ValueError(source.kind)
    pin = torch.device(device).type == "cuda"
    dl = _loader(_Indexed(base), order, batch_size, workers, pin)
    return dl


# ------------------------------------------------------------------- metrics


def new_class_metrics(scores: np.ndarray, labels: np.ndarray) -> dict:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    aps = []
    per_class = []
    for c in range(labels.shape[1]):
        y = labels[:, c]
        if (y == 1).any() and (y == 0).any():
            ap = average_precision(y, scores[:, c])
            aps.append(ap)
            per_class.append(ap)
        else:
            per_class.append(float("nan"))
    macro = float(np.mean(aps)) if aps else float("nan")
    p = sigmoid(scores)
    bce = float(-np.mean(labels * np.log(np.clip(p, 1e-12, 1.0))
                         + (1.0 - labels) * np.log(np.clip(1.0 - p, 1e-12, 1.0))))
    brier_cb, n_brier = class_balanced_brier_n(scores, labels)
    brier = float(np.mean((p - labels) ** 2))
    return {
        "new_macro_map": macro,
        "new_per_class_ap": [None if np.isnan(x) else float(x) for x in per_class],
        "new_bce": bce,
        "new_brier_class_balanced": float(brier_cb) if np.isfinite(brier_cb) else None,
        "new_brier_class_balanced_n": int(n_brier),
        "new_brier": brier,
    }


def history_metrics(deployed: np.ndarray, intact: np.ndarray,
                    old_labels: np.ndarray, tol: float = 1e-5,
                    topk: int = 1,
                    noisefloor_tol: float | None = None) -> dict:
    """Historical (phase-1) retention metrics.

    Reports both:
    - prediction agreement: fraction of ``(input, class)`` cells whose
      thresholded prediction (logit > 0) agrees with the intact phase-1 model,
      and ``hist_pred_topk_agreement``: fraction of inputs whose top-k label
      set agrees (k=1, i.e. top-1, by default);
    - logit equality at the measured fp32/fp64 noise floor: ``1e-3`` for fp32
      deployed paths, ``1e-9`` for fp64 (inferred from array dtype unless
      ``noisefloor_tol`` is given).
    The strict ``1e-5`` field is kept as a diagnostic only.
    """
    dep_raw = np.asarray(deployed)
    int_raw = np.asarray(intact)
    if noisefloor_tol is None:
        is_fp64 = (dep_raw.dtype == np.float64 and int_raw.dtype == np.float64)
        noisefloor_tol = 1e-9 if is_fp64 else 1e-3
    deployed = dep_raw.astype(np.float64, copy=False)
    intact = int_raw.astype(np.float64, copy=False)
    diff = np.abs(deployed - intact)
    per_input_max = diff.max(axis=1)
    cell_agree = np.mean((deployed > 0.0) == (intact > 0.0))
    n_classes = deployed.shape[1]
    k = max(1, min(int(topk), n_classes))
    dep_top = np.sort(np.argsort(-deployed, axis=1)[:, :k], axis=1)
    int_top = np.sort(np.argsort(-intact, axis=1)[:, :k], axis=1)
    topk_agree = np.mean(np.all(dep_top == int_top, axis=1))
    return {
        "hist_macro_map_deployed": macro_map(deployed, old_labels),
        "hist_macro_map_intact": macro_map(intact, old_labels),
        "hist_logit_drift_mean_abs": float(diff.mean()),
        "hist_logit_drift_max_abs": float(diff.max()),
        "hist_pred_agreement": float(cell_agree),
        "hist_pred_topk_agreement": float(topk_agree),
        "hist_pred_topk": int(k),
        "hist_equality_rate_noisefloor": float(
            np.mean(per_input_max <= noisefloor_tol)),
        "hist_equality_rate_noisefloor_tol": float(noisefloor_tol),
        "hist_equality_rate_bitwise": float(np.mean(per_input_max == 0.0)),
        "hist_equality_rate_numeric": float(np.mean(per_input_max <= tol)),
        "hist_n_inputs": int(deployed.shape[0]),
    }


# ----------------------------------------------------------- param / cost info


def param_metrics(bb, p1, adapter: Phase2Adapter, arm: str):
    """Parameter counts.

    ``trainable_params`` includes the B7 policy MLP when present;
    ``trainable_params_without_policy`` excludes it and is the field used for
    matched-capacity comparisons across arms.
    """
    trainable = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
    by_group = {}
    if adapter.use_lora:
        by_group["lora"] = sum(p.numel() for p in adapter.lora_params())
    if adapter.use_register and adapter.register is not None:
        by_group["register"] = int(adapter.register.numel())
    if adapter.head is not None:
        by_group["head"] = sum(p.numel() for p in adapter.head.parameters())
    if adapter.memory is not None:
        by_group["memory"] = int(adapter.memory.numel())
    policy_params = 0
    if adapter.policy is not None:
        policy_params = sum(p.numel() for p in adapter.policy.parameters())
        by_group["policy"] = policy_params
    backbone = sum(p.numel() for p in bb.model.parameters())
    phase1 = (sum(A.numel() + B.numel() for k in p1.loras for A, B in p1.loras[k])
              + sum(r.numel() for r in p1.registers)
              + sum(p.numel() for h in p1.heads for p in h.parameters()))
    total = backbone + phase1 + trainable
    return {
        "trainable_params": int(trainable),
        "trainable_params_without_policy": int(trainable - policy_params),
        "policy_params": int(policy_params),
        "trainable_params_by_group": by_group,
        "phase1_params": int(phase1),
        "backbone_params": int(backbone),
        "total_deployment_params": int(total),
        "total_deployment_param_bytes_fp32": int(total * 4),
    }


def state_metrics(arm: str, info: dict, cfg: dict, adapter: Phase2Adapter,
                  realised_forks: float, n_tokens: int):
    """Additional live states and analytic forward FLOPs per input.

    FLOPs convention: forward multiply-adds counted as 2 FLOPs, attention
    included (QK^T and AV cost 4*Q*K*d per layer).  The frozen phase-1 base
    pass runs over the n+1 phase-1 states (n patches + r_1) with M_1.
    Phase-2 query states Q run with M_2 and read K keys (Q=1 for B1/B2/B3;
    Q=1+F for B4/B6/B7; K=n+1+F for B4 append, K=n+1 for CoW, K=n+1+m for
    memory where memory K/V projections are added).  B8 full adaptation is a
    single pass over the n+1 phase-2 states (n patches + r_2) with M_2; it is
    NOT base + extra (no double counting).  Consequently for B8 the state
    fields follow the single-pass n+1 convention: ``total_states_per_layer``
    is n+1 and ``additional_live_states_per_layer`` is 0 (the frozen base pass
    is replaced by the phase-2 pass, so no states are added on top of it).
    """
    mode = info["mode"]
    if arm == "B0":
        add = 0
    elif arm in ("B1", "B2"):
        add = 1  # phase-2 register state
    elif mode == "memory":
        add = 1 + int(adapter.n_memory)
    elif mode == "append":
        add = 1 + float(realised_forks)
    elif mode == "cow":
        add = 1 + float(realised_forks)
    elif mode == "full":
        # B8 single pass replaces the base pass: n+1 total, 0 additional.
        add = 0
    else:
        add = 0
    states_phase1 = n_tokens + 1  # n patches + r_1
    total_states_per_layer = states_phase1 + add
    # analytic forward FLOPs convention (multiply-adds counted as 2 FLOPs):
    # base pass: 8*S1*d^2 + 4*S1*d*ffn + 4*S1^2*d per layer;
    # phase-2 extra: q/k/v/out + mlp over Q states and attention Q x K keys.
    d = int(cfg.get("dim", 768))
    ffn = int(cfg.get("ffn_dim", 3072))
    L = int(cfg.get("num_layers", 12))
    S1 = states_phase1
    base_per_layer = 8 * S1 * d * d + 4 * S1 * d * ffn + 4 * S1 * S1 * d
    Q = K = 0
    extra_proj = 0
    if mode == "full":
        Q = n_tokens + 1
        K = n_tokens + 1
    elif mode == "memory":
        Q = 1
        K = n_tokens + 1 + int(adapter.n_memory)
        extra_proj += 4 * int(adapter.n_memory) * d * d  # memory K,V
    elif mode == "append":
        Q = 1 + float(realised_forks)
        K = n_tokens + float(realised_forks) + 1
    elif mode == "cow":
        Q = 1 + float(realised_forks)
        K = n_tokens + 1
    elif mode in ("zero",):
        Q = 1
        K = n_tokens + 1
    if mode == "full":
        # single pass over n+1 phase-2 states with M_2 (n patches + r_2)
        total_flops = L * (8 * S1 * d * d + 4 * S1 * d * ffn + 4 * S1 * S1 * d)
    else:
        extra_per_layer = 0.0
        if Q > 0:
            extra_per_layer = (8 * Q * d * d + 4 * Q * d * ffn
                               + 4 * Q * K * d + extra_proj)
        total_flops = L * (base_per_layer + extra_per_layer)
    return {
        "additional_live_states_per_layer": float(add),
        "total_states_per_layer": float(total_states_per_layer),
        "flops_convention": ("forward multiply-adds*2; attention included; "
                             "base n+1 states with M_1; phase-2 Q query states x K keys; "
                             "memory K/V projected; B8 single pass over n+1 states with M_2 "
                             "(total_states_per_layer=n+1, additional_live_states_per_layer=0)"),
        "flops_forward_per_input": float(total_flops),
    }


# --------------------------------------------------------------- masks / B7


def _batch_masks(arm: str, info: dict, cfg: dict, item_ids, n: int,
                 epoch: int | None, train: bool, eval_f: int | None,
                 policy_scores: torch.Tensor | None = None):
    B = len(item_ids)
    mode = info["mode"]
    mask_np = np.zeros((B, n), dtype=bool)
    if mode not in ("cow", "append"):
        return torch.from_numpy(mask_np)
    seed = int(cfg["seed"])
    budgets = list(cfg["budgets"])
    for b, key in enumerate(item_ids):
        if not train:
            f = int(eval_f if eval_f is not None else cfg["selection_F"])
            if arm == "B7" and policy_scores is not None:
                sc = policy_scores[b].detach().float().cpu().numpy()
                mask_np[b] = M.policy_mask(sc, f)
            else:
                mask_np[b] = M.eval_mask(seed, key, n, f)
        else:
            if epoch is None:
                epoch = 0
            if arm == "B7":
                if policy_scores is None:
                    mask_np[b] = M.random_action_mask(seed, key, n, budgets,
                                                      epoch=epoch)
                else:
                    # main training: 20% random-action exploration, else policy top-F
                    rng = M.stable_rng(seed, f"explore:{epoch}", key)
                    if float(rng.random()) < float(cfg["policy_exploration"]):
                        mask_np[b] = M.random_action_mask(seed, key, n, budgets,
                                                          epoch=epoch)
                    else:
                        f = M.stable_budget(seed, key, budgets, epoch=epoch)
                        sc = policy_scores[b].detach().float().cpu().numpy()
                        mask_np[b] = M.policy_mask(sc, f)
            else:
                # B4/B6 (and B5 alias): paired random action masks
                mask_np[b] = M.random_action_mask(seed, key, n, budgets,
                                                  epoch=epoch)
    return torch.from_numpy(mask_np)


# In-memory or loader forward helpers


def _logits_for(arm: str, info: dict, bb, fw, p1, adapter: Phase2Adapter,
                raw: torch.Tensor, h0: torch.Tensor, mask, amp: bool, device):
    mode = info["mode"]
    if mode == "full":
        with _amp_ctx(device, amp):
            return phase2_full_logits(bb, p1, adapter, raw, h0=h0)
    with _amp_ctx(device, amp):
        return phase2_forward(bb, fw, p1, adapter, h0, mask=mask, mode=mode)


# ---------------------------------------------------------------- target gen


def generate_policy_targets(bb, fw, p1, adapter, cfg, train_items, source,
                            load_input, device, log):
    """Compute B7 exact/proxy targets on the 20% subset and fit the policy."""
    import zlib
    seed = int(cfg["seed"])
    n_total = len(train_items)
    smoke = bool(cfg.get("smoke", False))
    frac = float(cfg.get("policy_target_frac", 0.2))
    n_sub = max(1, int(round(n_total * frac)))
    if smoke:
        n_sub = min(n_sub, max(1, min(n_total, int(cfg.get("smoke_target_n", 4)))))
    rng_sub = np.random.default_rng(seed + 777)
    if n_sub >= n_total:
        sub_idx = list(range(n_total))
    else:
        sub_idx = sorted(rng_sub.choice(n_total, size=n_sub, replace=False).tolist())
    exact_n = min(int(cfg.get("policy_exact_inputs", 16)), len(sub_idx))
    exact_idx = set(sub_idx[:exact_n])
    exact_patches = int(cfg.get("policy_exact_patches", 32))
    grid = cfg["grid_shape"]
    amp = bool(cfg.get("amp", True))
    batch_size = int(cfg.get("batch_size", 32))
    n_tok = int(cfg["n_tokens"])
    d = int(cfg.get("dim", 768))
    t0 = time.time()
    # preallocate feature/target storage (CPU)
    feats = torch.empty((len(sub_idx) * n_tok, 2 * d), dtype=torch.float16)
    targets = torch.empty(len(sub_idx) * n_tok, dtype=torch.float32)
    exact_flags = torch.zeros(len(sub_idx) * n_tok, dtype=torch.bool)

    exact_vals, proxy_vals = [], []
    row_cursor = 0
    item_cursor = 0
    n_exact_done = 0
    exact_wall = 0.0
    t_proxy0 = time.time()
    workers = int(cfg.get("workers", 8))
    it = None
    if source is not None:
        rng_t = np.random.default_rng(seed + 778)
        it = iter_source_batches(source, train_items, sub_idx, batch_size,
                                 workers, device, rng=rng_t, train=True)
    cursor = sub_idx

    def _iter_batches():
        nonlocal it
        if it is not None:
            for raw, lab, idxs in it:
                yield raw, lab, idxs.tolist()
        else:
            for i in range(0, len(cursor), batch_size):
                idxs = cursor[i:i + batch_size]
                raw = torch.stack([load_input(train_items[j][0]) for j in idxs])
                lab = torch.stack([torch.from_numpy(train_items[j][1]) for j in idxs])
                yield raw, lab, idxs

    adapter.eval()
    for raw, lab, idxs in _iter_batches():
        raw = raw.to(device, non_blocking=True)
        lab_t = lab.to(device).float()
        with torch.no_grad():
            h0 = bb.front_end(raw)[0].float()
        B, n, _ = h0.shape
        assert n == n_tok, f"token count {n} != {n_tok}"
        f_cpu = POL.prepare_policy_features(bb, h0, grid)
        feats[row_cursor:row_cursor + B * n] = f_cpu.reshape(B * n, 2 * d)
        with _amp_ctx(device, amp):
            proxy, _ = POL.proxy_targets(bb, fw, p1, adapter, h0, lab_t)
        proxy = proxy.float().cpu()
        tgt = proxy.reshape(-1).clone()
        # exact single-patch targets on affordable subset
        for bi, global_idx in enumerate(idxs):
            if global_idx in exact_idx and n_exact_done < exact_n:
                tex0 = time.time()
                item_key = train_items[global_idx][0]
                k = min(exact_patches, n)
                pos_mask = M.stable_mask(seed, item_key, n, k, tag="exact_patches")
                positions = np.flatnonzero(pos_mask).tolist()
                ex = POL.exact_targets(
                    bb, fw, p1, adapter, h0[bi:bi + 1], lab_t[bi:bi + 1],
                    positions, mode="cow",
                    amp_ctx=(_amp_ctx(device, amp) if amp and torch.device(device).type == "cuda" else None),
                )
                for jj, p in enumerate(positions):
                    flat = bi * n + p
                    pr = float(tgt[flat].item())
                    tgt[flat] = float(ex[jj])
                    exact_flags[row_cursor + flat] = True
                    exact_vals.append(float(ex[jj]))
                    proxy_vals.append(pr)
                n_exact_done += 1
                exact_wall += time.time() - tex0
        targets[row_cursor:row_cursor + B * n] = tgt
        row_cursor += B * n
        item_cursor += B
        if item_cursor % (20 * batch_size) == 0:
            log(f"targets {item_cursor}/{len(sub_idx)} batches "
                f"({time.time() - t0:.0f}s)")
    assert row_cursor == len(sub_idx) * n_tok, (row_cursor, len(sub_idx) * n_tok)
    feats = feats[:row_cursor]
    targets = targets[:row_cursor]
    exact_flags = exact_flags[:row_cursor]
    corr = None
    if len(exact_vals) >= 2:
        ev = np.asarray(exact_vals, dtype=np.float64)
        pv = np.asarray(proxy_vals, dtype=np.float64)
        if ev.std() > 1e-12 and pv.std() > 1e-12:
            corr = float(np.corrcoef(ev, pv)[0, 1])
    log(f"policy targets: {len(sub_idx)} inputs, {row_cursor} "
        f"patches, exact={len(exact_vals)}, exact-proxy corr={corr}, "
        f"{(time.time() - t0):.1f}s")
    proxy_total_wall = time.time() - t_proxy0
    t_pol0 = time.time()
    fit_stats = POL.fit_policy(
        adapter, feats, targets,
        epochs=int(cfg["policy_epochs"]), lr=float(cfg["policy_lr"]),
        batch_size=int(cfg.get("policy_batch_size", 4096)),
        seed=seed, device=device, log=log,
    )
    t_pol = time.time() - t_pol0
    # attach decode params to adapter
    adapter.policy_mean = fit_stats["policy_target_mean"]
    adapter.policy_std = fit_stats["policy_target_std"]
    res = {
        "target_inputs": int(len(sub_idx)),
        "target_patches": int(row_cursor),
        "exact_patches": int(len(exact_vals)),
        "exact_proxy_corr": corr,
        "exact_proxy_corr_caveat": (
            "proxy = first-order -g.(h_adapt-h_reuse) from full_adapt_forward "
            "(B8 path), exact = single-patch loss flip from the CoW path "
            "(phase2_forward mode='cow'); single small sample, not tuned"),
        "policy_target_wall_s": float(time.time() - t0),
        "policy_target_proxy_wall_s": float(proxy_total_wall),
        "policy_target_exact_wall_s": float(exact_wall),
        "policy_fit_wall_s": float(t_pol),
        "policy_train_mse_per_epoch": fit_stats["policy_train_mse_per_epoch"],
        "policy_target_mean": adapter.policy_mean,
        "policy_target_std": adapter.policy_std,
    }
    del feats, targets
    return res


# ------------------------------------------------------------------- eval


def evaluate_dev(arm: str, info: dict, bb, fw, p1, adapter, cfg, dev_items,
                 dev_source, load_dev_input, device, eval_f: int,
                 dev_pooled=None, n_tokens: int | None = None,
                 policy_fitted: bool = True):
    adapter.eval()
    amp = bool(cfg.get("amp", True))
    workers = int(cfg.get("workers", 8))
    batch_size = int(cfg.get("dev_batch_size", 32))
    n_dev = len(dev_items)
    scores, labels = [], []
    fork_counts = []
    max_batches = cfg.get("max_dev_batches")
    n_batches_done = 0
    n_inputs_done = 0

    def handle(raw, lab, idxs, h0=None):
        nonlocal n_batches_done, n_inputs_done
        if info["mode"] == "pooled":
            # dev_pooled is CPU-pooled: gather with CPU indices (bit-identical
            # to a device-side gather) before transferring the batch to device.
            idx_t = torch.as_tensor(idxs, dtype=torch.long)
            with _amp_ctx(device, amp):
                logits = adapter.head(dev_pooled[idx_t].to(device))
            n_batches_done += 1
            n_inputs_done += len(idxs)
            return logits
        raw = raw.to(device, non_blocking=True)
        lab_t = torch.from_numpy(np.stack([dev_items[j][1] for j in idxs]))
        with torch.no_grad():
            if h0 is None:
                h0 = bb.front_end(raw)[0].float()
        B, n, _ = h0.shape
        item_ids = [dev_items[j][0] for j in idxs]
        pscores = None
        if arm == "B7" and policy_fitted:
            from cow.arms.policy import decoded_policy_scores
            with torch.no_grad():
                pscores = decoded_policy_scores(adapter, h0, cfg["grid_shape"])
        mask = _batch_masks(arm, info, cfg, item_ids, n, None, False,
                            eval_f, policy_scores=pscores)
        if info["mode"] in ("cow", "append"):
            fork_counts.extend(mask.sum(dim=1).tolist())
        elif info["mode"] == "full":
            fork_counts.extend([int(n)] * B)
        logits = _logits_for(arm, info, bb, fw, p1, adapter, raw, h0, mask,
                             amp, device)
        n_batches_done += 1
        n_inputs_done += B
        return logits

    with torch.no_grad():
        if info["mode"] == "pooled":
            order = list(range(n_dev))
            for i in range(0, n_dev, batch_size):
                if max_batches and n_batches_done >= int(max_batches):
                    break
                idxs = order[i:i + batch_size]
                lab = np.stack([dev_items[j][1] for j in idxs])
                logits = handle(None, None, idxs)
                scores.append(logits.detach().float().cpu().numpy())
                labels.append(lab)
        elif dev_source is not None:
            dl = iter_source_batches(dev_source, dev_items, list(range(n_dev)),
                                     batch_size, workers, device, rng=None,
                                     train=False)
            for raw, lab, idxs in dl:
                if max_batches and n_batches_done >= int(max_batches):
                    break
                logits = handle(raw, lab, idxs.tolist())
                scores.append(logits.detach().float().cpu().numpy())
                labels.append(lab.numpy())
        else:
            for i in range(0, n_dev, batch_size):
                if max_batches and n_batches_done >= int(max_batches):
                    break
                idxs = list(range(i, min(n_dev, i + batch_size)))
                raw = torch.stack([load_dev_input(dev_items[j][0]) for j in idxs])
                lab = np.stack([dev_items[j][1] for j in idxs])
                logits = handle(raw, lab, idxs)
                scores.append(logits.detach().float().cpu().numpy())
                labels.append(lab)
    scores = np.concatenate(scores)
    labels = np.concatenate(labels)
    stats = {
        "realised_fork_count_mean": (float(np.mean(fork_counts))
                                     if fork_counts else 0.0),
        "realised_fork_count_max": (int(np.max(fork_counts))
                                    if fork_counts else 0),
        "eval_F": int(eval_f) if info["mode"] in ("cow", "append", "full") else None,
        "n_batches_eval": int(n_batches_done),
        "n_inputs_eval": int(n_inputs_done),
    }
    return scores, labels, stats


def compute_history_subset(arm: str, info: dict, bb, fw, p1, adapter, cfg,
                           dev_items, old_dev_items, dev_source,
                           load_dev_input, device, n_sub: int,
                           eval_f: int, subset_indices=None):
    """Historical (phase-1) metrics on a/dev subset for all arms B0-B8.

    The deployed phase-1 logits are the old-reader outputs of the deployed arm
    model, compared to ``plain_forward(..., p=1)`` on the 40-class old labels:

    - B2/B4/B5/B6/B7: the P=2 versioned path with the **phase-1 head (index 0)**
      and the arm's fork mask; private version-2 states exist in the key set,
      but the phase-1 read mask admits only version-1 (base) keys per position.
    - B8: all-ones fork map, P=2 versioned phase-1 head (old reader stays on
      the phase-1 cumulative weights r_1/M_1).
    - B0/B1/B3: the deployed phase-1 read path is the unchanged frozen
      base path (M_1, r_1, H_1); for B3 the memory tokens and r_2 are appended
      only to the phase-2 reader's key set and are never visible to old queries.

    Failures propagate.

    Dtype policy: historical evaluation runs in fp32 with autocast DISABLED for
    BOTH the deployed and intact (plain_forward) paths, so the two are directly
    comparable (and no mixed bf16/fp32 head error occurs on CUDA).  This block
    never affects training or model selection.
    """
    from cow.arms.phase2_model import b5_forward, base_forward_states
    from cow.params import CowParams
    adapter.eval()
    if subset_indices is None:
        n_sub = min(int(n_sub), len(dev_items))
        idxs = list(range(n_sub))
        subset_desc = ("first dev inputs" if n_sub >= len(dev_items)
                       else f"first {len(idxs)} of {len(dev_items)} dev inputs")
    else:
        idxs = [int(i) for i in subset_indices]
        subset_desc = cfg.get(
            "history_subset_desc",
            f"fixed subset of {len(idxs)} of {len(dev_items)} dev inputs")
    n_sub = len(idxs)
    amp = False  # fp32 historical evaluation (autocast disabled, both paths)
    workers = int(cfg.get("workers", 8))
    bs = max(1, int(cfg.get("history_batch_size", 8)))
    intact_list, deployed_list, old_labs = [], [], []
    mode = info["mode"]

    def _old_label(j):
        vec = old_dev_items[j][1]
        return vec

    def _process_batch(raw, idxs_b):
        raw = raw.to(device, non_blocking=True)
        with torch.no_grad():
            h0 = bb.front_end(raw)[0].float()
            # fp32 with autocast disabled for BOTH intact and deployed paths.
            with _amp_ctx(device, amp):
                intact = plain_forward(bb, p1, raw, p=1, h0=h0)
                if arm in ("B2", "B4", "B5", "B6", "B7"):
                    item_ids = [dev_items[j][0] for j in idxs_b]
                    B, n, _ = h0.shape
                    mask = _batch_masks(arm if arm != "B5" else "B6", info, cfg,
                                        item_ids, n, None, False, eval_f)
                    zs = []
                    for b in range(B):
                        # phase-1 head (index 0) vs the 40-class intact logits
                        z1 = b5_forward(bb, p1, adapter, h0[b:b + 1],
                                        mask=mask[b:b + 1], path="versioned",
                                        head_phase=1)
                        zs.append(z1)
                    dep = torch.cat(zs, dim=0)
                elif arm == "B8":
                    B, n, _ = h0.shape
                    all_ones = torch.ones(B, n, dtype=torch.bool, device=device)
                    dep = torch.cat([
                        b5_forward(bb, p1, adapter, h0[b:b + 1],
                                   mask=all_ones[b:b + 1], path="versioned",
                                   head_phase=1)
                        for b in range(B)], dim=0)
                else:
                    # B0/B1/B3: deployed phase-1 read path is the unchanged
                    # frozen base path (M_1, r_1, H_1).  For B3 the memory keys
                    # and r_2 live only in the phase-2 key set; old queries
                    # never read them.
                    st = base_forward_states(bb, fw, p1, h0)
                    feat = st[:, -1, :]
                    head = p1.heads[0]
                    dep = head(feat.to(head.fc1_weight.dtype))
            intact = intact.detach().float().cpu().numpy()
            dep = dep.detach().float().cpu().numpy()
        return intact, dep

    # build batches (simple loader; preserve item ids)
    if mode == "pooled" or dev_source is None:
        for i in range(0, len(idxs), bs):
            ids = idxs[i:i + bs]
            raw = torch.stack([load_dev_input(dev_items[j][0]) for j in ids])
            a, d = _process_batch(raw, ids)
            intact_list.append(a); deployed_list.append(d)
    else:
        dl = iter_source_batches(dev_source, dev_items, idxs, bs, workers,
                                 device, rng=None, train=False)
        for raw, lab, idxs_t in dl:
            ids = idxs_t.tolist()
            a, d = _process_batch(raw, ids)
            intact_list.append(a); deployed_list.append(d)
    intact = np.concatenate(intact_list, axis=0)
    dep = np.concatenate(deployed_list, axis=0)
    old_labs = np.stack([_old_label(j) for j in idxs])
    return history_metrics(dep, intact, old_labs), {
        "history_n_inputs": int(len(idxs)),
        "history_subset": subset_desc,
    }


def measure_inference_metrics(arm: str, info: dict, bb, fw, p1, adapter, cfg,
                              dev_items, load_dev_input, device, amp: bool,
                              warmup: int = 5, iters_b1: int = 20,
                              iters_b32: int = 10):
    """Functional-forward latency (NOT deployment latency).

    Batch-1 p50/p95 and batch-32 throughput of the batched functional phase-2
    forward, with mask construction and B7 policy routing **inside the timed
    region**, on the target device; a contemporaneous frozen phase-1
    ``plain_forward`` reference is measured in the same block.  Fields are
    labelled ``functional_forward`` and must not be reported as deployment
    latency: the packed/optimised deployment timing for arms is done later.
    Device work is synchronised around each timed call.
    """
    import time as _time
    adapter.eval()
    n = min(32, len(dev_items))
    i0 = int(cfg.get("selection_F", 16))
    raws = torch.stack([load_dev_input(dev_items[j][0]) for j in range(n)]) \
        if n > 0 else None
    if raws is None:
        return {}
    raw1 = raws[:1].to(device)
    raw32 = raws[:min(32, n)].to(device)
    item_ids1 = [dev_items[0][0]]
    item_ids32 = [dev_items[j][0] for j in range(raw32.shape[0])]
    with torch.no_grad():
        h0_1 = bb.front_end(raw1)[0].float()
        h0_32 = bb.front_end(raw32)[0].float()

        def _sync():
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)

        def _frozen(raw_b, h0_b):
            with _amp_ctx(device, amp):
                return plain_forward(bb, p1, raw_b, p=1, h0=h0_b)

        def _arm(raw_b, h0_b, item_ids_b):
            B, ntok, _ = h0_b.shape
            pscores = None
            if arm == "B7":
                pscores = POL.decoded_policy_scores(adapter, h0_b,
                                                    cfg["grid_shape"])
            mask_b = None
            if info["mode"] in ("cow", "append"):
                mask_b = _batch_masks(arm, info, cfg, item_ids_b, ntok, None,
                                      False, i0, policy_scores=pscores).to(device)
            if info["mode"] == "pooled":
                with _amp_ctx(device, amp):
                    feats = phase1_pooled_features(bb, fw, p1, h0_b)
                    return adapter.head(feats.to(adapter.head.fc1_weight.dtype))
            return _logits_for(arm, info, bb, fw, p1, adapter, raw_b, h0_b,
                               mask_b, amp, device)

        def _time_it(fn, iters):
            for _ in range(min(warmup, max(1, iters))):
                fn()
            _sync()
            ts = []
            for _ in range(int(iters)):
                t0 = _time.perf_counter()
                fn()
                _sync()
                ts.append(_time.perf_counter() - t0)
            ts = np.asarray(ts)
            return float(np.median(ts) * 1000.0), float(np.percentile(ts, 95) * 1000.0)

        out = {
            "latency_impl": "functional_forward",
            "latency_note": (
                "batch-1 p95 of the batched functional phase-2 forward with "
                "mask/policy routing timed, same-block frozen phase-1 "
                "plain_forward reference; NOT deployment/packed latency "
                "(deployment timing deferred)"),
        }
        f_p50, f_p95 = _time_it(lambda: _frozen(raw1, h0_1), iters_b1)
        a_p50, a_p95 = _time_it(lambda: _arm(raw1, h0_1, item_ids1), iters_b1)
        out.update({
            "functional_forward_batch1_p50_ms_arm": a_p50,
            "functional_forward_batch1_p95_ms_arm": a_p95,
            "functional_forward_batch1_p50_ms_frozen_ref": f_p50,
            "functional_forward_batch1_p95_ms_frozen_ref": f_p95,
            "functional_forward_batch1_p95_ratio_vs_frozen": (
                a_p95 / f_p95 if f_p95 > 0 else None),
        })
        if raw32.shape[0] >= 2:
            def _thr(fn):
                for _ in range(min(warmup, 3)):
                    fn()
                _sync()
                t0 = _time.perf_counter()
                for _ in range(int(iters_b32)):
                    fn()
                _sync()
                return float(raw32.shape[0] * iters_b32
                             / max(1e-9, _time.perf_counter() - t0))
            out["functional_forward_batch32_throughput_arm_img_s"] = _thr(
                lambda: _arm(raw32, h0_32, item_ids32))
            out["functional_forward_batch32_throughput_frozen_ref_img_s"] = _thr(
                lambda: _frozen(raw32, h0_32))
    return out


# ------------------------------------------------------------------- train


def _param_groups(adapter: Phase2Adapter, cfg: dict):
    lr_l = float(cfg["lr_lora"])
    lr_h = float(cfg["lr_head"])
    lr_m = float(cfg.get("lr_memory", lr_h))
    wd = float(cfg["weight_decay"])
    groups = []
    if adapter.use_lora:
        groups.append({"params": adapter.lora_params(), "lr": lr_l, "weight_decay": wd})
    tok = []
    if adapter.register is not None:
        tok.append(adapter.register)
    if adapter.head is not None:
        tok.extend(list(adapter.head.parameters()))
    if tok:
        groups.append({"params": tok, "lr": lr_h, "weight_decay": wd})
    if adapter.memory is not None:
        groups.append({"params": [adapter.memory], "lr": lr_m, "weight_decay": wd})
    return groups


def _epoch_selectable(arm: str, epoch: int, warmup_epochs: int,
                      select_window: str = "all") -> bool:
    """Symmetric epoch-selection window for every arm (including B7).

    ``all`` (default) allows every epoch; ``main_only`` excludes warm-up
    epochs (``epoch < warmup_epochs``) for any arm.
    """
    if select_window not in ("all", "main_only"):
        raise ValueError(
            f"unknown select_window {select_window!r}; expected 'all' or 'main_only'"
        )
    if select_window == "all":
        return True
    return epoch >= warmup_epochs


def _save_ckpt(adapter: Phase2Adapter, path: str, cfg: dict, extra: dict,
               state_override: dict | None = None):
    state = {
        "arm": cfg["arm"],
        "stream": cfg["stream"],
        "adapter": state_override if state_override is not None else _model_state(adapter),
        "policy_mean": float(getattr(adapter, "policy_mean", 0.0)),
        "policy_std": float(getattr(adapter, "policy_std", 1.0)),
        "cfg": cfg,
        "extra": extra,
    }
    torch.save(state, path)
    return _sha256_file(path)


def train_phase2(cfg: dict) -> dict:
    """Run one phase-2 training config; returns metrics + saved checkpoint info."""
    arm = cfg["arm"]
    info = arm_info(arm)
    bb = cfg["bb"]
    p1 = cfg["p1"]                    # CowParams of frozen phase-1 model
    device = cfg["device"]
    seed = int(cfg["seed"])
    _seed_all(seed)
    tag = cfg.get("run_id", "")
    log = cfg.get("log", lambda msg: print(f"[{tag}] {msg}", flush=True))

    fw = precompute_phase1_weights(bb, p1)
    adapter = init_adapter(
        bb, dim=bb.dim, num_classes=int(cfg["n_new_classes"]),
        rank=int(cfg["rank"]), seed=seed, use_lora=bool(info["lora"]),
        use_register=bool(info["register"]),
        n_memory=int(cfg["memory_tokens"]) if info["memory"] else 0,
        use_policy=bool(info["policy"]),
        policy_hidden=int(cfg.get("policy_hidden", 128)),
    )
    adapter.to(device)
    for p in adapter.parameters():
        p.requires_grad_(True)

    train_items = cfg["train_items"]
    dev_items = cfg["dev_items"]
    source = cfg.get("source")
    dev_source = cfg.get("dev_source")
    load_input = cfg["load_input"]
    load_dev_input = cfg.get("load_dev_input")
    n_tokens = int(cfg["n_tokens"])
    nums = [int(cfg["n_new_classes"])]
    epochs = int(cfg["epochs"])
    if cfg.get("smoke"):
        epochs = int(cfg.get("smoke_epochs", 1))
    batch_size = int(cfg["batch_size"])
    workers = int(cfg.get("workers", 8))
    amp = bool(cfg.get("amp", True))
    mode = info["mode"]
    total_wall0 = time.time()

    # ---- B0: frozen pooled features computed once and cached
    train_pooled = dev_pooled = None
    feature_wall = 0.0
    if mode == "pooled":
        tfb = time.time()
        feats = []
        with torch.no_grad():
            if source is not None:
                rng_f = np.random.default_rng(seed + 123)
                dl = iter_source_batches(source, train_items,
                                         list(range(len(train_items))),
                                         batch_size, workers, device,
                                         rng=rng_f, train=True)
                for raw, lab, idxs in dl:
                    raw = raw.to(device, non_blocking=True)
                    h0 = bb.front_end(raw)[0].float()
                    feats.append(phase1_pooled_features(bb, fw, p1, h0).detach().float().cpu())
            else:
                for k, _ in train_items:
                    raw = load_input(k).unsqueeze(0).to(device)
                    h0 = bb.front_end(raw)[0].float()
                    feats.append(phase1_pooled_features(bb, fw, p1, h0).detach().float().cpu())
        train_pooled = torch.cat(feats, dim=0)
        feats = []
        with torch.no_grad():
            if dev_source is not None:
                dl = iter_source_batches(dev_source, dev_items,
                                         list(range(len(dev_items))),
                                         int(cfg.get("dev_batch_size", 32)),
                                         workers, device, rng=None, train=False)
                for raw, lab, idxs in dl:
                    raw = raw.to(device, non_blocking=True)
                    h0 = bb.front_end(raw)[0].float()
                    feats.append(phase1_pooled_features(bb, fw, p1, h0).detach().float().cpu())
            else:
                for k, _ in dev_items:
                    raw = load_dev_input(k).unsqueeze(0).to(device)
                    h0 = bb.front_end(raw)[0].float()
                    feats.append(phase1_pooled_features(bb, fw, p1, h0).detach().float().cpu())
        dev_pooled = torch.cat(feats, dim=0)
        feature_wall = time.time() - tfb
        log(f"B0 frozen pooled features train={tuple(train_pooled.shape)} "
            f"dev={tuple(dev_pooled.shape)} wall {feature_wall:.1f}s")

    optimizer = torch.optim.AdamW(_param_groups(adapter, cfg))
    loss_fn = nn.BCEWithLogitsLoss()
    steps_per_epoch = (math.ceil(len(train_items) / batch_size) if mode != "pooled"
                       else math.ceil(len(train_items) / batch_size))
    scheduler = _make_scheduler(optimizer, epochs, steps_per_epoch)
    warmup_epochs = int(round(epochs * float(cfg.get("warmup_frac", 0.4))))
    if arm == "B7":
        warmup_epochs = max(0, min(epochs, warmup_epochs))
    else:
        warmup_epochs = 0
    select_window = str(cfg.get("select_window", "all"))
    if select_window not in ("all", "main_only"):
        raise ValueError(
            f"unknown select_window {select_window!r}; expected 'all' or 'main_only'"
        )

    rng = np.random.default_rng(seed)
    dev_map_per_epoch = []
    train_loss_per_epoch = []
    wall_per_epoch = []
    eval_wall_per_epoch = []
    best_map = -1.0
    best_epoch = -1
    best_state = None
    best_scores = None
    best_labels = None
    best_eval_stats = None
    best_policy_fitted = True
    last_eval_stats = None
    last_scores = None
    last_labels = None
    last_policy_fitted = True
    policy_metrics = {}
    b7_targets_done = (arm != "B7")
    eval_f = int(cfg["selection_F"])
    model_trainable = list(adapter.parameters())

    log(f"start arm={arm} mode={mode} stream={cfg['stream']} epochs={epochs} "
        f"steps/epoch={steps_per_epoch} n_train={len(train_items)} "
        f"n_dev={len(dev_items)} inputs={'cache:' + source.kind if source else 'sync'}")

    for epoch in range(epochs):
        t0 = time.time()
        # B7: after warm-up epochs, generate targets and fit policy
        if arm == "B7" and (not b7_targets_done) and epoch >= warmup_epochs:
            log(f"B7 warm-up complete at epoch {epoch}; generating policy targets")
            policy_metrics = generate_policy_targets(
                bb, fw, p1, adapter, cfg, train_items, source, load_input,
                device, log)
            b7_targets_done = True

        adapter.train()
        bb.model.eval()
        order = list(range(len(train_items)))
        rng.shuffle(order)
        total_loss, n_batches = 0.0, 0
        in_warmup = (arm == "B7" and epoch < warmup_epochs)

        max_train_batches = cfg.get("max_train_batches")
        if mode == "pooled":
            for i in range(0, len(order), batch_size):
                if max_train_batches and n_batches >= int(max_train_batches):
                    break
                idxs = order[i:i + batch_size]
                # train_pooled is CPU-pooled: gather with CPU indices
                # (bit-identical to a device-side gather) before device transfer.
                idx_t = torch.as_tensor(idxs, dtype=torch.long)
                lab = torch.stack([torch.from_numpy(train_items[j][1]) for j in idxs]).to(device)
                optimizer.zero_grad(set_to_none=True)
                with _amp_ctx(device, amp):
                    logits = adapter.head(train_pooled[idx_t].to(device))
                loss = loss_fn(logits.float(), lab)
                loss.backward()
                optimizer.step()
                scheduler.step()
                total_loss += float(loss.detach().item())
                n_batches += 1
                if n_batches % LOG_EVERY == 0:
                    log(f"epoch {epoch + 1}/{epochs} batch {n_batches}/"
                        f"{steps_per_epoch} {time.time() - t0:.0f}s "
                        f"{(time.time() - t0) / n_batches:.3f} s/batch "
                        f"loss {total_loss / n_batches:.4f}")
        else:
            if source is not None:
                it = iter_source_batches(source, train_items, order, batch_size,
                                         workers, device, rng=rng, train=True)
                batches = ((raw, lab, idxs.tolist()) for raw, lab, idxs in it)
            else:
                def _sync_batches():
                    for i in range(0, len(order), batch_size):
                        idxs = order[i:i + batch_size]
                        raw = torch.stack([load_input(train_items[j][0]) for j in idxs])
                        lab = torch.stack([torch.from_numpy(train_items[j][1]) for j in idxs])
                        yield raw, lab, idxs
                batches = _sync_batches()
            for raw, lab, idxs in batches:
                if max_train_batches and n_batches >= int(max_train_batches):
                    break
                raw = raw.to(device, non_blocking=True)
                lab_dev = lab.to(device).float()
                with torch.no_grad():
                    h0 = bb.front_end(raw)[0].float()
                B, n, _ = h0.shape
                item_ids = [train_items[j][0] for j in idxs]
                pscores = None
                if arm == "B7" and not in_warmup:
                    with torch.no_grad():
                        pscores = POL.decoded_policy_scores(adapter, h0, cfg["grid_shape"])
                mask = _batch_masks(arm, info, cfg, item_ids, n, epoch, True,
                                    None, policy_scores=pscores)
                optimizer.zero_grad(set_to_none=True)
                logits = _logits_for(arm, info, bb, fw, p1, adapter, raw, h0,
                                     mask, amp, device)
                loss = loss_fn(logits.float(), lab_dev)
                loss.backward()
                optimizer.step()
                scheduler.step()
                total_loss += float(loss.detach().item())
                n_batches += 1
                if n_batches % LOG_EVERY == 0:
                    log(f"epoch {epoch + 1}/{epochs} batch {n_batches}/"
                        f"{steps_per_epoch} {time.time() - t0:.0f}s "
                        f"{(time.time() - t0) / n_batches:.3f} s/batch "
                        f"loss {total_loss / n_batches:.4f}")
        wall_per_epoch.append(time.time() - t0)
        train_loss_per_epoch.append(total_loss / max(1, n_batches))
        n_batches_per_epoch_timed = n_batches

        # ---- dev evaluation (new-class dev mAP only for selection)
        te0 = time.time()
        policy_fitted_this_epoch = not in_warmup
        scores, labels, estats = evaluate_dev(
            arm, info, bb, fw, p1, adapter, cfg, dev_items, dev_source,
            load_dev_input, device, eval_f, dev_pooled=dev_pooled,
            policy_fitted=policy_fitted_this_epoch)
        eval_wall_per_epoch.append(time.time() - te0)
        last_eval_stats = estats
        last_scores = scores
        last_labels = labels
        last_policy_fitted = policy_fitted_this_epoch
        nm = new_class_metrics(scores, labels)
        dev_map = nm["new_macro_map"]
        dev_map_per_epoch.append(dev_map)
        # Symmetric selection window; warm-up epochs (B7 only, policy not yet
        # fitted) are evaluated with the fixed random eval mask above.
        selectable = _epoch_selectable(arm, epoch, warmup_epochs, select_window)
        if selectable and np.isfinite(dev_map) and dev_map > best_map:
            best_map = float(dev_map)
            best_epoch = epoch
            best_state = _model_state(adapter)
            best_scores = scores.copy()
            best_labels = labels.copy()
            best_eval_stats = estats
            best_policy_fitted = policy_fitted_this_epoch
        log(f"epoch {epoch + 1}/{epochs} done loss {train_loss_per_epoch[-1]:.4f} "
            f"new_dev_mAP {dev_map:.4f} wall {wall_per_epoch[-1]:.1f}s "
            f"eval {eval_wall_per_epoch[-1]:.1f}s best {best_map:.4f}@{best_epoch + 1}")

    last_state = _model_state(adapter)
    # ---- restore best state; explicit documented fallback if every dev mAP is NaN
    best_fallback_last = False
    if best_state is None:
        if last_scores is None:
            raise RuntimeError("no dev evaluation was produced (no selectable epoch)")
        best_fallback_last = True
        best_epoch = epochs - 1
        best_map = float(dev_map_per_epoch[-1]) if dev_map_per_epoch else float("nan")
        best_state = last_state
        best_scores = last_scores
        best_labels = last_labels
        best_eval_stats = last_eval_stats
        best_policy_fitted = last_policy_fitted
        log("WARNING: no finite dev mAP in any selectable epoch; "
            "best_fallback_last=true (saving last epoch as best.pt)")
    adapter.load_state_dict(best_state, strict=True)
    adapter.eval()
    # final dev evaluation at every registry eval_F (selection F included)
    eval_fs = sorted({int(x) for x in cfg.get("eval_F", [eval_f])} | {int(eval_f)})
    final_eval_by_F = {}
    for f in eval_fs:
        sc_f, lb_f, st_f = evaluate_dev(
            arm, info, bb, fw, p1, adapter, cfg, dev_items, dev_source,
            load_dev_input, device, f, dev_pooled=dev_pooled,
            policy_fitted=best_policy_fitted)
        m_f = new_class_metrics(sc_f, lb_f)
        final_eval_by_F[str(f)] = {**m_f, "eval_stats": st_f}
    final_new = {k: v for k, v in final_eval_by_F[str(int(eval_f))].items()
                 if k != "eval_stats"}
    best_eval_stats = final_eval_by_F[str(int(eval_f))]["eval_stats"]
    final_new["selection_F"] = int(eval_f)
    peak_mem = 0
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        peak_mem = int(torch.cuda.max_memory_allocated(device))
    realised_forks = (best_eval_stats or {}).get("realised_fork_count_mean", 0.0)
    pmetrics = param_metrics(bb, p1, adapter, arm)
    smetrics = state_metrics(arm, info, {"dim": bb.dim, "ffn_dim": bb.ffn_dim,
                                         "num_layers": bb.num_layers},
                             adapter, realised_forks, n_tokens)

    # history metrics on dev subset (old labels only for reporting, never selection)
    hist = {}
    old_dev_items = cfg.get("old_dev_items")
    if old_dev_items is not None and cfg.get("history_subset", 500) != 0:
        try:
            hist, hinfo = compute_history_subset(
                arm, info, bb, fw, p1, adapter, cfg, dev_items, old_dev_items,
                dev_source, load_dev_input, device,
                int(cfg.get("history_subset", 500)), eval_f)
            hist.update(hinfo)
        except Exception as e:  # noqa: BLE001
            raise HistoryMetricsError(f"{type(e).__name__}: {e}") from e

    # ---- optional inference cost measurement (batch-1 p95, batch-32 throughput)
    inf_metrics = {}
    if cfg.get("measure_latency"):
        try:
            inf_metrics = measure_inference_metrics(
                arm, info, bb, fw, p1, adapter, cfg, dev_items,
                load_dev_input, device, amp)
        except Exception as e:  # noqa: BLE001
            inf_metrics = {"inference_error": f"{type(e).__name__}: {e}"}

    # ---- save checkpoints
    ckpt_dir = cfg.get("ckpt_dir")
    ckpt_info = {}
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
        best_path = os.path.join(ckpt_dir, "best.pt")
        extra = {"best_epoch": best_epoch, "best_dev_map": best_map,
                 "best_fallback_last": bool(best_fallback_last),
                 "best_policy_fitted": bool(best_policy_fitted),
                 "select_window": select_window,
                 "phase1_ckpt": cfg.get("phase1_ckpt"),
                 "phase1_ckpt_sha256": cfg.get("phase1_ckpt_sha256")}
        sha = _save_ckpt(adapter, best_path, {k: v for k, v in cfg.items()
                                              if k not in ("bb", "p1", "train_items",
                                                           "dev_items", "load_input",
                                                           "load_dev_input", "source",
                                                           "dev_source", "log")},
                         extra)
        ckpt_info = {"best_ckpt": best_path, "best_ckpt_sha256": sha}

    total_wall = time.time() - total_wall0
    metrics = {
        "dev_map_per_epoch": dev_map_per_epoch,
        "train_loss_per_epoch": train_loss_per_epoch,
        "wall_per_epoch_s": wall_per_epoch,
        "eval_wall_per_epoch_s": eval_wall_per_epoch,
        "best_dev_map": best_map,
        "best_epoch": best_epoch,
        "best_fallback_last": bool(best_fallback_last),
        "select_window": select_window,
        "last_policy_fitted": bool(last_policy_fitted),
        "best_eval_stats": best_eval_stats,
        "final_eval_by_F": final_eval_by_F,
        "final_eval_F": [int(f) for f in eval_fs],
        "b7_warmup_epochs": int(warmup_epochs),
        "b7_warmup_excluded_from_selection": bool(
            arm == "B7" and select_window == "main_only" and warmup_epochs > 0),
        "peak_memory_bytes": peak_mem,
        "feature_pass_wall_s": feature_wall,
        "training_wall_s": float(total_wall),
        "timed_train_batches": int(n_batches_per_epoch_timed),
        "train_s_per_batch": (float(wall_per_epoch[-1] / max(1, n_batches_per_epoch_timed))
                              if wall_per_epoch else None),
        "eval_s_per_batch": (float(eval_wall_per_epoch[-1] / max(1, (last_eval_stats or {}).get("n_batches_eval", 1)))
                             if eval_wall_per_epoch else None),
        "eval_batches_timed": int((last_eval_stats or {}).get("n_batches_eval", 0)),
        **final_new,
        **pmetrics,
        **smetrics,
        **hist,
        **policy_metrics,
        **inf_metrics,
        **ckpt_info,
        "n_train": len(train_items),
        "n_dev": len(dev_items),
        "n_tokens": n_tokens,
        "epochs": epochs,
        "steps_per_epoch": steps_per_epoch,
        "precision": ("bf16 autocast (transformer), fp32 front end + head"
                      if amp and torch.device(device).type == "cuda" else "fp32"),
        "input_source": source.kind if source is not None else "synchronous",
    }
    return {"metrics": metrics, "adapter": adapter, "last_state": last_state}


def save_last_checkpoint(adapter, cfg, metrics, last_state=None):
    ckpt_dir = cfg.get("ckpt_dir")
    if not ckpt_dir:
        return {}
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, "last.pt")
    sha = _save_ckpt(adapter, path, {k: v for k, v in cfg.items()
                                     if k not in ("bb", "p1", "train_items",
                                                  "dev_items", "load_input",
                                                  "load_dev_input", "source",
                                                  "dev_source", "log")},
                     {"metrics": {k: v for k, v in metrics.items()
                                  if not isinstance(v, (dict, list))}},
                     state_override=last_state)
    return {"last_ckpt": path, "last_ckpt_sha256": sha}
