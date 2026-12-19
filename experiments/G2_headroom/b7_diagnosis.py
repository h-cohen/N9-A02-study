"""Post-hoc B7 diagnosis (eval only, dev set).  Writes b7_diagnosis.json.

For each stream evaluates B7 best/last and B6 fixed-F16 best/last under
learned-policy masks (F=16), paired process-stable random masks (F=16), and
zero forks; B6 also under the B7 policy masks.  Collects policy-mask geometry,
score statistics, and per-class logit/calibration diagnostics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TIMM_FUSED_ATTN", "0")

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(16)

from cow.arms import masks as M  # noqa: E402
from cow.arms.phase2_model import (  # noqa: E402
    init_adapter, phase2_forward, precompute_phase1_weights,
)
from cow.arms.policy import decoded_policy_scores  # noqa: E402
from cow.arms.registry import arm_info, stream_config  # noqa: E402
from cow.backbones import wrap_backbone  # noqa: E402
from cow.loaders import load_beats, load_vit  # noqa: E402
from cow.train import cache as tc  # noqa: E402
from cow.train import data as td  # noqa: E402
from cow.train import phase2 as P2  # noqa: E402
from cow.train import phase2_data as p2d  # noqa: E402
from cow.train.model import load_checkpoint  # noqa: E402

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.dirname(EXP_DIR)

RUNS = {
    "vision": {
        "B7_best": "G2_headroom_20261219-1255_stageB_r2_g0_01_visionB7_s0",
        "B6_best": "G2_headroom_20261219-1014_stageB_q2_02b_visionB6_fixedF16_s0",
    },
    "audio": {
        "B7_best": "G2_headroom_20261219-1404_stageB_r2_g0_02_audioB7_s0",
        "B6_best": "G2_headroom_20261219-1333_stageB_r2_g4_02_audioB6_fixedF16_s0",
    },
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--ckpt-root", default=None)
    p.add_argument("--out", default=os.path.join(EXP_DIR, "b7_diagnosis.json"))
    p.add_argument("--streams", default="vision,audio")
    return p.parse_args()


def load_ckpt_model(ckpt_path, stream, bb, fw, p1, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arm = ck["arm"]
    info = arm_info(arm)
    reg = stream_config(stream, arm)
    cfg = dict(reg)
    cfg.update(ck.get("cfg", {}))
    cfg["device"] = device
    state = ck["adapter"]
    n_new = int(state["head.fc1_weight"].shape[0])
    n_mem = (int(state["memory"].shape[1])
             if info["memory"] and "memory" in state else 0)
    adapter = init_adapter(
        bb, dim=bb.dim, num_classes=n_new, rank=int(cfg["rank"]),
        seed=int(cfg["seed"]), use_lora=bool(info["lora"]),
        use_register=bool(info["register"]), n_memory=n_mem,
        use_policy=bool(info["policy"]),
        policy_hidden=int(cfg.get("policy_hidden", 128)))
    adapter.load_state_dict(state, strict=True)
    adapter.policy_mean = float(ck.get("policy_mean", 0.0))
    adapter.policy_std = float(ck.get("policy_std", 1.0))
    adapter.to(device)
    adapter.eval()
    return adapter, arm, info, cfg, ck


def build_dev(stream, streams, data_root):
    if stream == "vision":
        coco_root = os.path.join(data_root, "coco")
        img2new, img2base, file_names = p2d.load_coco_labels(coco_root, streams, 1)
        dev_items = p2d.vision_phase2_items(streams, "dev", coco_root,
                                            img2new, file_names, 1)

        def load_dev_input(iid):
            return td.load_vision_tensor(iid, coco_root, file_names[iid])
        return dev_items, load_dev_input, file_names, None
    fsd_root = os.path.join(data_root, "fsd50k")
    dev_items = p2d.audio_phase2_items(streams, "dev", fsd_root=fsd_root)

    def load_dev_input(fname):
        return td.load_audio_target(fname, fsd_root, data_root,
                                    target_seconds=10.0, crop="center")
    return dev_items, load_dev_input, None, fsd_root


def get_dev_source(stream, dev_items, file_names, fsd_root, num_new,
                   batch_size, workers, device, data_root):
    try:
        if stream == "vision":
            return tc.VisionSource(data_root, "dev", dev_items, file_names,
                                   num_new, batch_size, workers=workers,
                                   device=device)
        return tc.AudioSource(data_root, "dev", dev_items, num_new,
                              batch_size, 10.0, workers=workers, device=device)
    except (FileNotFoundError, AssertionError):
        return None


def bias_calibrated_bce(z, y, hold=500):
    """Fit per-class bias on first ``hold`` rows; evaluate BCE on the rest."""
    n = z.shape[0]
    zc = torch.from_numpy(z[:hold].astype(np.float64))
    yc = torch.from_numpy(y[:hold].astype(np.float64))
    b = torch.zeros(z.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([b], lr=0.5, max_iter=200, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            zc + b, yc, reduction="mean")
        loss.backward()
        return loss
    opt.step(closure)
    bb = b.detach().numpy()
    ze = z[hold:] + bb
    ye = y[hold:]
    bce = float(np.mean(np.logaddexp(0.0, ze) - ye * ze))
    return bce, [float(x) for x in bb]


def temp_calibrated_bce(z, y, hold=500):
    """Fit a scalar temperature on first ``hold`` rows; eval BCE on the rest."""
    zc = torch.from_numpy(z[:hold].astype(np.float64))
    yc = torch.from_numpy(y[:hold].astype(np.float64))
    logt = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([logt], lr=0.1, max_iter=200, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        t = torch.exp(logt)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            zc / t, yc, reduction="mean")
        loss.backward()
        return loss
    opt.step(closure)
    T = float(torch.exp(logt).item())
    ze = z[hold:] / T
    ye = y[hold:]
    bce = float(np.mean(np.logaddexp(0.0, ze) - ye * ze))
    return bce, T


def nn_dist_mean(mask_1d, H, W):
    idx = np.flatnonzero(mask_1d)
    if idx.size < 2:
        return float("nan")
    r = idx // W
    c = idx % W
    coords = np.stack([r, c], axis=1).astype(np.float64)
    # pairwise distances
    d = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt((d ** 2).sum(-1))
    np.fill_diagonal(dist, np.inf)
    return float(dist.min(axis=1).mean())


def summarize_scores(sc, lb):
    m = P2.new_class_metrics(sc, lb)
    bce_bias, bias = bias_calibrated_bce(sc, lb)
    bce_temp, temp = temp_calibrated_bce(sc, lb)
    return {
        **m,
        "logit_mean": float(sc.mean()),
        "logit_std": float(sc.std()),
        "logit_min": float(sc.min()),
        "logit_max": float(sc.max()),
        "per_class_logit_mean": [float(x) for x in sc.mean(0)],
        "frac_logit_pos": float((sc > 0).mean()),
        "diag_holdout_n": 500,
        "diag_bias_calibrated_bce_excl500": bce_bias,
        "diag_fitted_class_bias": bias,
        "diag_temp_calibrated_bce_excl500": bce_temp,
        "diag_fitted_temperature": temp,
    }


def run_stream(stream, args, streams, device):
    data_root = os.environ["N9_DATA"]
    ckpt_root = args.ckpt_root or os.environ.get("N9_CKPT", "/data/hadar/n9-cow/ckpt")
    if stream == "vision":
        bb_model, _ = load_vit("cpu")
    else:
        bb_model, _, _ = load_beats("cpu")
    bb = wrap_backbone(bb_model)
    bb.model.eval()
    dev_items, load_dev_input, file_names, fsd_root = build_dev(
        stream, streams, data_root)

    runs = RUNS[stream]
    models = {}
    for tag, rid in runs.items():
        for split in ("best", "last"):
            path = os.path.join(ckpt_root, "G2", rid, f"{split}.pt")
            if not os.path.exists(path):
                continue
            key = f"{tag}_{split}"
            adapter, arm, info, cfg, ck = load_ckpt_model(
                path, stream, bb, None, None, device)
            models[key] = {"adapter": adapter, "arm": arm, "info": info,
                           "cfg": cfg, "run_id": rid, "split": split,
                           "path": path, "ck": ck}
            print(f"[{stream}] loaded {key} arm={arm} policy_mean={adapter.policy_mean:.3e} "
                  f"policy_std={adapter.policy_std:.3e}", flush=True)
    # all models share frozen phase-1 checkpoint
    ck0 = next(iter(models.values()))["ck"]
    ckpt_p1 = ck0["extra"].get("phase1_ckpt") or ck0["cfg"]["phase1_ckpt"]
    p1_model = load_checkpoint(bb, ckpt_p1)
    bb.model.to(device)
    p1_model.to(device)
    p1_model.eval()
    p1 = p1_model._params()
    fw = precompute_phase1_weights(bb, p1)
    for m in models.values():
        m["adapter"].to(device)
        m["adapter"].eval()

    ref_cfg = models["B7_best_best"]["cfg"]
    n_new = int(ref_cfg["n_new_classes"])
    workers = int(ref_cfg.get("workers", 8))
    batch_size = int(ref_cfg.get("dev_batch_size", ref_cfg.get("batch_size", 32)))
    amp = bool(ref_cfg.get("amp", True))
    seed = int(ref_cfg["seed"])
    grid = tuple(int(x) for x in ref_cfg["grid_shape"])
    H, W = grid
    n_tok = int(ref_cfg["n_tokens"])
    dev_source = get_dev_source(stream, dev_items, file_names, fsd_root, n_new,
                                batch_size, workers, device, data_root)
    print(f"[{stream}] dev_source={'cache' if dev_source else 'sync'} n_dev={len(dev_items)}", flush=True)

    # condition list: name -> (model_key, mask_kind)
    b7_best = "B7_best_best"
    conds = {}
    for key in models:
        if key.startswith("B7"):
            conds[f"{key}__policy16"] = (key, f"policy_{key}")
        else:
            conds[f"{key}__policy16_from_B7"] = (key, f"policy_{b7_best}")
        conds[f"{key}__random16"] = (key, "random16")
        conds[f"{key}__zero"] = (key, "zero")
    scores_raw = {k: [] for k in conds}
    labels_all = []

    # policy geometry accumulators for B7_best and B7_last
    pol_keys = [k for k in models if "B7_" in k]
    pol_stats = {pk: {
        "n": 0, "pos_hist": np.zeros(n_tok, dtype=np.int64),
        "score_sum": 0.0, "score_sq": 0.0, "score_min": np.inf,
        "score_max": -np.inf, "frac_pos": 0.0,
        "raw_sum": 0.0, "raw_sq": 0.0,
        "per_pos_sum": np.zeros(n_tok, dtype=np.float64),
        "per_pos_sq": np.zeros(n_tok, dtype=np.float64),
        "masks": [], "nn_dist": [], "rand_nn_dist": [],
        "unique_masks": set(),
    } for pk in pol_keys}

    n_batches = 0
    t0 = time.time()

    def handle(raw, lab, idxs):
        nonlocal n_batches
        if raw is not None:
            raw = raw.to(device, non_blocking=True)
        with torch.no_grad():
            if raw is not None:
                h0 = bb.front_end(raw)[0].float()
            else:
                raise RuntimeError
        B, n, _ = h0.shape
        assert n == n_tok, (n, n_tok)
        item_ids = [dev_items[j][0] for j in idxs]
        with torch.no_grad():
            polsc_np = {}
            for pk in pol_keys:
                sc_all = decoded_policy_scores(models[pk]["adapter"], h0, grid)
                polsc_np[pk] = sc_all.detach().float().cpu().numpy()
            for b in range(B):
                for pk in pol_keys:
                    sc = polsc_np[pk][b].reshape(-1)
                    st = pol_stats[pk]
                    mask = M.policy_mask(sc, 16)
                    st["score_sum"] += float(sc.sum())
                    st["score_sq"] += float((sc ** 2).sum())
                    st["score_min"] = min(st["score_min"], float(sc.min()))
                    st["score_max"] = max(st["score_max"], float(sc.max()))
                    st["frac_pos"] += float((sc > 0).mean())
                    st["per_pos_sum"] += sc
                    st["per_pos_sq"] += sc ** 2
                    st["pos_hist"] += mask.astype(np.int64)
                    st["unique_masks"].add(mask.tobytes())
                    st["nn_dist"].append(nn_dist_mean(mask, H, W))
                    # paired random mask same item/budget
                    rm = M.eval_mask(seed, item_ids[b], n, 16)
                    st["rand_nn_dist"].append(nn_dist_mean(rm, H, W))
                    st["masks"].append(mask)
                    st["n"] += 1
        # masks per input for all mask kinds
        policy_masks = {}
        for pk in pol_keys:
            sc_np = polsc_np[pk]
            policy_masks[f"policy_{pk}"] = np.stack(
                [M.policy_mask(sc_np[b], 16) for b in range(B)], axis=0)
        random_masks = np.stack(
            [M.eval_mask(seed, item_ids[b], n, 16) for b in range(B)], axis=0)
        zero_masks = np.zeros((B, n), dtype=bool)
        mask_bank = {**policy_masks, "random16": random_masks, "zero": zero_masks}
        for cname, (mkey, mkind) in conds.items():
            adapter = models[mkey]["adapter"]
            info = models[mkey]["info"]
            mask = torch.from_numpy(mask_bank[mkind]).to(device)
            with P2._amp_ctx(device, amp):
                logits = phase2_forward(bb, fw, p1, adapter, h0, mask=mask,
                                        mode=info["mode"])
            scores_raw[cname].append(logits.detach().float().cpu().numpy())
        labels_all.append(lab.numpy())
        n_batches += 1
        if n_batches % 40 == 0:
            print(f"[{stream}] batch {n_batches} {time.time() - t0:.1f}s", flush=True)

    with torch.no_grad():
        if dev_source is not None:
            dl = P2.iter_source_batches(
                dev_source, dev_items, list(range(len(dev_items))),
                batch_size, workers, device, rng=None, train=False)
            for raw, lab, idxs in dl:
                handle(raw, lab, idxs.tolist())
        else:
            for i in range(0, len(dev_items), batch_size):
                idxs = list(range(i, min(len(dev_items), i + batch_size)))
                raw = torch.stack([load_dev_input(dev_items[j][0]) for j in idxs])
                lab = torch.stack([torch.from_numpy(dev_items[j][1]) for j in idxs])
                handle(raw, lab, idxs)

    labels = np.concatenate(labels_all, axis=0)
    results = {"conditions": {}}
    for cname in conds:
        sc = np.concatenate(scores_raw[cname], axis=0)
        results["conditions"][cname] = summarize_scores(sc, labels)
        r = results["conditions"][cname]
        print(f"[{stream}] {cname}: mAP={r['new_macro_map']:.4f} "
              f"BCE={r['new_bce']:.4f} logit_mean={r['logit_mean']:.2f} "
              f"logit_std={r['logit_std']:.2f} "
              f"calBCE={r['diag_bias_calibrated_bce_excl500']:.4f} T={r['diag_fitted_temperature']:.2f}",
              flush=True)

    # policy geometry summary
    pol_summary = {}
    for pk, st in pol_stats.items():
        n = st["n"]
        pos_hist = st["pos_hist"].astype(np.float64)
        freq = pos_hist / max(1, n)
        masks = np.stack(st["masks"], axis=0)  # [N, n]
        # score stats
        all_scores_mean = st["score_sum"] / (n * n_tok)
        all_scores_min = st["score_min"]
        all_scores_max = st["score_max"]
        # per-position means & within-position variance
        pos_mean = st["per_pos_sum"] / n
        pos_second = st["per_pos_sq"] / n
        within_var = np.maximum(pos_second - pos_mean ** 2, 0).mean()
        between_var = pos_mean.var()
        # identical masks
        uniq = len(st["unique_masks"])
        modal = max(masks.sum(axis=0)) / n  # not modal mask; fix below
        # exact modal mask: pack masks to ints or count hashes
        mask_ints = {}
        for m in masks:
            key = np.packbits(m).tobytes()
            mask_ints[key] = mask_ints.get(key, 0) + 1
        modal_frac = max(mask_ints.values()) / n if mask_ints else 0.0
        # sampled pairwise jaccard
        rngj = np.random.default_rng(0)
        sub = masks[:min(512, n)]
        inter = sub.astype(np.int32) @ sub.astype(np.int32).T
        sums = sub.sum(axis=1).astype(np.int32)
        union = sums[:, None] + sums[None, :] - inter
        jac = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
        iu = np.triu_indices(sub.shape[0], k=1)
        jac_mean = float(jac[iu].mean()) if iu[0].size else float("nan")
        # position-selection frequency stats
        exp_rate = 16.0 / n_tok
        pol_summary[pk] = {
            "n_inputs": int(n),
            "n_tokens": int(n_tok),
            "grid_shape": [H, W],
            "selected_per_input_mean": float(masks.sum(1).mean()),
            "selected_per_input_min": int(masks.sum(1).min()),
            "selected_per_input_max": int(masks.sum(1).max()),
            "random_expectation_per_input": 16.0,
            "expected_rate_per_pos": exp_rate,
            "pos_rate_min": float(freq.min()),
            "pos_rate_max": float(freq.max()),
            "pos_rate_std": float(freq.std()),
            "pos_rate_top10": [
                {"pos": int(i), "row": int(i // W), "col": int(i % W),
                 "rate": float(freq[i])}
                for i in np.argsort(-freq)[:10]],
            "histogram": [float(x) for x in freq],
            "histogram_flat": [int(x) for x in pos_hist],
            "nn_dist_mean": float(np.nanmean(st["nn_dist"])),
            "rand_nn_dist_mean": float(np.nanmean(st["rand_nn_dist"])),
            "unique_mask_count": int(uniq),
            "unique_mask_frac": float(uniq / max(1, n)),
            "modal_mask_share": float(modal_frac),
            "pairwise_jaccard_mean_sample512": jac_mean,
            "score_mean": float(all_scores_mean),
            "score_min": float(all_scores_min),
            "score_max": float(all_scores_max),
            "score_std": float(np.sqrt(max(0.0, st["score_sq"] / (n * n_tok)
                                           - all_scores_mean ** 2))),
            "score_frac_positive": float(st["frac_pos"] / n),
            "score_within_position_var_mean": float(within_var),
            "score_between_position_var": float(between_var),
            "score_between_to_total_ratio": float(
                between_var / max(1e-30, between_var + within_var)),
            "per_position_mean_score": [float(x) for x in pos_mean],
        }
    results["policy_geometry"] = pol_summary
    results["dev"] = {"n_dev": int(len(dev_items)), "n_new_classes": int(n_new)}
    results["runs"] = {k: {"run_id": v["run_id"], "split": v["split"],
                           "arm": v["arm"], "path": v["path"]}
                       for k, v in models.items()}
    return results


def main():
    args = parse_args()
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    streams = td.read_streams(EXP_ROOT)
    out = {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            out = json.load(f)
    for stream in args.streams.split(","):
        t0 = time.time()
        print(f"=== {stream} on {device} ===", flush=True)
        res = run_stream(stream.strip(), args, streams, device)
        res["wall_s"] = time.time() - t0
        out[stream] = res
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[{stream}] done in {time.time() - t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
