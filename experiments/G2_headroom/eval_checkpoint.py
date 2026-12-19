"""Post-hoc full-dev evaluation for a trained G2 phase-2 checkpoint.

Given a run_id (checkpoint at $N9_CKPT/G2/<run_id>/best.pt), re-evaluates on
the FULL dev set (no training, no selection change) and saves:

- per-example new-class scores ``[N, C_new]`` and labels to
  ``$N9_ROOT/results/G2/<run_id>_dev_scores.npz`` (sha256 in the JSON record);
- final eval metrics at each F in the registry ``eval_F`` (plus selection F);
- realised fork count and additional live states (``state_metrics``);
- for ALL arms B0-B8, historical (phase-1 head) metrics on the old classes
  versus the intact phase-1 model on a fixed >=500-input dev subset selected
  with ``np.random.default_rng(0).choice`` (hist macro mAP, max/mean abs
  drift, prediction agreement, noise-floor equality rate), computed in fp32
  with autocast disabled for both deployed and intact paths;
- an assertion that the selection-F new-class dev mAP reproduces the run's
  recorded ``best_dev_map`` within 1e-4.

Usage:
    uv run --env-file .env python experiments/G2_headroom/eval_checkpoint.py \
        --run-id G2_headroom_... --device cuda
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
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

from cow.arms.phase2_model import (  # noqa: E402
    init_adapter, phase1_pooled_features, precompute_phase1_weights,
)
from cow.arms.registry import arm_info, stream_config  # noqa: E402
from cow.backbones import wrap_backbone  # noqa: E402
from cow.loaders import load_beats, load_vit  # noqa: E402
from cow.train import cache as tc  # noqa: E402
from cow.train import data as td  # noqa: E402
from cow.train import phase2 as P2  # noqa: E402
from cow.train import phase2_data as p2d  # noqa: E402
from cow.train.model import load_checkpoint  # noqa: E402

EXP_ID = "G2_headroom"
EXP_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.dirname(EXP_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))
TOL_REPRO = 1e-4


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", action="append", required=True,
                   help="run id (repeatable); checkpoint at <ckpt_root>/G2/<run_id>/best.pt")
    p.add_argument("--device", default="cuda")
    p.add_argument("--checkpoint", choices=["best", "last"], default="best",
                   help="checkpoint to evaluate: best.pt (default) or last.pt")
    p.add_argument("--n-history", type=int, default=500)
    p.add_argument("--history-seed", type=int, default=0)
    p.add_argument("--ckpt-root", default=None,
                   help="default $N9_CKPT or /data/hadar/n9-cow/ckpt")
    p.add_argument("--results-root", default=None,
                   help="default $N9_ROOT/results/G2 or /data/hadar/n9-cow/results/G2")
    p.add_argument("--record-dir", default=EXP_DIR)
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


def _build_dev_items(stream, streams, data_root):
    """Build full phase-2 dev items, aligned old-class dev labels, loader."""
    if stream == "vision":
        coco_root = os.path.join(data_root, "coco")
        img2new, img2base, file_names = p2d.load_coco_labels(coco_root, streams, 1)
        dev_items = p2d.vision_phase2_items(streams, "dev", coco_root,
                                            img2new, file_names, 1)
        base_names = td.vision_base_classes(streams)
        old_dev = [(k, td._label_vec(base_names, img2base.get(k, set())))
                   for k, _ in dev_items]

        def load_dev_input(iid):
            return td.load_vision_tensor(iid, coco_root, file_names[iid])
        return dev_items, old_dev, load_dev_input, file_names, None

    fsd_root = os.path.join(data_root, "fsd50k")
    dev_items = p2d.audio_phase2_items(streams, "dev", fsd_root=fsd_root)
    base_names = td.audio_base_classes(streams)
    old_map = {}
    for fname, row in td._read_dev_gt(fsd_root).items():
        if row["split"] == "val":
            old_map[fname] = td._label_vec(base_names,
                                           row["labels"] & set(base_names))
    old_dev = [(k, old_map[k]) for k, _ in dev_items]

    def load_dev_input(fname):
        return td.load_audio_target(fname, fsd_root, data_root,
                                    target_seconds=10.0, crop="center")
    return dev_items, old_dev, load_dev_input, None, fsd_root


def _build_dev_source(stream, dev_items, file_names, fsd_root, num_new,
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


def _compute_dev_pooled(bb, fw, p1, cfg, dev_items, dev_source,
                        load_dev_input, device):
    """CPU-pooled phase-1 features for B0 (same feature path as training)."""
    workers = int(cfg.get("workers", 8))
    bs = int(cfg.get("dev_batch_size", 32))
    feats = []
    with torch.no_grad():
        if dev_source is not None:
            dl = P2.iter_source_batches(
                dev_source, dev_items, list(range(len(dev_items))),
                bs, workers, device, rng=None, train=False)
            for raw, lab, idxs in dl:
                raw = raw.to(device, non_blocking=True)
                h0 = bb.front_end(raw)[0].float()
                feats.append(phase1_pooled_features(bb, fw, p1, h0)
                             .detach().float().cpu())
        else:
            for k, _ in dev_items:
                raw = load_dev_input(k).unsqueeze(0).to(device)
                h0 = bb.front_end(raw)[0].float()
                feats.append(phase1_pooled_features(bb, fw, p1, h0)
                             .detach().float().cpu())
    return torch.cat(feats, dim=0)


def _eval_one(run_id, args, streams, device):
    t0 = time.time()
    ckpt_root = args.ckpt_root or os.environ.get(
        "N9_CKPT", "/data/hadar/n9-cow/ckpt")
    ckpt_path = os.path.join(ckpt_root, "G2", run_id,
                             f"{args.checkpoint}.pt")
    if not os.path.exists(ckpt_path):
        raise SystemExit(f"checkpoint missing: {ckpt_path}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arm = ck["arm"]
    stream = ck["stream"]
    info = arm_info(arm)
    reg = stream_config(stream, arm)
    cfg = dict(reg)
    cfg.update(ck.get("cfg", {}))
    cfg["device"] = device
    state = ck["adapter"]
    n_new = int(state["head.fc1_weight"].shape[0])
    n_mem = (int(state["memory"].shape[1])
             if info["memory"] and "memory" in state else 0)
    # backbone + phase-1 checkpoint
    data_root = os.environ["N9_DATA"]
    if stream == "vision":
        bb_model, _ = load_vit("cpu")
    else:
        bb_model, _, _ = load_beats("cpu")
    bb = wrap_backbone(bb_model)
    ckpt_p1 = (ck.get("extra", {}).get("phase1_ckpt")
               or cfg.get("phase1_ckpt") or reg["phase1_ckpt"])
    if not os.path.exists(ckpt_p1):
        raise SystemExit(f"phase-1 checkpoint missing: {ckpt_p1}")
    p1_sha = _sha256_file(ckpt_p1)
    exp_p1_sha = ck.get("extra", {}).get("phase1_ckpt_sha256")
    if exp_p1_sha is not None:
        assert p1_sha == exp_p1_sha, (ckpt_p1, p1_sha, exp_p1_sha)
    p1_model = load_checkpoint(bb, ckpt_p1)
    bb.model.to(device)
    p1_model.to(device)
    p1 = p1_model._params()
    bb.model.eval()
    p1_model.eval()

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
    fw = precompute_phase1_weights(bb, p1)

    # full dev set
    (dev_items, old_dev, load_dev_input, file_names, fsd_root) = \
        _build_dev_items(stream, streams, data_root)
    n_dev = len(dev_items)
    workers = int(cfg.get("workers", 8))
    batch_size = int(cfg.get("batch_size", 32))
    dev_source = _build_dev_source(stream, dev_items, file_names, fsd_root,
                                   n_new, batch_size, workers, device,
                                   data_root)
    sel_f = int(cfg.get("selection_F", reg["selection_F"]))
    eval_fs = sorted({int(x) for x in reg["eval_F"]} | {sel_f})
    if args.checkpoint == "best":
        policy_fitted = bool(ck.get("extra", {}).get("best_policy_fitted", True))
    else:
        policy_fitted = bool(
            (ck.get("extra", {}).get("metrics") or {}).get(
                "last_policy_fitted", True))
    dev_pooled = None
    if info["mode"] == "pooled":
        dev_pooled = _compute_dev_pooled(
            bb, fw, p1, cfg, dev_items, dev_source, load_dev_input, device)
        print(f"[{run_id}] computed dev_pooled {tuple(dev_pooled.shape)}",
              flush=True)

    final_eval_by_F = {}
    eval_outputs = {}
    for f in eval_fs:
        sc, lb, st = P2.evaluate_dev(
            arm, info, bb, fw, p1, adapter, cfg, dev_items, dev_source,
            load_dev_input, device, f, dev_pooled=dev_pooled,
            policy_fitted=policy_fitted)
        m = P2.new_class_metrics(sc, lb)
        final_eval_by_F[str(f)] = {**m, "eval_stats": st}
        eval_outputs[f] = (sc, lb, st)
        print(f"[{run_id}] F={f} new_dev_mAP={m['new_macro_map']:.6f} "
              f"bce={m['new_bce']:.6f} forks={st['realised_fork_count_mean']}",
              flush=True)

    rec_path = os.path.join(EXP_DIR, "runs", run_id, "metrics.json")
    if args.checkpoint == "best":
        recorded_best = ck.get("extra", {}).get("best_dev_map")
        if os.path.exists(rec_path):
            with open(rec_path) as f:
                recorded_best = json.load(f).get("best_dev_map", recorded_best)
        recorded_ref = "best_dev_map"
    else:
        if not os.path.exists(rec_path):
            raise SystemExit(f"metrics.json missing for last-epoch check: {rec_path}")
        with open(rec_path) as f:
            dev_maps = json.load(f).get("dev_map_per_epoch") or []
        if not dev_maps:
            raise SystemExit(f"dev_map_per_epoch missing in {rec_path}")
        recorded_best = float(dev_maps[-1])
        recorded_ref = "dev_map_per_epoch[-1]"
    map_sel = float(final_eval_by_F[str(sel_f)]["new_macro_map"])
    diff = abs(map_sel - float(recorded_best))
    print(f"[{run_id}] checkpoint={args.checkpoint} selection_F={sel_f} "
          f"eval_map={map_sel:.10f} recorded({recorded_ref})="
          f"{float(recorded_best):.10f} |diff|={diff:.3e}", flush=True)
    assert diff <= TOL_REPRO, (
        f"{recorded_ref} not reproduced for {run_id} ({args.checkpoint}): "
        f"eval={map_sel} recorded={recorded_best} |diff|={diff} > {TOL_REPRO}")

    # save per-example selection-F new-class scores and labels
    results_root = args.results_root or os.path.join(
        os.environ.get("N9_ROOT", "/data/hadar/n9-cow"), "results", "G2")
    os.makedirs(results_root, exist_ok=True)
    suffix = "" if args.checkpoint == "best" else "_last"
    npz_path = os.path.join(results_root, f"{run_id}_dev_scores{suffix}.npz")
    sc_sel, lb_sel, st_sel = eval_outputs[sel_f]
    np.savez(npz_path, scores=sc_sel.astype(np.float32),
             labels=lb_sel.astype(np.float32),
             selection_F=np.array(sel_f, dtype=np.int64),
             item_ids=np.asarray([k for k, _ in dev_items]))
    npz_sha = _sha256_file(npz_path)

    # realised fork count + additional live states (selection F)
    realised_mean = float(st_sel.get("realised_fork_count_mean", 0.0))
    realised_max = int(st_sel.get("realised_fork_count_max", 0))
    n_tokens = int(cfg.get("n_tokens", reg["n_tokens"]))
    smetrics = P2.state_metrics(
        arm, info, {"dim": bb.dim, "ffn_dim": bb.ffn_dim,
                    "num_layers": bb.num_layers},
        adapter, realised_mean, n_tokens)

    # historical metrics for ALL arms on the fixed >=500-input dev subset
    n_hist = min(int(args.n_history), n_dev)
    if n_dev >= 500 and n_hist < 500:
        raise SystemExit("history subset must be >=500 dev inputs")
    rng = np.random.default_rng(int(args.history_seed))
    if n_hist == n_dev:
        hist_idx = list(range(n_dev))
        hist_desc = "all dev inputs"
    else:
        hist_idx = sorted(rng.choice(n_dev, size=n_hist,
                                     replace=False).tolist())
        hist_desc = (f"default_rng({int(args.history_seed)}).choice("
                     f"{n_dev},{n_hist},replace=False) sorted")
    cfg_h = dict(cfg)
    cfg_h["history_subset_desc"] = hist_desc
    hist, hinfo = P2.compute_history_subset(
        arm, info, bb, fw, p1, adapter, cfg_h, dev_items, old_dev,
        dev_source, load_dev_input, device, n_hist, sel_f,
        subset_indices=hist_idx)
    print(f"[{run_id}] history n={hinfo['history_n_inputs']} "
          f"drift_max={hist['hist_logit_drift_max_abs']:.3e} "
          f"drift_mean={hist['hist_logit_drift_mean_abs']:.3e} "
          f"pred_agree={hist['hist_pred_agreement']:.4f} "
          f"noisefloor_eq={hist['hist_equality_rate_noisefloor']:.4f}",
          flush=True)

    record = {
        "run_id": run_id,
        "exp_id": EXP_ID,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "status": "ok",
        "stream": stream,
        "arm": arm,
        "device": device,
        "checkpoint_kind": args.checkpoint,
        "checkpoint": ckpt_path,
        "checkpoint_sha256": _sha256_file(ckpt_path),
        "phase1_ckpt": ckpt_p1,
        "phase1_ckpt_sha256": p1_sha,
        "n_dev": int(n_dev),
        "n_new_classes": int(n_new),
        "selection_F": int(sel_f),
        "eval_F": [int(f) for f in eval_fs],
        "best_dev_map_recorded": float(recorded_best),
        "recorded_reference": recorded_ref,
        "best_dev_map_eval": map_sel,
        "best_dev_map_abs_diff": diff,
        "reproduced_within_1e-4": bool(diff <= TOL_REPRO),
        "final_eval_by_F": final_eval_by_F,
        "realised_fork_count_mean": realised_mean,
        "realised_fork_count_max": realised_max,
        "additional_live_states_per_layer":
            smetrics["additional_live_states_per_layer"],
        "total_states_per_layer": smetrics["total_states_per_layer"],
        "flops_forward_per_input": smetrics["flops_forward_per_input"],
        "state_metrics": smetrics,
        "dev_scores_npz": npz_path,
        "dev_scores_sha256": npz_sha,
        "dev_scores_shape": [int(sc_sel.shape[0]), int(sc_sel.shape[1])],
        "history_subset": ({"n": int(len(hist_idx)), "seed": int(args.history_seed),
                            "method": hist_desc,
                            "indices": hist_idx}
                           if hist_idx is not None else None),
        "history_metrics": hist,
        "history_info": hinfo,
        "duration_sec": round(time.time() - t0, 1),
    }
    os.makedirs(args.record_dir, exist_ok=True)
    out_path = os.path.join(args.record_dir,
                            f"eval_{run_id}{suffix}.json")
    with open(out_path, "w") as f:
        json.dump(record, f, indent=2)
    print(f"[{run_id}] wrote {out_path} npz={npz_path} sha256={npz_sha}",
          flush=True)
    return record


def main():
    args = parse_args()
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    streams = td.read_streams(EXP_ROOT)
    for run_id in args.run_id:
        _eval_one(run_id, args, streams, device)


if __name__ == "__main__":
    main()
