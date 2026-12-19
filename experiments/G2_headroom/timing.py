"""G2 Stage A timing: real training/eval batches per arm on one GPU.

Measures, per stream and arm (B0, B1, B2, B3, B4, B6, B7, B8):
- training s/batch (real cache loader + fp32 front end + forward/backward/step),
- dev evaluation s/batch (selection F=16),
- B0 frozen pooled-feature pass s/batch (train + dev, once per run),
- B7 policy target-generation throughput (proxy stream + exact flips) and
  routing/policy cost per batch,
- peak GPU memory on the timed training step.

Extrapolates to full epoch / full dev / planned B7 20% target subset times and
writes JSON (also appended to experiments/results.jsonl).
"""

from __future__ import annotations

import argparse
import copy
import datetime as _dt
import fcntl
import json
import os
import subprocess
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TIMM_FUSED_ATTN", "0")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(16)

from cow.arms import registry as REG  # noqa: E402
from cow.arms.phase2_model import (  # noqa: E402
    init_adapter, phase1_pooled_features, precompute_phase1_weights,
)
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
N_TRAIN = {"vision": 21934, "audio": 1195}
N_DEV = {"vision": 12039, "audio": 4170}
ARMS = ["B0", "B1", "B2", "B3", "B4", "B6", "B7", "B8"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stream", choices=["audio", "vision"], required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--train-batches", type=int, default=24)
    p.add_argument("--dev-batches", type=int, default=8)
    p.add_argument("--warmup-batches", type=int, default=3)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--feature-batches", type=int, default=16)
    return p.parse_args()


def _gpu_snapshot():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"], text=True).strip().splitlines()
        apps = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
             "--format=csv,noheader,nounits"], text=True).strip().splitlines()
        return {"gpus": out, "compute_apps": [a for a in apps if a.strip()]}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _build_data(args, streams):
    data_root = os.environ["N9_DATA"]
    if args.stream == "vision":
        coco_root = os.path.join(data_root, "coco")
        img2new, img2base, file_names = p2d.load_coco_labels(coco_root, streams, 1)
        train_items = p2d.vision_phase2_items(streams, "train", coco_root,
                                              img2new, file_names, 1)
        dev_items = p2d.vision_phase2_items(streams, "dev", coco_root,
                                            img2new, file_names, 1)
        source = tc.VisionSource(data_root, "p2_train", train_items, file_names,
                                 len(p2d.vision_new_classes(streams)),
                                 args.batch_size, workers=args.workers,
                                 device=args.device)
        dev_source = tc.VisionSource(data_root, "dev", dev_items, file_names,
                                     len(p2d.vision_new_classes(streams)),
                                     args.batch_size, workers=args.workers,
                                     device=args.device)
        raw_for_ckpt = None
        return train_items, dev_items, source, dev_source
    fsd_root = os.path.join(data_root, "fsd50k")
    train_items = p2d.audio_phase2_items(streams, "train")
    dev_items = p2d.audio_phase2_items(streams, "dev", fsd_root=fsd_root)
    nc = len(p2d.audio_new_classes(streams))
    source = tc.AudioSource(data_root, "train", train_items, nc,
                            args.batch_size, 10.0, workers=args.workers,
                            device=args.device)
    dev_source = tc.AudioSource(data_root, "dev", dev_items, nc,
                                args.batch_size, 10.0, workers=args.workers,
                                device=args.device)
    return train_items, dev_items, source, dev_source


def _time_train_arm(arm, cfg, bb, p1, fw, adapter, source, train_items,
                    args, device, amp):
    info = REG.arm_info(arm)
    n = int(cfg["n_tokens"])
    batch_size = int(args.batch_size)
    opt = torch.optim.AdamW(P2._param_groups(adapter, cfg))
    loss_fn = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(0)
    order = list(range(len(train_items)))
    batches = P2.iter_source_batches(source, train_items, order, batch_size,
                                     args.workers, device, rng=rng, train=True)
    dts = []
    routing_s = 0.0
    t_prev = None
    i = 0
    for raw, lab, idxs in batches:
        raw = raw.to(device, non_blocking=True)
        lab_dev = lab.to(device).float()
        with torch.no_grad():
            h0 = bb.front_end(raw)[0].float()
        B, nn_tok, _ = h0.shape
        item_ids = [train_items[j][0] for j in idxs.tolist()]
        tr0 = time.perf_counter()
        pscores = None
        if arm == "B7":
            with torch.no_grad():
                from cow.arms.policy import decoded_policy_scores
                if not hasattr(adapter, "policy_mean"):
                    adapter.policy_mean, adapter.policy_std = 0.0, 1.0
                pscores = decoded_policy_scores(adapter, h0, cfg["grid_shape"])
            mask = P2._batch_masks(arm, info, cfg, item_ids, nn_tok, 10, True,
                                   None, policy_scores=pscores)
        else:
            mask = P2._batch_masks(arm, info, cfg, item_ids, nn_tok, 10, True,
                                   None, policy_scores=None)
        if arm == "B7":
            _sync(device)
            routing_s += time.perf_counter() - tr0
        opt.zero_grad(set_to_none=True)
        logits = P2._logits_for(arm, info, bb, fw, p1, adapter, raw, h0,
                                mask, amp, device)
        loss = loss_fn(logits.float(), lab_dev)
        loss.backward()
        opt.step()
        _sync(device)
        t_end = time.perf_counter()
        if i >= args.warmup_batches and t_prev is not None:
            dts.append(t_end - t_prev)
        t_prev = t_end
        i += 1
        if i >= args.warmup_batches + args.train_batches:
            break
    peak = 0
    if torch.device(device).type == "cuda":
        peak = int(torch.cuda.max_memory_allocated(device))
        torch.cuda.reset_peak_memory_stats(device)
    return {"train_s_per_batch": float(np.mean(dts)) if dts else None,
            "train_s_per_batch_std": float(np.std(dts)) if dts else None,
            "train_batches_timed": len(dts),
            "routing_s_per_batch": (float(routing_s / max(1, i - args.warmup_batches))
                                    if arm == "B7" else 0.0),
            "peak_memory_bytes": peak}


def _time_eval_arm(arm, cfg, bb, p1, fw, adapter, dev_source, dev_items,
                   eval_f, args, device, amp):
    info = REG.arm_info(arm)
    adapter.eval()
    order = list(range(len(dev_items)))
    batches = P2.iter_source_batches(dev_source, dev_items, order,
                                     int(args.batch_size), args.workers,
                                     device, rng=None, train=False)
    dts = []
    t_prev = None
    i = 0
    with torch.no_grad():
        for raw, lab, idxs in batches:
            raw = raw.to(device, non_blocking=True)
            h0 = bb.front_end(raw)[0].float()
            B, nn_tok, _ = h0.shape
            item_ids = [dev_items[j][0] for j in idxs.tolist()]
            pscores = None
            if arm == "B7":
                from cow.arms.policy import decoded_policy_scores
                if not hasattr(adapter, "policy_mean"):
                    adapter.policy_mean, adapter.policy_std = 0.0, 1.0
                pscores = decoded_policy_scores(adapter, h0, cfg["grid_shape"])
            mask = P2._batch_masks(arm, info, cfg, item_ids, nn_tok, None,
                                   False, eval_f, policy_scores=pscores)
            _ = P2._logits_for(arm, info, bb, fw, p1, adapter, raw, h0, mask,
                               amp, device)
            _sync(device)
            t_end = time.perf_counter()
            if i >= args.warmup_batches and t_prev is not None:
                dts.append(t_end - t_prev)
            t_prev = t_end
            i += 1
            if i >= args.warmup_batches + args.dev_batches:
                break
    return {"eval_s_per_batch": float(np.mean(dts)) if dts else None,
            "eval_batches_timed": len(dts)}


def main():
    args = parse_args()
    streams = td.read_streams(EXP_ROOT)
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    amp = device == "cuda"
    train_items, dev_items, source, dev_source = _build_data(args, streams)
    bb = wrap_backbone(load_vit("cpu")[0] if args.stream == "vision"
                       else load_beats("cpu")[0])
    cfg0 = REG.stream_config(args.stream, "B6")
    p1_model = load_checkpoint(bb, cfg0["phase1_ckpt"])
    bb.model.to(device)
    p1_model.to(device)
    p1 = p1_model._params()
    fw = precompute_phase1_weights(bb, p1)
    n_tokens = int(cfg0["n_tokens"])
    n_train = len(train_items)
    n_dev = len(dev_items)
    epochs = int(cfg0["epochs"])
    bs = int(args.batch_size)
    steps = int(np.ceil(n_train / bs))
    dev_steps = int(np.ceil(n_dev / bs))
    gpu_before = _gpu_snapshot() if device == "cuda" else None
    t_all = time.time()
    out = {
        "stream": args.stream, "device": device, "amp": amp,
        "batch_size": bs, "n_train": n_train, "n_dev": n_dev,
        "steps_per_epoch": steps, "dev_steps": dev_steps,
        "epochs": epochs, "n_tokens": n_tokens,
        "train_batches_timed": args.train_batches,
        "dev_batches_timed": args.dev_batches,
        "gpu_before": gpu_before,
        "warmup_batches": args.warmup_batches,
        "arms": {},
    }

    for arm in ARMS:
        if arm == "B0":
            info = REG.arm_info("B0")
            adapter = init_adapter(bb, bb.dim, int(cfg0["n_new_classes"]),
                                   int(cfg0["rank"]), 0, use_lora=False,
                                   use_register=False, n_memory=0,
                                   use_policy=False).to(device)
            # feature pass timing (fp32 no amp, as in trainer cache build)
            dtr, ddev = [], []
            with torch.no_grad():
                for which, items, src, out_dts in (
                        ("train", train_items, source, dtr),
                        ("dev", dev_items, dev_source, ddev)):
                    batches = P2.iter_source_batches(src, items,
                                                     list(range(len(items))),
                                                     bs, args.workers, device,
                                                     rng=np.random.default_rng(0),
                                                     train=(which == "train"))
                    t_prev = None
                    i = 0
                    for raw, lab, idxs in batches:
                        raw = raw.to(device, non_blocking=True)
                        h0 = bb.front_end(raw)[0].float()
                        _ = phase1_pooled_features(bb, fw, p1, h0)
                        _sync(device)
                        t_end = time.perf_counter()
                        if i >= args.warmup_batches and t_prev is not None:
                            out_dts.append(t_end - t_prev)
                        t_prev = t_end
                        i += 1
                        if i >= args.warmup_batches + args.feature_batches:
                            break
            feat_tr_s = float(np.mean(dtr)) if dtr else None
            feat_dev_s = float(np.mean(ddev)) if ddev else None
            # head train step timing on cached features
            pooled = torch.randn(n_train, bb.dim, device=device)
            labels = torch.zeros(n_train, int(cfg0["n_new_classes"]), device=device)
            opt = torch.optim.AdamW(P2._param_groups(adapter, cfg0))
            loss_fn = nn.BCEWithLogitsLoss()
            dts = []
            t_prev = None
            for step_i in range(args.warmup_batches + args.train_batches):
                t0 = time.perf_counter()
                idx = torch.randint(0, n_train, (bs,), device=device)
                opt.zero_grad(set_to_none=True)
                with P2._amp_ctx(device, amp):
                    logits = adapter.head(pooled[idx])
                loss = loss_fn(logits.float(), labels[idx])
                loss.backward(); opt.step(); _sync(device)
                t_end = time.perf_counter()
                if step_i >= args.warmup_batches and t_prev is not None:
                    dts.append(t_end - t_prev)
                t_prev = t_end
            head_step_s = float(np.mean(dts)) if dts else None
            head_eval_s = 0.0
            with torch.no_grad():
                ts = []
                for _ in range(20):
                    t0 = time.perf_counter()
                    with P2._amp_ctx(device, amp):
                        adapter.head(pooled[:bs])
                    _sync(device)
                    ts.append(time.perf_counter() - t0)
                head_eval_s = float(np.mean(ts))
            peak = int(torch.cuda.max_memory_allocated(device)) if device == "cuda" else 0
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            out["arms"][arm] = {
                "feature_train_s_per_batch": feat_tr_s,
                "feature_dev_s_per_batch": feat_dev_s,
                "train_s_per_batch": head_step_s,
                "eval_s_per_batch": head_eval_s,
                "peak_memory_bytes": peak,
                "note": "train step is head-only on cached frozen pooled features; "
                        "feature pass runs once per run",
            }
            print(f"[{args.stream} {arm}] " + json.dumps(out["arms"][arm]), flush=True)
            continue

        cfg = REG.stream_config(args.stream, arm, seed=0)
        adapter = init_adapter(
            bb, bb.dim, int(cfg["n_new_classes"]), int(cfg["rank"]), 0,
            use_lora=bool(REG.arm_info(arm)["lora"]),
            use_register=bool(REG.arm_info(arm)["register"]),
            n_memory=int(cfg["memory_tokens"]) if REG.arm_info(arm)["memory"] else 0,
            use_policy=bool(REG.arm_info(arm)["policy"]),
            policy_hidden=int(cfg["policy_hidden"])).to(device)
        for p in adapter.parameters():
            p.requires_grad_(True)
        adapter.train(); bb.model.eval()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        tres = _time_train_arm(arm, cfg, bb, p1, fw, adapter, source,
                               train_items, args, device, amp)
        adapter.eval()
        eres = _time_eval_arm(arm, cfg, bb, p1, fw, adapter, dev_source,
                              dev_items, int(cfg["selection_F"]), args,
                              device, amp)
        out["arms"][arm] = {**tres, **eres}
        if arm == "B7":
            # target generation on a sample, extrapolated to the planned 20% subset
            target_n = min(32, n_train)
            cfg_t = copy.deepcopy(cfg)
            cfg_t["smoke"] = False
            cfg_t["policy_target_frac"] = target_n / n_train
            cfg_t["policy_exact_inputs"] = 16
            cfg_t["policy_exact_patches"] = 32
            cfg_t["policy_epochs"] = 10
            cfg_t["policy_batch_size"] = 4096
            cfg_t["device"] = device
            cfg_t["workers"] = args.workers
            cfg_t["batch_size"] = bs
            def _log(m):
                print(f"[targets {args.stream}] {m}", flush=True)
            tg = P2.generate_policy_targets(bb, fw, p1, adapter, cfg_t,
                                            train_items, source, None,
                                            device, _log)
            n_planned = max(1, int(round(0.2 * n_train)))
            proxy_only = (tg["policy_target_proxy_wall_s"]
                          - tg["policy_target_exact_wall_s"])
            proxy_rate = proxy_only / max(1, tg["target_inputs"])
            planned_proxy = proxy_rate * n_planned
            # exact: same 16 inputs x 32 patches planned (scale if sample did fewer)
            exact_n_done = max(1, min(16, target_n))
            planned_exact = (tg["policy_target_exact_wall_s"]
                             * min(16, 16) / exact_n_done)
            sample_patches = max(1, tg["target_patches"])
            planned_patches = n_planned * n_tokens
            planned_fit = tg["policy_fit_wall_s"] * planned_patches / sample_patches
            out["arms"][arm].update({
                "target_sample": tg,
                "target_planned_inputs": n_planned,
                "target_planned_proxy_wall_s": float(planned_proxy),
                "target_planned_exact_wall_s": float(planned_exact),
                "target_planned_fit_wall_s": float(planned_fit),
                "target_planned_total_wall_s": float(planned_proxy + planned_exact + planned_fit),
            })
        out["arms"][arm]["peak_memory_bytes"] = max(
            out["arms"][arm].get("peak_memory_bytes", 0),
            tres.get("peak_memory_bytes", 0))
        print(f"[{args.stream} {arm}] " + json.dumps(
            {k: v for k, v in out["arms"][arm].items() if k != "target_sample"}),
            flush=True)

    # ---- extrapolate per run GPU-h
    for arm, a in out["arms"].items():
        if arm == "B0":
            train_epoch_s = None
            feature_total_s = None
            if a["train_s_per_batch"] is not None:
                train_epoch_s = a["train_s_per_batch"] * steps
            if a["feature_train_s_per_batch"] and a["feature_dev_s_per_batch"]:
                feature_total_s = (a["feature_train_s_per_batch"] * steps
                                   + a["feature_dev_s_per_batch"] * dev_steps)
            eval_epoch_s = a["eval_s_per_batch"] * dev_steps
            total = ((train_epoch_s or 0.0) * epochs
                     + eval_epoch_s * epochs
                     + (feature_total_s or 0.0))
            a.update({"train_epoch_s": train_epoch_s,
                      "eval_epoch_s": eval_epoch_s,
                      "feature_pass_total_s": feature_total_s,
                      "total_run_s": float(total),
                      "total_run_gpu_h": float(total / 3600.0)})
            continue
        train_epoch_s = (a["train_s_per_batch"] * steps
                         if a["train_s_per_batch"] is not None else None)
        eval_epoch_s = (a["eval_s_per_batch"] * dev_steps
                        if a["eval_s_per_batch"] is not None else None)
        total = ((train_epoch_s or 0.0) * epochs
                 + (eval_epoch_s or 0.0) * epochs)
        if arm == "B7":
            total += a.get("target_planned_total_wall_s", 0.0)
        a.update({"train_epoch_s": train_epoch_s,
                  "eval_epoch_s": eval_epoch_s,
                  "total_run_s": float(total),
                  "total_run_gpu_h": float(total / 3600.0)})
        if arm == "B7":
            a["target_generation_gpu_h"] = float(
                a.get("target_planned_total_wall_s", 0.0) / 3600.0)

    out["wall_s"] = time.time() - t_all
    out["gpu_after"] = _gpu_snapshot() if device == "cuda" else None
    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M")
    run_id = f"{EXP_ID}_{ts}_timing_{args.stream}"
    run_dir = os.path.join(EXP_DIR, "runs", run_id)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "run_id": run_id}, f, indent=2)
    out_path = os.path.join(EXP_DIR, f"timing_{args.stream}_{ts}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", out_path)
    rec = {
        "run_id": run_id, "exp_id": EXP_ID,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "git_commit": _git_commit(), "status": "ok",
        "params": {"stream": args.stream, "device": device,
                   "train_batches": args.train_batches,
                   "dev_batches": args.dev_batches,
                   "batch_size": bs},
        "metrics": out, "seeds": [0], "hardware": device,
        "duration_sec": round(out["wall_s"], 1),
        "notes": "Stage A per-arm timing (extrapolated to full epochs/dev)",
    }
    path = os.path.join(REPO_ROOT, "experiments", "results.jsonl")
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(json.dumps(rec) + "\n")
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


if __name__ == "__main__":
    main()
