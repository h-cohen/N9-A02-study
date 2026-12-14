"""E03 timing probe: training step, D0 and D1 throughput on one GPU.

Measures real work (not synthetic) and extrapolates to the full dev sets:

- ``train``: ``--n-batches`` real training batches at batch 32 (data load +
  fp32 front end + plain forward + backward + optimizer step) for one
  stream/variant; extrapolated to one full epoch (train + dev eval) and
  ``--epochs``.
- ``d0``: one D0 evaluation over ``--n-pairs`` dev pairs (all four conditions,
  both masks), extrapolated to the full D0 dev pair count of the stream.
- ``d1``: one D1 evaluation over ``--n-pairs`` dev inputs (i: all inputs x
  draws; ii: the fixed 500-input subset), extrapolated to the full D1 dev set.

GPU state is sampled (nvidia-smi) before and during the run; ``contaminated``
is set when any sample shows >10% utilisation or >2 GiB used on the chosen GPU
(review R1 item j).

Usage:
    uv run --env-file .env python experiments/E03_phase1_diag/timing.py \
        --component {train,d0,d1} --stream audio --variant A --device cuda
"""

from __future__ import annotations

import argparse
import datetime as _dt
import fcntl
import json
import os
import subprocess
import sys
import threading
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

from cow.backbones import wrap_backbone  # noqa: E402
from cow.loaders import load_beats, load_vit  # noqa: E402
from cow.train import data as td  # noqa: E402
from cow.train.model import (frozen_pooled_features, load_checkpoint,  # noqa: E402
                             plain_forward)
from cow.train.trainer import _amp_ctx, _build_model, _param_groups  # noqa: E402

EXP_ID = "E03_phase1_diag"
EXP_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.dirname(EXP_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))
sys.path.insert(0, EXP_DIR)

import diag as DG  # noqa: E402

# Full dev-set sizes (spec: E01 part B dev families, all dev inputs).
FULL_D0_PAIRS = {"audio": 6080, "vision": 21703}
FULL_D1_INPUTS = {"audio": 6080, "vision": 21703}
EPOCHS = {"audio": 30, "vision": 20}
N_TRAIN = {"audio": 12839, "vision": 95168}
N_DEV = {"audio": 4170, "vision": 12039}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--component", choices=["train", "d0", "d1"], default="train")
    p.add_argument("--stream", choices=["audio", "vision"], required=True)
    p.add_argument("--variant", choices=["A", "B"], default="A")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-batches", type=int, default=50)
    p.add_argument("--n-pairs", type=int, default=100)
    p.add_argument("--families", type=int, default=64,
                   help="dev families to load when building the timing pairs")
    p.add_argument("--n-boot", type=int, default=2000,
                   help="D0 bootstrap resamples included in the timed work")
    p.add_argument("--n-draws", type=int, default=5)
    p.add_argument("--n-ii", type=int, default=500)
    p.add_argument("--calib-inputs", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target-seconds", type=float, default=None)
    p.add_argument("--gpu-index", type=int, default=None)
    p.add_argument("--ckpt", default=None, help="Variant-A checkpoint for d0/d1")
    p.add_argument("--no-amp", action="store_true")
    return p.parse_args()


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def _gpu_state(index):
    """(memory used MiB, util %) of one GPU via nvidia-smi."""
    if index is None:
        return None, None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
             "--format=csv,noheader,nounits", "-i", str(index)], text=True)
        mem, util = (float(x) for x in out.strip().split(","))
        return mem, util
    except Exception:
        return None, None


class _GpuSampler(threading.Thread):
    """Sample (mem, util) every 2 s while the timed work runs."""

    def __init__(self, index, interval=2.0):
        super().__init__(daemon=True)
        self.index, self.interval = index, interval
        self.samples = []
        self._stop_evt = threading.Event()

    def run(self):
        while not self._stop_evt.is_set():
            mem, util = _gpu_state(self.index)
            if mem is not None:
                self.samples.append((mem, util))
            self._stop_evt.wait(self.interval)

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=10)


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _loaders(stream, streams, target_seconds, seed):
    data_root = os.environ["N9_DATA"]
    if stream == "audio":
        fsd_root = os.path.join(data_root, "fsd50k")
        train_items = td.audio_phase1_items(streams, "train")
        dev_items = td.audio_phase1_items(streams, "dev", fsd_root=fsd_root)
        rng = np.random.default_rng(seed)

        def load(fname):
            return td.load_audio_target(fname, fsd_root, data_root,
                                        target_seconds=target_seconds,
                                        crop="random", rng=rng)
        num_classes = len(td.audio_base_classes(streams))
    else:
        coco_root = os.path.join(data_root, "coco")
        img2cats, file_names = td.load_coco_base_labels(coco_root, streams)
        train_items = td.vision_phase1_items(streams, "train", coco_root,
                                             img2cats, file_names)
        dev_items = td.vision_phase1_items(streams, "dev", coco_root,
                                           img2cats, file_names)

        def load(iid):
            return td.load_vision_tensor(iid, coco_root, file_names[iid])
        num_classes = len(td.vision_base_classes(streams))
    return train_items, dev_items, load, num_classes


def _build(stream, variant, device, seed, num_classes):
    if stream == "audio":
        bb, _, _ = load_beats("cpu")
    else:
        bb, _ = load_vit("cpu")
    bb = wrap_backbone(bb)
    torch.manual_seed(seed)
    model = _build_model(bb, variant, num_classes, 16, seed)
    bb.model.to(device)
    model.to(device)
    return bb, model


# ------------------------------------------------------------------ components


def time_train(args, streams):
    target_seconds = args.target_seconds or (10.0 if args.stream == "audio" else None)
    train_items, dev_items, load, num_classes = _loaders(
        args.stream, streams, target_seconds, args.seed)
    bb, model = _build(args.stream, args.variant, args.device, args.seed, num_classes)
    optimizer = torch.optim.AdamW(_param_groups(model, {
        "lr_lora": 1e-4, "lr_head": 1e-3, "weight_decay": 1e-2}))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    amp = not args.no_amp
    bs = args.batch_size
    order = list(range(len(train_items)))
    np.random.default_rng(args.seed).shuffle(order)
    steps = min(args.n_batches, len(order) // bs)

    def pooled(k):
        return frozen_pooled_features(bb, load(k).unsqueeze(0).to(args.device))[0]

    def step(idxs):
        lab = torch.stack([torch.from_numpy(train_items[j][1]) for j in idxs]).to(args.device)
        optimizer.zero_grad(set_to_none=True)
        if args.variant == "A":
            raw = torch.stack([load(train_items[j][0]) for j in idxs]).to(args.device)
            with torch.no_grad():
                h0 = bb.front_end(raw)[0].float()
            with _amp_ctx(args.device, amp):
                logits = plain_forward(bb, model._params(), raw, h0=h0)
        else:
            logits = model(torch.stack([pooled(train_items[j][0]) for j in idxs]))
        loss = loss_fn(logits.float(), lab)
        loss.backward()
        optimizer.step()

    model.train()
    step_times, feature_pass_s = [], 0.0
    if args.variant == "B":
        n_feat = steps * bs
        t0 = time.perf_counter()
        feats = torch.stack([pooled(train_items[j][0]) for j in order[:n_feat]])
        _sync(args.device)
        feature_pass_s = time.perf_counter() - t0
        for n in range(steps):
            t1 = time.perf_counter()
            lab = torch.stack([torch.from_numpy(train_items[j][1])
                               for j in order[n * bs:(n + 1) * bs]]).to(args.device)
            optimizer.zero_grad(set_to_none=True)
            with _amp_ctx(args.device, amp):
                logits = model(feats[n * bs:(n + 1) * bs])
            loss = loss_fn(logits.float(), lab)
            loss.backward()
            optimizer.step()
            _sync(args.device)
            step_times.append(time.perf_counter() - t1)
    else:
        for n in range(steps):
            t0 = time.perf_counter()
            step(order[n * bs:(n + 1) * bs])
            _sync(args.device)
            step_times.append(time.perf_counter() - t0)

    # dev eval cost: front end + forward (fp32 front end, as in training)
    model.eval()
    with torch.no_grad():
        batch = [dev_items[j] for j in range(min(bs, len(dev_items)))]
        t0 = time.perf_counter()
        if args.variant == "A":
            raw = torch.stack([load(k) for k, _ in batch]).to(args.device)
            h0 = bb.front_end(raw)[0].float()
            with _amp_ctx(args.device, amp):
                plain_forward(bb, model._params(), raw, h0=h0)
        else:
            feats = torch.stack([pooled(k) for k, _ in batch])
            model(feats)
        _sync(args.device)
        eval_s_per_input = (time.perf_counter() - t0) / len(batch)

    s_per_batch = float(np.mean(step_times))
    n_batches = int(np.ceil(N_TRAIN[args.stream] / bs))
    train_epoch_s = s_per_batch * n_batches
    eval_epoch_s = eval_s_per_input * N_DEV[args.stream]
    epoch_s = train_epoch_s + eval_epoch_s
    feature_total = 0.0
    if args.variant == "B":
        feature_total = feature_pass_s / max(1, steps * bs) * (N_TRAIN[args.stream]
                                                              + N_DEV[args.stream])
    per_run = EPOCHS[args.stream] * epoch_s + feature_total
    return {
        "s_per_batch": s_per_batch, "n_batches_timed": steps,
        "n_batches_per_epoch": n_batches,
        "train_epoch_s": train_epoch_s, "eval_s_per_epoch": eval_epoch_s,
        "epoch_s": epoch_s, "feature_pass_s_per_run": feature_total,
        "gpu_hours_per_run": per_run / 3600.0,
    }


def _pairs_for_timing(args, streams, n_pairs):
    pairs = DG.build_pairs(args.stream, streams, args.families)
    if n_pairs and len(pairs) > n_pairs:
        step = max(1, len(pairs) // n_pairs)
        pairs = pairs[::step][:n_pairs]
    return pairs


def time_d0(args, streams):
    from cow.diag import d0 as D0

    pairs = _pairs_for_timing(args, streams, args.n_pairs)
    bb = DG._load_backbone(args.stream)
    ofit = torch.load(DG._ofit_path(args.stream), map_location="cpu",
                      weights_only=False)["model"]
    if not args.ckpt:
        raise SystemExit("--ckpt is required for --component d0")
    modelA = load_checkpoint(bb, args.ckpt)
    DG._move(bb, modelA, device=args.device)
    t0 = time.perf_counter()
    D0.run_d0(bb, modelA, ofit, pairs, device=args.device,
              random_seed=args.seed, n_boot=args.n_boot, check_restricted=0,
              batch_pairs=args.batch_size)
    _sync(args.device)
    elapsed = time.perf_counter() - t0
    full = FULL_D0_PAIRS[args.stream]
    per_run = elapsed * full / len(pairs)
    return {
        "n_pairs_timed": len(pairs), "seconds": elapsed,
        "s_per_pair": elapsed / len(pairs),
        "full_pairs": full, "gpu_hours_per_run": per_run / 3600.0,
    }


def time_d1(args, streams):
    """Time D1's parts separately: features, calibration, (i) and (ii)."""
    from cow.diag import d1 as D1
    from cow.diag.common import (full_attention_adapted_batch,
                                 make_p2_params, make_version_map,
                                 phase1_cow_params, scale_delta2)
    from cow.versioned import versioned_forward

    pairs = DG.build_d1_pairs(args.stream, args.families)
    if args.n_pairs and len(pairs) > args.n_pairs:
        step = max(1, len(pairs) // args.n_pairs)
        pairs = pairs[::step][:args.n_pairs]
    bb = DG._load_backbone(args.stream)
    ofit = torch.load(DG._ofit_path(args.stream), map_location="cpu",
                      weights_only=False)["model"]
    if not args.ckpt:
        raise SystemExit("--ckpt is required for --component d1")
    modelA = load_checkpoint(bb, args.ckpt)
    DG._move(bb, modelA, device=args.device)
    p1 = phase1_cow_params(modelA)
    batch = args.batch_size

    t0 = time.perf_counter()
    h0, claim, claims = D1.claimed_inputs(bb, ofit, pairs, args.device, batch=batch)
    _sync(args.device)
    t_feat = time.perf_counter() - t0

    t0 = time.perf_counter()
    scale = D1.calibrate_scale(bb, p1, h0, claims, args.device,
                               calibrate_inputs=args.calib_inputs)
    _sync(args.device)
    t_calib = time.perf_counter() - t0

    p2_zero, _ = make_p2_params(p1, delta2=D1._zero_delta(p1), seed=0,
                                device=args.device)
    t0 = time.perf_counter()
    with torch.no_grad():
        base = full_attention_adapted_batch(bb, p2_zero, h0, claim)
        for s in range(args.n_draws):
            _, delta2 = make_p2_params(p1, seed=s, device=args.device)
            p2d, _ = make_p2_params(p1, delta2=scale_delta2(delta2, scale),
                                    seed=0, device=args.device)
            full_attention_adapted_batch(bb, p2d, h0, claim)
    _sync(args.device)
    t_i = time.perf_counter() - t0

    ii_idx = sorted(np.random.default_rng(0).choice(
        len(pairs), size=min(args.n_ii, len(pairs)), replace=False).tolist())
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in range(args.n_draws):
            _, delta2 = make_p2_params(p1, seed=s, device=args.device)
            p2d, _ = make_p2_params(p1, delta2=scale_delta2(delta2, scale),
                                    seed=0, device=args.device)
            for i in ii_idx:
                V = make_version_map(int(h0.shape[1]), ~claims[int(i)],
                                     device=args.device)
                versioned_forward(bb, p2_zero, None, V, head_mode="register",
                                  h0=h0[int(i):int(i) + 1])
                versioned_forward(bb, p2d, None, V, head_mode="register",
                                  h0=h0[int(i):int(i) + 1])
    _sync(args.device)
    t_ii = time.perf_counter() - t0

    n = len(pairs)
    full = FULL_D1_INPUTS[args.stream]
    per_input_i = t_i / n
    per_input_ii = t_ii / len(ii_idx)
    per_run = (t_feat * full / n + t_calib
               + per_input_i * full + per_input_ii * min(args.n_ii, full))
    return {
        "n_inputs_timed": n, "n_ii_timed": len(ii_idx),
        "feature_s_per_input": t_feat / n, "calibration_s": t_calib,
        "i_s_per_input": per_input_i, "ii_s_per_input": per_input_ii,
        "n_ii": args.n_ii, "n_draws": args.n_draws, "full_inputs": full,
        "gpu_hours_per_run": per_run / 3600.0,
    }


def main():
    args = parse_args()
    streams = td.read_streams(EXP_ROOT)
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    mem0, util0 = _gpu_state(args.gpu_index)
    sampler = _GpuSampler(args.gpu_index) if args.gpu_index is not None else None
    if sampler:
        sampler.start()
    t_all = time.perf_counter()
    try:
        if args.component == "train":
            out = time_train(args, streams)
        elif args.component == "d0":
            out = time_d0(args, streams)
        else:
            out = time_d1(args, streams)
    finally:
        if sampler:
            sampler.stop()
    wall = time.perf_counter() - t_all

    samples = sampler.samples if sampler else []
    mem_max = max([mem0 or 0] + [s[0] for s in samples])
    util_max = max([util0 or 0] + [s[1] for s in samples])
    contaminated = bool(mem_max > 2048 or util_max > 10)

    run_id = (f"{EXP_ID}_{_dt.datetime.now():%Y%m%d-%H%M}_time_{args.component}"
              f"_{args.stream}{args.variant}")
    run_dir = os.path.join(EXP_DIR, "runs", run_id)
    os.makedirs(run_dir, exist_ok=True)
    gpu = torch.cuda.get_device_name(0) if torch.device(device).type == "cuda" else "cpu"
    out.update({
        "run_id": run_id, "component": args.component, "stream": args.stream,
        "variant": args.variant, "device": device, "gpu": gpu,
        "batch_size": args.batch_size, "wall_s": wall,
        "gpu_index": args.gpu_index,
        "gpu_mem_used_at_start_mib": mem0, "gpu_util_at_start_pct": util0,
        "gpu_mem_used_max_mib": mem_max, "gpu_util_max_pct": util_max,
        "gpu_samples": len(samples),
        "contaminated": contaminated,
        "precision": (f"bf16 autocast transformer, fp32 front end + head"
                      if not args.no_amp and torch.device(device).type == "cuda"
                      else "fp32"),
        "note": ("Single-component timing probe; extrapolated to the full dev "
                 "sets and epoch counts listed in the script."),
    })
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "run_id": run_id, "git_commit": _git_commit(),
                   "started_at": _dt.datetime.now(_dt.timezone.utc).isoformat()},
                  f, indent=2)
    with open(os.path.join(run_dir, "timing.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

    record = {
        "run_id": run_id, "exp_id": EXP_ID,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "status": "ok" if not contaminated else "ok_contaminated",
        "params": {"component": args.component, "stream": args.stream,
                   "variant": args.variant, "kind": "timing",
                   "batch_size": args.batch_size, "n_pairs": args.n_pairs},
        "metrics": {k: v for k, v in out.items() if k != "gpu_samples"},
        "seeds": [args.seed], "hardware": f"GPU{args.gpu_index} {gpu}",
        "duration_sec": round(wall, 1),
        "notes": ("timing probe; contaminated" if contaminated else "timing probe"),
    }
    path = os.path.join(REPO_ROOT, "experiments", "results.jsonl")
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(json.dumps(record) + "\n")
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


if __name__ == "__main__":
    main()
