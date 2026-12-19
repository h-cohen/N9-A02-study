"""G2 Stage A retention check for CoW arms (B2/B5/B6/B7/B8).

For each arm, loads a trained phase-2 adapter checkpoint (a smoke checkpoint is
sufficient for the Stage A construction check), builds the P=2 version map for
the arm on 500 fixed dev inputs, and computes phase-1 (historical) logits from
the independent packed and versioned paths.  Compares against the intact
phase-1 model (plain_forward p=1) on the same inputs.  Reports max abs diff,
mean abs diff, bitwise equality rate and numerical equality rate (<=1e-5).
Any failure beyond the fp32 noise tolerance stops with a non-zero exit.

Usage:
    uv run --env-file .env python experiments/G2_headroom/retention_check.py \
        --stream vision --device cuda \
        --ckpts B2=/path/best.pt,B6=/path/best.pt,B7=/path/best.pt,B8=/path/best.pt
"""

from __future__ import annotations

import argparse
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

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(16)

from cow.arms import masks as MM  # noqa: E402
from cow.arms.registry import arm_info, stream_config  # noqa: E402
from cow.arms.phase2_model import (  # noqa: E402
    build_p2_cow_params, init_adapter,
)
from cow.backbones import wrap_backbone  # noqa: E402
from cow.maps import init_version_map, apply_action, FORK  # noqa: E402
from cow.packed import packed_forward  # noqa: E402
from cow.versioned import versioned_forward  # noqa: E402
from cow.loaders import load_beats, load_vit  # noqa: E402
from cow.train import data as td  # noqa: E402
from cow.train import phase2_data as p2d  # noqa: E402
from cow.train.model import load_checkpoint, plain_forward  # noqa: E402

EXP_ID = "G2_headroom"
EXP_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.dirname(EXP_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))
TOL_NUMERIC = 1e-5
FAIL_TOL = 1e-4


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stream", choices=["audio", "vision"], required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--n-inputs", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpts", required=True,
                   help="comma list ARM=path, e.g. B2=...,B6=...,B7=...,B8=...")
    p.add_argument("--paths", default="packed,versioned")
    p.add_argument("--phase1-ckpt", default=None)
    return p.parse_args()


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def _parse_ckpts(s):
    out = {}
    for part in s.split(","):
        if not part.strip():
            continue
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _make_mask(arm, seed, item_key, n, eval_f):
    if arm in ("B2",):
        return torch.zeros(n, dtype=torch.bool)
    if arm in ("B5", "B6", "B7"):
        return torch.from_numpy(MM.eval_mask(seed, item_key, n, eval_f))
    if arm == "B8":
        return torch.ones(n, dtype=torch.bool)
    raise ValueError(arm)


def main():
    args = parse_args()
    streams = td.read_streams(EXP_ROOT)
    cfg0 = stream_config(args.stream, "B6", seed=args.seed)
    ckpt_p1 = args.phase1_ckpt or cfg0["phase1_ckpt"]
    ckpts = _parse_ckpts(args.ckpts)
    if "B5" not in ckpts and "B6" in ckpts:
        ckpts["B5"] = ckpts["B6"]
    arms = ["B2", "B5", "B6", "B7", "B8"]
    for a in arms:
        if a not in ckpts:
            raise SystemExit(f"missing checkpoint for {a} (need B2,B6,B7,B8; B5 aliases B6)")

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    data_root = os.environ["N9_DATA"]
    if args.stream == "vision":
        coco_root = os.path.join(data_root, "coco")
        img2new, img2base, file_names = p2d.load_coco_labels(coco_root, streams, 1)
        dev_items = p2d.vision_phase2_items(streams, "dev", coco_root,
                                            img2new, file_names, 1)

        def load_dev(item):
            return td.load_vision_tensor(item, coco_root, file_names[item])
        bb_model, _ = load_vit("cpu")
    else:
        fsd_root = os.path.join(data_root, "fsd50k")
        dev_items = p2d.audio_phase2_items(streams, "dev", fsd_root=fsd_root)

        def load_dev(item):
            return td.load_audio_target(item, fsd_root, data_root,
                                        target_seconds=10.0, crop="center")
        bb_model, _, _ = load_beats("cpu")
    bb = wrap_backbone(bb_model)
    n_dev = len(dev_items)
    n_take = min(int(args.n_inputs), n_dev)
    rng = np.random.default_rng(int(args.seed))
    if n_take == n_dev:
        take = list(range(n_dev))
    else:
        take = sorted(rng.choice(n_dev, size=n_take, replace=False).tolist())

    p1_model = load_checkpoint(bb, ckpt_p1)
    bb.model.to(device)
    p1_model.to(device)
    p1 = p1_model._params()
    # precompute h0 and intact phase-1 logits once (+ fp32 op-order noise floor)
    h0s, raw_items, intact_logits, p1_ver_logits = [], [], [], []
    V1 = init_version_map(1, 1, 1, device=device)
    with torch.no_grad():
        for j in take:
            raw = load_dev(dev_items[j][0]).unsqueeze(0).to(device)
            h0 = bb.front_end(raw)[0].float()
            n = h0.shape[1]
            z = plain_forward(bb, p1, raw, p=1, h0=h0)
            z1v = versioned_forward(bb, p1, None,
                                    init_version_map(1, n, 1, device=device),
                                    head_mode="register", h0=h0)[0]
            h0s.append(h0.cpu())
            intact_logits.append(z.detach().float().cpu())
            p1_ver_logits.append(z1v.detach().float().cpu())
            raw_items.append(dev_items[j][0])
    intact = torch.cat(intact_logits, dim=0).numpy()
    p1v = torch.cat(p1_ver_logits, dim=0).numpy()
    noise_diff = np.abs(p1v - intact)
    noise_floor = {
        "description": "intact phase-1 plain_forward vs versioned P=1 (same weights)",
        "max_abs_diff": float(noise_diff.max()),
        "mean_abs_diff": float(noise_diff.mean()),
        "bitwise_equality_rate": float(np.mean(noise_diff.max(axis=1) == 0.0)),
        "numeric_equality_rate_le_1e-5": float(
            np.mean(noise_diff.max(axis=1) <= TOL_NUMERIC)),
    }
    eval_f = int(cfg0["selection_F"])
    paths = [p.strip() for p in args.paths.split(",") if p.strip()]
    t0 = time.time()
    out = {
        "stream": args.stream, "n_inputs": int(n_take),
        "subset": ("all dev" if n_take == n_dev else
                   f"default_rng({args.seed}).choice({n_dev},{n_take})"),
        "tol_numeric": TOL_NUMERIC, "fail_tol": FAIL_TOL,
        "phase1_ckpt": ckpt_p1, "eval_F": eval_f,
        "noise_floor": noise_floor,
        "arms": {},
    }
    any_fail = False
    for arm in arms:
        kind = arm_info(arm if arm != "B5" else "B6")
        ck = torch.load(ckpts[arm], map_location="cpu", weights_only=False)
        assert ck["arm"] in (arm, "B6") or arm == "B5", (arm, ck.get("arm"))
        state = ck["adapter"]
        n_new = int(state["head.fc1_weight"].shape[0])
        adapter = init_adapter(
            bb, dim=bb.dim, num_classes=n_new, rank=int(cfg0["rank"]),
            seed=int(args.seed), use_lora=bool(kind["lora"]),
            use_register=bool(kind["register"]),
            n_memory=0, use_policy=bool(kind["policy"]),
            policy_hidden=int(cfg0.get("policy_hidden", 128)))
        adapter.load_state_dict(state, strict=True)
        adapter.policy_mean = float(ck.get("policy_mean", 0.0))
        adapter.policy_std = float(ck.get("policy_std", 1.0))
        adapter.to(device)
        adapter.eval()
        params2 = build_p2_cow_params(p1, adapter)
        arm_res = {}
        for path in paths:
            max_abs = 0.0
            mean_vals = []
            bitwise = 0
            numeric = 0
            noiseeq = 0
            cell_match = 0
            cell_total = 0
            top1_match = 0
            noise_tol = None
            for i in range(n_take):
                h0 = h0s[i].to(device)
                n = h0.shape[1]
                mask = _make_mask(arm, int(args.seed), raw_items[i], n, eval_f).unsqueeze(0)
                V = init_version_map(1, n, 2, device=device)
                pos = torch.nonzero(mask[0].to(device), as_tuple=False).squeeze(-1)
                if pos.numel():
                    apply_action(V[0], pos, phase=2, action=FORK)
                with torch.no_grad():
                    if path == "packed":
                        z = packed_forward(bb, params2, None, V,
                                           head_mode="register", h0=h0)[0]
                    else:
                        z = versioned_forward(bb, params2, None, V,
                                              head_mode="register", h0=h0)[0]
                z_np = z.detach().float().cpu().numpy()
                noise_tol = 1e-9 if z.dtype == torch.float64 else 1e-3
                d = np.abs(z_np - intact[i])
                m = float(d.max())
                max_abs = max(max_abs, m)
                mean_vals.append(float(d.mean()))
                if m == 0.0:
                    bitwise += 1
                if m <= TOL_NUMERIC:
                    numeric += 1
                if m <= noise_tol:
                    noiseeq += 1
                cell_match += int(np.sum((z_np > 0) == (intact[i] > 0)))
                cell_total += int(z_np.size)
                top1_match += int(np.argmax(z_np) == np.argmax(intact[i]))
            arm_res[path] = {
                "max_abs_diff": max_abs,
                "mean_abs_diff": float(np.mean(mean_vals)),
                "prediction_agreement_cell_rate": cell_match / max(1, cell_total),
                "prediction_agreement_top1_rate": top1_match / n_take,
                "equality_rate_noisefloor": noiseeq / n_take,
                "noisefloor_tol": noise_tol,
                "bitwise_equality_rate": bitwise / n_take,
                "numeric_equality_rate_le_1e-5": numeric / n_take,
            }
            if max_abs > FAIL_TOL:
                any_fail = True
        out["arms"][arm] = {"ckpt": ckpts[arm], "results": arm_res}
        print(f"[{arm}] " + json.dumps(arm_res), flush=True)
    status = "failed" if any_fail else "ok"
    out["status"] = status
    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M")
    out_path = os.path.join(EXP_DIR, f"retention_{args.stream}_{ts}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", out_path, "status", status)
    print("noise_floor", json.dumps(noise_floor), flush=True)
    rec = {
        "run_id": f"{EXP_ID}_{ts}_retention_{args.stream}",
        "exp_id": EXP_ID,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "git_commit": _git_commit(), "status": status,
        "params": {"stream": args.stream, "n_inputs": n_take,
                   "device": device, "paths": paths},
        "metrics": {"noise_floor": noise_floor, **out["arms"]},
        "seeds": [int(args.seed)],
        "hardware": device, "duration_sec": round(time.time() - t0, 1),
        "notes": "Stage A retention check (phase-1 logits packed/versioned vs intact)",
    }
    res_path = os.path.join(REPO_ROOT, "experiments", "results.jsonl")
    with open(res_path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(json.dumps(rec) + "\n")
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    if any_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
