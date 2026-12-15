"""E03b_rereports — D1 re-report (R1.3) and D0 extension (R1.4).

Usage:
    uv run python experiments/E03b_rereports/diag_r.py --which {d1r,d0r} \
        [--smoke] [--device cuda] [--seed 0] [--subset500] [--aggregate]

``d1r`` recomputes four logit variants on identical dev examples with one
common baseline (intact old logits), two perturbation sources (random phase-2
LoRA with E03 D1 calibration; trained phase-1 adapters), and keeps fixed-map
invariance and equality-to-intact as separate statements.  ``d0r`` extends D0
with the ``rand_oc`` and ``shape`` masks, the paired ``c(random_oc)-c(orc)``
location statistic and clean raw ``a,b,c,d`` rows per seed/stratum.
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

# Load .env defaults without logging values (the acceptance command omits
# --env-file).  Existing environment variables always win.
def _load_dotenv_defaults():
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(os.path.dirname(here))
    path = os.path.join(repo, ".env")
    if not os.path.exists(path):
        return
    try:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
    except OSError:
        pass


_load_dotenv_defaults()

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

from cow.train import data as td  # noqa: E402
from cow.train.model import load_checkpoint  # noqa: E402
from cow.diag import common as C  # noqa: E402
from cow.diag import d0 as D0  # noqa: E402
from cow.diag import d1 as D1  # noqa: E402

EXP_ID = "E03b_rereports"
EXP_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.dirname(EXP_DIR)                    # experiments/
REPO_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))
E03_DIAG_PATH = os.path.join(EXP_ROOT, "E03_phase1_diag", "diag.py")


def _load_e03_diag():
    spec = importlib.util.spec_from_file_location("e03_phase1_diag_mod", E03_DIAG_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E03 = _load_e03_diag()

SMOKE_FAMILIES = 8
SMOKE_N_II = 16
SMOKE_CALIB_INPUTS = 8
SMOKE_CHECK_RESTRICTED = 2
SMOKE_N_DRAWS = 1

# Phase-1 checkpoints: best.pt per seed (E03 report.md §3).
CKPT_RUNS = {
    ("audio", "A"): {
        0: "E03_phase1_diag_20261214-0051_audioA_s0",
        1: "E03_phase1_diag_20261214-0313_audioA_s1",
        2: "E03_phase1_diag_20261214-0535_audioA_s2",
    },
    ("vision", "A"): {
        0: "E03_phase1_diag_20261211-2011_visionA_s0",
        1: "E03_phase1_diag_20261211-2031_visionA_s1",
        2: "E03_phase1_diag_20261211-2213_visionA_s2",
    },
    ("audio", "B"): {
        0: "E03_phase1_diag_20261212-0519_audioB_s0",
        1: "E03_phase1_diag_20261212-0528_audioB_s1",
        2: "E03_phase1_diag_20261212-0537_audioB_s2",
    },
    ("vision", "B"): {
        0: "E03_phase1_diag_20261212-0430_visionB_s0",
        1: "E03_phase1_diag_20261212-0507_visionB_s1",
        2: "E03_phase1_diag_20261212-0516_visionB_s2",
    },
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--which", choices=["d1r", "d0r"], required=True)
    p.add_argument("--aggregate", action="store_true",
                   help="mean over training seeds from saved records (d0r/d1r)")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--subset500", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="restrict d1r to the fixed 500-input E03 D1(ii) subset "
                        "(default: on for full d1r runs, off for smoke)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--family-count", type=int, default=None)
    p.add_argument("--n-draws", type=int, default=None)
    p.add_argument("--n-ii", type=int, default=None)
    p.add_argument("--ii-seed", type=int, default=0)
    p.add_argument("--calib-inputs", type=int, default=None)
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--batch-pairs", type=int, default=32)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--boot-seed", type=int, default=0)
    p.add_argument("--check-restricted", type=int, default=None)
    p.add_argument("--ckpt-audio-a", default=None)
    p.add_argument("--ckpt-audio-b", default=None)
    p.add_argument("--ckpt-vision-a", default=None)
    p.add_argument("--ckpt-vision-b", default=None)
    args = p.parse_args()
    if args.family_count is None:
        args.family_count = SMOKE_FAMILIES if args.smoke else None
    if args.n_draws is None:
        args.n_draws = SMOKE_N_DRAWS if args.smoke else D1.N_DRAWS
    if args.n_ii is None:
        args.n_ii = SMOKE_N_II if args.smoke else D1.N_II
    if args.calib_inputs is None:
        args.calib_inputs = SMOKE_CALIB_INPUTS if args.smoke else D1.CALIB_INPUTS
    if args.check_restricted is None:
        args.check_restricted = (SMOKE_CHECK_RESTRICTED if args.smoke else 64)
    if args.subset500 is None:
        args.subset500 = bool(args.which == "d1r" and not args.smoke
                              and not args.aggregate)
    return args


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _default_ckpt(stream, variant, seed):
    run = CKPT_RUNS[(stream, variant)].get(int(seed))
    if run is None:
        raise SystemExit(f"no default {stream}/{variant} checkpoint for seed {seed}; "
                         f"pass --ckpt-{stream}-{variant.lower()}")
    return os.path.join(os.environ["N9_CKPT"], "E03", run, "best.pt")


def _resolve_ckpts(args):
    out = {}
    for stream in ("audio", "vision"):
        a_arg = {"audio": args.ckpt_audio_a, "vision": args.ckpt_vision_a}[stream]
        b_arg = {"audio": args.ckpt_audio_b, "vision": args.ckpt_vision_b}[stream]
        if args.aggregate:
            out[(stream, "A")] = a_arg
            out[(stream, "B")] = b_arg
            continue
        out[(stream, "A")] = a_arg or _default_ckpt(stream, "A", args.seed)
        if b_arg:
            out[(stream, "B")] = b_arg
        elif args.which == "d0r" and not args.smoke:
            out[(stream, "B")] = _default_ckpt(stream, "B", args.seed)
        else:
            out[(stream, "B")] = None
    return out


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy().tolist()
    return obj


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def d1r_dev_input_count(stream, family_count):
    """Number of dev inputs in the E03 D1 ordering for ``stream``."""
    if stream == "audio":
        return 2 * len(C.load_audio_families(E03.EXP_ROOT, family_count))
    return len(C.load_vision_families(E03.EXP_ROOT, family_count))


def build_d1r_pairs(stream, streams, family_count, n_audio=496, indices=None):
    """E03 D1 pairs (identical examples) annotated with base labels/stratum.

    ``indices`` optionally selects original dev input indices (E03 D1 ordering)
    and loads only those inputs; ``dev_index``/``dev_id`` are recorded on every
    pair so subset identity with E03 D1(ii) is checkable.
    """
    with open(os.path.join(E03.EXP_ROOT, "E01_compositions", "pairs.json")) as f:
        pairs_json = json.load(f)
    base_idx, _ = E03._base_idx(streams, stream)
    pairs = []
    if stream == "audio":
        rows = C.load_audio_families(E03.EXP_ROOT, family_count)
        n_total = 2 * len(rows)
        sel = list(range(n_total)) if indices is None else [int(i) for i in indices]
        cache = {}
        for i in sel:
            assert 0 <= i < n_total, (i, n_total)
            j, m_i = divmod(i, 2)
            row = rows[j]
            m = ("11", "01")[m_i]
            if j not in cache:
                cache[j] = C._load_audio_members(row)[0]
            members = cache[j]
            lab = np.zeros(len(base_idx), dtype=np.float64)
            if m == "11":
                lab[base_idx[row["pair_old"]]] = 1.0
            pid = f'{row["family_id"]}:{m}'
            pairs.append(dict(
                y_raw=torch.from_numpy(members[m]), n=n_audio,
                group=f'{row["o_source"]}|{row["n_source"]}',
                pair_id=pid, labels=lab, o=row["pair_old"],
                stratum=E03._overlap_class(pairs_json["audio"],
                                           row["pair_old"], row["pair_new"]),
                dev_index=int(i), dev_id=pid))
    else:
        rows = C.load_vision_families(E03.EXP_ROOT, family_count)
        n_total = len(rows)
        sel = list(range(n_total)) if indices is None else [int(i) for i in indices]
        coco_root = os.path.join(os.environ["N9_DATA"], "coco")
        img2cats, _ = td.load_coco_base_labels(coco_root, streams)
        for i in sel:
            assert 0 <= i < n_total, (i, n_total)
            row = rows[i]
            y, _ = C._load_vision_composite(row)
            old_absent = row["kind"] == "old_absent"
            iid = int(row["absent_image"] if old_absent else row["target_image"])
            host = iid
            lab = np.zeros(len(base_idx), dtype=np.float64)
            for name in img2cats.get(iid, set()):
                if name in base_idx:
                    lab[base_idx[name]] = 1.0
            pid = f"{row['family_id']}:{row['kind']}"
            overlap = E03._overlap_class(pairs_json["vision"],
                                         row["pair_old"], row["pair_new"])
            pairs.append(dict(
                y_raw=y, n=E03.N_VISION_PATCHES,
                group=f"{host}|{row['donor_image']}",
                pair_id=pid, labels=lab,
                stratum=f"{overlap}|occ{E03._occ_bin(float(row['occlusion']))}",
                dev_index=int(i), dev_id=pid))
    return pairs


def run_d1r(args, streams, ckpts):
    results = {}
    records = {}
    for stream in ("audio", "vision"):
        t_stream = time.time()
        bb = E03._load_backbone(stream)
        ofit = torch.load(E03._ofit_path(stream), map_location="cpu",
                          weights_only=False)["model"]
        ckpt_a = ckpts[(stream, "A")]
        modelA = load_checkpoint(bb, ckpt_a)
        E03._move(bb, modelA, device=args.device)
        n_tok = C.assert_tokens(bb, stream, 10.0 if stream == "audio" else None,
                                device=args.device)
        n_dev = d1r_dev_input_count(stream, args.family_count)
        calib_pairs = None
        if args.subset500:
            subset_idx = D1.d1_ii_indices(n_dev, n_ii=D1.N_II,
                                          ii_seed=args.ii_seed)
            pairs = build_d1r_pairs(stream, streams, args.family_count,
                                    n_audio=n_tok, indices=subset_idx)
            calib_idx = list(range(min(args.calib_inputs, n_dev)))
            calib_pairs = build_d1r_pairs(stream, streams, args.family_count,
                                          n_audio=n_tok, indices=calib_idx)
        else:
            pairs = build_d1r_pairs(stream, streams, args.family_count,
                                    n_audio=n_tok)
        assert all(p["n"] == n_tok for p in pairs), (stream, n_tok)
        rep = D1.run_d1r(bb, modelA, ofit, pairs, device=args.device,
                         n_draws=args.n_draws, calibrate=True, n_ii=args.n_ii,
                         ii_seed=args.ii_seed, batch=args.batch,
                         calib_inputs=args.calib_inputs, chunk=args.chunk,
                         calib_pairs=calib_pairs, n_dev_inputs=n_dev)
        records[stream] = rep.pop("per_input")
        rep["stream"] = stream
        rep["ckpt_a"] = ckpt_a
        rep["subset500"] = bool(args.subset500)
        rep["duration_sec"] = round(time.time() - t_stream, 2)
        results[stream] = rep
        print(json.dumps({"which": "d1r", "stream": stream,
                          "duration_sec": rep["duration_sec"],
                          **{k: v for k, v in rep.items()
                             if k not in ("intact", "restricted_before", "sources")},
                          "intact_brier": rep["intact"]["brier"],
                          "intact_ap": rep["intact"]["ap"],
                          "restricted_before_brier": rep["restricted_before"]["brier"],
                          "source_summary": {
                              src: {"scale": sb["scale"],
                                    "perturbation_norm_mean":
                                        sb["perturbation_norm_mean"],
                                    "fork_only_brier": sb["fork_only"]["brier"],
                                    "fork_only_ap": sb["fork_only"]["ap"]}
                              for src, sb in rep["sources"].items()}},
                         default=str))
    return results, records


def run_d0r(args, streams, ckpts):
    results = {}
    records = {}
    for stream in ("audio", "vision"):
        t_stream = time.time()
        bb = E03._load_backbone(stream)
        ofit = torch.load(E03._ofit_path(stream), map_location="cpu",
                          weights_only=False)["model"]
        ckpt_a = ckpts[(stream, "A")]
        ckpt_b = ckpts[(stream, "B")]
        modelA = load_checkpoint(bb, ckpt_a)
        modelB = load_checkpoint(bb, ckpt_b) if ckpt_b else None
        E03._move(bb, modelA, modelB, device=args.device)
        n_tok = C.assert_tokens(bb, stream, 10.0 if stream == "audio" else None,
                                device=args.device)
        pairs = E03.build_pairs(stream, streams, args.family_count, n_audio=n_tok)
        assert all(p["n"] == n_tok for p in pairs), (stream, n_tok)
        if stream == "vision":
            # Verify the ViT front end reports no padded/masked tokens for the
            # fixed 224x224 composites; all 14x14 patch positions are valid.
            with torch.no_grad():
                _, pad, _ = bb.front_end(pairs[0]["y_raw"].unsqueeze(0).to(args.device))
            assert pad.shape[1] == n_tok and not bool(pad.any()), (
                "vision front end reported padded/masked tokens")
        for p in pairs:
            p["grid_shape"] = (14, 14) if stream == "vision" else None
            if stream == "audio":
                n_samples = int(p.get("duration_samples", p["y_raw"].numel()))
                p["valid_support"] = C.audio_valid_support(n_samples, p["n"])
            else:
                p["valid_support"] = C.vision_valid_support(p["n"], grid_shape=(14, 14))
        rep = D0.run_d0(bb, modelA, ofit, pairs, device=args.device,
                        random_seed=args.seed, n_boot=args.n_boot,
                        boot_seed=args.boot_seed,
                        check_restricted=args.check_restricted,
                        batch_pairs=args.batch_pairs,
                        mask_types=D0.D0R_MASK_TYPES)
        recs = rep.pop("records", [])
        if recs and "shape_fallback" in recs[0]:
            by_stratum = {}
            for r in recs:
                st = r["stratum"]
                b = by_stratum.setdefault(st, {"n": 0, "permuted": 0,
                                               "translated": 0})
                b["n"] += 1
                if r.get("shape_fallback"):
                    b["permuted"] += 1
                else:
                    b["translated"] += 1
            rep["shape_fallback_counts"] = by_stratum
        rep["stream"] = stream
        rep["ckpt_a"] = ckpt_a
        rep["ckpt_b"] = ckpt_b
        rep["duration_sec"] = round(time.time() - t_stream, 2)
        if modelB is not None:
            rep["variantB"] = D0.run_d0_frozen(bb, modelB, pairs, device=args.device)
        results[stream] = rep
        records[stream] = recs
        print(json.dumps({"which": "d0r", "stream": stream,
                          "duration_sec": rep["duration_sec"],
                          "n_pairs": rep["n_pairs"],
                          "valid_support_summary":
                              rep.get("valid_support_summary"),
                          "restricted_check_max_diff":
                              rep["restricted_check_max_diff"],
                          "shape_fallback_counts": rep.get("shape_fallback_counts")},
                         default=str))
    return results, records


def _save_records(args, records, kind, meta=None):
    path = os.path.join(EXP_DIR, "runs", args.run_id, "records.json")
    payload = {"which": kind, "seed": args.seed, "run_id": args.run_id,
               "smoke": args.smoke, "family_count": args.family_count,
               "records": _jsonable(records)}
    if meta is not None:
        payload["meta"] = _jsonable(meta)
    with open(path, "w") as f:
        json.dump(payload, f)


D1R_COLUMNS = [
    "diag_run_id", "stream", "seed", "smoke", "family_count", "ckpt_a",
    "n_inputs", "n_dev_inputs", "subset500", "n_ii_inputs", "n_draws",
    "n_classes", "n_claimed_inputs", "claim_fraction", "n_claims_total",
    "fixed_map_bitwise_equal", "fixed_map_max_abs_diff",
    "equality_intact_bitwise_equal_count", "equality_intact_max_abs_diff",
    "equality_intact_mean_abs_diff", "source", "scale",
    "perturbation_norm_mean", "perturbation_norm_std", "perturbation_norm_n",
    "variant", "brier", "brier_n_defined", "ap", "brier_ci_lo", "brier_ci_hi",
    "ap_ci_lo", "ap_ci_hi", "per_class_abs_logit_mean_of_means",
    "per_class_abs_logit_mean_of_stds", "n_seeds",
]

D0R_COLUMNS = [
    "diag_run_id", "stream", "variant", "mask", "stratum", "n_pairs",
    "n_classes", "n_defined", "seed", "n_seeds", "ckpt_a", "ckpt_b",
    "shape_permuted_pairs", "shape_permuted_frac",
    "a", "b", "c", "d", *D0.LOSS_KEYS[4:],
    *[f"{k}_ci_{e}" for k in D0.LOSS_KEYS for e in ("lo", "hi")],
    "location_c_diff", "location_c_diff_ci_lo", "location_c_diff_ci_hi",
    "restricted_check_max_diff_fp64", "restricted_check_max_diff_fp32",
]


def _d1r_rows(run_id, results, args):
    rows = []
    for stream, rep in results.items():
        base = {
            "diag_run_id": run_id, "stream": stream, "seed": args.seed,
            "smoke": args.smoke, "family_count": args.family_count or "all",
            "ckpt_a": rep.get("ckpt_a"),
            "n_inputs": rep["n_inputs"],
            "n_dev_inputs": rep.get("n_dev_inputs", rep["n_inputs"]),
            "subset500": rep.get("subset500", ""),
            "n_ii_inputs": rep["n_ii_inputs"],
            "n_draws": rep["n_draws"], "n_classes": rep["n_classes"],
            "n_claimed_inputs": rep["n_claimed_inputs"],
            "claim_fraction": rep["claim_fraction"],
            "n_claims_total": rep["n_claims_total"],
            "fixed_map_bitwise_equal": rep["fixed_map_invariance"]["bitwise_equal"],
            "fixed_map_max_abs_diff": rep["fixed_map_invariance"]["max_abs_diff"],
            "equality_intact_bitwise_equal_count":
                rep["equality_to_intact"]["n_bitwise_equal"],
            "equality_intact_max_abs_diff":
                rep["equality_to_intact"]["max_abs_diff"],
            "equality_intact_mean_abs_diff":
                rep["equality_to_intact"]["mean_abs_diff"],
            "n_seeds": 1,
        }
        for variant in ("intact", "restricted_before"):
            m = rep[variant]
            row = dict(base, source="common", scale="", perturbation_norm_mean="",
                       perturbation_norm_std="", perturbation_norm_n="",
                       variant=variant, brier=m["brier"],
                       brier_n_defined=m["brier_n_defined"], ap=m["ap"],
                       per_class_abs_logit_mean_of_means=float(np.mean(
                           m["per_class_abs_logit_mean"])),
                       per_class_abs_logit_mean_of_stds=float(np.mean(
                           m["per_class_abs_logit_std"])))
            rows.append(row)
        for src, sb in rep["sources"].items():
            for variant in ("restricted_after", "fork_only"):
                m = sb[variant]
                row = dict(base, source=src, scale=sb["scale"],
                           perturbation_norm_mean=sb["perturbation_norm_mean"],
                           perturbation_norm_std=sb["perturbation_norm_std"],
                           perturbation_norm_n=sb["perturbation_norm_n"],
                           variant=variant, brier=m["brier"],
                           brier_n_defined=m["brier_n_defined"], ap=m["ap"],
                           per_class_abs_logit_mean_of_means=float(np.mean(
                               m["per_class_abs_logit_mean"])),
                           per_class_abs_logit_mean_of_stds=float(np.mean(
                               m["per_class_abs_logit_std"])))
                rows.append(row)
    return rows


def _d0r_rows(run_id, results, args, seed_label=None):
    rows = []
    seed_val = args.seed if seed_label is None else seed_label
    n_seeds = 1 if seed_label is None else args.n_seeds
    for stream, rep in results.items():
        shape_counts = rep.get("shape_fallback_counts", {})
        for mask, block in rep["per_mask"].items():
            entries = [("all", block["overall"], block["overall_ci95"],
                        rep["n_pairs"],
                        block.get("n_defined", block["overall"].get("n_defined", "")))]
            for name, sb in block["strata"].items():
                entries.append((name, sb["metrics"], sb["ci95"],
                                sb["n_pairs"],
                                sb.get("n_defined", sb["metrics"].get("n_defined", ""))))
            for name, mets, ci, n_pairs, nd in entries:
                row = {"diag_run_id": run_id, "stream": stream, "variant": "A",
                       "mask": mask, "stratum": name, "n_pairs": n_pairs,
                       "n_classes": rep["num_classes"], "n_defined": nd,
                       "seed": seed_val, "n_seeds": n_seeds,
                       "ckpt_a": rep.get("ckpt_a", ""), "ckpt_b": ""}
                if mask == "shape":
                    sc = shape_counts.get(name,
                                          shape_counts.get("all" if name == "all" else name))
                    if name == "all":
                        tot = sum(v["n"] for v in shape_counts.values()) if shape_counts else 0
                        per = sum(v["permuted"] for v in shape_counts.values()) if shape_counts else 0
                        sc = {"n": tot, "permuted": per}
                    if sc is not None:
                        row["shape_permuted_pairs"] = sc["permuted"]
                        row["shape_permuted_frac"] = (sc["permuted"] / sc["n"]
                                                      if sc["n"] else "")
                for k in D0.LOSS_KEYS:
                    row[k] = mets.get(k, "")
                for k, v in ci.items():
                    row[f"{k}_ci_lo"] = "" if v is None else v[0]
                    row[f"{k}_ci_hi"] = "" if v is None else v[1]
                row["restricted_check_max_diff_fp64"] = rep.get(
                    "restricted_check_max_diff", "")
                row["restricted_check_max_diff_fp32"] = rep.get(
                    "restricted_check_max_diff_fp32", "")
                rows.append(row)
        loc = rep.get("location_rand_oc_minus_orc")
        if loc:
            entries = [("all", loc["overall"])]
            entries += [(name, b) for name, b in loc["strata"].items()]
            for name, lb in entries:
                if name == "all":
                    n_pairs_loc = rep["n_pairs"]
                else:
                    n_pairs_loc = rep["per_mask"]["orc"]["strata"][name]["n_pairs"]
                row = {"diag_run_id": run_id, "stream": stream, "variant": "A",
                       "mask": "rand_oc_minus_orc", "stratum": name,
                       "n_pairs": n_pairs_loc,
                       "n_classes": rep["num_classes"], "n_defined": "",
                       "seed": seed_val, "n_seeds": n_seeds,
                       "ckpt_a": rep.get("ckpt_a", ""), "ckpt_b": "",
                       "location_c_diff": lb["value"],
                       "location_c_diff_ci_lo": lb["ci95"][0],
                       "location_c_diff_ci_hi": lb["ci95"][1]}
                rows.append(row)
        if "variantB" in rep:
            vb = rep["variantB"]
            row = {"diag_run_id": run_id, "stream": stream, "variant": "B",
                   "mask": "none", "stratum": "all", "n_pairs": vb["n_pairs"],
                   "n_classes": rep["num_classes"], "n_defined": vb.get("n_defined", ""),
                   "seed": seed_val, "n_seeds": n_seeds,
                   "ckpt_a": "", "ckpt_b": rep.get("ckpt_b", ""),
                   "a": vb["a"], "d": vb["d"], "physical_loss": vb["physical_loss"]}
            rows.append(row)
    return rows


def _merge_csv(path, run_id, rows, columns, replace_mean=False):
    """Replace this run's rows in ``path`` (other runs are kept).

    ``replace_mean`` also drops earlier cross-seed ``seed="mean(...)"`` rows for
    the streams in ``rows`` so re-aggregation does not duplicate mean rows
    (same behaviour as E03's ``_merge_csv``).
    """
    streams = {r["stream"] for r in rows}
    old = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("diag_run_id") == run_id:
                    continue
                if replace_mean and r.get("seed", "").startswith("mean(") \
                        and r.get("stream") in streams:
                    continue
                old.append(r)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in old:
            w.writerow({k: r.get(k, "") for k in columns})
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in columns})


def _compact_metrics(which, results):
    """Small metrics payload for results.jsonl (<50 KB)."""
    out = {}
    if which == "d1r":
        for stream, rep in results.items():
            out[stream] = {
                "n_inputs": rep["n_inputs"],
                "n_dev_inputs": rep.get("n_dev_inputs", rep["n_inputs"]),
                "subset500": rep.get("subset500", False),
                "n_ii_inputs": rep["n_ii_inputs"],
                "n_draws": rep["n_draws"],
                "claim_fraction": rep["claim_fraction"],
                "n_claimed_inputs": rep["n_claimed_inputs"],
                "intact": {k: rep["intact"][k] for k in ("brier", "ap",
                                                          "brier_n_defined")},
                "restricted_before": {k: rep["restricted_before"][k]
                                      for k in ("brier", "ap", "brier_n_defined")},
                "fixed_map_invariance": rep["fixed_map_invariance"],
                "equality_to_intact": rep["equality_to_intact"],
                "fork_only_note": rep.get("fork_only_note", D1.D1R_FORK_ONLY_NOTE),
                "sources": {
                    src: {
                        "scale": sb["scale"],
                        "perturbation_norm_mean": sb["perturbation_norm_mean"],
                        "perturbation_norm_std": sb["perturbation_norm_std"],
                        "perturbation_norm_n": sb["perturbation_norm_n"],
                        "restricted_after": {k: sb["restricted_after"][k]
                                             for k in ("brier", "ap",
                                                       "brier_n_defined")},
                        "fork_only": {k: sb["fork_only"][k]
                                      for k in ("brier", "ap", "brier_n_defined")},
                    } for src, sb in rep["sources"].items()},
            }
    else:
        for stream, rep in results.items():
            out[stream] = {
                "n_pairs": rep["n_pairs"],
                "restricted_check_max_diff": rep.get("restricted_check_max_diff"),
                "per_mask_overall": {
                    mask: {"metrics": block["overall"],
                           "ci95": block["overall_ci95"],
                           "n_defined": block.get(
                               "n_defined", block["overall"].get("n_defined"))}
                    for mask, block in rep["per_mask"].items()},
                "location_overall": rep.get("location_rand_oc_minus_orc", {}).get("overall"),
                "shape_fallback_counts": rep.get("shape_fallback_counts"),
                "valid_support_summary": rep.get("valid_support_summary"),
                "variantB": rep.get("variantB"),
            }
    return out


def _append_results(args, status, metrics, duration, notes=""):
    record = {
        "run_id": args.run_id, "exp_id": EXP_ID,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "git_commit": _git_commit(), "status": status,
        "params": {
            "which": args.which, "smoke": args.smoke,
            "aggregate": getattr(args, "aggregate", False),
            "seed": getattr(args, "seed", 0),
            "seeds": getattr(args, "used_seeds", None),
            "subset500": bool(getattr(args, "subset500", False)),
            "device": args.device, "family_count": args.family_count,
            "n_draws": args.n_draws, "n_ii": args.n_ii,
            "ii_seed": args.ii_seed,
            "calib_inputs": args.calib_inputs, "chunk": args.chunk,
            "check_restricted": args.check_restricted,
            "n_boot": args.n_boot, "boot_seed": args.boot_seed,
            "ckpts": getattr(args, "ckpts_json", {}),
        },
        "metrics": metrics,
        "seeds": list(getattr(args, "used_seeds", [args.seed])),
        "hardware": (torch.cuda.get_device_name(0)
                     if args.device.startswith("cuda") and torch.cuda.is_available()
                     else "cpu"),
        "duration_sec": round(duration, 1),
        "notes": notes,
    }
    line = json.dumps(_jsonable(record), default=str)
    assert len(line) < 50_000, f"results.jsonl line too long: {len(line)} bytes"
    path = os.path.join(REPO_ROOT, "experiments", "results.jsonl")
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(line + "\n")
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _save_config(args, run_dir, ckpts):
    ckpts_used = {}
    for (stream, variant), path in ckpts.items():
        if path:
            ckpts_used[f"{stream}_{variant}"] = {
                "path": path, "sha256": _sha256(path)}
    ofit_hashes = {}
    for stream in ("audio", "vision"):
        path = E03._ofit_path(stream)
        if os.path.exists(path):
            ofit_hashes[stream] = {"path": path, "sha256": _sha256(path)}
    cfg = {
        "run_id": args.run_id, "exp_id": EXP_ID, "which": args.which,
        "aggregate": args.aggregate, "seed": args.seed, "smoke": args.smoke,
        "subset500": bool(getattr(args, "subset500", False)),
        "device": args.device, "family_count": args.family_count,
        "n_draws": args.n_draws, "n_ii": args.n_ii, "ii_seed": args.ii_seed,
        "calib_inputs": args.calib_inputs, "chunk": args.chunk,
        "batch": args.batch, "batch_pairs": args.batch_pairs,
        "n_boot": args.n_boot, "boot_seed": args.boot_seed,
        "check_restricted": args.check_restricted,
        "ckpts": ckpts_used, "ofit": ofit_hashes,
        "git_commit": _git_commit(),
        "started_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
    }
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    return cfg


def _load_seed_records(which, seeds):
    runs_dir = os.path.join(EXP_DIR, "runs")
    found = {}
    if not os.path.isdir(runs_dir):
        return found
    for name in sorted(os.listdir(runs_dir)):
        path = os.path.join(runs_dir, name, "records.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            payload = json.load(f)
        if payload.get("which") != which or payload.get("seed") not in seeds:
            continue
        if payload.get("smoke"):
            continue
        for stream, recs in payload["records"].items():
            if recs:
                found[(stream, payload["seed"])] = (name, recs)
    return found


def run_d0r_aggregate(args):
    seed_list = [int(s) for s in args.seeds.split(",") if s.strip()]
    found = _load_seed_records("d0r", seed_list)
    if not found:
        raise SystemExit(f"no d0r records.json found for seeds {seed_list}")
    streams = sorted({s for s, _ in found})
    results = {}
    for stream in streams:
        seed_ids = sorted(s for st, s in found if st == stream)
        per_seed = [found[(stream, s)][1] for s in seed_ids]
        rep = D0.aggregate_seeds(per_seed, n_boot=args.n_boot,
                                 boot_seed=args.boot_seed,
                                 masks=D0.D0R_MASK_TYPES)
        rep["stream"] = stream
        rep["num_classes"] = len(per_seed[0][0]["labels"])
        rep["ckpt_a"] = ""
        rep["ckpt_b"] = ""
        rep["seed_ids"] = seed_ids
        rep["source_runs"] = [found[(stream, s)][0] for s in seed_ids]
        # shape fallback counts summed across seeds
        counts = {}
        for s in seed_ids:
            for r in found[(stream, s)][1]:
                st = r["stratum"]
                c = counts.setdefault(st, {"n": 0, "permuted": 0, "translated": 0})
                c["n"] += 1
                if r.get("shape_fallback"):
                    c["permuted"] += 1
                else:
                    c["translated"] += 1
        rep["shape_fallback_counts"] = counts
        results[stream] = rep
    args.n_seeds = len({seed for (_, seed) in found})
    rows = _d0r_rows(args.run_id, results, args,
                     seed_label="mean(" + ",".join(map(str, seed_list)) + ")")
    _merge_csv(os.path.join(EXP_DIR, "d0r_table.csv"), args.run_id, rows,
               D0R_COLUMNS, replace_mean=True)
    return results


def _d1r_aggregate_rows(run_id, results, args, seed_label):
    rows = []
    for stream, rep in results.items():
        eq = rep.get("equality_to_intact", {})
        base = {
            "diag_run_id": run_id, "stream": stream, "seed": seed_label,
            "smoke": False, "family_count": "",
            "ckpt_a": rep.get("ckpt_a", ""),
            "n_inputs": rep["n_inputs"],
            "n_dev_inputs": rep.get("n_dev_inputs", ""),
            "subset500": rep.get("subset500", ""),
            "n_ii_inputs": rep.get("n_ii_inputs", rep["n_inputs"]),
            "n_draws": rep.get("n_draws", ""),
            "n_classes": rep["n_classes"],
            "n_claimed_inputs": rep.get("n_claimed_inputs", ""),
            "claim_fraction": rep.get("claim_fraction", ""),
            "n_claims_total": rep.get("n_claims_total", ""),
            "fixed_map_bitwise_equal":
                rep.get("fixed_map_invariance", {}).get("bitwise_equal", ""),
            "fixed_map_max_abs_diff": "",
            "equality_intact_bitwise_equal_count": eq.get("n_bitwise_equal", ""),
            "equality_intact_max_abs_diff": eq.get("max_abs_diff", ""),
            "equality_intact_mean_abs_diff": eq.get("mean_abs_diff", ""),
            "n_seeds": rep.get("n_seeds", len(rep.get("seed_ids", []))),
        }
        for variant in ("intact", "restricted_before"):
            m = rep[variant]["metrics"]
            ci = rep[variant]["ci95"]
            rows.append(dict(
                base, source="common", scale="", perturbation_norm_mean="",
                perturbation_norm_std="", perturbation_norm_n="",
                variant=variant, brier=m["brier"], brier_n_defined="",
                ap=m["ap"],
                brier_ci_lo=ci["brier"][0], brier_ci_hi=ci["brier"][1],
                ap_ci_lo=ci["ap"][0], ap_ci_hi=ci["ap"][1],
                per_class_abs_logit_mean_of_means="",
                per_class_abs_logit_mean_of_stds=""))
        for src, sb in rep["sources"].items():
            sm = sb["metrics"]
            sci = sb["ci95"]
            for variant in ("restricted_after", "fork_only"):
                rows.append(dict(
                    base, source=src, scale=sb.get("scale", ""),
                    perturbation_norm_mean=sm.get("perturbation_norm_mean", ""),
                    perturbation_norm_std=sb.get("perturbation_norm_std", ""),
                    perturbation_norm_n=sb.get("perturbation_norm_n", ""),
                    variant=variant,
                    brier=sm[f"{variant}_brier"],
                    brier_n_defined="", ap=sm[f"{variant}_ap"],
                    brier_ci_lo=sci[f"{variant}_brier"][0],
                    brier_ci_hi=sci[f"{variant}_brier"][1],
                    ap_ci_lo=sci[f"{variant}_ap"][0],
                    ap_ci_hi=sci[f"{variant}_ap"][1],
                    per_class_abs_logit_mean_of_means="",
                    per_class_abs_logit_mean_of_stds=""))
    return rows


def _compact_d1r_aggregate(results):
    out = {}
    for stream, rep in results.items():
        out[stream] = {
            "n_seeds": rep["n_seeds"], "seeds": rep["seeds"],
            "n_inputs": rep["n_inputs"],
            "n_dev_inputs": rep.get("n_dev_inputs", ""),
            "subset500": rep.get("subset500", ""),
            "n_ii_inputs": rep.get("n_ii_inputs", rep["n_inputs"]),
            "n_draws_by_source": rep.get("n_draws_by_source"),
            "n_classes": rep["n_classes"],
            "claim_fraction": rep.get("claim_fraction"),
            "claim_fraction_ci95": rep.get("claim_fraction_ci95"),
            "fixed_map_invariance": rep.get("fixed_map_invariance"),
            "equality_to_intact": rep.get("equality_to_intact"),
            "fork_only_note": rep.get("fork_only_note"),
            "metrics": rep["metrics"], "ci95": rep["ci95"],
            "sources": {
                src: {"scale": sb.get("scale"),
                      "n_draws": sb.get("n_draws"),
                      "metrics": sb.get("metrics"),
                      "ci95": sb.get("ci95")}
                for src, sb in rep["sources"].items()},
        }
    return out


def _record_meta(run_name):
    path = os.path.join(EXP_DIR, "runs", run_name, "records.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f).get("meta", {}) or {}


def run_d1r_aggregate(args):
    seed_list = [int(s) for s in args.seeds.split(",") if s.strip()]
    found = _load_seed_records("d1r", seed_list)
    if not found:
        raise SystemExit(f"no d1r records.json found for seeds {seed_list} "
                         "(run diag_r.py --which d1r --seed S for each seed first)")
    streams = sorted({s for s, _ in found})
    results = {}
    for stream in streams:
        seed_ids = sorted(s for st, s in found if st == stream)
        per_seed = [found[(stream, s)][1] for s in seed_ids]
        rep = D1.aggregate_d1r_seeds(per_seed, n_boot=args.n_boot,
                                     boot_seed=args.boot_seed)
        rep["stream"] = stream
        rep["ckpt_a"] = ""
        rep["seed_ids"] = seed_ids
        rep["source_runs"] = [found[(stream, s)][0] for s in seed_ids]
        metas = [_record_meta(found[(stream, s)][0]).get(stream, {})
                 for s in seed_ids]
        if metas and metas[0].get("n_dev_inputs") is not None:
            rep["n_dev_inputs"] = metas[0]["n_dev_inputs"]
        if metas and metas[0].get("subset500") is not None:
            rep["subset500"] = metas[0]["subset500"]
        results[stream] = rep
    args.used_seeds = sorted({seed for (_, seed) in found})
    args.n_seeds = len(args.used_seeds)
    rows = _d1r_aggregate_rows(args.run_id, results, args,
                               "mean(" + ",".join(map(str, args.used_seeds)) + ")")
    _merge_csv(os.path.join(EXP_DIR, "d1r_table.csv"), args.run_id, rows,
               D1R_COLUMNS, replace_mean=True)
    return results


def main():
    args = parse_args()
    args.ckpts = {} if args.aggregate else _resolve_ckpts(args)
    args.ckpts_json = {f"{s}_{v}": p for (s, v), p in args.ckpts.items() if p}
    tag = ("aggregate_" if args.aggregate else "") + args.which + \
        ("_smoke" if args.smoke else "")
    args.run_id = f"{EXP_ID}_{_dt.datetime.now():%Y%m%d-%H%M}_{tag}"
    run_dir = os.path.join(EXP_DIR, "runs", args.run_id)
    os.makedirs(run_dir, exist_ok=True)
    _save_config(args, run_dir, args.ckpts)
    log_fh = open(os.path.join(run_dir, "log.txt"), "w")
    out, err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _Tee(out, log_fh), _Tee(err, log_fh)

    status, metrics = "ok", {}
    t0 = time.time()
    try:
        if args.aggregate:
            if args.which == "d0r":
                results = run_d0r_aggregate(args)
                metrics = _compact_metrics("d0r", results)
            elif args.which == "d1r":
                results = run_d1r_aggregate(args)
                metrics = _compact_d1r_aggregate(results)
            else:
                raise SystemExit("--aggregate is implemented for d0r/d1r only")
        else:
            streams = td.read_streams(EXP_ROOT)
            if args.which == "d1r":
                results, records = run_d1r(args, streams, args.ckpts)
                meta = {st: {"n_dev_inputs": rep.get("n_dev_inputs"),
                             "subset500": rep.get("subset500")}
                        for st, rep in results.items()}
                _save_records(args, records, kind="d1r", meta=meta)
                rows = _d1r_rows(args.run_id, results, args)
                _merge_csv(os.path.join(EXP_DIR, "d1r_table.csv"),
                           args.run_id, rows, D1R_COLUMNS)
                metrics = _compact_metrics("d1r", results)
            else:
                results, records = run_d0r(args, streams, args.ckpts)
                _save_records(args, records, kind="d0r")
                rows = _d0r_rows(args.run_id, results, args)
                _merge_csv(os.path.join(EXP_DIR, "d0r_table.csv"),
                           args.run_id, rows, D0R_COLUMNS)
                metrics = _compact_metrics("d0r", results)
        duration = time.time() - t0
        with open(os.path.join(run_dir, "metrics.json"), "w") as f:
            json.dump(_jsonable(results), f, indent=2, default=str)
        _append_results(args, status, metrics, duration)
        print(f"[done {duration:.1f}s] run_id={args.run_id}")
    except Exception as e:  # noqa: BLE001
        duration = time.time() - t0
        print(f"\nDIAG_R FAILED: {type(e).__name__}: {e}")
        try:
            _append_results(args, "failed", {}, duration,
                            notes=f"failed: {type(e).__name__}: {e}")
        except Exception:
            pass
        raise
    finally:
        sys.stdout, sys.stderr = out, err
        log_fh.close()


if __name__ == "__main__":
    main()
