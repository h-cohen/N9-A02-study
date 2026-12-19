#!/usr/bin/env python3
"""G2_headroom analysis: per-arm tables, paired S1-source bootstrap, figures, ledger.

CPU only, deterministic, seed 0. No training code is imported or changed.
Reads only:
  - /data/hadar/n9-cow/results/G2/<run_id>_dev_scores.npz (19 valid runs)
  - experiments/G2_headroom/runs/<run_id>/metrics.json
  - experiments/G2_headroom/eval_<run_id>.json
  - experiments/results.jsonl
  - experiments/G1b_optimization/results/*.json
  - experiments/E02b_packed/results/g1_20261217-1530/bench_g1.json
  - experiments/G3_prep/exposure_prefix_*.json
  - experiments/E01_compositions/streams.json (class names only)

Dependence unit: each G2 phase-2 dev item is one original COCO image / FSD50K
clip (item_ids are unique within each stream). S1's dependence structure found
giant source components only for the E01 composite diagnostic families, where
old/new/background source IDs were reused across families. G2 dev items have
no cross-item source reuse (each image/clip is its own source), so the S1
multiway source-level bootstrap with one source per observation reduces to a
source-aware example-level Bayesian bootstrap (independent Exp(1) weight per
image/clip); paired comparisons use the identical weight draws for both arms.
AP is recomputed inside every replicate from the weighted observations.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cow.stats import (
    iter_pigeonhole_weights,
    prepare_ap,
    source_codes_from_lists,
)
from cow.train.metrics import average_precision, macro_map

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "experiments" / "G2_headroom"
RUNS_DIR = EXP_DIR / "runs"
NPZ_DIR = Path("/data/hadar/n9-cow/results/G2")
RESULTS_JSONL = ROOT / "experiments" / "results.jsonl"
G1B_DIR = ROOT / "experiments" / "G1b_optimization" / "results"
G1_BENCH = ROOT / "experiments" / "E02b_packed" / "results" / "g1_20261217-1530" / "bench_g1.json"
G3_DIR = ROOT / "experiments" / "G3_prep"
STREAMS_JSON = ROOT / "experiments" / "E01_compositions" / "streams.json"
FIG_DIR = EXP_DIR / "figures"

SEED = 0
N_BOOT = 2000
BOOT_CHUNK = 16

# 19 valid Stage B runs. The duplicate 0924 vision B6 fixed-F16 run is excluded.
VALID_RUNS = {
    "vision": [
        ("B0", "B0", "frozen pooled head", "G2_headroom_20261219-0752_stageB_q1_01b_visionB0_cpu_s0"),
        ("B1", "B1", "register only", "G2_headroom_20261219-0821_stageB_q1_02_visionB1_s0"),
        ("B2", "B2", "register + LoRA, zero forks", "G2_headroom_20261219-0845_stageB_q1_03_visionB2_s0"),
        ("B3", "B3", "protected memory tokens (m=16)", "G2_headroom_20261219-0936_stageB_q1_05_visionB3_s0"),
        ("B4", "B4", "appended patches (fixed F=16)", "G2_headroom_20261219-1152_stageB_q2_04_visionB4_fixedF16_s0"),
        ("B6_F16", "B6", "CoW-F fixed F=16 (random allocation)", "G2_headroom_20261219-1014_stageB_q2_02b_visionB6_fixedF16_s0"),
        ("B6_F8", "B6", "CoW-F fixed F=8 (random allocation)", "G2_headroom_20261219-1104_stageB_q2_03_visionB6_fixedF8_s0"),
        ("B6_sched", "B6", "CoW-F random schedule (eval F=16)", "G2_headroom_20261219-0839_stageB_q2_01b_visionB6_sched_s0"),
        ("B7", "B7", "CoW-F learned allocation (eval F=16)", "G2_headroom_20261219-1255_stageB_r2_g0_01_visionB7_s0"),
        ("B8", "B8", "full private adaptation (single pass)", "G2_headroom_20261219-0911_stageB_q1_04_visionB8_s0"),
    ],
    "audio": [
        ("B0", "B0", "frozen pooled head", "G2_headroom_20261219-1014_stageB_q1_06b_audioB0_cpu_s0"),
        ("B1", "B1", "register only", "G2_headroom_20261219-1014_stageB_q1_07_audioB1_s0"),
        ("B2", "B2", "register + LoRA, zero forks", "G2_headroom_20261219-1049_stageB_q1_08_audioB2_s0"),
        ("B3", "B3", "protected memory tokens (m=16)", "G2_headroom_20261219-1142_stageB_q1_10_audioB3_s0"),
        ("B4", "B4", "appended patches (fixed F=16)", "G2_headroom_20261219-1443_stageB_r2_g0_03_audioB4_s0"),
        ("B6_F16", "B6", "CoW-F fixed F=16 (random allocation)", "G2_headroom_20261219-1333_stageB_r2_g4_02_audioB6_fixedF16_s0"),
        ("B6_sched", "B6", "CoW-F random schedule (eval F=16)", "G2_headroom_20261219-1255_stageB_r2_g4_01_audioB6_sched_s0"),
        ("B7", "B7", "CoW-F learned allocation (eval F=16)", "G2_headroom_20261219-1404_stageB_r2_g0_02_audioB7_s0"),
        ("B8", "B8", "full private adaptation (single pass)", "G2_headroom_20261219-1121_stageB_q1_09_audioB8_s0"),
    ],
}

INVALID_DUPLICATE = "G2_headroom_20261219-0924_stageB_q2_02_visionB6_fixedF16_s0"

# Post-hoc matched-epoch comparison: B7_last vs B6 fixed-F16 last.pt.
LAST_COMPARISON = {
    "vision": ("B7", "B6_F16"),
    "audio": ("B7", "B6_F16"),
}

DISPLAY = {
    "B0": "B0", "B1": "B1", "B2": "B2", "B3": "B3", "B4": "B4",
    "B6_F16": "B6 F16", "B6_F8": "B6 F8", "B6_sched": "B6 sched",
    "B7": "B7", "B8": "B8",
    "B7_last": "B7 (last)", "B6_F16_last": "B6 F16 (last)",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def is_gpu_record(row: dict) -> bool:
    hw = str(row.get("hardware", "")).lower()
    return ("cuda" in hw) or ("nvidia" in hw) or ("rtx" in hw)


def weighted_macro_ap_chunked(pre, W: np.ndarray, chunk: int = BOOT_CHUNK) -> np.ndarray:
    """S1 weighted_macro_ap_from_pre formula, in chunks to bound memory.

    Identical mathematics to cow.stats.bootstrap.weighted_macro_ap_from_pre
    (verified numerically to ~4e-16), but chunking keeps the cumsum arrays in
    cache and makes 2,000 source-bootstrap replicates tractable on CPU.
    """
    nb = W.shape[0]
    out = np.zeros(nb, dtype=np.float64)
    for start in range(0, nb, chunk):
        end = min(nb, start + chunk)
        Wc = W[start:end]
        ap_sum = np.zeros(end - start, dtype=np.float64)
        n_defined = np.zeros(end - start, dtype=np.float64)
        for order, y_pos in pre:
            if not bool(np.any(y_pos)):
                continue
            w = np.take(Wc, order, axis=1)
            y = y_pos[None, :].astype(np.float64)
            w_pos = w * y
            tot = np.cumsum(w, axis=1)
            tp = np.cumsum(w_pos, axis=1)
            pos_w = tp[:, -1]
            neg_w = tot[:, -1] - pos_w
            defined = (pos_w > 0) & (neg_w > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                prec = np.where(tot > 0, tp / np.where(tot > 0, tot, 1.0), 0.0)
                ap = np.where(
                    pos_w > 0,
                    (w_pos * prec).sum(axis=1) / np.where(pos_w > 0, pos_w, 1.0),
                    0.0,
                )
            ap_sum += np.where(defined, ap, 0.0)
            n_defined += defined.astype(np.float64)
        out[start:end] = np.where(
            n_defined > 0, ap_sum / np.maximum(n_defined, 1), np.nan
        )
    return out


def percentile_ci(values: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def load_g1b_tables():
    main = json.load(open(G1B_DIR / "G1b_optimization_20261219-0533_bench_g1b_main_latency.json"))["summary"]
    add = json.load(open(G1B_DIR / "G1b_optimization_20261219-0902_frozengraph_latency.json"))["summary"]
    psweep = json.load(open(G1B_DIR / "G1b_optimization_20261219-0815_p_sweep_latency.json"))["summary"]
    profile = json.load(open(G1B_DIR / "G1b_optimization_20261219-0509_profile_profile_summary.json"))["summary"]
    main_idx = {(v["modality"], int(v["F"]), v["mask"], v["arm"]): v for v in main.values()}
    add_idx = {(v["modality"], int(v["F"]), v["mask"], v["arm"]): v for v in add.values()}
    p_idx = {(v["modality"], int(v["P"]), int(v["F"]), v["mask"], v["arm"]): v for v in psweep.values()}
    return main_idx, add_idx, p_idx, profile


def g1b_attribution(stream: str, variant: str, main_idx, add_idx):
    """Return (eager_ratio, graph_frozen_ratio, note) for CoW arms; None otherwise."""
    if variant == "B2":
        a = add_idx.get((stream, 0, "f0", "opt_reg_graph"))
        m = main_idx.get((stream, 0, "f0", "opt_reg_graph"))
        if a:
            return (
                float(a["p95_ratio_vs_frozen"]),
                float(a["p95_ratio_vs_frozen_graph"]),
                f"G1b addendum F=0 opt_reg_graph (both references; addendum eager ratio "
                f"{a['p95_ratio_vs_frozen']:.2f}, graph-captured frozen ratio "
                f"{a['p95_ratio_vs_frozen_graph']:.2f}; main-campaign F=0 opt_reg_graph "
                f"eager ratio {m['p95_ratio_vs_frozen']:.2f} in a separate run); mechanism "
                "proxy (G1b fixture/policy stand-in, not a G2 checkpoint deployment timing)",
            )
    if variant in ("B6_F16", "B6_sched"):
        a = add_idx.get((stream, 16, "random", "opt_packed_graph"))
        m = main_idx.get((stream, 16, "random", "opt_packed_graph"))
        if a:
            return (
                float(a["p95_ratio_vs_frozen"]),
                float(a["p95_ratio_vs_frozen_graph"]),
                f"G1b addendum F=16 random opt_packed_graph (both references; eager "
                f"{a['p95_ratio_vs_frozen']:.2f}, graph-captured frozen "
                f"{a['p95_ratio_vs_frozen_graph']:.2f}; main-campaign F=16 random "
                f"opt_packed_graph eager ratio {m['p95_ratio_vs_frozen']:.2f} in a "
                "separate run); mechanism proxy, not a G2 checkpoint deployment timing",
            )
    if variant == "B6_F8":
        m = main_idx.get((stream, 8, "random", "opt_packed_graph"))
        if m:
            return (
                float(m["p95_ratio_vs_frozen"]),
                None,
                "G1b main-campaign F=8 random opt_packed_graph vs eager frozen "
                f"({m['p95_ratio_vs_frozen']:.2f}); addendum graph-captured frozen "
                "reference was only measured at F=0/F=16, so no graph-frozen ratio at F=8; "
                "mechanism proxy, not a G2 checkpoint deployment timing",
            )
    if variant == "B7":
        a = add_idx.get((stream, 16, "random", "opt_packed_graph"))
        if a:
            return (
                float(a["p95_ratio_vs_frozen"]),
                float(a["p95_ratio_vs_frozen_graph"]),
                "PROXY ONLY: G1b addendum F=16 random opt_packed_graph (eager "
                f"{a['p95_ratio_vs_frozen']:.2f}, graph-captured frozen "
                f"{a['p95_ratio_vs_frozen_graph']:.2f}); G1b has no learned allocation "
                "policy/masks and does not measure G2 B7; do not treat as B7 deployment latency",
            )
    if variant in ("B3", "B4", "B8"):
        return (
            None,
            None,
            "no packed/optimised implementation for this arm; not measured in G1b; "
            "NO deployment latency claim",
        )
    return (
        None,
        None,
        "non-CoW baseline; G1b optimised CoW paths not applied to a trained G2 "
        "checkpoint; functional forward only, no deployment latency claim",
    )


def load_streams_class_names():
    streams = json.load(open(STREAMS_JSON))
    out = {}
    for stream in ("vision", "audio"):
        names = [c["name"] for c in streams[stream]["classes"] if c.get("role") == "inc1"]
        out[stream] = names
    return out


def build_arm_rows():
    records = [json.loads(line) for line in open(RESULTS_JSONL)]
    by_run = {r["run_id"]: r for r in records}
    main_idx, add_idx, p_idx, profile = load_g1b_tables()
    class_names = load_streams_class_names()
    rows = {"vision": {}, "audio": {}}
    validation = {"npz_sha256": {}, "n_items": {}, "unique_item_ids": {}}

    for stream, variants in VALID_RUNS.items():
        rows[stream] = {}
        for variant, arm, desc, rid in variants:
            run_dir = RUNS_DIR / rid
            metrics = json.load(open(run_dir / "metrics.json"))
            ev = json.load(open(EXP_DIR / f"eval_{rid}.json"))
            npz_path = NPZ_DIR / f"{rid}_dev_scores.npz"
            sha = sha256_file(npz_path)
            assert sha == ev["dev_scores_sha256"], f"sha mismatch {rid}"
            validation["npz_sha256"][rid] = sha
            z = np.load(npz_path, allow_pickle=True)
            scores = z["scores"].astype(np.float64)
            labels = z["labels"].astype(np.float64)
            item_ids = z["item_ids"]
            assert scores.shape == labels.shape
            assert len(item_ids) == labels.shape[0]
            validation["n_items"][rid] = int(labels.shape[0])
            validation["unique_item_ids"][rid] = int(len(np.unique(item_ids)))
            if stream not in ("vision", "audio"):
                raise RuntimeError("bad stream")
            validation.setdefault("labels_hash", {})[stream] = hashlib.sha256(
                labels.astype(np.float32).tobytes()
            ).hexdigest()
            validation.setdefault("item_ids_hash", {})[stream] = hashlib.sha256(
                np.asarray(item_ids).astype(str).tobytes()
            ).hexdigest()

            # Historical metrics: stageB_runs.md provenance rule.
            ev_hist = ev.get("history_metrics") or {}
            if ev_hist:
                hist = ev_hist
                hist_source = "eval JSON history_metrics (fixed rng(0) 500 subset, fp32)"
                hist_info = ev.get("history_info", {})
            else:
                hist = {k: v for k, v in metrics.items() if k.startswith("hist_")}
                hist_source = "metrics.json hist_* (first 500 dev inputs)"
                hist_info = {
                    "history_n_inputs": metrics.get("history_n_inputs"),
                    "history_subset": metrics.get("history_subset"),
                }
            hist_flag = ""
            if (not ev_hist) and float(hist.get("hist_logit_drift_max_abs", 0.0)) > 0.1:
                hist_flag = (
                    "recorded pre-fix (before commit 6ef0006 mixed bf16/fp32 history path "
                    "bug); drift/equality not a read-rule result"
                )

            rec = by_run.get(rid)
            if rec is None:
                raise RuntimeError(f"missing results.jsonl record {rid}")
            gpu = is_gpu_record(rec)
            dur_s = float(rec.get("duration_sec") or 0.0)
            training_gpu_h = dur_s / 3600.0 if gpu else 0.0
            policy_target_gpu_h = (
                float(metrics["policy_target_wall_s"]) / 3600.0
                if arm == "B7" and "policy_target_wall_s" in metrics
                else 0.0
            )
            eager_ratio, graph_ratio, g1b_note = g1b_attribution(
                stream, variant, main_idx, add_idx
            )
            per_class = []
            for c in range(labels.shape[1]):
                ap = average_precision(labels[:, c], scores[:, c])
                per_class.append(float(ap))
            rows[stream][variant] = {
                "stream": stream,
                "variant": variant,
                "arm": arm,
                "description": desc,
                "run_id": rid,
                "git_commit": rec.get("git_commit"),
                "status": rec.get("status"),
                "new_macro_map": float(macro_map(scores, labels)),
                "new_per_class_ap": per_class,
                "new_bce": float(metrics["new_bce"]),
                "new_brier_class_balanced": float(metrics["new_brier_class_balanced"]),
                "new_brier": float(metrics["new_brier"]),
                "hist_macro_map_deployed": float(hist["hist_macro_map_deployed"]),
                "hist_macro_map_intact": float(hist["hist_macro_map_intact"]),
                "hist_logit_drift_mean_abs": float(hist["hist_logit_drift_mean_abs"]),
                "hist_logit_drift_max_abs": float(hist["hist_logit_drift_max_abs"]),
                "hist_pred_agreement": float(hist["hist_pred_agreement"]),
                "hist_pred_topk_agreement": float(hist.get("hist_pred_topk_agreement", float("nan"))),
                "hist_equality_rate_noisefloor": float(hist["hist_equality_rate_noisefloor"]),
                "hist_equality_rate_noisefloor_tol": float(hist.get("hist_equality_rate_noisefloor_tol", 1e-3)),
                "hist_equality_rate_bitwise": float(hist.get("hist_equality_rate_bitwise", float("nan"))),
                "hist_n_inputs": int(hist["hist_n_inputs"]),
                "history_subset": hist_info.get("history_subset"),
                "history_source": hist_source,
                "history_flag": hist_flag,
                "realised_fork_count_mean": float(ev["realised_fork_count_mean"]),
                "realised_fork_count_max": int(ev["realised_fork_count_max"]),
                "additional_live_states_per_layer": float(ev["additional_live_states_per_layer"]),
                "total_states_per_layer": float(ev["total_states_per_layer"]),
                "trainable_params": int(metrics["trainable_params"]),
                "trainable_params_without_policy": int(metrics["trainable_params_without_policy"]),
                "policy_params": int(metrics.get("policy_params", 0)),
                "trainable_params_by_group": metrics.get("trainable_params_by_group", {}),
                "total_deployment_params": int(metrics["total_deployment_params"]),
                "total_deployment_param_bytes_fp32": int(metrics["total_deployment_param_bytes_fp32"]),
                "peak_memory_bytes": int(metrics["peak_memory_bytes"]),
                "peak_memory_note": (
                    "metrics.json peak_memory_bytes=0 because B0 ran on CPU fallback; not measured on GPU"
                    if int(metrics["peak_memory_bytes"]) == 0
                    else ""
                ),
                "flops_forward_per_input": float(metrics["flops_forward_per_input"]),
                "flops_convention": metrics["flops_convention"],
                "functional_forward_batch1_p50_ms": float(metrics["functional_forward_batch1_p50_ms_arm"]),
                "functional_forward_batch1_p95_ms": float(metrics["functional_forward_batch1_p95_ms_arm"]),
                "functional_forward_p95_frozen_ref_ms": float(metrics["functional_forward_batch1_p95_ms_frozen_ref"]),
                "functional_forward_p95_ratio_vs_frozen": float(metrics["functional_forward_batch1_p95_ratio_vs_frozen"]),
                "functional_batch32_throughput_img_s": float(metrics["functional_forward_batch32_throughput_arm_img_s"]),
                "selection_F": int(ev.get("selection_F", z["selection_F"])),
                "training_gpu_h": training_gpu_h,
                "training_wall_s": dur_s,
                "hardware": rec.get("hardware"),
                "policy_target_gpu_h": policy_target_gpu_h,
                "policy_target_wall_s": float(metrics.get("policy_target_wall_s", 0.0)),
                "exact_proxy_corr": metrics.get("exact_proxy_corr"),
                "g1b_opt_ratio_eager_frozen": eager_ratio,
                "g1b_opt_ratio_graph_frozen": graph_ratio,
                "g1b_note": g1b_note,
                "class_names": class_names[stream],
            }
    # Cross-arm alignment per stream.
    for stream in ("vision", "audio"):
        variants = VALID_RUNS[stream]
        ref_rid = variants[0][3]
        zr = np.load(NPZ_DIR / f"{ref_rid}_dev_scores.npz", allow_pickle=True)
        lab0 = zr["labels"]
        ids0 = zr["item_ids"]
        for _, _, _, rid in variants:
            z = np.load(NPZ_DIR / f"{rid}_dev_scores.npz", allow_pickle=True)
            assert np.array_equal(z["labels"], lab0), f"labels differ {rid}"
            assert np.array_equal(z["item_ids"], ids0), f"item_ids differ {rid}"
        assert len(np.unique(ids0)) == len(ids0), "duplicate dev source IDs"
    return rows, validation, records


def build_bootstrap(rows):
    results = {
        "dependence": {}, "variants": {}, "comparisons": {},
        "extra_comparisons": {}, "post_hoc_comparisons": {},
        "last_variants": {},
    }
    for stream in ("vision", "audio"):
        ids0 = None
        scores = {}
        labels = None
        run_id_by_variant = {}
        for variant, arm, desc, rid in VALID_RUNS[stream]:
            run_id_by_variant[variant] = rid
            z = np.load(NPZ_DIR / f"{rid}_dev_scores.npz", allow_pickle=True)
            if ids0 is None:
                ids0 = z["item_ids"]
                labels = z["labels"].astype(np.float64)
            scores[variant] = z["scores"].astype(np.float64)
        # Post-hoc matched-epoch last.pt scores (B7 and B6 fixed-F16).
        last_scores = {}
        last_bce = {}
        for variant in LAST_COMPARISON[stream]:
            rid = run_id_by_variant[variant]
            npz_path = NPZ_DIR / f"{rid}_dev_scores_last.npz"
            ev_path = EXP_DIR / f"eval_{rid}_last.json"
            assert npz_path.exists(), f"missing last-epoch npz {npz_path}"
            assert ev_path.exists(), f"missing last-epoch eval json {ev_path}"
            ev_last = json.load(open(ev_path))
            assert ev_last.get("checkpoint_kind") == "last", ev_path
            assert sha256_file(npz_path) == ev_last["dev_scores_sha256"], f"sha mismatch {rid} last"
            z = np.load(npz_path, allow_pickle=True)
            assert np.array_equal(np.asarray(z["item_ids"]).astype(str),
                                  np.asarray(ids0).astype(str)), f"item_ids mismatch {rid} last"
            assert np.array_equal(z["labels"].astype(np.float64), labels), f"labels mismatch {rid} last"
            key = f"{variant}_last"
            last_scores[key] = z["scores"].astype(np.float64)
            sel_f = str(int(ev_last["selection_F"]))
            last_bce[key] = float(ev_last["final_eval_by_F"][sel_f]["new_bce"])
        n = len(ids0)
        n_unique = len(np.unique(ids0))
        unit = "COCO dev image_id" if stream == "vision" else "FSD50K dev clip filename"
        source_lists = [[f"{stream}:{x}"] for x in np.asarray(ids0).astype(str).tolist()]
        codes, n_levels = source_codes_from_lists(source_lists)
        # Even if duplicates ever appeared, source_codes shares the same factor
        # weight across observations with the same source ID (S1 multiway form).
        rng = np.random.default_rng(SEED)
        W = np.concatenate(
            [wc for _, wc in iter_pigeonhole_weights(codes, n_levels, N_BOOT, rng, chunk=128)],
            axis=0,
        )
        assert W.shape == (N_BOOT, n)
        pre = {v: prepare_ap(scores[v], labels) for v in scores}
        ap_rep = {v: weighted_macro_ap_chunked(pre[v], W) for v in scores}
        pre_last = {v: prepare_ap(last_scores[v], labels) for v in last_scores}
        ap_rep_last = {v: weighted_macro_ap_chunked(pre_last[v], W) for v in last_scores}
        results["dependence"][stream] = {
            "unit": unit,
            "n_observations": int(n),
            "n_unique_sources": int(n_unique),
            "n_source_levels": int(n_levels),
            "sources_per_observation": 1,
            "method": (
                "S1 multiway/pigeonhole source-level Bayesian bootstrap "
                "(cow.stats.iter_pigeonhole_weights, Exp(1) factor weights) with one "
                "source per dev image/clip; paired arms share identical weight draws; "
                "AP recomputed inside each replicate (2000 replicates, seed 0)"
            ),
        }
        for variant in scores:
            point = rows[stream][variant]["new_macro_map"]
            ci_lo, ci_hi = percentile_ci(ap_rep[variant])
            rows[stream][variant]["new_macro_map_ci_lo"] = ci_lo
            rows[stream][variant]["new_macro_map_ci_hi"] = ci_hi
            results["variants"].setdefault(stream, {})[variant] = {
                "point": point,
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "rep_mean": float(np.mean(ap_rep[variant])),
                "rep_std": float(np.std(ap_rep[variant], ddof=1)),
            }
        for key in last_scores:
            point = float(macro_map(last_scores[key], labels))
            ci_lo, ci_hi = percentile_ci(ap_rep_last[key])
            results["last_variants"].setdefault(stream, {})[key] = {
                "point": point,
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "new_bce": last_bce[key],
                "rep_mean": float(np.mean(ap_rep_last[key])),
                "rep_std": float(np.std(ap_rep_last[key], ddof=1)),
                "epoch": "last",
            }

        def add_comp(table, a, b, label):
            if a not in scores or b not in scores:
                return
            point = (rows[stream][a]["new_macro_map"] - rows[stream][b]["new_macro_map"]) * 100.0
            diffs = (ap_rep[a] - ap_rep[b]) * 100.0
            lo, hi = percentile_ci(diffs)
            table.setdefault(stream, []).append(
                {
                    "a": a, "b": b, "label": label,
                    "diff_pp": float(point), "ci_lo_pp": float(lo), "ci_hi_pp": float(hi),
                    "rep_mean_pp": float(np.mean(diffs)),
                    "frac_positive": float(np.mean(diffs > 0)),
                }
            )

        pre_reg = [
            ("B6_F16", "B2", "B6 fixed-F16 vs B2 [sparse vs zero-fork LoRA]"),
            ("B6_F8", "B2", "B6 fixed-F8 vs B2 [sparse vs zero-fork LoRA]"),
            ("B6_sched", "B2", "B6 schedule vs B2 [sparse vs zero-fork LoRA]"),
            ("B6_F16", "B1", "B6 fixed-F16 vs B1"),
            ("B6_F8", "B1", "B6 fixed-F8 vs B1"),
            ("B6_sched", "B1", "B6 schedule vs B1"),
            ("B2", "B1", "B2 vs B1"),
            ("B2", "B0", "B2 vs B0"),
            ("B1", "B0", "B1 vs B0"),
            ("B8", "B2", "B8 vs B2 [full private reference vs zero-fork LoRA]"),
            ("B3", "B2", "B3 vs B2 [protected memory vs zero-fork LoRA]"),
            ("B3", "B6_F16", "B3 vs B6(F16) [protected memory vs CoW at matched live states]"),
            ("B4", "B6_F16", "B4 vs B6(F16) [appended patches vs CoW at matched live states]"),
            ("B7", "B6_F16", "B7 vs B6 fixed-F16 [learned vs random allocation, matched realised forks]"),
            ("B7", "B6_sched", "B7 vs B6 schedule [learned vs random allocation, matched realised forks]"),
        ]
        for a, b, label in pre_reg:
            add_comp(results["comparisons"], a, b, label)
        # Supporting headroom contrasts (descriptive/post hoc).
        extra = [
            ("B8", "B0", "B8 vs B0 [headroom support]"),
            ("B8", "B1", "B8 vs B1 [headroom support]"),
            ("B4", "B2", "B4 vs B2 [support]"),
        ]
        for a, b, label in extra:
            add_comp(results["extra_comparisons"], a, b, label)
        # Post-hoc matched-epoch comparison (B7_last vs B6 fixed-F16 last).
        a_var, b_var = LAST_COMPARISON[stream]
        a_key, b_key = f"{a_var}_last", f"{b_var}_last"
        a_point = results["last_variants"][stream][a_key]["point"]
        b_point = results["last_variants"][stream][b_key]["point"]
        point = (a_point - b_point) * 100.0
        diffs = (ap_rep_last[a_key] - ap_rep_last[b_key]) * 100.0
        lo, hi = percentile_ci(diffs)
        results["post_hoc_comparisons"].setdefault(stream, []).append(
            {
                "a": a_key, "b": b_key,
                "label": ("post_hoc; selection-matched: B7 (last epoch) vs "
                          "B6 fixed-F16 (last epoch)"),
                "analysis": "post_hoc",
                "selection": "selection-matched",
                "diff_pp": float(point), "ci_lo_pp": float(lo),
                "ci_hi_pp": float(hi),
                "rep_mean_pp": float(np.mean(diffs)),
                "frac_positive": float(np.mean(diffs > 0)),
            }
        )
        del W, ap_rep, ap_rep_last
    return results


def classify_comparison(stream: str, c: dict):
    a, b = c["a"], c["b"]
    d, lo, hi = c["diff_pp"], c["ci_lo_pp"], c["ci_hi_pp"]

    def band(x):
        if x >= 2.0:
            return ">= +2 pt"
        if x >= 0.5:
            return "0.5-2 pt"
        return "< +0.5 pt"

    if a.startswith("B6_") and b == "B2":
        if d >= 2.0:
            row = "Sparse CoW >= +2 pt: strong evidence of useful sparse adaptation (pending replication)"
        elif d >= 0.5:
            row = "Sparse CoW 0.5-2 pt: continue to historical-transfer pilot"
        else:
            row = "Sparse CoW < +0.5 pt: weak sparse adaptation (keep inexpensive transfer diagnostic)"
        if lo > 0 or hi < 0:
            sign = "positive" if d > 0 else "negative"
            row += f"; CI excludes 0 ({sign}, magnitude still {band(d)})"
        else:
            row += "; CI includes 0"
        return row
    if a.startswith("B6_") and b == "B1":
        return (
            f"B6 vs B1 (register-only, not the strong zero-fork LoRA control): "
            f"magnitude {band(d)}; gain is shared with B2 vs B1 (LoRA/register "
            "adaptation), not evidence for sparse forks"
        )
    if (a, b) in [("B2", "B1"), ("B2", "B0"), ("B1", "B0")]:
        base = f"Readout/adaptation contrast ({a}-{b}); magnitude {band(d)} (not a sparse-CoW row)"
        if stream == "audio" and (a, b) == ("B1", "B0"):
            base += "; audio B0 > B1: register-only hurts readout (negative diff for B1-B0)"
        return base
    if (a, b) == ("B8", "B2"):
        if d <= 0.5 or lo <= 0:
            return (
                "B8 headroom check: full private adaptation (practical reference, not upper "
                f"bound) does not add positive headroom over zero-fork LoRA (B8-B2 = "
                f"{d:+.2f} pp, 95% CI [{lo:+.2f}, {hi:+.2f}])"
            )
        return f"B8 headroom check: B8 exceeds B2 by {band(d)} with CI lower bound > 0"
    if (a, b) == ("B3", "B2"):
        return (
            "Protected memory B3 vs B2 (not matched live states; matched-states screen is "
            "B3 vs B6_F16 and B4 vs B6_F16)"
        )
    if a in ("B3", "B4") and b == "B6_F16":
        # CoW - comparator = -(A - B), CI = [-hi, -lo]
        cow_minus = -d
        cow_lo, cow_hi = -hi, -lo
        if cow_lo > 0:
            return (
                "Matching-CoW screen: CoW(F16) >= comparator with CI excluding 0 "
                f"(CoW - comparator = {cow_minus:+.2f} pp, 95% CI [{cow_lo:+.2f}, {cow_hi:+.2f}])"
            )
        return (
            "Protected memory/appended copies matching CoW: architectural advantage "
            f"unestablished (CoW - comparator = {cow_minus:+.2f} pp, 95% CI "
            f"[{cow_lo:+.2f}, {cow_hi:+.2f}]; CoW not >= comparator with CI excluding 0)"
        )
    if a == "B7" and b in ("B6_F16", "B6_sched"):
        return (
            "Selection artefact: asymmetric best-epoch selection (original B7 excluded "
            "warm-up epochs; not an allocation effect; matched-epoch comparison is "
            f"post_hoc/selection-matched; original diff {d:+.2f} pp, 95% CI "
            f"[{lo:+.2f}, {hi:+.2f}])"
        )
    return "Descriptive"


def classify_post_hoc(stream: str, c: dict):
    d, lo, hi = c["diff_pp"], c["ci_lo_pp"], c["ci_hi_pp"]
    if d > 0 and lo > 0:
        verdict = "learned allocation beats random with CI excluding 0"
    elif lo <= 0 <= hi:
        verdict = ("statistically indistinguishable from random at matched epochs; "
                   "learned selection fails to beat random: report selector failure "
                   "independently")
    else:
        verdict = ("learned selection fails to beat random: report selector failure "
                   "independently")
    return (
        "post_hoc; selection-matched; "
        f"{verdict} (learned - random = {d:+.2f} pp, 95% CI [{lo:+.2f}, {hi:+.2f}])"
    )


def compute_ledger(records):
    g2_rows = [r for r in records if r.get("exp_id") == "G2_headroom"]
    stage_a = []
    stage_b = []
    other_cpu = []
    for r in g2_rows:
        rid = r.get("run_id", "")
        if is_gpu_record(r):
            if "stageB" in rid:
                stage_b.append(r)
            else:
                stage_a.append(r)
        else:
            if "stageB" in rid:
                stage_b.append(r)
            else:
                other_cpu.append(r)
    def sum_gpu(rs):
        return sum((float(r.get("duration_sec") or 0.0) / 3600.0) for r in rs if is_gpu_record(r))
    stage_a_gpu = sum_gpu(stage_a)
    stage_b_gpu = sum_gpu(stage_b)
    g2_total = stage_a_gpu + stage_b_gpu
    # Other experiment ledgers
    def exp_sum(exp_id, only_ok=False, only_ids=None):
        rs = [r for r in records if r.get("exp_id") == exp_id and is_gpu_record(r)]
        if only_ok:
            rs = [r for r in rs if r.get("status") == "ok"]
        if only_ids is not None:
            rs = [r for r in rs if r.get("run_id") in only_ids]
        return sum((float(r.get("duration_sec") or 0.0) / 3600.0) for r in rs)
    e02b_all = exp_sum("E02b_packed")
    e02b_main = sum(
        (float(r.get("duration_sec") or 0.0) / 3600.0)
        for r in records
        if r.get("run_id") == "E02b_packed_20261217-1530_bench_g1"
    )
    g1b_total = exp_sum("G1b_optimization")
    e03c_total = exp_sum("E03c_snapshot_validation")
    g3_gpu_records = [
        r for r in records
        if r.get("exp_id") == "G3_prep" and is_gpu_record(r)
    ]
    g3_ledger_h = exp_sum("G3_prep")
    # Nominal values given in the brief / reports.
    nominal = {
        "g1_nominal": 0.40,
        "g1b_computed": g1b_total,
        "g2_stageA": stage_a_gpu,
        "g2_stageB": stage_b_gpu,
        "g2_total": g2_total,
        "g3_nominal": 0.1,
        "e03c_separate": e03c_total,
    }
    guard_nominal = 0.40 + g1b_total + g2_total + 0.1
    guard_ledger_only = e02b_all + g1b_total + g2_total + g3_ledger_h
    return {
        "stage_a_runs": stage_a,
        "stage_b_runs": stage_b,
        "other_g2_cpu_runs": other_cpu,
        "stage_a_gpu_h": stage_a_gpu,
        "stage_b_gpu_h": stage_b_gpu,
        "g2_total_gpu_h": g2_total,
        "e02b_gpu_h": e02b_all,
        "e02b_main_gpu_h": e02b_main,
        "g1b_gpu_h": g1b_total,
        "e03c_gpu_h": e03c_total,
        "g3_gpu_h_ledger": g3_ledger_h,
        "g3_gpu_records": len(g3_gpu_records),
        "guard_nominal_gpu_h": guard_nominal,
        "guard_ledger_only_gpu_h": guard_ledger_only,
        "guard_limit_gpu_h": 40.0,
        "guard_remaining_nominal_gpu_h": 40.0 - guard_nominal,
        "guard_remaining_ledger_only_gpu_h": 40.0 - guard_ledger_only,
        "nominal": nominal,
    }


def save_csvs(rows, boot, ledger):
    # per-arm metrics CSV
    fields = [
        "stream", "variant", "arm", "description", "run_id", "git_commit", "status",
        "new_macro_map", "new_macro_map_ci_lo", "new_macro_map_ci_hi",
        "new_bce", "new_brier_class_balanced", "new_brier",
        "hist_macro_map_deployed", "hist_macro_map_intact",
        "hist_logit_drift_mean_abs", "hist_logit_drift_max_abs",
        "hist_pred_agreement", "hist_pred_topk_agreement",
        "hist_equality_rate_noisefloor", "hist_equality_rate_noisefloor_tol",
        "hist_equality_rate_bitwise", "hist_n_inputs", "history_subset",
        "history_source", "history_flag",
        "realised_fork_count_mean", "realised_fork_count_max",
        "additional_live_states_per_layer", "total_states_per_layer",
        "trainable_params", "trainable_params_without_policy", "policy_params",
        "total_deployment_params", "total_deployment_param_bytes_fp32",
        "peak_memory_bytes", "peak_memory_note",
        "flops_forward_per_input", "flops_convention",
        "functional_forward_batch1_p50_ms", "functional_forward_batch1_p95_ms",
        "functional_forward_p95_frozen_ref_ms", "functional_forward_p95_ratio_vs_frozen",
        "functional_batch32_throughput_img_s", "selection_F",
        "training_gpu_h", "training_wall_s", "hardware",
        "policy_target_gpu_h", "policy_target_wall_s", "exact_proxy_corr",
        "g1b_opt_ratio_eager_frozen", "g1b_opt_ratio_graph_frozen", "g1b_note",
    ]
    with open(EXP_DIR / "per_arm_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for stream in ("vision", "audio"):
            for variant, _, _, _ in VALID_RUNS[stream]:
                row = dict(rows[stream][variant])
                w.writerow(row)
    # per-class AP CSV
    with open(EXP_DIR / "per_class_ap.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stream", "variant", "arm", "run_id", "class_index", "class_name", "ap"])
        for stream in ("vision", "audio"):
            for variant, arm, desc, rid in VALID_RUNS[stream]:
                row = rows[stream][variant]
                for c, ap in enumerate(row["new_per_class_ap"]):
                    name = row["class_names"][c] if c < len(row["class_names"]) else f"class_{c}"
                    w.writerow([stream, variant, arm, rid, c, name, f"{ap:.12f}"])
    # paired comparisons CSV
    with open(EXP_DIR / "paired_comparisons.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "stream", "table", "a", "b", "label", "diff_pp", "ci_lo_pp", "ci_hi_pp",
            "rep_mean_pp", "frac_positive", "v2_5_screen_row",
        ])
        for stream in ("vision", "audio"):
            for table_name, key in [("pre_registered", "comparisons"),
                                    ("supporting", "extra_comparisons"),
                                    ("post_hoc", "post_hoc_comparisons")]:
                for c in boot[key][stream]:
                    if table_name == "pre_registered":
                        row_text = classify_comparison(stream, c)
                    elif table_name == "post_hoc":
                        row_text = classify_post_hoc(stream, c)
                    else:
                        row_text = "descriptive"
                    w.writerow([
                        stream, table_name, c["a"], c["b"], c["label"],
                        f"{c['diff_pp']:.6f}", f"{c['ci_lo_pp']:.6f}", f"{c['ci_hi_pp']:.6f}",
                        f"{c['rep_mean_pp']:.6f}", f"{c['frac_positive']:.4f}", row_text,
                    ])
    # G2 ledger CSV (all G2 records)
    g2_records = [r for r in ledger["_records"] if r.get("exp_id") == "G2_headroom"]
    with open(EXP_DIR / "compute_ledger.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "category", "status", "hardware", "duration_sec", "gpu_h", "note"])
        for r in g2_records:
            rid = r.get("run_id", "")
            cat = "stageB" if "stageB" in rid else "stageA"
            gpu = is_gpu_record(r)
            dh = float(r.get("duration_sec") or 0.0)
            w.writerow([
                rid, cat, r.get("status"), r.get("hardware"), f"{dh:.2f}",
                f"{(dh / 3600.0 if gpu else 0.0):.8f}", r.get("notes", ""),
            ])


# ------------------------------------------------------------------ figures

PALETTE = {
    "B0": "#4C4C4C", "B1": "#1f77b4", "B2": "#2ca02c", "B3": "#9467bd",
    "B4": "#8c564b", "B6_F16": "#d62728", "B6_F8": "#ff7f0e",
    "B6_sched": "#e377c2", "B7": "#17becf", "B8": "#bcbd22",
}
MARKERS = {
    "B0": "o", "B1": "s", "B2": "^", "B3": "P", "B4": "D",
    "B6_F16": "v", "B6_F8": "<", "B6_sched": ">", "B7": "X", "B8": "*",
}


def setup_mpl():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 220,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })


def annotate_points(ax, xs, ys, labels, fontsize=7, dx=0.0, dy=0.0):
    for x, y, lab in zip(xs, ys, labels):
        ax.annotate(lab, (x, y), xytext=(4 + dx, 3 + dy), textcoords="offset points",
                    fontsize=fontsize, clip_on=True)


def fig1_acquisition_vs_states(rows, boot, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, stream in zip(axes, ("vision", "audio")):
        variants = [v for v, _, _, _ in VALID_RUNS[stream]]
        xs = []
        ys = []
        yerrs = []
        labels = []
        for v in variants:
            r = rows[stream][v]
            x = r["additional_live_states_per_layer"]
            xs.append(x)
            ys.append(r["new_macro_map"] * 100.0)
            yerrs.append([
                (r["new_macro_map"] - r["new_macro_map_ci_lo"]) * 100.0,
                (r["new_macro_map_ci_hi"] - r["new_macro_map"]) * 100.0,
            ])
            labels.append(DISPLAY[v])
        # tiny deterministic horizontal offset only when state counts coincide,
        # so coincident points remain visible; annotated in caption.
        from collections import defaultdict
        groups = defaultdict(list)
        for i, x in enumerate(xs):
            groups[round(x, 3)].append(i)
        xdisp = list(xs)
        for indices in groups.values():
            if len(indices) > 1:
                offs = np.linspace(-0.18, 0.18, len(indices)) if len(indices) > 1 else [0]
                for j, i in enumerate(indices):
                    xdisp[i] = xs[i] + float(offs[j])
        for i, v in enumerate(variants):
            ax.errorbar(
                xdisp[i], ys[i], yerr=np.asarray(yerrs[i]).reshape(2, 1),
                fmt=MARKERS[v], color=PALETTE[v], markersize=7, capsize=2,
                markeredgecolor="black", markeredgewidth=0.5, elinewidth=0.8,
            )
        annotate_points(ax, xdisp, ys, labels)
        ax.set_xlabel("Additional live states per layer (state-count convention; small x offset for coincident points)")
        ax.set_ylabel("New-class macro mAP (%)")
        ax.set_title(f"{stream.capitalize()}: acquisition vs realised additional states")
        ax.text(
            0.02, 0.98,
            "B8: additional_live_states=0 by single-pass convention\n"
            "(196/496 realised private forks vision/audio; total states/layer=n+1)",
            transform=ax.transAxes, va="top", fontsize=7,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.85),
        )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig2_acquisition_vs_latency(rows, boot, main_idx, add_idx, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, stream in zip(axes, ("vision", "audio")):
        variants = [v for v, _, _, _ in VALID_RUNS[stream]]
        xs, ys, labels = [], [], []
        for v in variants:
            r = rows[stream][v]
            xs.append(r["functional_forward_batch1_p95_ms"])
            ys.append(r["new_macro_map"] * 100.0)
            labels.append(DISPLAY[v])
            ax.scatter(xs[-1], ys[-1], marker=MARKERS[v], color=PALETTE[v],
                       s=65, edgecolor="black", linewidth=0.5, zorder=3)
        # annotate
        for x, y, lab in zip(xs, ys, labels):
            ax.annotate(lab, (x, y), xytext=(4, 3), textcoords="offset points", fontsize=7)
        # G1b optimised CoW matched points (clearly separate series)
        g1b_pts = []
        if "B2" in rows[stream]:
            a = add_idx.get((stream, 0, "f0", "opt_reg_graph"))
            if a:
                g1b_pts.append((a["p95_ms"], rows[stream]["B2"]["new_macro_map"] * 100.0,
                                "B2/opt_reg F0", "s"))
        if "B6_F16" in rows[stream]:
            a = add_idx.get((stream, 16, "random", "opt_packed_graph"))
            if a:
                g1b_pts.append((a["p95_ms"], rows[stream]["B6_F16"]["new_macro_map"] * 100.0,
                                "B6 F16/opt_packed", "D"))
        if "B6_F8" in rows[stream]:
            m = main_idx.get((stream, 8, "random", "opt_packed_graph"))
            if m:
                g1b_pts.append((m["p95_ms"], rows[stream]["B6_F8"]["new_macro_map"] * 100.0,
                                "B6 F8/opt_packed (main)", "<"))
        if "B7" in rows[stream]:
            a = add_idx.get((stream, 16, "random", "opt_packed_graph"))
            if a:
                g1b_pts.append((a["p95_ms"], rows[stream]["B7"]["new_macro_map"] * 100.0,
                                "B7/random-F16 proxy", "X"))
        for i, (x, y, lab, mk) in enumerate(g1b_pts):
            ax.scatter(x, y, marker=mk, facecolor="none", edgecolor="black",
                       s=95, linewidth=1.3, zorder=4)
            ax.annotate(lab, (x, y), xytext=(5, -9), textcoords="offset points", fontsize=6.5)
        ax.scatter([], [], marker="o", color="0.35", edgecolor="black", s=60,
                   label="G2 arms: functional-forward p95 (filled; labelled)")
        ax.scatter([], [], marker="o", facecolor="none", edgecolor="black", s=85,
                   linewidth=1.3, label="G1b optimised CoW: mechanism points (open)")
        ax.set_xscale("log")
        ax.set_xlabel("Batch-1 p95 latency (ms, log scale)")
        ax.set_ylabel("New-class macro mAP (%)")
        ax.set_title(f"{stream.capitalize()}: acquisition vs measured latency")
        ax.legend(loc="lower right", framealpha=0.9, fontsize=7)
    fig.suptitle(
        "Filled = G2 functional-forward p95 (NOT deployment latency); open = G1b optimised CoW mechanism points",
        fontsize=9, y=1.01,
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig3_acquisition_vs_memory(rows, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for row_i, stream in enumerate(("vision", "audio")):
        variants = [v for v, _, _, _ in VALID_RUNS[stream]]
        # deployment parameter bytes
        ax = axes[row_i, 0]
        for v in variants:
            r = rows[stream][v]
            x = r["total_deployment_param_bytes_fp32"] / 1e6
            y = r["new_macro_map"] * 100.0
            ax.scatter(x, y, marker=MARKERS[v], color=PALETTE[v], s=60,
                       edgecolor="black", linewidth=0.5)
            ax.annotate(DISPLAY[v], (x, y), xytext=(4, 3), textcoords="offset points", fontsize=7)
        ax.set_xlabel("Total deployment parameter bytes (MB, 1 MB=1e6 B)")
        ax.set_ylabel("New-class macro mAP (%)")
        ax.set_title(f"{stream.capitalize()}: acquisition vs deployment parameter bytes")
        # peak memory
        ax = axes[row_i, 1]
        for v in variants:
            r = rows[stream][v]
            peak = r["peak_memory_bytes"]
            if peak <= 0:
                ax.annotate(
                    f"{DISPLAY[v]}: CPU fallback, peak not measured",
                    (0.02, 0.04), xycoords="axes fraction", fontsize=7,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.7"),
                )
                continue
            x = peak / 1e9
            y = r["new_macro_map"] * 100.0
            ax.scatter(x, y, marker=MARKERS[v], color=PALETTE[v], s=60,
                       edgecolor="black", linewidth=0.5)
            ax.annotate(DISPLAY[v], (x, y), xytext=(4, 3), textcoords="offset points", fontsize=7)
        ax.set_xlabel("Peak training memory (GB)")
        ax.set_ylabel("New-class macro mAP (%)")
        ax.set_title(f"{stream.capitalize()}: acquisition vs peak memory")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig4_latency_decomposition(g1_bench, profile, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    # Panel A: G1 component timers F=0
    comp_keys = [
        ("layers_s", "layers"), ("policy_s", "policy stand-in"),
        ("pack_meta_s", "pack metadata"), ("heads_s", "heads"),
        ("front_end_s", "front end"), ("state_init_s", "state init"),
        ("final_norm_s", "final norm"),
    ]
    mods = ["vision", "audio"]
    bottom = np.zeros(2)
    colors = plt.cm.tab20(np.linspace(0, 1, len(comp_keys)))
    for j, (key, label) in enumerate(comp_keys):
        vals = np.array([
            g1_bench["summary"][m]["component_timers_F0"]["median_s"][key] * 1000.0
            for m in mods
        ])
        axes[0].bar(mods, vals, bottom=bottom, label=label, color=colors[j], width=0.55)
        bottom += vals
    for i, m in enumerate(mods):
        axes[0].text(i, bottom[i] + 1.5, f"total {bottom[i]:.1f} ms", ha="center", fontsize=8)
    axes[0].set_ylabel("G1 component timer (ms, median of 5 reps)")
    axes[0].set_title("G1 packed F=0 component timers")
    axes[0].legend(fontsize=7, ncol=2)
    # Panel B: G1b profile wall = GPU busy + idle
    arms = ["frozen", "packed_zero_fork", "packed_random_F8", "packed_clustered_F16"]
    arm_labels = ["frozen", "packed zero-fork", "packed random F8", "packed clustered F16"]
    x = np.arange(len(arms))
    width = 0.36
    for k, m in enumerate(mods):
        busy = np.array([profile[m][a]["gpu_busy_ms"] for a in arms])
        idle = np.array([profile[m][a]["gpu_idle_ms"] for a in arms])
        offset = -width / 2 if k == 0 else width / 2
        axes[1].bar(x + offset, busy, width, label=f"{m} GPU busy",
                    color="#2ca02c" if k == 0 else "#1f77b4")
        axes[1].bar(x + offset, idle, width, bottom=busy, label=f"{m} GPU idle/launch",
                    color="#98df8a" if k == 0 else "#aec7e8")
        for i, a in enumerate(arms):
            axes[1].text(x[i] + offset, busy[i] + idle[i] + 3,
                         f"{profile[m][a]['total_kernels']}k",
                         ha="center", fontsize=6, rotation=90)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(arm_labels, rotation=20, ha="right")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Profiler wall time (ms, log; busy+idle)")
    axes[1].set_title("G1b torch.profiler decomposition (kernels annotated)")
    axes[1].legend(fontsize=6.5, ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig5_historical_drift(rows, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, stream in zip(axes, ("vision", "audio")):
        variants = [v for v, _, _, _ in VALID_RUNS[stream]]
        x = np.arange(len(variants))
        means = []
        maxs = []
        for v in variants:
            r = rows[stream][v]
            means.append(max(r["hist_logit_drift_mean_abs"], 1e-9))
            maxs.append(max(r["hist_logit_drift_max_abs"], 1e-9))
        ax.plot(x, maxs, "o-", color="#d62728", label="max |Δlogit|", markersize=6)
        ax.plot(x, means, "s--", color="#1f77b4", label="mean |Δlogit|", markersize=5)
        for i, v in enumerate(variants):
            r = rows[stream][v]
            if r["history_flag"]:
                ax.scatter(x[i], maxs[i], s=120, facecolors="none", edgecolors="black",
                           linewidth=1.2, zorder=5)
                ax.annotate("*", (x[i], maxs[i]), xytext=(0, 8), textcoords="offset points",
                            ha="center", fontsize=11)
            if r["hist_logit_drift_max_abs"] == 0.0:
                ax.annotate("0", (x[i], 1e-9), xytext=(0, 5), textcoords="offset points",
                            ha="center", fontsize=7)
        ax.axhline(1e-3, color="gray", ls=":", lw=1)
        ax.text(len(variants) - 0.5, 1.2e-3, "noise-floor tol 1e-3", ha="right", fontsize=7, color="gray")
        ax.set_yscale("log")
        ax.set_ylim(8e-10, 2.0)
        ax.set_xticks(x)
        ax.set_xticklabels([DISPLAY[v] for v in variants], rotation=30, ha="right")
        ax.set_ylabel("Historical logit drift (abs logit units)")
        ax.set_title(f"{stream.capitalize()}: historical prediction drift")
        ax.legend(fontsize=7)
        ax.text(
            0.01, 0.02,
            "all arms: eval fp32, autocast off, fixed rng(0) 500 subset;\n"
            "phase-1 deployed-model logits vs intact plain_forward",
            transform=ax.transAxes, fontsize=6.2,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.7", alpha=0.85),
        )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig6_incremental_cost_vs_forks(main_idx, p_idx, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for row_i, stream in enumerate(("vision", "audio")):
        # Panel main P=5 vs F
        ax = axes[row_i, 0]
        Fs = [0, 4, 8, 16] + ([32] if stream == "audio" else [])
        for arm, ls, tag in [
            ("opt_packed_graph", "-", "opt_packed_graph"),
            ("opt_packed_eager", "--", "opt_packed_eager"),
        ]:
            for mask, marker in [("random", "o"), ("clustered", "s")]:
                xs, ys = [], []
                for F in Fs:
                    m = "f0" if F == 0 else mask
                    v = main_idx.get((stream, F, m, arm))
                    if v is None:
                        continue
                    xs.append(F)
                    ys.append(v["p95_ratio_vs_frozen"])
                if xs:
                    ax.plot(xs, ys, ls, marker=marker, markersize=4,
                            label=f"{tag} {mask}" if Fs else tag)
        # opt_reg_graph zero-fork reference at F=0/16 (latency independent of F)
        reg = main_idx.get((stream, 16, "random", "opt_reg_graph")) or main_idx.get((stream, 0, "f0", "opt_reg_graph"))
        if reg:
            ax.axhline(reg["p95_ratio_vs_frozen"], color="black", ls=":", lw=1,
                       label=f"opt_reg_graph ({reg['p95_ratio_vs_frozen']:.2f}x)")
        ax.axhline(1.3, color="red", ls="--", lw=1, label="1.3x cap")
        ax.set_xlabel("Fork count F (P=5; F=0 is f0 mask)")
        ax.set_ylabel("p95 ratio vs same-block eager frozen")
        ax.set_title(f"{stream.capitalize()}: G1b main P=5 incremental cost vs F")
        ax.legend(fontsize=6.3, ncol=2)
        # Panel P sweep
        ax = axes[row_i, 1]
        for F, mask, marker in [(0, "f0", "o"), (16, "random", "s")]:
            for arm, ls in [("opt_packed_graph", "-"), ("opt_reg_graph", ":")]:
                xs, ys = [], []
                for P in [1, 2, 3, 5]:
                    v = p_idx.get((stream, P, F, mask, arm))
                    if v is None:
                        continue
                    xs.append(P)
                    ys.append(v["p95_ratio_vs_frozen"])
                if xs:
                    ax.plot(xs, ys, ls, marker=marker, markersize=4,
                            label=f"{arm} F={F}")
        ax.axhline(1.3, color="red", ls="--", lw=1, label="1.3x cap")
        ax.set_xlabel("Number of phases P")
        ax.set_ylabel("p95 ratio vs same-block eager frozen")
        ax.set_title(f"{stream.capitalize()}: G1b P sweep (F=0/16)")
        ax.legend(fontsize=6.5, ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig7_exposure_vs_headroom(rows, boot, path):
    exposures = []
    for stream, f2, fname in [
        ("vision", 16, "exposure_prefix_vision_f216.json"),
        ("vision", 32, "exposure_prefix_vision_f232.json"),
        ("audio", 16, "exposure_prefix_audio_f216.json"),
        ("audio", 32, "exposure_prefix_audio_f232.json"),
    ]:
        d = json.load(open(G3_DIR / fname))
        s = d["structural_common_reference"]
        exposures.append({
            "stream": stream, "f2": f2,
            "eligible_fraction": float(s["eligible_fraction_pooled"]),
            "H1_read_fraction": float(s["fraction_actually_reading_intermediate_all_positions"]),
            "low_exposure": bool(s.get("low_exposure_transition", False)),
            "file": f"experiments/G3_prep/{fname}",
        })
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axes[0]
    labels = [f"{e['stream']}\nF2={e['f2']}" for e in exposures]
    vals = [e["H1_read_fraction"] * 100.0 for e in exposures]
    colors = ["#1f77b4" if e["stream"] == "vision" else "#2ca02c" for e in exposures]
    bars = ax.bar(labels, vals, color=colors, width=0.6)
    ax.axhline(5.0, color="red", ls="--", lw=1, label="5% low-exposure threshold")
    for b, e in zip(bars, exposures):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.25,
                f"{b.get_height():.2f}%" + ("\nLOW" if e["low_exposure"] else ""),
                ha="center", fontsize=7)
    ax.set_ylabel("H1 historical read fraction (all positions, %)")
    ax.set_title("G3 structural historical exposure (phase-2 prefix)")
    ax.legend(fontsize=7)
    # Right: G2 acquisition headroom proxies with CIs
    ax = axes[1]
    contrast_keys = [
        ("B2", "B0", "B2 - B0"),
        ("B6_F16", "B2", "B6 F16 - B2"),
        ("B8", "B2", "B8 - B2"),
    ]
    x = np.arange(len(contrast_keys))
    width = 0.36
    for k, stream in enumerate(("vision", "audio")):
        pts, los, his = [], [], []
        for a, b, _ in contrast_keys:
            c = next((c for c in boot["comparisons"][stream] + boot["extra_comparisons"][stream]
                      if c["a"] == a and c["b"] == b), None)
            if c is None:
                pts.append(0.0); los.append(0.0); his.append(0.0)
            else:
                pts.append(c["diff_pp"])
                los.append(c["diff_pp"] - c["ci_lo_pp"])
                his.append(c["ci_hi_pp"] - c["diff_pp"])
        off = -width / 2 if k == 0 else width / 2
        ax.bar(x + off, pts, width, yerr=[los, his], capsize=3,
               label=stream, color="#1f77b4" if k == 0 else "#2ca02c")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([c[2] for c in contrast_keys])
    ax.set_ylabel("G2 new-class mAP gap (percentage points, 95% CI)")
    ax.set_title("Potential transfer headroom proxy: G2 acquisition gaps")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return exposures


# ------------------------------------------------------------------- report

def fmt_pp(x):
    return f"{x:+.2f}"


def fmt_pct_ci(row):
    return (
        f"{row['new_macro_map']*100:.2f} "
        f"[{row['new_macro_map_ci_lo']*100:.2f}, {row['new_macro_map_ci_hi']*100:.2f}]"
    )


def fmt_hist_row(row):
    flag = "*" if row["history_flag"] else ""
    return (
        f"{row['hist_macro_map_deployed']*100:.2f}{flag} | "
        f"{row['hist_logit_drift_mean_abs']:.2e} | "
        f"{row['hist_logit_drift_max_abs']:.2e}{flag} | "
        f"{row['hist_pred_agreement']:.4f} | "
        f"{row['hist_equality_rate_noisefloor']:.4f}{flag}"
    )


def fmt_g1b(row):
    e, g, note = row["g1b_opt_ratio_eager_frozen"], row["g1b_opt_ratio_graph_frozen"], row["g1b_note"]
    if e is None and g is None:
        if row["arm"] in ("B3", "B4", "B8"):
            return "none (no packed/optimised implementation; no deployment latency claim)"
        return "— (non-CoW; not applicable)"
    if row["variant"] == "B7":
        return f"proxy eager {e:.2f}x / graph-frozen {g:.2f}x (F16 random proxy only)"
    if g is None:
        return f"eager {e:.2f}x / graph-frozen not measured"
    return f"eager {e:.2f}x / graph-frozen {g:.2f}x"


def write_report(rows, boot, ledger, exposures, fig_files, manifest):
    lines = []
    lines.append('> **Q0 (verbatim):** "At zero backward drift and a fixed latency budget, does giving a later phase access to sparse historical patch states buy more new-class accuracy than the strongest exact baseline?"')
    lines.append("")
    lines.append("# Gate G2 — adaptation headroom and architectural value (v2.5 P4-P6; dev only, one seed screen)")
    lines.append("")
    lines.append(
        "**Status:** G2 screen complete; 19 valid Stage B runs (vision 10, audio 9); "
        "one seed (seed 0) = cost/failure screen only; **no publication claim**. "
        "The INVALID_CONFIG duplicate vision B6 fixed-F16 run "
        f"`{INVALID_DUPLICATE}` is excluded from all tables/figures and retained in the ledger. "
        "All dev scores are from `/data/hadar/n9-cow/results/G2/<run_id>_dev_scores.npz` "
        "(sha256 verified against each `eval_<run_id>.json`); the post-hoc matched-epoch "
        "last-epoch scores are from `<run_id>_dev_scores_last.npz` (sha256 in "
        "`eval_<run_id>_last.json`). **Correction:** the original B7 rows used an asymmetric "
        "best-epoch selection window (B7 excluded warm-up epochs; all other arms selected over "
        "all epochs), so the original B7 rows are marked † and are selection artefacts; see "
        "Problems and corrections."
    )
    lines.append("")
    lines.append("## 0. Uncertainty method and dependence unit")
    lines.append("")
    for stream in ("vision", "audio"):
        d = boot["dependence"][stream]
        lines.append(
            f"- **{stream}**: {d['n_observations']} dev observations, {d['n_unique_sources']} "
            f"unique sources; unit = {d['unit']} (one source per image/clip, "
            f"{d['n_source_levels']} source levels). S1 found giant source components only "
            "for the E01 composite diagnostic families (old/new/background sources reused across "
            "families); the G2 phase-2 dev sets are ordinary single-image/single-clip splits with "
            "unique item_ids and no cross-item source reuse. We therefore use the S1 "
            "multiway/pigeonhole source-level Bayesian bootstrap (`cow.stats.iter_pigeonhole_weights`, "
            "Exp(1) weights) with one source per observation (equivalently a source-aware "
            "example-level Bayesian bootstrap); paired arms use identical weight draws; AP is "
            "recomputed inside each of 2000 replicates; 95% CIs are 2.5/97.5 percentiles; seed 0."
        )
    lines.append(
        "- If images/clips had shared source IDs, the same S1 multiway method would assign one "
        "factor weight per shared source ID (product weight); the unique item_ids observed here "
        "rule out item-level sharing within the available dev metadata."
    )
    lines.append("")
    lines.append("## 1. Complete per-arm tables")
    lines.append("")
    lines.append(
        "Point mAP/AP are recomputed from the saved per-example logits; for vision B0 the npz "
        "recompute is 6.4e-7 below `metrics.json` `best_dev_map` (eval JSON reproduction within "
        "1e-4); all other arms match to <3e-6. CIs are S1 source-bootstrap 95% CIs. "
        "Historical metrics: ALL arms (B0-B8) use `eval_<run_id>.json` `history_metrics` "
        "on the fixed `default_rng(0)` 500-input subset (fp32, autocast off), computed as the "
        "phase-1 logits of the deployed arm model vs the intact phase-1 `plain_forward`. "
        "No pre-fix `metrics.json` history rows remain; non-CoW arms (B0, B1, B3, B4) were "
        "re-evaluated under the fixed history path (see Problems)."
    )
    lines.append("")
    lines.append(
        "**Selection protocol:** ALL arms (B0-B8) select on best new-class dev mAP over ALL "
        "epochs, **except original B7 runs**, which excluded their warm-up epochs from "
        "best-epoch selection (asymmetric; all other arms had no warm-up exclusion). Original "
        "B7 rows are therefore marked † and labelled selection artefacts; the matched-epoch "
        "post-hoc last-epoch comparison is reported in §2. Late epochs overfit (logit "
        "overconfidence; BCE ~0.7 at the last epoch for both B6 and B7 vision)."
    )
    lines.append("")
    for stream in ("vision", "audio"):
        lines.append(f"### {stream.capitalize()} — accuracy and historical retention")
        lines.append("")
        lines.append("| variant | new mAP % [95% CI] | new BCE | Brier (class-balanced) | Brier (mean) | hist mAP % | drift mean | drift max | pred agreement | noise-floor equality | realised forks mean | additional live states |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for variant, arm, desc, rid in VALID_RUNS[stream]:
            r = rows[stream][variant]
            label = f"{DISPLAY[variant]} †" if variant == "B7" else DISPLAY[variant]
            lines.append(
                f"| {label} | {fmt_pct_ci(r)} | {r['new_bce']:.3f} | "
                f"{r['new_brier_class_balanced']:.4f} | {r['new_brier']:.4f} | "
                f"{fmt_hist_row(r)} | "
                f"{r['realised_fork_count_mean']:.3f} | {r['additional_live_states_per_layer']:.3f} |"
            )
        lines.append("")
        lines.append(f"### {stream.capitalize()} — cost, memory, latency and compute")
        lines.append("")
        lines.append("| variant | trainable params (with / without policy) | deployment parameter bytes (fp32) | peak memory | FLOPs (GFLOPs) | functional p95 ms (ratio vs frozen) | G1b optimised CoW ratio vs eager frozen | G1b optimised CoW ratio vs graph-captured frozen | training GPU-h | policy-target GPU-h |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for variant, arm, desc, rid in VALID_RUNS[stream]:
            r = rows[stream][variant]
            label = f"{DISPLAY[variant]} †" if variant == "B7" else DISPLAY[variant]
            params = f"{r['trainable_params']:,} / {r['trainable_params_without_policy']:,}"
            if r["policy_params"]:
                params += f" (policy {r['policy_params']:,})"
            peak = (
                "0 (CPU fallback; not measured on GPU)"
                if r["peak_memory_bytes"] <= 0
                else f"{r['peak_memory_bytes']:,} B ({r['peak_memory_bytes']/1e9:.3f} GB)"
            )
            e = r["g1b_opt_ratio_eager_frozen"]
            g = r["g1b_opt_ratio_graph_frozen"]
            if e is None and g is None:
                e_s = g_s = fmt_g1b(r)
            elif g is None:
                e_s = f"{e:.2f}x"; g_s = "not measured (addendum F=0/16 only)"
            else:
                e_s = f"{e:.2f}x"; g_s = f"{g:.2f}x"
            if r["variant"] == "B7" and e is not None:
                e_s += " (proxy, F16 random)"; g_s += " (proxy, F16 random)"
            lines.append(
                f"| {label} | {params} | {r['total_deployment_param_bytes_fp32']:,} | "
                f"{peak} | {r['flops_forward_per_input']/1e9:.2f} | "
                f"{r['functional_forward_batch1_p95_ms']:.2f} ({r['functional_forward_p95_ratio_vs_frozen']:.2f}x) | "
                f"{e_s} | {g_s} | {r['training_gpu_h']:.4f} | "
                f"{r['policy_target_gpu_h']:.4f} |"
            )
        lines.append("")
        # per-row footnotes for G1b
        for variant, arm, desc, rid in VALID_RUNS[stream]:
            r = rows[stream][variant]
            if r["g1b_opt_ratio_eager_frozen"] is not None or r["g1b_opt_ratio_graph_frozen"] is not None:
                lines.append(f"- {DISPLAY[variant]} G1b attribution: {r['g1b_note']}")
            elif arm in ("B3", "B4", "B8"):
                lines.append(f"- {DISPLAY[variant]} G1b: no packed/optimised implementation; not measured; no deployment latency claim.")
        lines.append(
            "- FLOPs convention (from metrics.json): forward multiply-adds x2; attention included; "
            "base n+1 states with M_1; phase-2 Q query states x K keys; memory K/V projected; "
            "B8 is a single pass over n+1 states with M_2 (`total_states_per_layer=n+1`, "
            "`additional_live_states_per_layer=0`), hence its 0 additional states is a counting "
            "convention, not zero adaptation (196 realised private forks). Exact FLOPs/bytes in "
            "`per_arm_metrics.csv`."
        )
        lines.append(
            "- Functional-forward p95 is the G2 training/eval batched functional forward with "
            "mask/policy routing timed against a same-block frozen reference; it is **not** "
            "deployment/packed latency. G1b ratios are mechanism-level optimised-path benchmarks "
            "(G1b fixture + policy stand-in, P=5), not timings of the trained G2 checkpoints; "
            "eager and graph-captured frozen references are kept separate and never mixed."
        )
        lines.append("")

    lines.append(
        "Per-class AP for all 19 runs is in `per_class_ap.csv` (supplementary); all per-arm "
        "numbers including exact bytes/FLOPs and full run IDs are in `per_arm_metrics.csv`; "
        "full run_ids for the variant labels are also in the ledger table below. "
        "B7 `policy-target GPU-h` = full-run `policy_target_wall_s/3600` (charged to B7; the "
        "separate Stage A target-timing runs 42.5 s/18.0 s are also counted in the Stage A ledger)."
    )
    lines.append("")
    lines.append("## 2. Paired bootstrap differences (identical examples, seed 0, 2000 replicates)")
    lines.append("")
    lines.append(
        "All entries are mAP percentage-point differences `A - B` with 95% paired source-bootstrap "
        "CIs (same Exp(1) weights for both arms, AP recomputed in every replicate). The v2.5 "
        "screening rows are prioritisation only: sparse CoW >= +2 pt (strong pending replication), "
        "0.5-2 pt (continue to historical-transfer pilot), < 0.5 pt (weak sparse adaptation); "
        "B8 headroom; protected memory/appended copies matching CoW; learned vs random selection. "
        "The original B7-B6 rows (marked †) are selection artefacts from the asymmetric "
        "best-epoch selection window; their numbers remain visible but are not allocation "
        "effects. The post-hoc matched-epoch comparison (`post_hoc`, `selection-matched`) is "
        "reported separately for each stream."
    )
    lines.append("")
    for stream in ("vision", "audio"):
        lines.append(f"### {stream.capitalize()} — pre-registered paired comparisons")
        lines.append("")
        lines.append("| A - B | point diff (pp) | 95% CI (pp) | v2.5 screening row / classification |")
        lines.append("|---|---:|---:|---|")
        for c in boot["comparisons"][stream]:
            cls = classify_comparison(stream, c)
            a_lbl = f"{DISPLAY[c['a']]} †" if c['a'] == "B7" else DISPLAY[c['a']]
            b_lbl = f"{DISPLAY[c['b']]} †" if c['b'] == "B7" else DISPLAY[c['b']]
            lines.append(
                f"| {a_lbl} - {b_lbl} | {fmt_pp(c['diff_pp'])} | "
                f"[{fmt_pp(c['ci_lo_pp'])}, {fmt_pp(c['ci_hi_pp'])}] | {cls} |"
            )
        if stream == "audio":
            lines.append("No audio fixed-F8 run was trained (audio has fixed-F16 and schedule; schedule includes F=32 as a mechanism point, selection eval at F=16).")
        lines.append("")
        lines.append(f"### {stream.capitalize()} — POST-HOC matched-epoch comparison (`post_hoc`, `selection-matched`)")
        lines.append("")
        lines.append("| A - B | B7 last mAP % | B6 last mAP % | last BCE (B7 / B6) | point diff (pp) | 95% CI (pp) | label / classification |")
        lines.append("|---|---:|---:|---:|---:|---:|---|")
        lv = boot["last_variants"][stream]
        for c in boot["post_hoc_comparisons"][stream]:
            a_lv = lv[c["a"]]
            b_lv = lv[c["b"]]
            cls = classify_post_hoc(stream, c)
            lines.append(
                f"| {DISPLAY[c['a']]} - {DISPLAY[c['b']]} | "
                f"{a_lv['point']*100:.2f} [{a_lv['ci_lo']*100:.2f}, {a_lv['ci_hi']*100:.2f}] | "
                f"{b_lv['point']*100:.2f} [{b_lv['ci_lo']*100:.2f}, {b_lv['ci_hi']*100:.2f}] | "
                f"{a_lv['new_bce']:.3f} / {b_lv['new_bce']:.3f} | "
                f"{fmt_pp(c['diff_pp'])} | "
                f"[{fmt_pp(c['ci_lo_pp'])}, {fmt_pp(c['ci_hi_pp'])}] | {cls} |"
            )
        lines.append("")
        lines.append(
            "- Both arms are evaluated at their last epoch (`last.pt`): B7 with its learned "
            "policy masks, B6 fixed-F16 with process-stable random eval masks; paired bootstrap "
            "uses the same 2000 source-bootstrap weight draws as the main table (AP recomputed "
            "inside every replicate). B7_last vs B6_last is selection-matched because both "
            "arms are scored at the same final epoch rather than through asymmetric best-epoch "
            "selection. Late epochs overfit (logit overconfidence; vision BCE ~0.7 at the "
            "last epoch for both B6 and B7)."
        )
        lines.append("")
        lines.append(f"### {stream.capitalize()} — supporting headroom contrasts (descriptive, post hoc)")
        lines.append("")
        lines.append("| A - B | point diff (pp) | 95% CI (pp) |")
        lines.append("|---|---:|---:|")
        for c in boot["extra_comparisons"][stream]:
            lines.append(
                f"| {DISPLAY[c['a']]} - {DISPLAY[c['b']]} | {fmt_pp(c['diff_pp'])} | "
                f"[{fmt_pp(c['ci_lo_pp'])}, {fmt_pp(c['ci_hi_pp'])}] |"
            )
        lines.append("")

    # Interpretation helpers
    def comp(stream, a, b, table="comparisons"):
        return next(c for c in boot[table][stream] if c["a"] == a and c["b"] == b)

    lines.append("## 3. Interpretation (blunt; one seed = screen only, no publication claim)")
    lines.append("")
    lines.append("### Does sparse adaptation improve acquisition?")
    for stream in ("vision", "audio"):
        b6s = [comp(stream, a, b) for a, b in [
            ("B6_F16", "B2"), ("B6_F8", "B2"), ("B6_sched", "B2")
        ] if a in rows[stream]]
        b6b1 = [comp(stream, a, b) for a, b in [
            ("B6_F16", "B1"), ("B6_F8", "B1"), ("B6_sched", "B1")
        ] if a in rows[stream]]
        s = "; ".join(
            f"{a}-B2 {fmt_pp(c['diff_pp'])} pp [{fmt_pp(c['ci_lo_pp'])}, {fmt_pp(c['ci_hi_pp'])}]"
            for (a, _), c in zip([(x["a"], x["b"]) for x in b6s], b6s)
        )
        s2 = "; ".join(
            f"{c['a']}-B1 {fmt_pp(c['diff_pp'])} pp [{fmt_pp(c['ci_lo_pp'])}, {fmt_pp(c['ci_hi_pp'])}]"
            for c in b6b1
        )
        b2b1 = comp(stream, "B2", "B1")
        lines.append(
            f"- **{stream}**: sparse CoW vs B2 (strong zero-fork register+LoRA): {s}. "
            f"vs B1 (register only): {s2}. B2-B1 = {fmt_pp(b2b1['diff_pp'])} pp "
            f"[{fmt_pp(b2b1['ci_lo_pp'])}, {fmt_pp(b2b1['ci_hi_pp'])}]. "
            "So sparse forks beat register-only B1 by the same margin that zero-fork LoRA B2 "
            "already achieves; against B2 the sparse point estimates are negative/zero and all "
            "fall in the **< +0.5 pt weak sparse adaptation** row. No evidence that sparse forks "
            "improve acquisition over strong zero-fork LoRA."
        )
    lines.append("")
    lines.append("### Do sparse forks beat protected memory (B3) or appended patches (B4)?")
    for stream in ("vision", "audio"):
        b3b2 = comp(stream, "B3", "B2")
        b3b6 = comp(stream, "B3", "B6_F16")
        b4b6 = comp(stream, "B4", "B6_F16")
        cow_b3 = (-b3b6["diff_pp"], -b3b6["ci_hi_pp"], -b3b6["ci_lo_pp"])
        cow_b4 = (-b4b6["diff_pp"], -b4b6["ci_hi_pp"], -b4b6["ci_lo_pp"])
        b3pct = (rows[stream]["B3"]["trainable_params_without_policy"] /
                 rows[stream]["B6_F16"]["trainable_params_without_policy"] - 1.0) * 100.0
        lines.append(
            f"- **{stream}**: B3-B2 {fmt_pp(b3b2['diff_pp'])} pp "
            f"[{fmt_pp(b3b2['ci_lo_pp'])}, {fmt_pp(b3b2['ci_hi_pp'])}]. "
            f"At matched additional live states (17/layer): CoW F16 - B3 = "
            f"{fmt_pp(cow_b3[0])} pp [{fmt_pp(cow_b3[1])}, {fmt_pp(cow_b3[2])}]; "
            f"CoW F16 - B4 = {fmt_pp(cow_b4[0])} pp [{fmt_pp(cow_b4[1])}, {fmt_pp(cow_b4[2])}]. "
            f"B3 trainable params are +{b3pct:.1f}% vs B6 F16 (accepted <=15% tolerance). "
            "All CIs include 0; CoW is not >= comparator with CI excluding 0, so the "
            "**protected memory/appended copies matching CoW → architectural advantage "
            "unestablished** row applies. B3 has slightly higher point mAP than CoW in both "
            "streams, but the differences are small and uncertain."
        )
    lines.append("")
    lines.append("### Is learned allocation better than random?")
    for stream in ("vision", "audio"):
        b7f = comp(stream, "B7", "B6_F16")
        b7s = comp(stream, "B7", "B6_sched")
        ph = boot["post_hoc_comparisons"][stream][0]
        lv = boot["last_variants"][stream]
        a_lv, b_lv = lv[ph["a"]], lv[ph["b"]]
        ch = rows[stream]["B7"]["exact_proxy_corr"]
        fork_diff = abs(rows[stream]["B7"]["realised_fork_count_mean"] - 16.0)
        lines.append(
            f"- **{stream}**: original (asymmetric best-epoch) B7-B6 fixed-F16 "
            f"{fmt_pp(b7f['diff_pp'])} pp [{fmt_pp(b7f['ci_lo_pp'])}, {fmt_pp(b7f['ci_hi_pp'])}]; "
            f"B7-B6 schedule {fmt_pp(b7s['diff_pp'])} pp "
            f"[{fmt_pp(b7s['ci_lo_pp'])}, {fmt_pp(b7s['ci_hi_pp'])}] — **selection artefact** "
            "(B7 excluded warm-up epochs from best-epoch selection while B6/all other arms "
            "selected over all epochs; these numbers are kept visible but withdrawn as an "
            "allocation effect). "
            f"Matched last-epoch post-hoc comparison (`post_hoc`, `selection-matched`): "
            f"B7(last) - B6 fixed-F16(last) = {fmt_pp(ph['diff_pp'])} pp "
            f"[{fmt_pp(ph['ci_lo_pp'])}, {fmt_pp(ph['ci_hi_pp'])}] "
            f"(B7 {a_lv['point']*100:.2f}% vs B6 {b_lv['point']*100:.2f}%). "
            "Learned allocation is **statistically indistinguishable from random placement at "
            "matched epochs**, and the policy is inert: on the same checkpoint, learned-policy "
            "vs paired-random vs zero-fork masks give the same mAP/BCE, and policy fit R² is "
            "1.8% vision / 0.8% audio (`b7_diagnosis.md`). Per the v2.5 table row 'learned "
            "selection fails to beat random: report selector failure independently'; it does "
            "not rescue the architectural claim. "
            f"Realised forks B7 {rows[stream]['B7']['realised_fork_count_mean']:.3f} vs B6 "
            f"16.000 (|diff|={fork_diff:.3f} fork). "
            f"B7 policy parameters {rows[stream]['B7']['policy_params']:,}; recorded "
            f"exact-proxy target correlation {ch:.3f} (single small sample, no tuning). "
            "Late epochs overfit (logit overconfidence; BCE ~0.7 at the last epoch for both "
            "B6 and B7 vision; audio last-epoch BCE ~0.43)."
        )
    lines.append("")
    lines.append("### Is there adaptation headroom in vision and audio (B8, B2 vs B0/B1)?")
    for stream in ("vision", "audio"):
        b2b0 = comp(stream, "B2", "B0")
        b2b1 = comp(stream, "B2", "B1")
        b1b0 = comp(stream, "B1", "B0")
        b8b2 = comp(stream, "B8", "B2")
        b8b0 = comp(stream, "B8", "B0", "extra_comparisons")
        b8b1 = comp(stream, "B8", "B1", "extra_comparisons")
        if stream == "vision":
            lines.append(
                f"- **vision**: B2-B0 = {fmt_pp(b2b0['diff_pp'])} pp "
                f"[{fmt_pp(b2b0['ci_lo_pp'])}, {fmt_pp(b2b0['ci_hi_pp'])}]; "
                f"B2-B1 = {fmt_pp(b2b1['diff_pp'])} pp "
                f"[{fmt_pp(b2b1['ci_lo_pp'])}, {fmt_pp(b2b1['ci_hi_pp'])}]; "
                f"B1-B0 = {fmt_pp(b1b0['diff_pp'])} pp "
                f"[{fmt_pp(b1b0['ci_lo_pp'])}, {fmt_pp(b1b0['ci_hi_pp'])}]. "
                f"B8 (full private adaptation, practical reference not upper bound) - B2 = "
                f"{fmt_pp(b8b2['diff_pp'])} pp [{fmt_pp(b8b2['ci_lo_pp'])}, {fmt_pp(b8b2['ci_hi_pp'])}]; "
                f"B8-B0 = {fmt_pp(b8b0['diff_pp'])} pp "
                f"[{fmt_pp(b8b0['ci_lo_pp'])}, {fmt_pp(b8b0['ci_hi_pp'])}]; "
                f"B8-B1 = {fmt_pp(b8b1['diff_pp'])} pp "
                f"[{fmt_pp(b8b1['ci_lo_pp'])}, {fmt_pp(b8b1['ci_hi_pp'])}]. "
                "Vision has a clear adaptation gain from register+LoRA (B2 > B0/B1), but full "
                "private adaptation B8 gives no positive headroom over B2 and is only ~marginal "
                "over frozen B0; B8 is not an upper bound, yet it shows no extra acquisition "
                "headroom being left on the table by B2."
            )
        else:
            lines.append(
                f"- **audio**: B0 > B1: B1-B0 = {fmt_pp(b1b0['diff_pp'])} pp "
                f"[{fmt_pp(b1b0['ci_lo_pp'])}, {fmt_pp(b1b0['ci_hi_pp'])}] "
                "(register-only **hurts readout** relative to the frozen pooled head; report this "
                "readout effect separately from adaptation). B2-B1 = "
                f"{fmt_pp(b2b1['diff_pp'])} pp [{fmt_pp(b2b1['ci_lo_pp'])}, {fmt_pp(b2b1['ci_hi_pp'])}] "
                "(LoRA recovers part of the register loss) but B2-B0 = "
                f"{fmt_pp(b2b0['diff_pp'])} pp [{fmt_pp(b2b0['ci_lo_pp'])}, {fmt_pp(b2b0['ci_hi_pp'])}] "
                "(point estimate still below frozen pooled; CI includes 0). B8-B2 = "
                f"{fmt_pp(b8b2['diff_pp'])} pp [{fmt_pp(b8b2['ci_lo_pp'])}, {fmt_pp(b8b2['ci_hi_pp'])}]; "
                f"B8-B0 = {fmt_pp(b8b0['diff_pp'])} pp "
                f"[{fmt_pp(b8b0['ci_lo_pp'])}, {fmt_pp(b8b0['ci_hi_pp'])}]; "
                f"B8-B1 = {fmt_pp(b8b1['diff_pp'])} pp "
                f"[{fmt_pp(b8b1['ci_lo_pp'])}, {fmt_pp(b8b1['ci_hi_pp'])}]. "
                "Audio shows no positive adaptation headroom over the frozen pooled readout; "
                "readout choice dominates, adaptation over B1 does not reach B0, and sparse "
                "forks add nothing over B2."
            )
    lines.append("")
    lines.append(
        "**Bottom line (negative results stated plainly):** one seed only, screen not agreement: "
        "sparse CoW forks do not improve new-class acquisition over the strong zero-fork "
        "register+LoRA baseline B2 in vision or audio; they match protected memory/appended "
        "patches (no architectural advantage established); learned allocation is statistically "
        "indistinguishable from random placement at matched epochs and the policy is inert "
        "(original B7 gap was a selection artefact; learned selection fails to beat random — "
        "report selector failure independently); "
        "full private adaptation B8 is not better than B2 (and in audio is worse than B0); "
        "vision adaptation helps mainly through LoRA/register (B2 > B0), while audio's frozen "
        "pooled head beats register-only B1. **No publication claim from this single-seed screen.**"
    )
    lines.append("")
    lines.append("## 4. Figures")
    lines.append("")
    descs = {
        "fig1_acquisition_vs_realised_additional_states.png": (
            "Acquisition (new mAP % with 95% CI) vs additional live states/layer "
            "(state-count convention; coincident points offset slightly for visibility; B8=0 "
            "additional states by single-pass convention, 196 realised private forks)."
        ),
        "fig2_acquisition_vs_functional_p95_latency.png": (
            "Acquisition vs G2 functional-forward batch-1 p95 latency (log ms; NOT deployment "
            "latency). Open markers separately mark G1b optimised CoW mechanism points "
            "(addendum F0/F16; main-campaign F8; B7 random-F16 proxy only)."
        ),
        "fig3_acquisition_vs_deployment_memory.png": (
            "Acquisition vs total deployment parameter bytes (MB) and peak training memory "
            "(GB); B0 peak memory was not measured on GPU (CPU fallback)."
        ),
        "fig4_frozen_vs_packed_latency_decomposition.png": (
            "G1 packed F=0 component timers (G1 bench_g1.json) and G1b torch.profiler "
            "wall/GPU-busy/idle decomposition with kernel counts (profile_summary.json)."
        ),
        "fig5_historical_prediction_drift.png": (
            "Historical phase-1 logit drift (mean and max abs) across arms on log scale; "
            "all arms evaluated in fp32 on the fixed default_rng(0) 500-input subset; "
            "noise-floor tolerance 1e-3 shown (vision P=1 plain-vs-versioned fp32 floor 4.3e-5)."
        ),
        "fig6_incremental_cost_vs_fork_count.png": (
            "G1b incremental p95 ratio vs fork count F (P=5 main campaign) and vs number of "
            "phases P (p_sweep F=0/16), eager-frozen reference, with 1.3x cap line."
        ),
        "fig7_historical_exposure_vs_transfer_headroom.png": (
            "G3 structural historical exposure (left; H1 actual read fraction, 5% low-exposure "
            "threshold) vs G2 acquisition-gap proxies for potential transfer headroom (right; "
            "95% CIs). G3 training was not run; no simulated data."
        ),
    }
    for fname in fig_files:
        lines.append(f"### {fname}")
        lines.append("")
        lines.append(f"![{fname}](figures/{fname})")
        lines.append("")
        lines.append(descs.get(fname, ""))
        lines.append("")
    lines.append(
        "All figure data sources and the script commit/sha256 are in "
        "`figures/manifest.json`; the script is `experiments/G2_headroom/analyze.py`."
    )
    lines.append("")
    lines.append("## 5. Compute ledger and 40 GPU-h guard")
    lines.append("")
    lines.append("### G2 per-run GPU-h (from `experiments/results.jsonl` records)")
    lines.append("")
    lines.append("| run_id | stage | status | hardware | GPU-h | wall s / note |")
    lines.append("|---|---|---|---|---:|---|")
    def gpu_h_of(r):
        if not is_gpu_record(r):
            return 0.0
        return float(r.get("duration_sec") or 0.0) / 3600.0
    for r in ledger["stage_a_runs"]:
        lines.append(
            f"| `{r['run_id']}` | Stage A | {r.get('status')} | {r.get('hardware')} | "
            f"{gpu_h_of(r):.6f} | {float(r.get('duration_sec') or 0):.1f} s |"
        )
    for r in ledger["stage_b_runs"]:
        note = f"{float(r.get('duration_sec') or 0):.1f} s"
        if not is_gpu_record(r):
            note += " (CPU fallback; 0 GPU-h)"
        if r.get("run_id") == INVALID_DUPLICATE:
            note += "; INVALID_CONFIG duplicate (scores sha same as B6 schedule); excluded from tables/figures"
        if r.get("status") != "ok":
            note += f"; {r.get('notes', '')[:70]}"
        lines.append(
            f"| `{r['run_id']}` | Stage B | {r.get('status')} | {r.get('hardware')} | "
            f"{gpu_h_of(r):.6f} | {note} |"
        )
    n_cpu_other = len(ledger["other_g2_cpu_runs"])
    wall_cpu_other = sum(float(r.get("duration_sec") or 0.0) for r in ledger["other_g2_cpu_runs"])
    lines.append(
        f"| {n_cpu_other} other Stage A CPU smoke/small runs | Stage A | mixed | cpu | 0.000000 | "
        f"{wall_cpu_other:.1f} s wall total; 0 GPU-h |"
    )
    lines.append(
        f"| **Stage A GPU subtotal** | | | | **{ledger['stage_a_gpu_h']:.6f}** | includes failed retention_audio 0.1483 + B7 target timing 0.0168 |"
    )
    lines.append(
        f"| **Stage B GPU subtotal** | | | | **{ledger['stage_b_gpu_h']:.6f}** | includes failed pre-resume attempts and INVALID_CONFIG duplicate 0.8112 |"
    )
    lines.append(
        f"| **G2 total GPU-h** | | | | **{ledger['g2_total_gpu_h']:.6f}** | Stage A + Stage B |"
    )
    lines.append("")
    lines.append(
        "Failed/invalid runs excluded from arm tables but retained in the ledger: "
        f"`{INVALID_DUPLICATE}` (INVALID_CONFIG duplicate vision B6 fixed-F16, 0.811194 GPU-h, "
        "same dev-scores sha256 as the valid B6 schedule config; excluded); "
        "failed pre-resume vision B0 (`...-0748_stageB_q1_01_visionB0_s0`, 0.0306), vision B6 "
        "schedule (`...-0748_stageB_q2_01_visionB6_sched_s0`, 0.7972), audio B0 "
        "(`...-1010_stageB_q1_06_audioB0_s0`, 0.0237); Stage A retention_audio failed threshold "
        "on versioned fp32 (0.1483, packed bitwise accepted by decision); CPU fallback B0 "
        "vision/audio (0 GPU-h; 2067.5/3428.7 s wall). Earlier failed CPU smoke runs "
        "(`...-0347_visionB0_s0_smoke`, `...-0351_visionB7_s0_smoke`) are in the ledger CSV with "
        "0 GPU-h."
    )
    lines.append("")
    lines.append("### Cumulative ledger vs 40 GPU-h guard")
    lines.append("")
    lines.append("| component | GPU-h (computed / nominal) | source / note |")
    lines.append("|---|---:|---|")
    lines.append(
        f"| G1 (E02b packed) | {ledger['e02b_gpu_h']:.6f} computed; nominal 0.40 | "
        f"results.jsonl E02b CUDA records (main campaign {ledger['e02b_main_gpu_h']:.6f}); "
        "brief/G1 report nominal ~0.40 |"
    )
    lines.append(
        f"| G1b optimisation | {ledger['g1b_gpu_h']:.6f} | results.jsonl G1b CUDA records (matches 3.514 report) |"
    )
    lines.append(
        f"| G2 Stage A timing/smokes | {ledger['stage_a_gpu_h']:.6f} | results.jsonl G2 Stage A CUDA records |"
    )
    lines.append(
        f"| G2 Stage B | {ledger['stage_b_gpu_h']:.6f} | results.jsonl G2 Stage B CUDA records (matches 11.97 report) |"
    )
    lines.append(
        f"| G3 prep timing | {ledger['g3_gpu_h_ledger']:.6f} ledger; nominal ~0.1 | "
        f"{ledger['g3_gpu_records']} G3 GPU timing records have duration_sec=0.0 in results.jsonl; "
        "G3_prep report nominal ~0.1 |"
    )
    lines.append(
        f"| **Cumulative guard (G1 nominal 0.40 + G1b + G2 + G3 nominal 0.1)** | "
        f"**{ledger['guard_nominal_gpu_h']:.6f}** | 40 GPU-h limit; remaining "
        f"{ledger['guard_remaining_nominal_gpu_h']:.6f} GPU-h |"
    )
    lines.append(
        f"| Cumulative using results.jsonl-only G1 (0.3434) and G3 ledger 0.0000 | "
        f"{ledger['guard_ledger_only_gpu_h']:.6f} | strict ledger-only lower bound; remaining "
        f"{ledger['guard_remaining_ledger_only_gpu_h']:.6f} GPU-h |"
    )
    lines.append(
        f"| E03c snapshot validation (reported separately) | {ledger['e03c_gpu_h']:.6f} | "
        "not part of the G1/G2 40 GPU-h guard; full run 2866.5 s |"
    )
    lines.append("")
    lines.append("## Problems and corrections")
    lines.append("")
    ph_v = boot["post_hoc_comparisons"]["vision"][0]
    ph_a = boot["post_hoc_comparisons"]["audio"][0]
    lv_v = boot["last_variants"]["vision"]
    lv_a = boot["last_variants"]["audio"]
    lines.append(
        "- **2026-12-19 — B7 selection-protocol asymmetry (correction; analysis only, no "
        "retraining).** *Cause:* the orchestrator introduced an asymmetry by accepting review "
        "finding 8 for B7 only: B7's warm-up epochs were excluded from best-epoch selection "
        "(`src/cow/train/phase2.py:965-969`, `:854-856`, `:1095`), while B6 and all other arms "
        "selected over all epochs; B7 warm-up dev evaluation also used an unfitted policy mask. "
        "B7 fixed-F16 was thereby scored at a late overconfident epoch (vision epoch 14) while "
        "B6 selected its early best epoch (vision epoch 0). The originally reported B7-B6 = "
        "-2.61 pp (vision) / -0.41 pp (audio) are selection artefacts, not allocation effects; "
        "the statement 'learned allocation loses to random (-2.6 pp)' is withdrawn (original "
        "numbers kept visible above, labelled selection artefact). *Correction:* post-hoc "
        "matched last-epoch comparison (`post_hoc`, `selection-matched`) from `last.pt` dev "
        "scores (`*_dev_scores_last.npz` + sha256): vision B7 "
        f"{lv_v['B7_last']['point']*100:.2f}% vs B6 {lv_v['B6_F16_last']['point']*100:.2f}% = "
        f"{fmt_pp(ph_v['diff_pp'])} pp [{fmt_pp(ph_v['ci_lo_pp'])}, {fmt_pp(ph_v['ci_hi_pp'])}]; "
        f"audio B7 {lv_a['B7_last']['point']*100:.2f}% vs B6 "
        f"{lv_a['B6_F16_last']['point']*100:.2f}% = {fmt_pp(ph_a['diff_pp'])} pp "
        f"[{fmt_pp(ph_a['ci_lo_pp'])}, {fmt_pp(ph_a['ci_hi_pp'])}]. Learned allocation is "
        "statistically indistinguishable from random placement at matched epochs and the policy "
        "is inert (policy vs paired-random vs zero-fork masks give the same mAP/BCE; policy fit "
        "R² 1.8% vision / 0.8% audio; `b7_diagnosis.md`), per the v2.5 table row 'learned "
        "selection fails to beat random: report selector failure independently'. Late epochs "
        "overfit (logit overconfidence; vision BCE ~0.7 at the last epoch for both B6 and B7). "
        "ALL arms select on best dev mAP over all epochs except original B7 (excluded warm-up). "
        "Future runs use symmetric `--select-window {all,main_only}` default `all` for every "
        "arm including B7; B7 warm-up dev evaluation uses the fixed random eval mask so warm-up "
        "epochs are comparable; existing per-arm behaviour is reproducible via `main_only` for "
        "B7. No retraining."
    )
    lines.append("")
    lines.append("## 6. Problems, deviations and caveats")
    lines.append("")
    lines.append(
        "1. **Historical-retention re-measurement (non-CoW arms):** the pre-fix non-CoW "
        "history rows (vision/audio B1 and B3, vision B4; recorded 0.75 drift, equality 0 from "
        "the mixed bf16/fp32 history block) are superseded. Vision and audio checkpoints for "
        "B0, B1, B3 and B4 were re-evaluated under the fixed history path (fp32, autocast off, "
        "fixed `default_rng(0)` 500-input subset, deployed-model phase-1 logits vs intact "
        "`plain_forward`). All eight rows have prediction agreement 1.0 and noise-floor "
        "equality (tol 1e-3) 1.0, with drift mean <=1.06e-5; drift max is vision B0/B1/B3 "
        "4.39e-5 and B4 1.20e-4, audio B0/B1/B3 2.02e-4 and B4 1.03e-4. Vision B0/B1/B3 max "
        "exceeds the single-input P=1 plain-vs-versioned fp32 floor (4.29e-5) by 2.2%, and B4 "
        "by 2.8x. Diagnosis on the same fixed 500 inputs (`history_noncoh_diagnosis.json`, "
        "same batched history protocol): the versioned P=1 old-reader floor is 1.14e-4 vision "
        "/ 9.54e-5 audio; B4 fork vs no-fork is 1.20e-4 vs 1.14e-4 vision and 1.03e-4 vs "
        "9.54e-5 audio, and perturbing all adapter/private parameters leaves B4 old-reader "
        "logits bitwise identical (max diff 0.0), so old queries/keys do not read private "
        "keys. B0 (no adapter read path) and B3 (memory tokens only in the phase-2 key set) "
        "reproduce the base-path fp32 op-order difference; audio base-path 2.02e-4 is "
        "identical across B0/B1/B3 and independent of adapter/memory/LoRA. Residual drift is "
        "fp32 implementation/reduction-order noise (consistent with Stage A versioned fp32 "
        "<=1.8e-4, fp64 <=7.8e-7), not a read-map effect; B3/B4 retention does not fail."
    )
    lines.append(
        "2. **Historical macro-mAP subsets aligned:** all 19 valid arms now use the fixed "
        "`default_rng(0)` 500-input subset in `eval_<run_id>.json`; previous non-CoW "
        "first-500 `metrics.json` values are superseded, so history mAP is directly "
        "comparable across arms (vision 77.45%, audio 53.67%)."
    )
    lines.append(
        "3. **B0 CPU fallback / peak memory:** both B0 valid runs ran on CPU after GPU indexing "
        "bugs (wall 2067.5 s vision, 3428.7 s audio, 0 GPU-h); `peak_memory_bytes=0` means "
        "not measured on GPU, not zero memory. B0 eval/npz recompute differs from metrics.json "
        "by 6.4e-7 mAP (within the 1e-4 reproduction check)."
    )
    lines.append(
        "4. **Stage A retention decision:** packed path is bitwise on audio and at the fp32 "
        "P=1 noise floor on vision; the versioned fp32 path differs by up to 1.77e-4 for B8 "
        "(fp64 <=7.8e-7), which triggered the `failed` status in the Stage A retention_audio "
        "record; accepted by stageB_decisions.md, no read-rule violation."
    )
    lines.append(
        "5. **B3 capacity:** m=16 matched additional live states 17/layer to B6 F16; trainable "
        "params are +6.7% vision / +12.2% audio vs B6 F16 (accepted <=15% tolerance)."
    )
    lines.append(
        "6. **B4 implementation:** appended patches at same positions; registry `cow=False`; "
        "no packed/optimised implementation, no deployment latency claim. B3/B8 likewise "
        "have no packed/optimised implementation in G1b."
    )
    lines.append(
        "7. **B5:** equivalence check only (not trained twice); Stage A max |B6-B5| = "
        "1.19e-6 vision / 1.04e-7 audio. No B5 row in arm tables."
    )
    lines.append(
        "8. **B7 targets:** policy-target cost is charged to B7 (run `policy_target_wall_s` "
        "reported; Stage A measured planned-subset targets 42.5 s/0.0118 GPU-h vision and "
        "18.0 s/0.0050 GPU-h audio). Exact-vs-proxy target correlation is low and variable "
        "(Stage A 0.115 vision/0.080 audio; full-run metrics 0.021 vision/0.320 audio; small "
        "sample, no tuning). Original B7 best-epoch selection was asymmetric; the original "
        "B7-B6 gap is a selection artefact and at matched last epochs learned allocation is "
        "statistically indistinguishable from random placement with an inert policy (see "
        "Problems and corrections)."
    )
    lines.append(
        "9. **G1b latency attribution:** G1b ratios are optimised-path mechanism benchmarks "
        "(phase-1+adapter fixture, policy stand-in, P=5) with eager-frozen and graph-captured "
        "frozen references kept separate; addendum `frozen_graph` is 0.50x vision/0.46x audio "
        "eager frozen, so like-for-like ratios are larger and vision fails 1.3x at F=0/F=16; "
        "audio passes only at F=0. Addendum only measured F=0/16; vision B6 F8 has eager "
        "reference only. B7 learned masks/policy are not in G1b (random F=16 proxy only). "
        "No deployment latency is claimed for B3/B4/B8 or for any trained G2 checkpoint."
    )
    lines.append(
        "10. **G3 exposure/timing:** G3 training was not run; exposure JSONs are structural "
        "pre-outcome prefix properties (vision F2=16/32: 8.16%/16.33%; audio F2=16/32: "
        "3.23% (low-exposure flag, below 5%)/6.45%). G3 timing records have duration_sec=0.0 "
        "in results.jsonl, so the ~0.1 GPU-h in the guard table is the G3_prep report nominal."
    )
    lines.append(
        "11. **S1 dependence:** G2 dev items are unique images/clips, so the S1 multiway "
        "bootstrap with one source per observation reduces to an example-level Bayesian "
        "bootstrap; no shared-source IDs exist in the G2 dev inputs. CIs are dev sampling "
        "uncertainty only (one seed, one class order; no seed/cross-order uncertainty)."
    )
    lines.append("")
    text = "\n".join(lines) + "\n"
    (EXP_DIR / "report.md").write_text(text)


def main():
    setup_mpl()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rows, validation, records = build_arm_rows()
    boot = build_bootstrap(rows)
    ledger = compute_ledger(records)
    ledger["_records"] = records
    # Save results JSON (without huge class_names duplication is fine)
    out_json = {
        "seed": SEED,
        "n_boot": N_BOOT,
        "validation": validation,
        "dependence": boot["dependence"],
        "variants": boot["variants"],
        "comparisons": boot["comparisons"],
        "extra_comparisons": boot["extra_comparisons"],
        "post_hoc_comparisons": boot["post_hoc_comparisons"],
        "last_variants": boot["last_variants"],
        "per_arm": rows,
        "ledger": {
            k: v for k, v in ledger.items()
            if k not in ("_records", "stage_a_runs", "stage_b_runs", "other_g2_cpu_runs")
        },
    }
    with open(EXP_DIR / "analysis_results.json", "w") as f:
        json.dump(out_json, f, indent=2, sort_keys=True, default=str)
    save_csvs(rows, boot, ledger)

    main_idx, add_idx, p_idx, profile = load_g1b_tables()
    g1_bench = json.load(open(G1_BENCH))

    fig_files = [
        "fig1_acquisition_vs_realised_additional_states.png",
        "fig2_acquisition_vs_functional_p95_latency.png",
        "fig3_acquisition_vs_deployment_memory.png",
        "fig4_frozen_vs_packed_latency_decomposition.png",
        "fig5_historical_prediction_drift.png",
        "fig6_incremental_cost_vs_fork_count.png",
        "fig7_historical_exposure_vs_transfer_headroom.png",
    ]
    fig1_acquisition_vs_states(rows, boot, FIG_DIR / fig_files[0])
    fig2_acquisition_vs_latency(rows, boot, main_idx, add_idx, FIG_DIR / fig_files[1])
    fig3_acquisition_vs_memory(rows, FIG_DIR / fig_files[2])
    fig4_latency_decomposition(g1_bench, profile, FIG_DIR / fig_files[3])
    fig5_historical_drift(rows, FIG_DIR / fig_files[4])
    fig6_incremental_cost_vs_forks(main_idx, p_idx, FIG_DIR / fig_files[5])
    exposures = fig7_exposure_vs_headroom(rows, boot, FIG_DIR / fig_files[6])

    try:
        script_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        script_commit = "unknown"
    script_sha = sha256_file(Path(__file__).resolve())
    manifest = {
        "script": "experiments/G2_headroom/analyze.py",
        "script_commit": script_commit,
        "script_sha256": script_sha,
        "seed": SEED,
        "n_boot": N_BOOT,
        "dependence_unit": {
            "vision": "one COCO dev image (image_id) per observation; unique IDs",
            "audio": "one FSD50K dev clip (filename) per observation; unique IDs",
        },
        "bootstrap_method": boot["dependence"]["vision"]["method"],
        "figures": [
            {
                "file": f"figures/{fig_files[0]}",
                "title": "acquisition vs realised additional states",
                "data_sources": [
                    "experiments/G2_headroom/runs/<run_id>/metrics.json (additional_live_states_per_layer, peak_memory_bytes)",
                    "experiments/G2_headroom/eval_<run_id>.json (realised_fork_count_mean, additional_live_states_per_layer)",
                    "/data/hadar/n9-cow/results/G2/<run_id>_dev_scores.npz (mAP + bootstrap CIs)",
                ],
            },
            {
                "file": f"figures/{fig_files[1]}",
                "title": "acquisition vs measured p95 latency (G2 functional + G1b optimised CoW points separately)",
                "data_sources": [
                    "experiments/G2_headroom/runs/<run_id>/metrics.json (functional_forward_batch1_p95_ms_arm)",
                    "experiments/G1b_optimization/results/G1b_optimization_20261219-0902_frozengraph_latency.json",
                    "experiments/G1b_optimization/results/G1b_optimization_20261219-0533_bench_g1b_main_latency.json",
                    "/data/hadar/n9-cow/results/G2/<run_id>_dev_scores.npz (new mAP)",
                ],
            },
            {
                "file": f"figures/{fig_files[2]}",
                "title": "acquisition vs deployment parameter bytes and peak memory",
                "data_sources": [
                    "experiments/G2_headroom/runs/<run_id>/metrics.json (total_deployment_param_bytes_fp32, peak_memory_bytes)",
                    "/data/hadar/n9-cow/results/G2/<run_id>_dev_scores.npz (new mAP)",
                ],
            },
            {
                "file": f"figures/{fig_files[3]}",
                "title": "frozen vs packed latency decomposition (G1 component timers + G1b profile)",
                "data_sources": [
                    "experiments/E02b_packed/results/g1_20261217-1530/bench_g1.json (component_timers_F0)",
                    "experiments/G1b_optimization/results/G1b_optimization_20261219-0509_profile_profile_summary.json",
                ],
            },
            {
                "file": f"figures/{fig_files[4]}",
                "title": "historical prediction drift across arms",
                "data_sources": [
                    "experiments/G2_headroom/eval_<run_id>.json history_metrics (all arms B0-B8, fixed rng(0) 500 subset, fp32)",
                ],
            },
            {
                "file": f"figures/{fig_files[5]}",
                "title": "incremental cost vs fork count (G1b P/F data)",
                "data_sources": [
                    "experiments/G1b_optimization/results/G1b_optimization_20261219-0533_bench_g1b_main_latency.json",
                    "experiments/G1b_optimization/results/G1b_optimization_20261219-0815_p_sweep_latency.json",
                ],
            },
            {
                "file": f"figures/{fig_files[6]}",
                "title": "historical exposure (G3_prep) vs potential transfer headroom (G2 acquisition gaps)",
                "data_sources": [
                    "experiments/G3_prep/exposure_prefix_vision_f216.json",
                    "experiments/G3_prep/exposure_prefix_vision_f232.json",
                    "experiments/G3_prep/exposure_prefix_audio_f216.json",
                    "experiments/G3_prep/exposure_prefix_audio_f232.json",
                    "/data/hadar/n9-cow/results/G2/<run_id>_dev_scores.npz (G2 gaps with 95% CIs)",
                ],
            },
        ],
        "tables": [
            "per_arm_metrics.csv", "per_class_ap.csv", "paired_comparisons.csv",
            "compute_ledger.csv", "analysis_results.json",
        ],
        "results_jsonl": "experiments/results.jsonl",
        "class_names_source": "experiments/E01_compositions/streams.json (inc1 role)",
        "valid_run_ids": {stream: [rid for _, _, _, rid in VALID_RUNS[stream]] for stream in ("vision", "audio")},
        "post_hoc_last_scores": {
            stream: {
                f"{variant}_last": f"/data/hadar/n9-cow/results/G2/{rid}_dev_scores_last.npz"
                for variant, _, _, rid in VALID_RUNS[stream]
                if variant in LAST_COMPARISON[stream]
            }
            for stream in ("vision", "audio")
        },
        "excluded_invalid_config_run_id": INVALID_DUPLICATE,
    }
    with open(FIG_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    write_report(rows, boot, ledger, exposures, fig_files, manifest)
    print("wrote", EXP_DIR / "report.md", "and figures/manifest.json")


if __name__ == "__main__":
    main()
