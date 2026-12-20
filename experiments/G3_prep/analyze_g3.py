#!/usr/bin/env python3
"""G3 decisive-pilot analysis: paired S1 bootstrap, exposure, negative transfer,
secondary fixed-checkpoint route-swap, and the pre-registered stop rule.

CPU only, deterministic, seed 0.  Reads only:
  - experiments/G3_prep/runs/<run_id>/{config.json,metrics.json}
  - /data/hadar/n9-cow/results/G3/<run_id>_dev_scores.npz

Bootstrap: identical paired dev examples; AP recomputed inside each of 2000
replicates using the S1 multiway/pigeonhole source-level Bayesian bootstrap
with one image-id source per dev item (the same construction as
experiments/G2_headroom/analyze.py); paired arms share identical weight draws.

Nothing here tunes a model, selects a comparison post hoc, or changes any
decision: the comparison list and stop rule are fixed before results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cow.stats import (
    iter_pigeonhole_weights,
    prepare_ap,
    source_codes_from_lists,
)
from cow.train.metrics import macro_map

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
RESULTS_JSONL = REPO_ROOT / "experiments" / "results.jsonl"

SEED = 0
N_BOOT = 2000
BOOT_CHUNK = 16  # identical chunking to G2_headroom/analyze.py

ARMS = ["H0", "H1", "H2", "H3", "H4", "H5"]
COMPARISONS = [
    ("H1", "H0", "H1 fixed-latest vs H0 base fallback"),
    ("H2", "H0", "H2 global selection vs H0 base fallback"),
    ("H3", "H0", "H3 adaptive per-position vs H0 base fallback"),
    ("H3", "H1", "H3 adaptive per-position vs H1 fixed-latest"),
    ("H3", "H2", "H3 adaptive per-position vs H2 global selection"),
    ("H3", "H4", "H3 adaptive vs H4 shuffled selection (matched count)"),
    ("H3", "H5", "H3 adaptive vs H5 random selection (matched exposure)"),
    ("H1", "H4", "H1 fixed-latest vs H4 shuffled selection"),
    ("H1", "H5", "H1 fixed-latest vs H5 random selection"),
]

STOP_RULE_TEXT = (
    "CONTINUE only if (H1 or H3 > H0 with 95% CI excluding 0) OR "
    "(H3 > H4 and H3 > H5 with CI excluding 0); otherwise STOP."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def percentile_ci(values: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def weighted_macro_ap_chunked(pre, W: np.ndarray, chunk: int = BOOT_CHUNK) -> np.ndarray:
    """S1 weighted macro AP formula (identical to G2_headroom/analyze.py)."""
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


def parse_runs_arg(values) -> dict:
    """Parse explicit ``--runs ARM=run_id ...`` (also comma-separated)."""
    out = {}
    if not values:
        return out
    for value in values:
        for part in str(value).split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise SystemExit(
                    f"invalid --runs entry {part!r}; expected ARM=<run_id>")
            arm, run_id = (x.strip() for x in part.split("=", 1))
            if arm not in ARMS:
                raise SystemExit(
                    f"invalid --runs arm {arm!r}; expected one of {ARMS}")
            if not run_id:
                raise SystemExit(f"empty run_id for --runs {arm}=...")
            if arm in out:
                raise SystemExit(f"duplicate --runs for {arm}")
            out[arm] = run_id
    return out


def discover_runs(runs_dir: Path, mode: str = "real",
                  explicit: dict[str, str] | None = None):
    """Find one vision run per arm H0-H5 with config.json + metrics.json.

    Never selects the latest silently: if an arm has more than one matching run
    it must be named explicitly via ``--runs ARM=<run_id>``; an explicit run id
    must match exactly one discovered record.
    """
    explicit = dict(explicit or {})
    by_arm: dict[str, list[dict]] = {a: [] for a in ARMS}
    for run_dir in sorted(runs_dir.iterdir()):
        cfg_path = run_dir / "config.json"
        met_path = run_dir / "metrics.json"
        if not (cfg_path.exists() and met_path.exists()):
            continue
        try:
            cfg = json.load(open(cfg_path))
            metrics = json.load(open(met_path))
        except Exception:
            continue
        arm = cfg.get("arm") or metrics.get("arm")
        stream = cfg.get("stream") or metrics.get("stream")
        if arm not in ARMS or stream != "vision":
            continue
        smoke = bool(cfg.get("smoke", metrics.get("smoke", False)))
        tiny = bool(cfg.get("tiny_fixture", metrics.get("tiny_fixture", False)))
        if mode == "real" and (smoke or tiny):
            continue
        if mode == "smoke" and not smoke:
            continue
        run_id = cfg.get("run_id") or metrics.get("run_id") or run_dir.name
        by_arm[arm].append({
            "arm": arm, "run_id": run_id, "run_dir": str(run_dir),
            "config": cfg, "metrics": metrics,
        })
    selected = {}
    warnings = []
    for arm in ARMS:
        cands = sorted(by_arm[arm], key=lambda r: r["run_id"])
        if arm in explicit:
            want = explicit[arm]
            match = [c for c in cands if c["run_id"] == want]
            if len(match) != 1:
                raise SystemExit(
                    f"--runs {arm}={want}: expected exactly one matching {mode} "
                    f"vision run, found {len(match)} "
                    f"(available: {[c['run_id'] for c in cands]})")
            selected[arm] = match[0]
            continue
        if not cands:
            continue
        if len(cands) > 1:
            raise SystemExit(
                f"{arm}: {len(cands)} matching {mode} vision runs "
                f"({[c['run_id'] for c in cands]}); refusing to pick latest "
                f"silently -- pass explicit --runs {arm}=<run_id> ...")
        selected[arm] = cands[0]
    return selected, warnings


def validate_reference_runs(selected: dict) -> dict:
    """Fail loudly unless H4/H5 used the same H3 reference run being compared."""
    present = [a for a in ("H4", "H5") if a in selected]
    if not present:
        return {}
    if "H3" not in selected:
        raise SystemExit(
            f"H4/H5 reference verification requires the H3 run in the selection "
            f"(missing H3; H4/H5 reference runs cannot be checked)")
    h3_id = str(selected["H3"]["run_id"])
    checked = {}
    for arm in present:
        rec = selected[arm]
        cfg = rec["config"]
        m = rec["metrics"]
        m_ref = m.get("reference_source_run_id")
        if m_ref is None:
            m_ref = (m.get("selector_stats") or {}).get("reference_source_run_id")
        if m_ref is None:
            m_ref = ((m.get("exposure") or {}).get("selector_stats") or {}).get(
                "reference_source_run_id")
        if str(m_ref) != h3_id:
            raise SystemExit(
                f"{arm} [{rec['run_id']}] metrics reference_source_run_id="
                f"{m_ref!r} != compared H3 run_id {h3_id!r}")
        ref_path = cfg.get("reference")
        if not ref_path:
            raise SystemExit(
                f"{arm} [{rec['run_id']}] config has no reference path; cannot "
                f"verify it used the compared H3 run {h3_id!r}")
        cfg_ref_id = None
        rp = Path(ref_path)
        if rp.exists():
            try:
                with open(rp) as f:
                    cfg_ref_id = json.load(f).get("source_run_id")
            except Exception:
                cfg_ref_id = None
        if not cfg_ref_id:
            cfg_ref_id = rp.parent.name
        if str(cfg_ref_id) != h3_id:
            raise SystemExit(
                f"{arm} [{rec['run_id']}] config reference {ref_path} resolves "
                f"to H3 source_run_id={cfg_ref_id!r} != compared H3 run_id "
                f"{h3_id!r}")
        checked[arm] = {
            "reference_path": str(ref_path),
            "reference_source_run_id": str(cfg_ref_id),
            "h3_run_id": h3_id,
        }
    return checked


H4_H5_EXPOSURE_ASYMMETRY_NOTE = (
    "H4/H5 dev exposure is derived from H3's dev-time counts (reference.json "
    "counts_dev; H5 per-batch target total from H3 counts_dev/rate_dev). This "
    "is a stated asymmetry: H4 and H5 are matched count/exposure controls, not "
    "competitors against H3's selection. Re-scoring H4/H5 under train-derived "
    "exposure counts would require re-running each arm's dev forward with "
    "alternate masks; it is not computed in this CPU-only analysis. Each arm's "
    "own train-realised exposure (including H4/H5) is reported in the exposure "
    "train_realised_* fields."
)


def load_scores(selected: dict, results_dir: Path):
    data = {}
    ref_ids = None
    ref_labels = None
    ref_prefix_sha = None
    ref_elig_sha = None
    validation = {"npz_sha256": {}, "prefix_sha256": {}, "eligibility_sha256": {}}
    for arm, rec in selected.items():
        metrics = rec["metrics"]
        cfg = rec["config"]
        run_id = rec["run_id"]
        npz_path = results_dir / f"{run_id}_dev_scores.npz"
        if not npz_path.exists():
            raise SystemExit(f"missing dev scores npz: {npz_path}")
        sha = sha256_file(npz_path)
        expected = metrics.get("dev_scores_sha256") or cfg.get("dev_scores_sha256")
        if expected and sha != expected:
            raise SystemExit(f"dev scores sha mismatch for {run_id}: {sha} != {expected}")
        z = np.load(npz_path, allow_pickle=True)
        scores = z["scores"].astype(np.float64)
        labels = z["labels"].astype(np.float64)
        ids = np.asarray([str(x) for x in z["item_ids"]])
        assert scores.shape == labels.shape
        assert len(ids) == labels.shape[0]
        if ref_ids is None:
            ref_ids, ref_labels = ids, labels
        else:
            assert np.array_equal(ids, ref_ids), f"item_ids differ for {run_id}"
            assert np.array_equal(labels, ref_labels), f"labels differ for {run_id}"
        psha = cfg.get("phase2_ckpt_sha256") or metrics.get("phase2_ckpt_sha256")
        esha = cfg.get("eligibility_sha256") or metrics.get("eligibility_sha256")
        if ref_prefix_sha is None:
            ref_prefix_sha = psha
        if psha and ref_prefix_sha and psha != ref_prefix_sha:
            raise SystemExit(f"common prefix sha differs for {run_id}")
        if ref_elig_sha is None:
            ref_elig_sha = esha
        if esha and ref_elig_sha and esha != ref_elig_sha:
            raise SystemExit(f"eligibility sha differs for {run_id}")
        validation["npz_sha256"][arm] = sha
        validation["prefix_sha256"][arm] = psha
        validation["eligibility_sha256"][arm] = esha
        data[arm] = {
            "run_id": run_id, "scores": scores, "labels": labels,
            "metrics": metrics, "config": cfg, "npz_path": str(npz_path),
        }
    validation["n_dev_items"] = int(len(ref_ids)) if ref_ids is not None else 0
    validation["n_unique_items"] = int(len(np.unique(ref_ids))) if ref_ids is not None else 0
    validation["item_ids_sha256"] = (
        hashlib.sha256(np.asarray(ref_ids, dtype=str).tobytes()).hexdigest()
        if ref_ids is not None else None)
    validation["labels_sha256"] = (
        hashlib.sha256(ref_labels.astype(np.float64).tobytes()).hexdigest()
        if ref_labels is not None else None)
    return data, ref_ids, ref_labels, validation


def paired_bootstrap(data: dict, ids, labels) -> dict:
    arms = [a for a in ARMS if a in data]
    if not arms:
        return {}
    source_lists = [[f"vision:{x}"] for x in np.asarray(ids, dtype=str).tolist()]
    codes, n_levels = source_codes_from_lists(source_lists)
    rng = np.random.default_rng(SEED)
    pre = {a: prepare_ap(data[a]["scores"], labels) for a in arms}
    ap_per_arm = {a: [] for a in arms}
    for _, W in iter_pigeonhole_weights(codes, n_levels, N_BOOT, rng, chunk=128):
        for a in arms:
            ap_per_arm[a].append(weighted_macro_ap_chunked(pre[a], W))
    ap_rep = {a: np.concatenate(ap_per_arm[a], axis=0) for a in arms}
    assert all(len(ap_rep[a]) == N_BOOT for a in arms)

    out = {
        "dependence": {
            "unit": "COCO dev image_id",
            "n_observations": int(len(ids)),
            "n_unique_sources": int(len(np.unique(ids))),
            "n_source_levels": int(n_levels),
            "method": (
                "S1 multiway/pigeonhole source-level Bayesian bootstrap "
                "(cow.stats.iter_pigeonhole_weights, Exp(1) factor weights) with one "
                "source per dev image; paired arms share identical weight draws; "
                f"AP recomputed inside each replicate ({N_BOOT} replicates, seed {SEED})"
            ),
        },
        "variants": {},
        "comparisons": {},
    }
    for a in arms:
        point = float(macro_map(data[a]["scores"], labels))
        lo, hi = percentile_ci(ap_rep[a])
        out["variants"][a] = {
            "run_id": data[a]["run_id"],
            "new_macro_map": point,
            "ci_lo": lo, "ci_hi": hi,
            "rep_mean": float(np.mean(ap_rep[a])),
            "rep_std": float(np.std(ap_rep[a], ddof=1)),
        }
    for a, b, label in COMPARISONS:
        if a not in data or b not in data:
            continue
        point = (out["variants"][a]["new_macro_map"]
                 - out["variants"][b]["new_macro_map"]) * 100.0
        diffs = (ap_rep[a] - ap_rep[b]) * 100.0
        lo, hi = percentile_ci(diffs)
        key = f"{a}-{b}"
        out["comparisons"][key] = {
            "a": a, "b": b, "label": label,
            "a_run_id": data[a]["run_id"], "b_run_id": data[b]["run_id"],
            "diff_pp": float(point),
            "ci_lo_pp": lo, "ci_hi_pp": hi,
            "rep_mean_pp": float(np.mean(diffs)),
            "frac_positive": float(np.mean(diffs > 0)),
            "ci_excludes_zero": bool(lo > 0 or hi < 0),
            "positive_with_95ci": bool(lo > 0),
        }
    return out


def exposure_report(data: dict) -> dict:
    fields = [
        "n_inputs", "n_positions_per_input", "eligible_positions_total",
        "eligible_positions_mean_per_input", "eligible_fraction_pooled",
        "fraction_with_intermediate_version",
        "fraction_actually_reading_intermediate_among_eligible",
        "fraction_actually_reading_intermediate_all_positions",
        "fraction_inputs_with_any_history_read",
        "fraction_with_multiple_distinct_historical_alternatives",
        "fraction_old_fork_positions_overwritten_by_current_forks",
        "low_exposure_threshold", "low_exposure_convention",
        "low_exposure_transition", "fraction_inputs_below_5pct_exposure",
    ]
    out = {"per_arm": {}, "run_ids": {}}
    for arm in ARMS:
        if arm not in data:
            continue
        m = data[arm]["metrics"]
        exp = m.get("exposure", {}) or {}
        row = {k: exp.get(k) for k in fields}
        row["train_realised_history_fraction_among_eligible"] = m.get(
            "train_realised_history_fraction_among_eligible")
        row["train_realised_history_fraction_all_positions"] = m.get(
            "train_realised_history_fraction_all_positions")
        row["train_realised_history_reads_mean_per_input"] = m.get(
            "train_realised_history_reads_mean_per_input")
        row["selector_stats"] = m.get("selector_stats")
        row["per_class_exposure"] = exp.get("per_class_exposure")
        row["exposure_by_composition_type"] = exp.get("exposure_by_composition_type")
        out["per_arm"][arm] = row
        out["run_ids"][arm] = data[arm]["run_id"]
    return out


def h4_h5_exposure_asymmetry(data: dict) -> dict:
    """Report H4/H5 dev exposure asymmetry and available train-derived stats."""
    per_arm = {}
    ref_rates = {}
    for arm in ("H4", "H5"):
        if arm not in data:
            continue
        m = data[arm]["metrics"]
        cfg = data[arm]["config"]
        row = {
            "run_id": data[arm]["run_id"],
            "reference_source_run_id": (
                m.get("reference_source_run_id")
                or (m.get("selector_stats") or {}).get(
                    "reference_source_run_id")
                or ((m.get("exposure") or {}).get("selector_stats") or {}).get(
                    "reference_source_run_id")),
            "train_realised_history_fraction_among_eligible": m.get(
                "train_realised_history_fraction_among_eligible"),
            "train_realised_history_reads_mean_per_input": m.get(
                "train_realised_history_reads_mean_per_input"),
        }
        ref_path = cfg.get("reference")
        if ref_path and Path(ref_path).exists():
            try:
                with open(ref_path) as f:
                    ref = json.load(f)
                row["reference_rate_train"] = ref.get("rate_train")
                row["reference_rate_dev"] = ref.get("rate_dev")
                row["reference_total_history_reads_train"] = ref.get(
                    "total_history_reads_train")
                row["reference_total_history_reads_dev"] = ref.get(
                    "total_history_reads_dev")
            except Exception:
                pass
        per_arm[arm] = row
    return {
        "note": H4_H5_EXPOSURE_ASYMMETRY_NOTE,
        "controls_not_competitors": ["H4", "H5"],
        "dev_exposure_source": "H3 dev-time counts (reference.json)",
        "train_derived_dev_rescoring_computed": False,
        "train_derived_dev_rescoring_reason": (
            "requires re-running each arm's dev forward with alternate masks; "
            "not cheap in CPU-only analysis"),
        "per_arm": per_arm,
    }


def negative_transfer_report(data: dict) -> dict:
    out = {"per_arm": {}, "run_ids": {}, "note": (
        "matched assignments: each eligible dev position is flipped base<->history "
        "individually with all other routes fixed at that arm's reference "
        "assignment; loss delta = history minus base on new-class logits BCE")}
    for arm in ARMS:
        if arm not in data:
            continue
        neg = data[arm]["metrics"].get("negative_transfer", {}) or {}
        keys = [
            "eligible_positions_tested", "history_better", "base_better",
            "approx_equal", "history_eliminates_fresh_fork_need",
            "history_increases_fresh_fork_need",
            "history_reduces_fresh_fork_need_partial",
            "mean_loss_delta_history_minus_base", "loss_delta_stats",
            "loss_delta_histogram", "tol", "n_inputs",
        ]
        out["per_arm"][arm] = {k: neg.get(k) for k in keys}
        out["run_ids"][arm] = data[arm]["run_id"]
    return out


def route_swap_report(data: dict) -> dict:
    out = {
        "label": ("SECONDARY fixed-checkpoint route-swap (evaluation-only, "
                  "NOT a trained arm; same trained checkpoint re-evaluated under "
                  "forced H0/H1 read rules)"),
        "per_arm": {}, "run_ids": {},
    }
    for arm in ARMS:
        if arm not in data:
            continue
        m = data[arm]["metrics"]
        out["per_arm"][arm] = {
            "route_swap_base_new_macro_map": m.get("route_swap_base_new_macro_map"),
            "route_swap_base_new_bce": m.get("route_swap_base_new_bce"),
            "route_swap_latest_new_macro_map": m.get("route_swap_latest_new_macro_map"),
            "route_swap_latest_new_bce": m.get("route_swap_latest_new_bce"),
            "route_swap_base_roles": m.get("route_swap_base_roles"),
            "route_swap_latest_roles": m.get("route_swap_latest_roles"),
        }
        out["run_ids"][arm] = data[arm]["run_id"]
    return out


def evaluate_stop_rule(comparisons: dict) -> dict:
    def positive_with_ci(key: str) -> bool:
        c = comparisons.get(key)
        return bool(c is not None and c.get("ci_lo_pp", -1.0) > 0.0)

    cond1 = positive_with_ci("H1-H0") or positive_with_ci("H3-H0")
    cond2 = positive_with_ci("H3-H4") and positive_with_ci("H3-H5")
    verdict = "CONTINUE" if (cond1 or cond2) else "STOP"
    return {
        "rule_verbatim": STOP_RULE_TEXT,
        "condition1_H1_or_H3_gt_H0_ci95_excludes_0": bool(cond1),
        "condition2_H3_gt_H4_and_H3_gt_H5_ci95_excludes_0": bool(cond2),
        "verdict": verdict,
        "basis": {
            "H1-H0_ci_lo_pp": comparisons.get("H1-H0", {}).get("ci_lo_pp"),
            "H3-H0_ci_lo_pp": comparisons.get("H3-H0", {}).get("ci_lo_pp"),
            "H3-H4_ci_lo_pp": comparisons.get("H3-H4", {}).get("ci_lo_pp"),
            "H3-H5_ci_lo_pp": comparisons.get("H3-H5", {}).get("ci_lo_pp"),
            "note": ("missing required comparison counts as not satisfying its "
                     "condition (no CONTINUE without the pre-registered evidence)"),
        },
    }


def plot_negative_transfer_hist(neg: dict, path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        print(f"[plot] skipped negative-transfer histogram ({type(e).__name__}: {e})")
        return
    arms = [a for a in ARMS if a in neg["per_arm"]]
    if not arms:
        return
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    width = 0.8 / max(1, len(arms))
    x = None
    for i, arm in enumerate(arms):
        hist = neg["per_arm"][arm].get("loss_delta_histogram") or {}
        counts = hist.get("counts") or []
        edges = hist.get("edges") or []
        if not counts or not edges or sum(counts) == 0:
            continue
        if x is None:
            x = np.arange(len(counts))
        ax.bar(x + (i - (len(arms) - 1) / 2.0) * width, counts, width=width,
               label=f"{arm} ({neg['run_ids'][arm]})")
    if x is not None:
        ax.set_xticks(x)
        ax.set_xlabel("per-position BCE loss delta (history - base), fixed bins")
        ax.set_ylabel("eligible position count")
        ax.set_title("G3 negative-transfer histogram (matched assignments; history - base)")
        ax.legend(fontsize=6.5)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180)
    plt.close(fig)


def print_report(out: dict):
    print("G3 decisive-pilot analysis")
    print("run_ids:", json.dumps({a: v.get("run_id") for a, v in out.get("variants", {}).items()}))
    print("\nPer-arm phase-3 new-class macro mAP / BCE / Brier / retention / params / GPU-h")
    def _fmt(v, spec):
        return format(v, spec) if v is not None else "n/a"
    for arm in ARMS:
        if arm not in out["per_arm_summary"]:
            continue
        s = out["per_arm_summary"][arm]
        print(f"  {arm} [{s['run_id']}] mAP={s['new_macro_map']:.4f} "
              f"CI=[{s['ci_lo']:.4f},{s['ci_hi']:.4f}] bce={s['new_bce']:.4f} "
              f"brier={s['new_brier']:.4f} "
              f"packed_ret1_drift={_fmt(s.get('phase1_retention_max_abs'), '.3g')} "
              f"packed_ret1_agree={_fmt(s.get('phase1_pred_agreement'), '.4f')} "
              f"packed_ret2_drift={_fmt(s.get('phase2_retention_max_abs'), '.3g')} "
              f"packed_ret2_agree={_fmt(s.get('phase2_pred_agreement'), '.4f')} "
              f"deployed_ret1_drift={_fmt(s.get('deployed_phase1_retention_max_abs'), '.3g')} "
              f"deployed_ret1_agree={_fmt(s.get('deployed_phase1_pred_agreement'), '.4f')} "
              f"deployed_ret2_drift={_fmt(s.get('deployed_phase2_retention_max_abs'), '.3g')} "
              f"deployed_ret2_agree={_fmt(s.get('deployed_phase2_pred_agreement'), '.4f')} "
              f"retention_pass=packed:{s.get('packed_retention_pass')}/"
              f"deployed:{s.get('deployed_retention_pass')} "
              f"params={s['trainable_params']} gpu_h={s['gpu_h']:.4f}")

    print("\nPaired S1 bootstrap comparisons (pp, 95% CI; 2000 replicates, AP recomputed)")
    for key, c in out["bootstrap"]["comparisons"].items():
        print(f"  {key} [{c['a_run_id']} - {c['b_run_id']}]: "
              f"{c['diff_pp']:+.2f} pp CI [{c['ci_lo_pp']:+.2f}, {c['ci_hi_pp']:+.2f}] "
              f"frac_pos={c['frac_positive']:.3f}")

    print("\nExposure report (dev; low-exposure 5% convention flagged)")
    for arm, r in out["exposure"]["per_arm"].items():
        print(f"  {arm} [{out['exposure']['run_ids'][arm]}]: "
              f"eligible_pos={r['eligible_positions_total']} "
              f"intermediate_frac={r['fraction_with_intermediate_version']} "
              f"reading_among_elig={r['fraction_actually_reading_intermediate_among_eligible']} "
              f"reading_all={r['fraction_actually_reading_intermediate_all_positions']} "
              f"multi_alt={r['fraction_with_multiple_distinct_historical_alternatives']} "
              f"overwritten={r['fraction_old_fork_positions_overwritten_by_current_forks']} "
              f"low_exposure_flag={r['low_exposure_transition']}")
    asym = out.get("h4_h5_exposure_asymmetry") or {}
    if asym:
        print("\n" + str(asym.get("note")))
        for arm, r in (asym.get("per_arm") or {}).items():
            print(f"  {arm} [{r.get('run_id')}] dev-exposure reference="
                  f"{r.get('reference_source_run_id')} "
                  f"reference_rate_train={r.get('reference_rate_train')} "
                  f"reference_rate_dev={r.get('reference_rate_dev')} "
                  f"train_realised_exposure="
                  f"{r.get('train_realised_history_fraction_among_eligible')}")

    print("\nNegative-transfer diagnostic (matched assignments, all other routes fixed)")
    for arm, r in out["negative_transfer"]["per_arm"].items():
        print(f"  {arm} [{out['negative_transfer']['run_ids'][arm]}]: "
              f"n={r['eligible_positions_tested']} h_better={r['history_better']} "
              f"b_better={r['base_better']} equal={r['approx_equal']} "
              f"mean_delta={r['mean_loss_delta_history_minus_base']}")
        hist = r.get("loss_delta_histogram") or {}
        if hist.get("counts"):
            edges = hist.get("edges") or []
            bins = ", ".join(f"[{edges[i]:.0e},{edges[i+1]:.0e}):{hist['counts'][i]}"
                             for i in range(len(hist["counts"])))
            print(f"    loss histogram history-minus-base: {bins}")

    print("\n" + out["route_swap"]["label"])
    for arm, r in out["route_swap"]["per_arm"].items():
        print(f"  {arm} [{out['route_swap']['run_ids'][arm]}]: "
              f"route_swap_base_mAP={r['route_swap_base_new_macro_map']} "
              f"route_swap_latest_mAP={r['route_swap_latest_new_macro_map']}")

    print("\nPRE-REGISTERED STOP RULE (verbatim):")
    print(STOP_RULE_TEXT)
    sr = out["stop_rule"]
    print(f"VERDICT: {sr['verdict']}")
    print(f"condition1={sr['condition1_H1_or_H3_gt_H0_ci95_excludes_0']} "
          f"condition2={sr['condition2_H3_gt_H4_and_H3_gt_H5_ci95_excludes_0']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(EXP_DIR / "runs"))
    ap.add_argument("--results-dir", default=None,
                    help="default $N9_ROOT/results/G3 or /data/hadar/n9-cow/results/G3")
    ap.add_argument("--out-dir", default=str(EXP_DIR))
    ap.add_argument("--mode", choices=["real", "smoke"], default="real")
    ap.add_argument("--out-name", default="analysis_g3")
    ap.add_argument("--runs", nargs="+", default=None,
                    help="explicit ARM=<run_id> mapping (also comma-separated); "
                         "required when an arm has more than one matching run")
    args = ap.parse_args()
    explicit_runs = parse_runs_arg(args.runs)
    results_dir = Path(args.results_dir) if args.results_dir else Path(
        __import__("os").environ.get("N9_ROOT", "/data/hadar/n9-cow"),
        "results", "G3")
    out_dir = Path(args.out_dir)
    selected, warnings = discover_runs(Path(args.runs_dir), args.mode,
                                       explicit=explicit_runs)
    for w in warnings:
        print("[warn]", w)
    if not selected:
        raise SystemExit(f"no matching G3 {args.mode} vision runs found in {args.runs_dir}")
    missing = [a for a in ARMS if a not in selected]
    if missing:
        print(f"[warn] missing arms: {missing}")
    ref_validation = validate_reference_runs(selected)
    data, ids, labels, validation = load_scores(selected, results_dir)
    boot = paired_bootstrap(data, ids, labels)
    exp = exposure_report(data)
    neg = negative_transfer_report(data)
    route = route_swap_report(data)
    asym = h4_h5_exposure_asymmetry(data)
    stop = evaluate_stop_rule(boot.get("comparisons", {}))

    per_arm_summary = {}
    for arm in ARMS:
        if arm not in data:
            continue
        m = data[arm]["metrics"]
        v = boot["variants"][arm]
        per_arm_summary[arm] = {
            "run_id": data[arm]["run_id"],
            "new_macro_map": v["new_macro_map"],
            "ci_lo": v["ci_lo"], "ci_hi": v["ci_hi"],
            "new_per_class_ap": m.get("new_per_class_ap"),
            "new_bce": m.get("new_bce"),
            "new_brier": m.get("new_brier"),
            "new_brier_class_balanced": m.get("new_brier_class_balanced"),
            "phase1_retention_max_abs": m.get("phase1_retention_max_abs"),
            "phase1_pred_agreement": m.get("phase1_pred_agreement"),
            "phase2_retention_max_abs": m.get("phase2_retention_max_abs"),
            "phase2_pred_agreement": m.get("phase2_pred_agreement"),
            "deployed_phase1_retention_max_abs": m.get(
                "deployed_phase1_retention_max_abs"),
            "deployed_phase1_pred_agreement": m.get(
                "deployed_phase1_pred_agreement"),
            "deployed_phase2_retention_max_abs": m.get(
                "deployed_phase2_retention_max_abs"),
            "deployed_phase2_pred_agreement": m.get(
                "deployed_phase2_pred_agreement"),
            "packed_retention_pass": m.get("packed_retention_pass"),
            "deployed_retention_pass": m.get("deployed_retention_pass"),
            "trainable_params": m.get("trainable_params"),
            "trainable_params_without_policy": m.get("trainable_params_without_policy"),
            "gpu_h": m.get("gpu_h"),
            "best_epoch": m.get("best_epoch"),
            "select_window": m.get("select_window"),
            "phase2_ckpt_sha256": m.get("phase2_ckpt_sha256"),
            "eligibility_sha256": m.get("eligibility_sha256"),
            "dev_scores_npz": data[arm]["npz_path"],
        }
    out = {
        "mode": args.mode,
        "validation": validation,
        "reference_validation": ref_validation,
        "h4_h5_exposure_asymmetry": asym,
        "per_arm_summary": per_arm_summary,
        "bootstrap": boot,
        "variants": boot.get("variants", {}),
        "exposure": exp,
        "negative_transfer": neg,
        "route_swap": route,
        "stop_rule": stop,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{args.out_name}.json"
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)
    hist_csv = out_dir / f"{args.out_name}_negative_transfer_hist.csv"
    with open(hist_csv, "w") as f:
        f.write("arm,run_id,edge_lo,edge_hi,count\n")
        for arm, r in neg["per_arm"].items():
            hist = r.get("loss_delta_histogram") or {}
            edges = hist.get("edges") or []
            counts = hist.get("counts") or []
            for i, c in enumerate(counts):
                f.write(f"{arm},{neg['run_ids'][arm]},{edges[i]:.12g},"
                        f"{edges[i + 1]:.12g},{int(c)}\n")
    plot_negative_transfer_hist(
        neg, out_dir / "figures" / f"{args.out_name}_negative_transfer_hist.png")
    print_report(out)
    print(f"\nWrote {json_path}")
    print(f"Wrote {hist_csv}")


if __name__ == "__main__":
    main()
