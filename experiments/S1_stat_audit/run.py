"""S1_stat_audit — dependence-aware bootstrap CIs + phase-causal data-access audit.

CPU only, dev data only (no test content), training-free.  Recomputes the
existing headline CIs on saved per-input records with a multiway source-level
(pigeonhole/Bayesian) bootstrap and writes old-vs-corrected CI tables.

Usage:
    uv run python experiments/S1_stat_audit/run.py            # full CPU audit
    uv run python experiments/S1_stat_audit/run.py --smoke    # tiny smoke
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import fcntl
import json
import os
import subprocess
import sys
import time
import zlib

import numpy as np

from cow.stats import (
    class_balanced_brier_from_weighted,
    coverage_simulation,
    graph_components,
    iter_pigeonhole_weights,
    prepare_ap,
    source_codes_from_lists,
    source_reuse_stats,
    validate_manifest_rows,
    weighted_class_balanced_brier,
    weighted_macro_ap_from_pre,
)

EXP_ID = "S1_stat_audit"
EXP_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.dirname(EXP_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))
E01 = os.path.join(EXP_ROOT, "E01_compositions")
E03B = os.path.join(EXP_ROOT, "E03b_rereports")
E03 = os.path.join(EXP_ROOT, "E03_phase1_diag")

D0R_MASKS = ("orc", "ofit", "random", "rand_oc", "shape")
D0R_RUNS = [
    "E03b_rereports_20261215-1030_d0r",
    "E03b_rereports_20261215-1033_d0r",
    "E03b_rereports_20261215-1501_d0r",
]
D0R_AGG = "E03b_rereports_20261215-1836_aggregate_d0r"
D1R_RUNS = [
    "E03b_rereports_20261215-0714_d1r",
    "E03b_rereports_20261215-0800_d1r",
    "E03b_rereports_20261215-0852_d1r",
]
D1R_AGG = "E03b_rereports_20261215-1835_aggregate_d1r"
D1E03_RUNS = [
    "E03_phase1_diag_20261214-0730_d1",
    "E03_phase1_diag_20261214-0801_d1",
    "E03_phase1_diag_20261214-0825_d1",
]
D1E03_AGG = "E03_phase1_diag_20261214-0923_aggregate_d1"
S2_DIR = os.path.join(E03B, "secondary", "tables")

D0_HEADLINE_KEYS = ("evidence_loss", "interference", "restriction_cost",
                    "physical_loss")
D0_ALL_KEYS = ("a", "b", "c", "d", "evidence_loss", "interference",
               "restriction_cost", "interaction", "physical_loss")
D1_KEYS = ("i_mean", "i_max", "ii_mean", "ii_max")


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _seed_rng(boot_seed, tag):
    return np.random.default_rng(
        [int(boot_seed), int(zlib.crc32(tag.encode()) & 0xFFFFFFFF)])


def load_dev_manifest():
    with open(os.path.join(E01, "audio_families.csv"), newline="") as f:
        audio = [r for r in csv.DictReader(f) if r["split"] == "dev"]
    with open(os.path.join(E01, "vision_families.csv"), newline="") as f:
        vision = [r for r in csv.DictReader(f) if r["split"] == "dev"]
    return audio, vision


def audio_pair_sources(audio_rows):
    """Two D0/D1 inputs per family (old/absent or 11/01), same source set."""
    out = []
    for r in audio_rows:
        ids = [r["o_source"], r["n_source"], r["bg_source"]]
        out.append(ids)
        out.append(ids)
    return out


def vision_row_sources(vision_rows):
    out = []
    for r in vision_rows:
        host = r["absent_image"] if r["kind"] == "old_absent" else r["target_image"]
        out.append([host, r["donor_image"]])
    return out


def _group_for_vision_row(r):
    host = r["absent_image"] if r["kind"] == "old_absent" else r["target_image"]
    return f"{host}|{r['donor_image']}"


def verify_record_mapping(stream, recs, audio_rows, vision_rows):
    if stream == "audio":
        assert len(recs) == 2 * len(audio_rows), (len(recs), len(audio_rows))
        for fi, r in enumerate(audio_rows):
            g = f"{r['o_source']}|{r['n_source']}"
            assert recs[2 * fi]["group"] == g, (fi, recs[2 * fi]["group"], g)
            assert recs[2 * fi + 1]["group"] == g
    else:
        assert len(recs) == len(vision_rows), (len(recs), len(vision_rows))
        for i, r in enumerate(vision_rows):
            g = _group_for_vision_row(r)
            assert recs[i]["group"] == g, (i, recs[i]["group"], g)


# --------------------------------------------------------------- dependence


def summarize_dependence(audio_rows, vision_rows):
    audio_roles = {
        "old_source": [r["o_source"] for r in audio_rows],
        "new_source": [r["n_source"] for r in audio_rows],
        "background": [r["bg_source"] for r in audio_rows],
    }
    audio_fam_tagged = []
    audio_fam_merged = []
    for r in audio_rows:
        fid = r["family_id"]
        o, n, bg = r["o_source"], r["n_source"], r["bg_source"]
        audio_fam_tagged.append((fid, [f"old:{o}", f"new:{n}", f"bg:{bg}"]))
        audio_fam_merged.append((fid, [o, n, bg]))

    vfam = {}
    for r in vision_rows:
        d = vfam.setdefault(r["family_id"], {})
        d["target"] = r["target_image"]
        d["donor"] = r["donor_image"]
        if r["kind"] == "old_absent":
            d["absent"] = r["absent_image"]
    vision_roles = {
        "old_target_host": [d["target"] for d in vfam.values()],
        "donor_new_source": [d["donor"] for d in vfam.values()],
        "background_absent_host": [d["absent"] for d in vfam.values()
                                   if "absent" in d],
    }
    vision_fam_tagged = []
    vision_fam_merged = []
    for fid, d in vfam.items():
        sources_t = [f"target:{d['target']}", f"donor:{d['donor']}"]
        sources_m = [d["target"], d["donor"]]
        if "absent" in d:
            sources_t.append(f"absent:{d['absent']}")
            sources_m.append(d["absent"])
        vision_fam_tagged.append((fid, sources_t))
        vision_fam_merged.append((fid, sources_m))

    audio_groups = set(f"{r['o_source']}|{r['n_source']}" for r in audio_rows)
    vision_groups = set(_group_for_vision_row(r) for r in vision_rows)
    return {
        "audio_dev": {
            "n_families": int(len(audio_rows)),
            "n_d0_d1_inputs": int(2 * len(audio_rows)),
            "roles": source_reuse_stats(audio_roles),
            "family_source_graph_role_tagged": graph_components(audio_fam_tagged),
            "family_source_graph_identity_merged": graph_components(audio_fam_merged),
            "original_bootstrap_groups": {
                "key": "o_source|n_source",
                "n_distinct": int(len(audio_groups)),
                "note": ("same family old/absent or 11/01 share a group; shared "
                         "o/n/bg across families are ignored"),
            },
        },
        "vision_dev": {
            "n_families": int(len(vfam)),
            "n_d0_d1_inputs": int(len(vision_rows)),
            "roles": source_reuse_stats(vision_roles),
            "family_source_graph_role_tagged": graph_components(vision_fam_tagged),
            "family_source_graph_identity_merged": graph_components(vision_fam_merged),
            "original_bootstrap_groups": {
                "key": ("host|donor_image (host = absent_image if old_absent "
                        "else target_image)"),
                "n_distinct": int(len(vision_groups)),
                "note": ("occ0/occ1/occ2 rows of a family share target|donor; "
                         "rows sharing only a host or only a donor are treated "
                         "independent"),
            },
        },
    }


# ----------------------------------------------------------- validation guard


def run_manifest_validation():
    out = {}
    with open(os.path.join(E01, "audio_families.csv"), newline="") as f:
        arows = list(csv.DictReader(f))
    with open(os.path.join(E01, "vision_families.csv"), newline="") as f:
        vrows = list(csv.DictReader(f))
    for split in ("dev", "test", "all"):
        sp = None if split == "all" else split
        out[f"audio_{split}"] = validate_manifest_rows(arows, "audio", split=sp)
        out[f"vision_{split}"] = validate_manifest_rows(vrows, "vision", split=sp)
    return out


# --------------------------------------------------------------- CI row helper


def _ci_row(category, stream, quantity, scope, mask, stratum, n, point,
            old_ci, new_ci):
    old_lo, old_hi = (old_ci[0], old_ci[1]) if old_ci is not None else (None, None)
    new_lo, new_hi = (new_ci[0], new_ci[1]) if new_ci is not None else (None, None)

    def sig(lo, hi):
        if lo is None or hi is None:
            return None
        return bool(lo > 0 or hi < 0)

    osig, nsig = sig(old_lo, old_hi), sig(new_lo, new_hi)
    return {
        "category": category,
        "stream": stream,
        "quantity": quantity,
        "scope": scope,
        "mask": mask,
        "stratum": stratum,
        "n": int(n),
        "point": float(point),
        "orig_ci_lo": old_lo,
        "orig_ci_hi": old_hi,
        "corr_ci_lo": new_lo,
        "corr_ci_hi": new_hi,
        "orig_excludes_zero": osig,
        "corr_excludes_zero": nsig,
        "zero_conclusion_changed": (osig != nsig),
        "orig_ci_width": (None if old_lo is None else float(old_hi - old_lo)),
        "corr_ci_width": (None if new_lo is None else float(new_hi - new_lo)),
    }


# --------------------------------------------------------------- D0 corrected


def compact_d0_seed(path, stream, mask_types):
    with open(path) as f:
        payload = json.load(f)
    recs = payload["records"][stream]
    N = len(recs)
    labels = np.asarray([r["labels"] for r in recs], dtype=np.float64)
    C = labels.shape[1]
    V = 2 + 2 * len(mask_types)
    S = np.empty((N, V * 2 * C), dtype=np.float64)

    def put(v, logits):
        prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -709.0, 709.0)))
        brier = (prob - labels) ** 2
        base = v * 2 * C
        S[:, base:base + C] = brier * (labels == 1)
        S[:, base + C:base + 2 * C] = brier * (labels == 0)

    put(0, np.asarray([r["a"] for r in recs], dtype=np.float64))
    put(1, np.asarray([r["d"] for r in recs], dtype=np.float64))
    v = 2
    for m in mask_types:
        put(v, np.asarray([r["b"][m] for r in recs], dtype=np.float64))
        v += 1
    for m in mask_types:
        put(v, np.asarray([r["c"][m] for r in recs], dtype=np.float64))
        v += 1
    strata = [r["stratum"] for r in recs]
    return labels, S, strata


def _old_d0_lookup(old_d0, stream, mask, stratum):
    block = old_d0[stream]["per_mask"][mask]
    if stratum == "all":
        return block["overall"], block["overall_ci95"], old_d0[stream]["n_pairs"]
    sb = block["strata"][stratum]
    return sb["metrics"], sb["ci95"], sb["n_pairs"]


def _weighted_terms(brier, mask):
    a, d = brier["a"], brier["d"]
    b, c = brier[f"{mask}_b"], brier[f"{mask}_c"]
    return {
        "a": a, "b": b, "c": c, "d": d,
        "evidence_loss": b - a,
        "interference": c - b,
        "restriction_cost": c - d,
        "interaction": (c - d) - (b - a),
        "physical_loss": d - a,
    }


def run_d0_corrected(audio_rows, vision_rows, old_d0, n_boot, boot_seed):
    rows_out = []
    for stream in ("audio", "vision"):
        t0 = time.time()
        if stream == "audio":
            meta_rows = audio_rows
            source_lists = audio_pair_sources(audio_rows)
        else:
            meta_rows = vision_rows
            source_lists = vision_row_sources(vision_rows)
        seed_S = []
        labels_ref = None
        strata_ref = None
        for run in D0R_RUNS:
            path = os.path.join(E03B, "runs", run, "records.json")
            labels, S, strata = compact_d0_seed(path, stream, D0R_MASKS)
            if labels_ref is None:
                labels_ref = labels
                strata_ref = strata
                counts_mat = np.concatenate(
                    [(labels == 1).astype(np.float64),
                     (labels == 0).astype(np.float64)], axis=1)
            else:
                assert np.array_equal(labels, labels_ref), "seed labels differ"
                assert strata == strata_ref, "seed strata differ"
            seed_S.append(S)
        N, C = labels_ref.shape
        pos_counts = (labels_ref == 1)
        neg_counts = (labels_ref == 0)
        strata_names = sorted(set(strata_ref))
        strata_idx = {name: [i for i, s in enumerate(strata_ref) if s == name]
                      for name in strata_names}
        subsets = [("all", list(range(N)))] + [(name, strata_idx[name])
                                               for name in strata_names]
        for subset_name, idx_list in subsets:
            idx = np.asarray(idx_list, dtype=np.intp)
            Nsub = len(idx)
            counts_sub = counts_mat[idx]
            S_sub = [S[idx] for S in seed_S]
            pos_sub = pos_counts[idx]
            neg_sub = neg_counts[idx]
            sub_sources = [source_lists[i] for i in idx]
            codes, n_levels = source_codes_from_lists(sub_sources)
            rng = _seed_rng(boot_seed, f"d0|{stream}|{subset_name}")
            vals = {m: {k: np.empty(n_boot, dtype=np.float64)
                        for k in D0_ALL_KEYS} for m in D0R_MASKS}
            loc_vals = np.empty(n_boot, dtype=np.float64)
            names = (["a", "d"] + [f"{m}_b" for m in D0R_MASKS] +
                     [f"{m}_c" for m in D0R_MASKS])
            for start, W in iter_pigeonhole_weights(codes, n_levels, n_boot,
                                                    rng, chunk=128):
                nb = W.shape[0]
                cnt = W @ counts_sub
                pos_cnt = cnt[:, :C]
                neg_cnt = cnt[:, C:]
                seed_briers = []
                for S_s in S_sub:
                    R = W @ S_s
                    brier = {}
                    for v_i, name in enumerate(names):
                        block = R[:, v_i * 2 * C:(v_i + 1) * 2 * C]
                        brier[name] = class_balanced_brier_from_weighted(
                            block[:, :C], pos_cnt, block[:, C:], neg_cnt)
                    seed_briers.append(brier)
                for m in D0R_MASKS:
                    terms_seeds = [_weighted_terms(b, m) for b in seed_briers]
                    for k in D0_ALL_KEYS:
                        vals[m][k][start:start + nb] = np.nanmean(
                            np.stack([t[k] for t in terms_seeds], axis=0), axis=0)
                loc_terms = [b["rand_oc_c"] - b["orc_c"] for b in seed_briers]
                loc_vals[start:start + nb] = np.nanmean(
                    np.stack(loc_terms, axis=0), axis=0)
            # point recomputation (unit weights)
            pt_briers = []
            pos_c = pos_sub.sum(axis=0, keepdims=True).astype(float)
            neg_c = neg_sub.sum(axis=0, keepdims=True).astype(float)
            for S_s in S_sub:
                bp = {}
                for v_i, name in enumerate(names):
                    block = S_s[:, v_i * 2 * C:(v_i + 1) * 2 * C]
                    bp[name] = class_balanced_brier_from_weighted(
                        block[:, :C].sum(axis=0, keepdims=True), pos_c,
                        block[:, C:].sum(axis=0, keepdims=True), neg_c)[0]
                pt_briers.append(bp)
            for m in D0R_MASKS:
                old_met, old_ci, old_n = _old_d0_lookup(old_d0, stream, m,
                                                        subset_name)
                pt_terms = [_weighted_terms(b, m) for b in pt_briers]
                for k in D0_HEADLINE_KEYS:
                    pt = float(np.nanmean([t[k] for t in pt_terms]))
                    old_pt = float(old_met[k])
                    if abs(pt - old_pt) > 2e-9:
                        raise AssertionError(
                            f"D0 point mismatch {stream}/{subset_name}/{m}/{k}: "
                            f"{pt} vs {old_pt}")
                    arr = vals[m][k]
                    ok = np.isfinite(arr)
                    ci = ([float(np.percentile(arr[ok], 2.5)),
                           float(np.percentile(arr[ok], 97.5))]
                          if ok.sum() >= 2 else [None, None])
                    rows_out.append(_ci_row(
                        "D0", stream, k, "all" if subset_name == "all" else "stratum",
                        m, subset_name, old_n, old_pt, old_ci[k], ci))
            old_loc_block = old_d0[stream]["location_rand_oc_minus_orc"]
            if subset_name == "all":
                old_loc = old_loc_block["overall"]
                old_n_loc = old_d0[stream]["n_pairs"]
            else:
                old_loc = old_loc_block["strata"][subset_name]
                old_n_loc = old_d0[stream]["per_mask"]["orc"]["strata"][subset_name]["n_pairs"]
            pt_loc = float(np.nanmean([
                b["rand_oc_c"] - b["orc_c"] for b in pt_briers]))
            if abs(pt_loc - float(old_loc["value"])) > 2e-9:
                raise AssertionError(
                    f"D0 location point mismatch {stream}/{subset_name}: "
                    f"{pt_loc} vs {old_loc['value']}")
            ok = np.isfinite(loc_vals)
            loc_ci = ([float(np.percentile(loc_vals[ok], 2.5)),
                       float(np.percentile(loc_vals[ok], 97.5))]
                      if ok.sum() >= 2 else [None, None])
            rows_out.append(_ci_row(
                "D0_location", stream, "location_c_diff_rand_oc_minus_orc",
                "all" if subset_name == "all" else "stratum", "rand_oc_minus_orc",
                subset_name, old_n_loc, float(old_loc["value"]),
                old_loc["ci95"], loc_ci))
        print(f"D0 corrected {stream}: {time.time()-t0:.1f}s", flush=True)
    return rows_out


# ------------------------------------------------------- D1 E03 full-dev CIs


def run_d1_e03_corrected(audio_rows, vision_rows, old_d1e, n_boot, boot_seed):
    out_rows = []
    for stream in ("audio", "vision"):
        t0 = time.time()
        source_lists = (audio_pair_sources(audio_rows) if stream == "audio"
                        else vision_row_sources(vision_rows))
        codes, n_levels = source_codes_from_lists(source_lists)
        seed_arrays = []
        for run in D1E03_RUNS:
            path = os.path.join(E03, "runs", run, "records.json")
            with open(path) as f:
                payload = json.load(f)
            recs = payload["records"][stream]
            verify_record_mapping(stream, recs, audio_rows, vision_rows)
            seed_arrays.append({
                k: np.asarray([r[k] for r in recs], dtype=np.float64)
                for k in D1_KEYS
            })
        vals = {k: np.empty(n_boot, dtype=np.float64) for k in D1_KEYS}
        rng = _seed_rng(boot_seed, f"d1_e03|{stream}")
        for start, W in iter_pigeonhole_weights(codes, n_levels, n_boot, rng,
                                                chunk=128):
            nb = W.shape[0]
            per_seed = []
            for arrs in seed_arrays:
                d = {}
                for k in D1_KEYS:
                    v = arrs[k]
                    ok = np.isfinite(v)
                    num = W @ np.where(ok, v, 0.0)
                    den = W @ ok.astype(np.float64)
                    d[k] = np.where(den > 0, num / np.where(den > 0, den, 1.0),
                                    np.nan)
                per_seed.append(d)
            for k in D1_KEYS:
                vals[k][start:start + nb] = np.nanmean(
                    np.stack([d[k] for d in per_seed], axis=0), axis=0)
        old_met = old_d1e[stream]["metrics"]
        old_ci = old_d1e[stream]["ci95"]
        n_inputs = old_d1e[stream]["n_inputs"]
        for k in D1_KEYS:
            # point recomputation (unit weights) from saved records
            pt = float(np.nanmean([float(np.nanmean(a[k])) for a in seed_arrays]))
            if abs(pt - float(old_met[k])) > 2e-9:
                raise AssertionError(
                    f"D1 E03 point mismatch {stream}/{k}: {pt} vs {old_met[k]}")
            arr = vals[k]
            ok = np.isfinite(arr)
            ci = ([float(np.percentile(arr[ok], 2.5)),
                   float(np.percentile(arr[ok], 97.5))] if ok.sum() >= 2
                  else [None, None])
            out_rows.append(_ci_row(
                "D1_E03", stream, k, "all", "full_attention_i", "all",
                n_inputs, float(old_met[k]), old_ci[k], ci))
        print(f"D1 E03 corrected {stream}: {time.time()-t0:.1f}s", flush=True)
    return out_rows


# ------------------------------------------------------ D1r (E03b) corrected


def run_d1r_corrected(audio_rows, vision_rows, old_d1r, n_boot, boot_seed):
    out_rows = []
    audio_by_family = {r["family_id"]: r for r in audio_rows}
    vision_by_key = {(r["family_id"], r["kind"]): r for r in vision_rows}
    for stream in ("audio", "vision"):
        t0 = time.time()
        seed_recs = []
        for run in D1R_RUNS:
            with open(os.path.join(E03B, "runs", run, "records.json")) as f:
                payload = json.load(f)
            seed_recs.append(payload["records"][stream])
        ref = seed_recs[0]
        for recs in seed_recs[1:]:
            assert [r["dev_id"] for r in recs] == [r["dev_id"] for r in ref]
            assert [r["group"] for r in recs] == [r["group"] for r in ref]
        source_lists = []
        for r in ref:
            fid, suffix = r["dev_id"].rsplit(":", 1)
            if stream == "audio":
                row = audio_by_family[fid]
                assert r["group"] == f"{row['o_source']}|{row['n_source']}"
                source_lists.append([row["o_source"], row["n_source"],
                                     row["bg_source"]])
            else:
                row = vision_by_key[(fid, suffix)]
                host = (row["absent_image"] if row["kind"] == "old_absent"
                        else row["target_image"])
                assert r["group"] == f"{host}|{row['donor_image']}"
                source_lists.append([host, row["donor_image"]])
        codes, n_levels = source_codes_from_lists(source_lists)
        N = len(ref)
        labels = np.asarray([r["labels"] for r in ref], dtype=np.float64)
        C = labels.shape[1]
        pos_mat = (labels == 1).astype(np.float64)
        neg_mat = (labels == 0).astype(np.float64)
        ones = np.ones(N, dtype=np.float64)

        def sigmoid(x):
            return 1.0 / (1.0 + np.exp(-np.clip(x, -709.0, 709.0)))

        def prep_logits(logits, lab, need_ap=True):
            prob = sigmoid(logits)
            brier = (prob - lab) ** 2
            return {
                "bp": brier * (lab == 1),
                "bn": brier * (lab == 0),
                "pre": prepare_ap(logits, lab) if need_ap else None,
            }

        seed_data = []
        for recs in seed_recs:
            lab = np.asarray([r["labels"] for r in recs], dtype=np.float64)
            assert np.array_equal(lab, labels)
            claim_vec = np.asarray([r["claim_fraction"] for r in recs],
                                   dtype=np.float64)
            intact_logits = np.asarray([r["intact"] for r in recs],
                                       dtype=np.float64)
            rb_logits = np.asarray([r["restricted_before"] for r in recs],
                                   dtype=np.float64)
            sd = {
                "claim": claim_vec,
                "intact": prep_logits(intact_logits, lab),
                "rb": prep_logits(rb_logits, lab),
                "src": {},
            }
            for src in ("random", "trained"):
                nd = len(recs[0]["sources"][src]["fork_only"])
                fork_preps, ra_preps, norm_list = [], [], []
                ra_eq_rb = True
                for d in range(nd):
                    fork_logits = np.asarray(
                        [r["sources"][src]["fork_only"][d] for r in recs],
                        dtype=np.float64)
                    ra_logits = np.asarray(
                        [r["sources"][src]["restricted_after"][d] for r in recs],
                        dtype=np.float64)
                    norm = np.asarray(
                        [r["sources"][src]["perturbation_norm"][d] for r in recs],
                        dtype=np.float64)
                    fork_preps.append(prep_logits(fork_logits, lab))
                    norm_list.append(norm)
                    if np.array_equal(ra_logits, rb_logits):
                        ra_preps.append(None)
                    else:
                        ra_eq_rb = False
                        ra_preps.append(prep_logits(ra_logits, lab))
                sd["src"][src] = {
                    "fork": fork_preps,
                    "ra": ra_preps,
                    "ra_equals_rb": ra_eq_rb,
                    "norm": norm_list,
                }
            seed_data.append(sd)

        def wb(prep, W, pos_cnt, neg_cnt):
            return class_balanced_brier_from_weighted(
                W @ prep["bp"], pos_cnt, W @ prep["bn"], neg_cnt)

        def wap(prep, W):
            return weighted_macro_ap_from_pre(prep["pre"], W)

        metric_keys = list(old_d1r[stream]["metrics"].keys())
        vals = {k: np.empty(n_boot, dtype=np.float64) for k in metric_keys}
        rng = _seed_rng(boot_seed, f"d1r|{stream}")
        for start, W in iter_pigeonhole_weights(codes, n_levels, n_boot, rng,
                                                chunk=128):
            nb = W.shape[0]
            cnt = W @ np.concatenate([pos_mat, neg_mat], axis=1)
            pos_cnt = cnt[:, :C]
            neg_cnt = cnt[:, C:]
            denom = W @ ones
            per_seed = []
            for sd in seed_data:
                d = {}
                d["claim_fraction"] = np.where(
                    denom > 0, (W @ sd["claim"]) / np.where(denom > 0, denom, 1.0),
                    np.nan)
                for name, key in (("intact", "intact"), ("rb", "restricted_before")):
                    pr = sd[name]
                    d[f"{key}_brier"] = wb(pr, W, pos_cnt, neg_cnt)
                    d[f"{key}_ap"] = wap(pr, W)
                for src in ("random", "trained"):
                    sdata = sd["src"][src]
                    fb = np.stack([wb(pr, W, pos_cnt, neg_cnt)
                                   for pr in sdata["fork"]], axis=0)
                    fa = np.stack([wap(pr, W) for pr in sdata["fork"]], axis=0)
                    d[f"{src}_fork_only_brier"] = np.nanmean(fb, axis=0)
                    d[f"{src}_fork_only_ap"] = np.nanmean(fa, axis=0)
                    if sdata["ra_equals_rb"]:
                        d[f"{src}_restricted_after_brier"] = d["restricted_before_brier"]
                        d[f"{src}_restricted_after_ap"] = d["restricted_before_ap"]
                    else:
                        rb_ = np.stack([wb(pr, W, pos_cnt, neg_cnt)
                                        for pr in sdata["ra"]], axis=0)
                        ra_ = np.stack([wap(pr, W) for pr in sdata["ra"]], axis=0)
                        d[f"{src}_restricted_after_brier"] = np.nanmean(rb_, axis=0)
                        d[f"{src}_restricted_after_ap"] = np.nanmean(ra_, axis=0)
                    num = np.zeros(nb)
                    den = np.zeros(nb)
                    for norm in sdata["norm"]:
                        ok = np.isfinite(norm)
                        num += W @ np.where(ok, norm, 0.0)
                        den += W @ ok.astype(np.float64)
                    d[f"{src}_norm_num"] = num
                    d[f"{src}_norm_den"] = den
                per_seed.append(d)
            for key in metric_keys:
                if key.endswith("perturbation_norm_mean"):
                    src = key.split("_")[0]
                    num = sum(d[f"{src}_norm_num"] for d in per_seed)
                    den = sum(d[f"{src}_norm_den"] for d in per_seed)
                    vals[key][start:start + nb] = np.where(
                        den > 0, num / np.where(den > 0, den, 1.0), np.nan)
                else:
                    vals[key][start:start + nb] = np.nanmean(
                        np.stack([d[key] for d in per_seed], axis=0), axis=0)
        old_met = old_d1r[stream]["metrics"]
        old_ci = old_d1r[stream]["ci95"]
        n_inputs = old_d1r[stream]["n_inputs"]
        for key in metric_keys:
            arr = vals[key]
            ok = np.isfinite(arr)
            ci = ([float(np.percentile(arr[ok], 2.5)),
                   float(np.percentile(arr[ok], 97.5))] if ok.sum() >= 2
                  else [None, None])
            out_rows.append(_ci_row(
                "D1r", stream, key, "all", "d1r_subset500", "all",
                n_inputs, float(old_met[key]), old_ci[key], ci))
        print(f"D1r corrected {stream}: {time.time()-t0:.1f}s", flush=True)
    return out_rows


# ---------------------------------------------------------- S2 corrected gap


def run_s2_corrected(audio_rows, n_boot, boot_seed):
    with open(os.path.join(S2_DIR, "covariates.csv"), newline="") as f:
        cov_rows = list(csv.DictReader(f))
    with open(os.path.join(S2_DIR, "manifest.json")) as f:
        manifest = json.load(f)
    with open(os.path.join(S2_DIR, "model_summary.csv"), newline="") as f:
        model_rows = {r["model"]: r for r in csv.DictReader(f)}
    assert len(cov_rows) == 2 * len(audio_rows)
    y = np.asarray([float(r["y"]) for r in cov_rows], dtype=np.float64)
    sep = np.asarray([r["stratum"] == "separable" for r in cov_rows])
    for i, r in enumerate(cov_rows):
        fi = int(r["pair_row"]) // 2
        row = audio_rows[fi]
        assert r["group"] == f"{row['o_source']}|{row['n_source']}"
    old_classes = sorted(set(r["old_class"] for r in cov_rows))
    cidx = {c: i for i, c in enumerate(old_classes)}
    inds = np.zeros((len(cov_rows), len(old_classes) * 2), dtype=np.float64)
    for i, r in enumerate(cov_rows):
        inds[i, 2 * cidx[r["old_class"]] + (1 if sep[i] else 0)] = 1.0
    source_lists = audio_pair_sources(audio_rows)
    codes, n_levels = source_codes_from_lists(source_lists)
    raw_vals = np.empty(n_boot, dtype=np.float64)
    adj_vals = np.empty(n_boot, dtype=np.float64)
    rng = _seed_rng(boot_seed, "s2|audio")
    for start, W in iter_pigeonhole_weights(codes, n_levels, n_boot, rng,
                                            chunk=128):
        nb = W.shape[0]
        w_sep = W @ sep.astype(np.float64)
        w_ov = W @ (~sep).astype(np.float64)
        y_sep = W @ (y * sep)
        y_ov = W @ (y * (~sep))
        raw_vals[start:start + nb] = (y_sep / np.where(w_sep > 0, w_sep, 1.0) -
                                      y_ov / np.where(w_ov > 0, w_ov, 1.0))
        M = (W @ inds).reshape(nb, len(old_classes), 2)
        Y = (W @ (inds * y[:, None])).reshape(nb, len(old_classes), 2)
        W0, W1 = M[..., 0], M[..., 1]
        Y0, Y1 = Y[..., 0], Y[..., 1]
        valid = (W0 > 0) & (W1 > 0)
        ybar0 = np.where(valid, Y0 / np.where(valid, W0, 1.0), 0.0)
        ybar1 = np.where(valid, Y1 / np.where(valid, W1, 1.0), 0.0)
        wc = np.where(valid, (W0 * W1) / np.where(valid, W0 + W1, 1.0), 0.0)
        adj_vals[start:start + nb] = (
            (wc * (ybar1 - ybar0)).sum(axis=1) /
            np.where(wc.sum(axis=1) > 0, wc.sum(axis=1), 1.0))
    # point recomputations (unit weights)
    raw_pt = float(y[sep].mean() - y[~sep].mean())
    m0 = (1 - sep).astype(float)
    m1 = sep.astype(float)
    W0 = np.bincount([2 * cidx[r["old_class"]] for r in cov_rows], weights=m0,
                     minlength=2 * len(old_classes))[::2]
    W1 = np.bincount([2 * cidx[r["old_class"]] for r in cov_rows], weights=m1,
                     minlength=2 * len(old_classes))[::2]
    Y0 = np.bincount([2 * cidx[r["old_class"]] for r in cov_rows],
                     weights=m0 * y, minlength=2 * len(old_classes))[::2]
    Y1 = np.bincount([2 * cidx[r["old_class"]] for r in cov_rows],
                     weights=m1 * y, minlength=2 * len(old_classes))[::2]
    valid = (W0 > 0) & (W1 > 0)
    wc = np.where(valid, W0 * W1 / np.where(valid, W0 + W1, 1.0), 0.0)
    adj_pt = float((wc * (Y1 / np.where(valid, W1, 1.0) -
                         Y0 / np.where(valid, W0, 1.0))).sum() / wc.sum())
    if abs(raw_pt - float(manifest["raw_gap"])) > 1e-10:
        raise AssertionError(f"S2 raw point mismatch: {raw_pt} vs {manifest['raw_gap']}")
    old_adj_pt = float(model_rows["old_class_fe"]["adjusted_stratum_gap"])
    if abs(adj_pt - old_adj_pt) > 1e-8:
        raise AssertionError(f"S2 adjusted point mismatch: {adj_pt} vs {old_adj_pt}")
    old_raw_ci = [float(model_rows["stratum_only"]["raw_gap_ci_lo"]),
                  float(model_rows["stratum_only"]["raw_gap_ci_hi"])]
    old_adj_ci = [float(model_rows["old_class_fe"]["adjusted_ci_lo"]),
                  float(model_rows["old_class_fe"]["adjusted_ci_hi"])]
    raw_ci = [float(np.percentile(raw_vals, 2.5)),
              float(np.percentile(raw_vals, 97.5))]
    adj_ci = [float(np.percentile(adj_vals, 2.5)),
              float(np.percentile(adj_vals, 97.5))]
    out_rows = [
        _ci_row("S2", "audio", "separable_minus_overlapping_gap", "all",
                "raw_stratum_gap", "all", len(cov_rows), raw_pt, old_raw_ci, raw_ci),
        _ci_row("S2", "audio", "old_class_fe_adjusted_stratum_gap", "all",
                "old_class_fe", "all", len(cov_rows), old_adj_pt, old_adj_ci,
                adj_ci),
    ]
    # Note old adjusted point from model_summary; our adj_pt matches.
    return out_rows


# ------------------------------------------------------------------ smoke


def run_smoke(args):
    audio_rows, vision_rows = load_dev_manifest()
    dep = summarize_dependence(audio_rows[:8], vision_rows[:16])
    val = {
        "dev_audio_first8": validate_manifest_rows(audio_rows[:8], "audio",
                                                   split="dev"),
        "dev_vision_first16": validate_manifest_rows(vision_rows[:16], "vision",
                                                     split="dev"),
    }
    cov = coverage_simulation(n_rep=10, n_boot=20, seed=0)
    rng = np.random.default_rng(0)
    labels = (rng.random((12, 3)) < 0.5).astype(float)
    labels[:, 0] = [1, 0] * 6
    logits = rng.normal(size=(12, 3))
    W = rng.exponential(1.0, size=(5, 12))
    brier = weighted_class_balanced_brier(logits, labels, W)
    ap = weighted_macro_ap_from_pre(prepare_ap(logits, labels), W)
    return {
        "smoke": True,
        "dependence": dep,
        "validation": val,
        "coverage_simulation": cov,
        "sanity": {"weighted_brier": brier.tolist(),
                   "weighted_ap": ap.tolist()},
    }


# --------------------------------------------------------------- main / full


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--boot-seed", type=int, default=0)
    p.add_argument("--sim-reps", type=int, default=300)
    p.add_argument("--sim-boot", type=int, default=400)
    p.add_argument("--tag", default=None)
    return p.parse_args()


def append_results(args, run_id, status, metrics, duration, notes=""):
    record = {
        "run_id": run_id,
        "exp_id": EXP_ID,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "status": status,
        "params": {
            "smoke": bool(args.smoke),
            "n_boot": args.n_boot,
            "boot_seed": args.boot_seed,
            "sim_reps": args.sim_reps,
            "sim_boot": args.sim_boot,
            "device": "cpu",
        },
        "metrics": _jsonable(metrics),
        "seeds": [0, 1, 2],
        "hardware": "cpu",
        "duration_sec": round(float(duration), 1),
        "notes": notes,
    }
    line = json.dumps(_jsonable(record), default=str)
    assert len(line) < 48_000, f"results.jsonl line too long: {len(line)}"
    path = os.path.join(REPO_ROOT, "experiments", "results.jsonl")
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(line + "\n")
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _write_ci_csv(path, rows):
    cols = ["category", "stream", "quantity", "scope", "mask", "stratum", "n",
            "point", "orig_ci_lo", "orig_ci_hi", "corr_ci_lo", "corr_ci_hi",
            "orig_excludes_zero", "corr_excludes_zero",
            "zero_conclusion_changed", "orig_ci_width", "corr_ci_width"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})


def main():
    args = parse_args()
    tag = args.tag or ("smoke" if args.smoke else "full")
    run_id = f"{EXP_ID}_{_dt.datetime.now():%Y%m%d-%H%M}_{tag}"
    run_dir = os.path.join(EXP_DIR, "runs", run_id)
    os.makedirs(run_dir, exist_ok=True)
    if args.smoke:
        args.n_boot = min(args.n_boot, 20)
        args.sim_reps = min(args.sim_reps, 10)
        args.sim_boot = min(args.sim_boot, 20)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({
            "run_id": run_id, "exp_id": EXP_ID, "smoke": args.smoke,
            "n_boot": args.n_boot, "boot_seed": args.boot_seed,
            "sim_reps": args.sim_reps, "sim_boot": args.sim_boot,
            "git_commit": _git_commit(),
            "started_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        }, f, indent=2)
    t0 = time.time()
    log_fh = open(os.path.join(run_dir, "log.txt"), "w")
    out_stream, err_stream = sys.stdout, sys.stderr

    class _Tee:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, data):
            for st in self.streams:
                st.write(data)

        def flush(self):
            for st in self.streams:
                st.flush()

    sys.stdout = _Tee(out_stream, log_fh)
    sys.stderr = _Tee(err_stream, log_fh)
    try:
        if args.smoke:
            result = run_smoke(args)
            with open(os.path.join(run_dir, "metrics.json"), "w") as f:
                json.dump(_jsonable(result), f, indent=2)
            metrics = {
                "smoke": True,
                "coverage": result["coverage_simulation"],
                "dependence_audio_families": result["dependence"]["audio_dev"]["n_families"],
            }
            append_results(args, run_id, "ok", metrics, time.time() - t0)
            print(json.dumps({"run_id": run_id, "status": "ok",
                              "duration_sec": round(time.time() - t0, 1)}))
            log_fh.flush()
            return

        print(f"[{run_id}] validation guard ...", flush=True)
        validation = run_manifest_validation()
        print(f"[{run_id}] dependence structure ...", flush=True)
        audio_rows, vision_rows = load_dev_manifest()
        dependence = summarize_dependence(audio_rows, vision_rows)
        print(f"[{run_id}] coverage simulation ...", flush=True)
        coverage = coverage_simulation(n_rep=args.sim_reps, n_boot=args.sim_boot,
                                       seed=0)
        print(f"[{run_id}] D0 corrected CIs ...", flush=True)
        old_d0 = json.load(open(os.path.join(E03B, "runs", D0R_AGG, "metrics.json")))
        ci_rows = run_d0_corrected(audio_rows, vision_rows, old_d0,
                                   args.n_boot, args.boot_seed)
        print(f"[{run_id}] D1 E03 corrected CIs ...", flush=True)
        old_d1e = json.load(open(os.path.join(E03, "runs", D1E03_AGG,
                                              "metrics.json")))
        ci_rows += run_d1_e03_corrected(audio_rows, vision_rows, old_d1e,
                                        args.n_boot, args.boot_seed)
        print(f"[{run_id}] D1r corrected CIs ...", flush=True)
        old_d1r = json.load(open(os.path.join(E03B, "runs", D1R_AGG,
                                              "metrics.json")))
        ci_rows += run_d1r_corrected(audio_rows, vision_rows, old_d1r,
                                     args.n_boot, args.boot_seed)
        print(f"[{run_id}] S2 corrected CIs ...", flush=True)
        ci_rows += run_s2_corrected(audio_rows, args.n_boot, args.boot_seed)

        out = {
            "run_id": run_id,
            "validation": validation,
            "dependence": dependence,
            "coverage_simulation": coverage,
            "ci_rows": ci_rows,
        }
        with open(os.path.join(EXP_DIR, "corrected_ci.json"), "w") as f:
            json.dump(_jsonable(out), f, indent=2)
        with open(os.path.join(run_dir, "metrics.json"), "w") as f:
            json.dump(_jsonable(out), f, indent=2)
        _write_ci_csv(os.path.join(EXP_DIR, "corrected_ci_table.csv"), ci_rows)
        changed = [r for r in ci_rows if r["zero_conclusion_changed"]]
        changed_summary = [
            {"category": r["category"], "stream": r["stream"],
             "quantity": r["quantity"], "mask": r["mask"],
             "stratum": r["stratum"], "point": r["point"],
             "orig_ci": [r["orig_ci_lo"], r["orig_ci_hi"]],
             "corr_ci": [r["corr_ci_lo"], r["corr_ci_hi"]]}
            for r in changed
        ]
        with open(os.path.join(EXP_DIR, "conclusions_changed.json"), "w") as f:
            json.dump(changed_summary, f, indent=2)
        metrics = {
            "dependence": {
                "audio": dependence["audio_dev"]["family_source_graph_identity_merged"],
                "vision": dependence["vision_dev"]["family_source_graph_identity_merged"],
            },
            "coverage": coverage,
            "n_ci_rows": len(ci_rows),
            "n_conclusions_changed_zero": len(changed),
            "changed_head": changed_summary[:10],
            "validation_ok_dev": bool(validation["audio_dev"]["ok"] and
                                      validation["vision_dev"]["ok"]),
            "validation_ok_test_vision": bool(validation["vision_test"]["ok"]),
        }
        append_results(args, run_id, "ok", metrics, time.time() - t0)
        print(f"[{run_id}] done in {time.time()-t0:.1f}s; "
              f"{len(ci_rows)} CI rows, {len(changed)} zero-conclusion changes")
    except Exception as e:
        append_results(args, run_id, "failed", {}, time.time() - t0,
                       notes=f"failed: {type(e).__name__}: {e}")
        raise
    finally:
        sys.stdout = out_stream
        sys.stderr = err_stream
        log_fh.close()


if __name__ == "__main__":
    main()
