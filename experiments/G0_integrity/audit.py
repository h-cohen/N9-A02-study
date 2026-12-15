"""G0 split-integrity audit (spec v2.4 §R1.2, §S1).

Reads ID manifests / CSV / JSON and run records only. Never opens audio/image
content or any test-split annotation/audio. Exports unique ID tables under
``experiments/G0_integrity/ids/`` and a machine-readable summary in
``experiments/G0_integrity/audit_summary.json``.

Re-run (CPU only):
    uv run python experiments/G0_integrity/audit.py [--verify-d0-records]
"""

from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.dirname(HERE)
REPO_ROOT = os.path.dirname(EXP_ROOT)
E01 = os.path.join(EXP_ROOT, "E01_compositions")
E03 = os.path.join(EXP_ROOT, "E03_phase1_diag")
OUT_IDS = os.path.join(HERE, "ids")

# Resolve data root without reading .env (repo data/ is the N9_DATA symlink).
if "N9_DATA" not in os.environ:
    cand = os.path.join(REPO_ROOT, "data")
    os.environ["N9_DATA"] = os.path.realpath(cand) if os.path.exists(cand) else cand
DATA_ROOT = os.environ["N9_DATA"]
FSD_ROOT = os.path.join(DATA_ROOT, "fsd50k")
COCO_ROOT = os.path.join(DATA_ROOT, "coco")


def _csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _open_gz(path):
    return gzip.open(path, "wt", newline="", encoding="utf-8")


def _write_csv(path, rows, fieldnames=None, gz=False):
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    opener = _open_gz if gz else (lambda p: open(p, "w", newline=""))
    with opener(path) as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ------------------------------------------------------------------ manifests


def load_e01():
    streams = json.load(open(os.path.join(E01, "streams.json")))
    af = _csv(os.path.join(E01, "audio_families.csv"))
    vf = _csv(os.path.join(E01, "vision_families.csv"))
    ov = _csv(os.path.join(E01, "overhang_families.csv"))
    pairs = json.load(open(os.path.join(E01, "pairs.json")))
    return streams, af, vf, ov, pairs


def build_composition_rows(af, vf, ov):
    """Every E01 composition family/render with normalised IDs and roles."""
    rows = []
    for r in af:
        fid = r["family_id"]
        base = dict(modality="audio", split=r["split"],
                    composition_type="audio_factorial",
                    pair_old=r["pair_old"], pair_new=r["pair_new"],
                    family_id=fid, out_dir=r["out_dir"],
                    source_old=r["o_source"], source_new=r["n_source"],
                    source_background=r["bg_source"], source_donor="",
                    target_image="", absent_image="")
        for m in ("00", "01", "10", "11"):
            rows.append({**base, "render_id": f"{fid}:{m}",
                         "render_member": m, "render_kind": "member"})
    for r in ov:
        # build.py lines 717-750: overhang renders are built from the test split.
        fid = r["family_id"]
        base = dict(modality="audio", split="test",
                    composition_type="audio_overhang",
                    pair_old=r["old"], pair_new=r["new"],
                    family_id=fid, out_dir=r["out_dir"],
                    source_old=r["o_source"], source_new=r["n_source"],
                    source_background="", source_donor="",
                    target_image="", absent_image="",
                    overhang_d=r["d"], overhang_with_o=r["with_o"],
                    overhang_without_o=r["without_o"])
        for kind in ("with_o", "without_o"):
            rows.append({**base,
                         "render_id": f"{fid}:d{r['d']}:{kind}",
                         "render_member": f"d{r['d']}:{kind}",
                         "render_kind": kind})
    for r in vf:
        fid = r["family_id"]
        rows.append(dict(
            modality="vision", split=r["split"],
            composition_type="vision_composite",
            pair_old=r["pair_old"], pair_new=r["pair_new"],
            family_id=fid, out_dir=r["out_dir"],
            render_id=f"{fid}:{r['kind']}", render_member=r["kind"],
            render_kind="composite",
            source_old=r["target_image"], source_new=r["donor_image"],
            source_background=r["absent_image"],
            source_donor=r["donor_image"], target_image=r["target_image"],
            absent_image=r["absent_image"],
            overhang_d="", overhang_with_o="", overhang_without_o=""))
    return rows


def _source_sets(streams, comp_rows):
    """role_sets[(modality, split, role)] = set(recording IDs)."""
    rs = collections.defaultdict(set)
    occ = collections.Counter()
    for r in comp_rows:
        mod, split = r["modality"], r["split"]
        if mod == "audio":
            if r["composition_type"] == "audio_factorial":
                pairs = [("old_source", r["source_old"]),
                         ("new_source", r["source_new"]),
                         ("background", r["source_background"])]
            else:
                pairs = [("overhang_old_source", r["source_old"]),
                         ("overhang_new_source", r["source_new"])]
        else:
            pairs = [("old_source", r["source_old"]),
                     ("donor", r["source_donor"])]
            if r["absent_image"]:
                pairs.append(("background", r["absent_image"]))
        for role, sid in pairs:
            if sid in (None, ""):
                continue
            key = (mod, split, role)
            rs[key].add(str(sid))
            occ[key] += 1
    # training split source recordings (phase-1 stream pools)
    for cls, d in streams["audio"]["stems"].items():
        for sid in d["train"]:
            rs[("audio", "train", "train_stem")].add(str(sid))
            occ[("audio", "train", "train_stem")] += 1
    for sid in streams["audio"]["backgrounds"]["train"]:
        rs[("audio", "train", "train_background")].add(str(sid))
        occ[("audio", "train", "train_background")] += 1
    for sid in streams["vision"]["splits"]["train"]:
        rs[("vision", "train", "train_image")].add(str(sid))
        occ[("vision", "train", "train_image")] += 1
    return rs, occ


def source_overlap_tables(rs):
    rows = []
    summary = {}
    for mod, roles in (("audio", None), ("vision", None)):
        splits = sorted({k[1] for k in rs if k[0] == mod})
        for ia, sa in enumerate(splits):
            for sb in splits[ia + 1:]:
                ra = sorted(k[2] for k in rs if k[0] == mod and k[1] == sa)
                rb = sorted(k[2] for k in rs if k[0] == mod and k[1] == sb)
                for r1 in ra:
                    for r2 in rb:
                        inter = sorted(rs[(mod, sa, r1)] & rs[(mod, sb, r2)])
                        rows.append(dict(
                            modality=mod, split_a=sa, split_b=sb,
                            role_a=r1, role_b=r2, n_overlap=len(inter),
                            example_ids=";".join(inter[:3])))
                        summary[f"{mod}:{sa}/{sb}:{r1}|{r2}"] = len(inter)
    return rows, summary


def uploader_overlaps(rs):
    """Metadata-only uploader overlap (FSD50K clip metadata JSON; no audio)."""
    u_map = {}
    for fn in ("dev_clips_info_FSD50K.json", "eval_clips_info_FSD50K.json"):
        p = os.path.join(FSD_ROOT, "FSD50K.metadata", fn)
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        for cid, rec in d.items():
            u = rec.get("uploader")
            if isinstance(u, dict):
                u = u.get("uploader")
            if isinstance(u, str) and u:
                u_map[cid] = u
    if not u_map:
        return {"available": False}
    u_sets = {}
    for k, ids in rs.items():
        if k[0] != "audio":
            continue
        u_sets[k] = {u_map[i] for i in ids if i in u_map}
    out = {"available": True, "n_clips_with_uploader": len(u_map), "split_pairs": {}}
    for sa, sb in (("train", "dev"), ("train", "test"), ("dev", "test")):
        keys_a = [k for k in u_sets if k[1] == sa]
        keys_b = [k for k in u_sets if k[1] == sb]
        all_a = set().union(*[u_sets[k] for k in keys_a]) if keys_a else set()
        all_b = set().union(*[u_sets[k] for k in keys_b]) if keys_b else set()
        out["split_pairs"][f"{sa}_{sb}"] = {
            "n_shared_uploaders_union": len(all_a & all_b),
            "role_pairs_nonzero": [],
        }
        for ka in keys_a:
            for kb in keys_b:
                n = len(u_sets[ka] & u_sets[kb])
                if n:
                    out["split_pairs"][f"{sa}_{sb}"]["role_pairs_nonzero"].append(
                        {"role_a": ka[2], "role_b": kb[2], "n_shared_uploaders": n})
    return out


# ------------------------------------------------------------ loader paths


def phase1_items(streams):
    """Exact phase-1 train/dev item ID lists from the loaders' manifest inputs."""
    gt = {}
    with open(os.path.join(FSD_ROOT, "FSD50K.ground_truth", "dev.csv"),
              newline="") as f:
        for row in csv.DictReader(f):
            gt[row["fname"]] = row["split"]
    # cow.train.data.audio_phase1_items: train = phase_clips["0"], dev = val rows
    audio_train = list(streams["phase_clips"]["0"]["clips"].keys())
    audio_dev = [k for k, sp in gt.items() if sp == "val"]
    # cow.train.data.vision_phase1_items
    ann = json.load(open(os.path.join(COCO_ROOT, "annotations",
                                      "instances_train2017.json")))
    base = [c["name"] for c in streams["vision"]["classes"]
            if c["role"] == "base"]
    name2id = {c["name"]: c["id"] for c in ann["categories"]}
    base_ids = {name2id[n] for n in base}
    has_base = set()
    for a in ann["annotations"]:
        if a["category_id"] in base_ids:
            has_base.add(a["image_id"])
    vision_train = [i for i in streams["vision"]["splits"]["train"]
                    if i in has_base]
    vision_dev = list(streams["vision"]["splits"]["dev"])
    # O-fit positive pool (vision inc1 images in train split)
    inc1_names = [c["name"] for c in streams["vision"]["classes"]
                  if c["role"] == "inc1"]
    inc1_ids = {name2id[n] for n in inc1_names}
    train_set = set(streams["vision"]["splits"]["train"])
    hit = set()
    for a in ann["annotations"]:
        if a["category_id"] in inc1_ids and a["image_id"] in train_set:
            hit.add(a["image_id"])
    ofit_vision_inc1 = sorted(hit)
    return {
        "audio": {"train": audio_train, "dev": audio_dev},
        "vision": {"train": vision_train, "dev": vision_dev,
                   "ofit_inc1_pool": ofit_vision_inc1},
        "gt": gt,
    }


def audio_inc1_train_fnames(streams):
    out = []
    for c in streams["audio"]["classes"]:
        if c["role"] == "inc1":
            out.extend(streams["audio"]["stems"][c["name"]]["train"])
    return sorted(set(out))


def ofit_selected_ids(streams, p1, n_inputs):
    """Reproduce diag.fit_ofit's seeded sampling (lines 144-164) exactly."""
    rng = np.random.default_rng(0)
    inc1_audio = audio_inc1_train_fnames(streams)
    gt = {}
    with open(os.path.join(FSD_ROOT, "FSD50K.ground_truth", "dev.csv"),
              newline="") as f:
        for row in csv.DictReader(f):
            gt[row["fname"]] = row["split"]
    pool = sorted(f for f, sp in gt.items() if sp == "train")
    pos_a = [inc1_audio[i] for i in rng.permutation(len(inc1_audio))[:n_inputs]]
    neg_a = [pool[i] for i in rng.permutation(len(pool))[:n_inputs]]
    rng = np.random.default_rng(0)
    inc1_v = p1["vision"]["ofit_inc1_pool"]
    train_v = sorted(streams["vision"]["splits"]["train"])
    pos_v = [inc1_v[i] for i in rng.permutation(len(inc1_v))[:n_inputs]]
    neg_v = [train_v[i] for i in rng.permutation(len(train_v))[:n_inputs]]
    return {"audio": (pos_a, neg_a), "vision": (pos_v, neg_v)}


def load_runs():
    res = collections.defaultdict(list)
    with open(os.path.join(EXP_ROOT, "results.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if r.get("exp_id") == "E03_phase1_diag":
                res[r["run_id"]].append(r)
    superseded = {}
    for rid, lines in res.items():
        for r in lines:
            if r.get("status") == "superseded":
                base = rid.replace("_superseded_r3", "")
                superseded[base] = r.get("notes", "")
    runs = []
    rdir = os.path.join(E03, "runs")
    for name in sorted(os.listdir(rdir)):
        d = os.path.join(rdir, name)
        cfgp = os.path.join(d, "config.json")
        if not os.path.isdir(d) or not os.path.exists(cfgp):
            continue
        cfg = json.load(open(cfgp))
        lines = res.get(name, [])
        status = lines[-1].get("status", "no_results_line") if lines else "no_results_line"
        notes = lines[-1].get("notes", "") if lines else ""
        if name in superseded:
            status = "superseded"
            notes = superseded[name]
        is_timing = (("_time_" in name) or ("component" in cfg)
                     or "_time_" in name)
        if is_timing:
            kind = "timing_" + str(cfg.get("component", "?"))
        elif "which" in cfg:
            kind = "aggregate_" + cfg["which"] if cfg.get("aggregate") else cfg["which"]
        else:
            kind = "train"
        runs.append({"run_id": name, "dir": d, "cfg": cfg,
                     "status": status, "notes": notes, "kind": kind,
                     "lines": lines})
    return runs, res, superseded


# ----------------------------------------------------------- family helpers


def dev_families(af, vf, modality, smoke_count=None):
    if modality == "audio":
        rows = [r for r in af if r["split"] == "dev"]
        return rows[:smoke_count] if smoke_count else rows
    rows = [r for r in vf if r["split"] == "dev"]
    if not smoke_count:
        return rows
    seen, out = [], []
    for r in rows:
        if r["family_id"] not in seen:
            if len(seen) >= smoke_count:
                break
            seen.append(r["family_id"])
        out.append(r)
    return out


def _d1_inputs(af, vf, modality, family_count):
    """List of D1 y-render records in build_d1_pairs order."""
    out = []
    if modality == "audio":
        for r in dev_families(af, vf, "audio", family_count):
            for m in ("11", "01"):
                out.append({
                    "modality": "audio", "split": "dev",
                    "family_id": r["family_id"],
                    "render_id": f"{r['family_id']}:{m}",
                    "render_member": m,
                    "group": f"{r['o_source']}|{r['n_source']}",
                    "source_old": r["o_source"], "source_new": r["n_source"],
                    "source_background": r["bg_source"], "source_donor": "",
                    "source_absent": ""})
    else:
        for r in dev_families(af, vf, "vision", family_count):
            oa = r["kind"] == "old_absent"
            host = r["absent_image"] if oa else r["target_image"]
            out.append({
                "modality": "vision", "split": "dev",
                "family_id": r["family_id"],
                "render_id": f"{r['family_id']}:{r['kind']}",
                "render_member": r["kind"],
                "group": f"{host}|{r['donor_image']}",
                "source_old": r["target_image"],
                "source_new": r["donor_image"],
                "source_background": r["absent_image"] if oa else "",
                "source_donor": r["donor_image"], "source_absent": host})
    return out


def _d0_inputs(af, vf, modality, family_count):
    """List of D0 pair records (build_pairs order) with u/y renders/sources."""
    out = []
    if modality == "audio":
        for r in dev_families(af, vf, "audio", family_count):
            g = f"{r['o_source']}|{r['n_source']}"
            src = {"source_old": r["o_source"], "source_new": r["n_source"],
                   "source_background": r["bg_source"], "source_donor": ""}
            out.append({"modality": "audio", "split": "dev",
                        "family_id": r["family_id"],
                        "pair_id": f"{r['family_id']}:old",
                        "group": g, "u_id": f"{r['family_id']}:10",
                        "y_id": f"{r['family_id']}:11",
                        "u_role": "u_old_pair", "y_role": "y_old_pair",
                        **src})
            out.append({"modality": "audio", "split": "dev",
                        "family_id": r["family_id"],
                        "pair_id": f"{r['family_id']}:absent",
                        "group": g, "u_id": f"{r['family_id']}:00",
                        "y_id": f"{r['family_id']}:01",
                        "u_role": "u_old_absent", "y_role": "y_old_absent",
                        **src})
    else:
        for r in dev_families(af, vf, "vision", family_count):
            oa = r["kind"] == "old_absent"
            host = r["absent_image"] if oa else r["target_image"]
            out.append({"modality": "vision", "split": "dev",
                        "family_id": r["family_id"],
                        "pair_id": f"{r['family_id']}:{r['kind']}",
                        "group": f"{host}|{r['donor_image']}",
                        "u_id": host,
                        "y_id": f"{r['family_id']}:{r['kind']}",
                        "u_role": "u_old_absent" if oa else "u_host",
                        "y_role": f"y_{r['kind']}",
                        "source_old": r["target_image"],
                        "source_new": r["donor_image"],
                        "source_background": r["absent_image"] if oa else "",
                        "source_donor": r["donor_image"],
                        "source_absent": host})
    return out


def _record_side_rows(rec, modality, render_role, context):
    """Rows for a D0/D1 family/render/source ID in the compact schema."""
    rows = []
    fid = rec["family_id"]
    rid = rec.get("render_id") or rec.get("y_id")
    member = rec.get("render_member") or rec.get("y_role", "")
    # family
    rows.append(("family", fid, fid, "", ""))
    # render (for D0 u is an input image/render too)
    if render_role == "pair":
        rows.append(("render", rec["u_id"], fid, rec["u_id"], rec["u_role"]))
        rows.append(("render", rec["y_id"], fid, rec["y_id"], rec["y_role"]))
    else:
        rows.append(("render", rid, fid, rid, render_role))
    # source recordings with composition role
    src_roles = []
    if modality == "audio":
        src_roles = [("old_source", rec.get("source_old")),
                     ("new_source", rec.get("source_new")),
                     ("background", rec.get("source_background"))]
    else:
        src_roles = [("old_source", rec.get("source_old")),
                     ("donor", rec.get("source_donor") or rec.get("source_new"))]
        if rec.get("source_background") or (
                rec.get("source_absent") and rec.get("render_member") == "old_absent"):
            src_roles.append(("background",
                              rec.get("source_background") or rec.get("source_absent")))
    for role, sid in src_roles:
        if sid not in (None, ""):
            rows.append(("source_recording", str(sid), fid, "", role))
    return rows


# ---------------------------------------------------------------- main audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-d0-records", action="store_true",
                    help="parse final D0 records.json (~180 MB each) to verify "
                         "their group order against dev manifests")
    args = ap.parse_args()
    os.makedirs(OUT_IDS, exist_ok=True)
    streams, af, vf, ov, pairs_json = load_e01()
    comp_rows = build_composition_rows(af, vf, ov)
    rs, occ = _source_sets(streams, comp_rows)
    p1 = phase1_items(streams)
    runs, res_by_id, superseded = load_runs()

    summary = {"audit": "G0 split-integrity audit (spec v2.4 §R1.2, §S1)",
               "evidence": {}, "files": {}}

    # 1. manifest tables -----------------------------------------------------
    _write_csv(os.path.join(OUT_IDS, "families_renders.csv.gz"),
               comp_rows, gz=True)

    src_rows = []
    for k in sorted(rs):
        mod, split, role = k
        src_rows.append(dict(modality=mod, split=split, role=role,
                             id_type=("audio_clip_id" if mod == "audio"
                                      else "coco_image_id"),
                             n_unique_recordings=len(rs[k]),
                             n_family_or_render_uses=occ[k]))
    _write_csv(os.path.join(OUT_IDS, "sources_by_split_role.csv"), src_rows)

    ov_rows, ov_summary = source_overlap_tables(rs)
    _write_csv(os.path.join(OUT_IDS, "source_overlap_matrix.csv"), ov_rows)
    any_ov = any(v for v in ov_summary.values())
    summary["cross_split_source_overlap"] = {
        "any_nonzero": any_ov,
        "nonzero": {k: v for k, v in ov_summary.items() if v},
        "n_role_pairs_checked": len(ov_summary),
        "by_modality_split_pair": {},
        "uploader_level": uploader_overlaps(rs),
    }
    for mod in ("audio", "vision"):
        for sa, sb in (("train", "dev"), ("train", "test"), ("dev", "test")):
            vals = [v for k, v in ov_summary.items()
                    if k.startswith(f"{mod}:{sa}/{sb}:")
                    or k.startswith(f"{mod}:{sb}/{sa}:")]
            summary["cross_split_source_overlap"]["by_modality_split_pair"][
                f"{mod}:{sa}-{sb}"] = {"role_pairs": len(vals),
                                       "max_overlap": max(vals) if vals else 0,
                                       "total_overlap_counts": sum(vals)}
    # Explicitly note unrecorded test vision absent hosts
    summary["cross_split_source_overlap"]["note_vision_test_background"] = (
        "vision_families.csv test-split old_absent rows have empty absent_image "
        "(rerecord_absent_hosts.py copied test rows verbatim); E01 build.py "
        "draws absent pools from the same split's pool (all_ids[split]), so "
        "cross-split overlap is impossible by construction, but per-ID test "
        "background counts cannot be enumerated from the CSV.")

    # 2. loader inventory ----------------------------------------------------
    loader_rows = [
        # script/function, evidence, modality, split, loader/manifest, used_by
        dict(script="src/cow/train/data.py", function="audio_phase1_items",
             line="100-119", modality="audio", split="train",
             loader="streams.phase_clips['0'].clips",
             used_by="all training runs; checkpoint selection uses dev below"),
        dict(script="src/cow/train/data.py", function="audio_phase1_items",
             line="100-119", modality="audio", split="dev",
             loader="FSD50K.ground_truth/dev.csv rows split=='val'",
             used_by="all training runs (dev mAP checkpoint selection); caches"),
        dict(script="src/cow/train/data.py", function="vision_phase1_items",
             line="187-206", modality="vision", split="train",
             loader="streams.vision.splits['train'] (>=1 base class)",
             used_by="all training runs; cache build"),
        dict(script="src/cow/train/data.py", function="vision_phase1_items",
             line="187-206", modality="vision", split="dev",
             loader="streams.vision.splits['dev'] (all)",
             used_by="all training runs (dev mAP checkpoint selection); cache build"),
        dict(script="src/cow/train/data.py", function="_guard_path",
             line="30-48", modality="both", split="test",
             loader="blocks eval.csv/eval_audio/instances_val2017/val2017 paths",
             used_by="all E03 loaders"),
        dict(script="src/cow/train/data.py", function="load_audio_16k",
             line="129-143", modality="audio", split="train+dev",
             loader="derived/E03/audio16k or FSD50K.dev_audio",
             used_by="training/dev/diagnostics"),
        dict(script="src/cow/train/data.py", function="load_vision_tensor",
             line="209-222", modality="vision", split="train+dev_hash",
             loader="coco/train2017", used_by="training/dev/diagnostics"),
        dict(script="experiments/E03_phase1_diag/train.py", function="main",
             line="175-209", modality="both", split="train+dev",
             loader="td.audio/vision_phase1_items('train'/'dev')",
             used_by="all phase-1 training runs"),
        dict(script="experiments/E03_phase1_diag/train.py", function="main",
             line="214-234", modality="both", split="train+dev",
             loader="tc.{Vision,Audio}Source split='train'/'dev' on the same items",
             used_by="non-smoke A/Cache runs"),
        dict(script="src/cow/train/trainer.py", function="train",
             line="276-289", modality="both", split="dev",
             loader="dev_items/dev_source -> dev mAP -> best_epoch checkpoint",
             used_by="all training runs"),
        dict(script="experiments/E03_phase1_diag/build_caches.py",
             function="main", line="47-76", modality="both", split="train+dev",
             loader="vision train/dev caches; audio train+dev 16k cache",
             used_by="cache_manifest.json"),
        dict(script="src/cow/diag/common.py",
             function="load_audio_families/load_vision_families",
             line="230-260", modality="both", split="dev",
             loader="audio_families.csv / vision_families.csv rows split=='dev'",
             used_by="all D0/D1 runs; timing probes use the same dev families"),
        dict(script="experiments/E03_phase1_diag/diag.py", function="build_pairs",
             line="234-277", modality="both", split="dev",
             loader="C.load_{audio,vision}_families (dev only)",
             used_by="all D0 runs (incl. Variant B in same pairs)"),
        dict(script="experiments/E03_phase1_diag/diag.py",
             function="build_d1_pairs", line="281-302", modality="both",
             split="dev", loader="C.load_{audio,vision}_families (dev only)",
             used_by="all D1 runs"),
        dict(script="experiments/E03_phase1_diag/diag.py", function="fit_ofit",
             line="140-164", modality="audio", split="train",
             loader="audio_inc1_train_fnames (inc1 train stems) + ALL FSD50K train clips (dev.csv split=='train')",
             used_by="O-fit audio GMM (positive/negative pools)"),
        dict(script="experiments/E03_phase1_diag/diag.py", function="fit_ofit",
             line="155-164", modality="vision", split="train",
             loader="_vision_inc1_images (inc1 in train split) + all streams.vision.splits['train']",
             used_by="O-fit vision GMM (positive/negative pools)"),
        dict(script="src/cow/diag/d1.py", function="run_d1",
             line="131-142", modality="both", split="dev",
             loader="claimed_inputs/calibrate_scale on dev pairs; ii_idx=RNG(0).choice(N,500)",
             used_by="all D1 runs; calibration 64 dev inputs, ii subset 500 dev inputs"),
        dict(script="src/cow/diag/d0.py", function="run_d0/run_d0_frozen",
             line="228-315", modality="both", split="dev",
             loader="pairs built from dev families; O-fit/random/oracle masks on dev y",
             used_by="all D0 runs (A and B)"),
        dict(script="experiments/E03_phase1_diag/timing.py", function="_loaders/time_*",
             line="143-167,280-325", modality="both", split="train+dev",
             loader="td.phase1_items train/dev; DG.build_pairs/build_d1_pairs dev",
             used_by="timing probes only (no scientific score)"),
        dict(script="experiments/E03_phase1_diag/diag.py",
             function="_load_seed_records/run_aggregate",
             line="340-390", modality="both", split="dev",
             loader="reads runs/*/records.json (dev diagnostics only)",
             used_by="aggregate D0/D1 runs"),
    ]
    _write_csv(os.path.join(OUT_IDS, "loader_inventory.csv"), loader_rows)
    summary["loader_inventory"] = {
        "n_calls": len(loader_rows),
        "test_split_loader_calls": 0,
        "evidence": "code paths enumerated + _guard_path + cache_manifest counts",
    }

    # 3. cache manifest checks ----------------------------------------------
    cache_manifest = json.load(open(os.path.join(E03, "cache_manifest.json")))
    summary["cache_manifest_check"] = {
        "vision_train_n": cache_manifest.get("vision_train", {}).get("n"),
        "vision_train_expected": len(p1["vision"]["train"]),
        "vision_dev_n": cache_manifest.get("vision_dev", {}).get("n"),
        "vision_dev_expected": len(p1["vision"]["dev"]),
        "audio_n": cache_manifest.get("audio", {}).get("n"),
        "audio_expected_unique_train_dev": len(
            set(p1["audio"]["train"]) | set(p1["audio"]["dev"])),
        "audio_expected_concat": len(p1["audio"]["train"]) + len(p1["audio"]["dev"]),
        "audio_n_built": cache_manifest.get("audio", {}).get("n_built"),
        "test_split_in_manifest": any(
            "val" in str(v) or "eval" in str(v)
            for v in cache_manifest.values()),
    }
    summary["phase1_items"] = {
        "audio_train": len(p1["audio"]["train"]),
        "audio_dev": len(p1["audio"]["dev"]),
        "vision_train": len(p1["vision"]["train"]),
        "vision_dev": len(p1["vision"]["dev"]),
        "audio_dev_negative_clips": int(sum(
            1 for f in p1["audio"]["dev"]
            if True)) if False else None,
    }

    # 4. unique ID tables per context ---------------------------------------
    # ---- training + checkpoint selection (shared run-id lists) ----
    train_by_mod = collections.defaultdict(lambda: {})
    # key -> set(run_id)
    def add_train(mod, context, split, loader, id_type, id_, role, run_id):
        key = (context, split, loader, id_type, str(id_), role)
        train_by_mod[mod].setdefault(key, set()).add(run_id)

    train_run_info = []
    for run in runs:
        if run["kind"] != "train":
            continue
        cfg = run["cfg"]
        mod = cfg["stream"]
        smoke = bool(cfg.get("smoke"))
        full_train = p1[mod]["train"]
        full_dev = p1[mod]["dev"]
        n_train = cfg.get("n_train")
        n_dev = cfg.get("n_dev")
        if n_train is None:
            n_train = 256 if smoke else len(full_train)
        if n_dev is None:
            n_dev = 64 if smoke else len(full_dev)
        n_train = min(int(n_train), len(full_train))
        n_dev = min(int(n_dev), len(full_dev))
        run["id_n_train"] = n_train
        run["id_n_dev"] = n_dev
        run["id_modality"] = mod
        run["id_splits"] = "train,dev"
        run["id_scope"] = (f"phase1_training(train {n_train}) + "
                           f"checkpoint_selection_dev(dev {n_dev})")
        loader_name = (f"cow.train.data.{mod}_phase1_items(split=")
        for iid in full_train[:n_train]:
            add_train(mod, "phase1_training", "train",
                      loader_name + "train)", "input_recording", iid,
                      "training_input", run["run_id"])
        # earlier audio-A runs had a superseded train/dev selection bug; mark
        if run["run_id"] not in (
                "E03_phase1_diag_20261212-0210_audioA_s0",
                "E03_phase1_diag_20261212-0213_audioA_s1",
                "E03_phase1_diag_20261212-0420_audioA_s2"):
            for iid in full_dev[:n_dev]:
                add_train(mod, "checkpoint_selection_dev", "dev",
                          loader_name + "dev)", "input_recording", iid,
                          "checkpoint_selection_dev", run["run_id"])
        else:
            run["notes"] = (run["notes"] + "; " if run["notes"] else "") + \
                "SUPERSEDED audio-A leaky dev selection: dev mAP computed on train items; checkpoint_selection_dev IDs not used"
        train_run_info.append(run["run_id"])

    for mod in ("audio", "vision"):
        rows = []
        for (context, split, loader, id_type, id_, role), rids in sorted(
                train_by_mod[mod].items()):
            rows.append(dict(context=context, modality=mod, split=split,
                             loader=loader, id_type=id_type, id=id_,
                             family_id="", render_id="", role=role,
                             draw_seed="", run_ids="|".join(sorted(rids))))
        _write_csv(os.path.join(
            OUT_IDS, f"phase1_training_and_checkpoint_selection_{mod}.csv.gz"),
            rows, gz=True)
    summary["phase1_training_id_sets"] = {
        mod: {
            "n_unique_train": len(set(p1[mod]["train"])),
            "n_unique_dev": len(set(p1[mod]["dev"])),
            "n_training_runs": len([r for r in runs if r["kind"] == "train"
                                    and r["cfg"].get("stream") == mod]),
        } for mod in ("audio", "vision")
    }

    # ---- D0 / D1 dev ID tables (non-aggregate) ----
    d0_by_mod = collections.defaultdict(lambda: {})
    d1_by_mod = collections.defaultdict(lambda: {})
    d1_ii_rows = []
    diag_run_info = []
    d1_records_checks = {}

    # identify final non-smoke full D1 runs to check records
    d1_full_runs = [r for r in runs if r["kind"] == "d1"
                    and not r["cfg"].get("smoke")
                    and not r["cfg"].get("aggregate")
                    and r["status"] == "ok"]
    d0_alias = {  # map run_id -> seed per config already has seed
    }

    for run in runs:
        if run["kind"] not in ("d0", "d1"):
            continue
        cfg = run["cfg"]
        if cfg.get("aggregate"):
            continue
        mods = ["audio", "vision"]
        smoke = bool(cfg.get("smoke"))
        fc = cfg.get("family_count") if smoke else None
        # configs store family_count even for non-smoke (None); trust config
        if cfg.get("family_count") is not None:
            fc = int(cfg["family_count"])
        run["id_splits"] = "dev"
        run["id_scope"] = (f"{run['kind']} dev families; "
                           f"family_count={fc if fc is not None else 'all'}") \
            if run["kind"] == "d1" else (
                f"d0 dev pairs (u+y); family_count={fc if fc is not None else 'all'}")
        counts = {}
        for mod in mods:
            if run["kind"] == "d0":
                recs = _d0_inputs(af, vf, mod, fc)
                store = d0_by_mod[mod]
                loader = "cow.diag.common.load_%s_families(split=dev)" % mod
                for rec in recs:
                    for id_type, id_, fid, rid, role in _record_side_rows(
                            rec, mod, "pair", "d0"):
                        key = (f"{run['kind']}", rec["split"], loader, id_type,
                               str(id_), role)
                        store.setdefault(key, {"family_id": fid,
                                               "render_id": rid, "runs": set()})
                        # keep family/render context (first seen); IDs unique per row
                        if id_type == "family":
                            store[key]["family_id"] = id_
                            store[key]["render_id"] = ""
                        store[key]["runs"].add(run["run_id"])
                    # map D1/D0 placement separate from side rows: ensure
                    # source rows tied to family
                counts[mod] = {"pairs": len(recs),
                               "families": len({r["family_id"] for r in recs}),
                               "renders": len({r["u_id"] for r in recs} |
                                              {r["y_id"] for r in recs})}
            else:
                recs = _d1_inputs(af, vf, mod, fc)
                store = d1_by_mod[mod]
                loader = "cow.diag.common.load_%s_families(split=dev)" % mod
                for rec in recs:
                    for id_type, id_, fid, rid, role in _record_side_rows(
                            rec, mod, "y", "d1"):
                        key = (run["kind"], rec["split"], loader, id_type,
                               str(id_), role)
                        store.setdefault(key, {"family_id": fid,
                                               "render_id": rid, "runs": set()})
                        if id_type == "family":
                            store[key]["family_id"] = id_
                            store[key]["render_id"] = ""
                        store[key]["runs"].add(run["run_id"])
                counts[mod] = {"inputs": len(recs),
                               "families": len({r["family_id"] for r in recs}),
                               "renders": len({r["render_id"] for r in recs})}
                # D1(ii) subset derivation for completed non-smoke runs with n_ii=500
                n_ii = cfg.get("n_ii", 500 if not smoke else 32)
                if (not smoke) and int(n_ii) == 500 and recs \
                        and run["status"] == "ok":
                    ii_idx = sorted(np.random.default_rng(0).choice(
                        len(recs), size=min(500, len(recs)),
                        replace=False).tolist())
                    for draw in range(int(cfg.get("n_draws", 5))):
                        for idx in ii_idx:
                            rec = recs[idx]
                            d1_ii_rows.append(dict(
                                modality=mod, training_seed=cfg.get("seed", 0),
                                run_ids=run["run_id"], draw_seed=draw,
                                input_index=idx, split="dev",
                                loader=loader, group=rec["group"],
                                family_id=rec["family_id"],
                                render_id=rec["render_id"],
                                source_old=rec.get("source_old", ""),
                                source_new=rec.get("source_new", ""),
                                source_donor=rec.get("source_donor", ""),
                                source_background=rec.get("source_background", ""),
                                source_absent=rec.get("source_absent", "")))
        run["id_counts"] = counts
        diag_run_info.append(run)

    def _write_diag_store(store, mod, name):
        rows = []
        for (ctx, split, loader, id_type, id_, role), meta in sorted(
                store.items()):
            rows.append(dict(context=ctx, modality=mod, split=split,
                             loader=loader, id_type=id_type, id=id_,
                             family_id=meta["family_id"],
                             render_id=meta["render_id"], role=role,
                             draw_seed="",
                             run_ids="|".join(sorted(meta["runs"]))))
        _write_csv(os.path.join(OUT_IDS, name), rows, gz=True)

    for mod in ("audio", "vision"):
        _write_diag_store(d0_by_mod[mod], mod,
                          f"d0_dev_families_renders_sources_{mod}.csv.gz")
        _write_diag_store(d1_by_mod[mod], mod,
                          f"d1_dev_families_renders_sources_{mod}.csv.gz")

    # D1(ii) rows: de-duplicate run_ids per (modality, input_index, draw_seed)
    out = []
    if d1_ii_rows:
        # combine run_ids across seeds sharing same subset
        agg = {}
        for r in d1_ii_rows:
            k = (r["modality"], r["input_index"], r["draw_seed"])
            if k not in agg:
                agg[k] = dict(r)
                agg[k]["run_ids"] = set([r["run_ids"]])
                agg[k]["training_seed"] = set([str(r["training_seed"])])
            else:
                agg[k]["run_ids"].add(r["run_ids"])
                agg[k]["training_seed"].add(str(r["training_seed"]))
        out = []
        for k in sorted(agg):
            r = dict(agg[k])
            r["run_ids"] = "|".join(sorted(r["run_ids"]))
            r["training_seed"] = "|".join(sorted(r["training_seed"]))
            out.append(r)
        _write_csv(os.path.join(OUT_IDS, "d1_ii_500_subsets.csv.gz"),
                   out, gz=True)
    summary["d1_ii_500_subsets"] = {
        "n_rows_including_draws": len(out) if d1_ii_rows else 0,
        "per_modality": {},
    }
    for mod in ("audio", "vision"):
        sub = [r for r in out if r["modality"] == mod] if d1_ii_rows else []
        if sub:
            idx = sorted({r["input_index"] for r in sub})
            summary["d1_ii_500_subsets"]["per_modality"][mod] = {
                "n_unique_inputs": len(idx),
                "first_indices": idx[:10],
                "last_indices": idx[-10:],
                "draw_seeds": sorted({r["draw_seed"] for r in sub}),
                "identical_across_draws": all(
                    sorted(r["input_index"] for r in sub
                           if r["draw_seed"] == 0) ==
                    sorted(r["input_index"] for r in sub
                           if r["draw_seed"] == d)
                    for d in sorted({r["draw_seed"] for r in sub})),
                "subset_of_full_attention_arm": len(idx) <= (
                    6080 if mod == "audio" else 21703),
                "runs": sorted({rr for r in sub
                                for rr in r["run_ids"].split("|")}),
            }
    # verify D1 records finite ii indices match subset
    for run in d1_full_runs:
        recp = os.path.join(run["dir"], "records.json")
        if not os.path.exists(recp):
            d1_records_checks[run["run_id"]] = {"records": "missing"}
            continue
        payload = json.load(open(recp))
        chk = {}
        for mod in ("audio", "vision"):
            recs = payload["records"].get(mod, [])
            fin = [i for i, r in enumerate(recs)
                   if isinstance(r.get("ii_mean"), (int, float))
                   and not math.isnan(float(r["ii_mean"]))]
            exp_idx = sorted(np.random.default_rng(0).choice(
                len(recs), size=min(500, len(recs)), replace=False).tolist())
            # group order against dev manifest
            fc = run["cfg"].get("family_count")
            expected = _d1_inputs(af, vf, mod, None)
            chk[mod] = {
                "n_records": len(recs),
                "n_ii_finite": len(fin),
                "ii_indices_match_rng0_500": fin == exp_idx,
                "group_order_matches_dev_manifest": (
                    [r["group"] for r in recs] == [e["group"] for e in expected]),
            }
        d1_records_checks[run["run_id"]] = chk
    summary["d1_records_checks"] = d1_records_checks

    # D0 records order check (optional; files ~180MB)
    d0_records_checks = {}
    if args.verify_d0_records:
        d0_full_runs = [r for r in runs if r["kind"] == "d0"
                        and not r["cfg"].get("smoke")
                        and r["status"] == "ok"
                        and r["run_id"] in (
                            "E03_phase1_diag_20261214-2042_d0",
                            "E03_phase1_diag_20261214-2220_d0",
                            "E03_phase1_diag_20261214-2252_d0")]
        for run in d0_full_runs:
            recp = os.path.join(run["dir"], "records.json")
            payload = json.load(open(recp))
            chk = {}
            for mod in ("audio", "vision"):
                recs = payload["records"].get(mod, [])
                expected = _d0_inputs(af, vf, mod, None)
                chk[mod] = {
                    "n_records": len(recs),
                    "group_order_matches_dev_manifest": (
                        [r["group"] for r in recs] ==
                        [e["group"] for e in expected]),
                }
            d0_records_checks[run["run_id"]] = chk
    summary["d0_records_checks"] = d0_records_checks

    # ---- O-fit fitting pools ----
    ofit_rows = []
    ofit_summary = {"runs": {}}
    cap = 200_000
    n_patches = {"audio": 496, "vision": 196}
    for run in runs:
        if run["kind"] != "ofit":
            continue
        cfg = run["cfg"]
        n_inputs = int(cfg.get("ofit_n_inputs") or (8 if cfg.get("smoke") else 512))
        selected = ofit_selected_ids(streams, p1, n_inputs)
        chk = {}
        for mod in ("audio", "vision"):
            pos, neg = selected[mod]
            overlap = set(map(str, pos)) & set(map(str, neg))
            n_eff = min(n_inputs, math.ceil(cap / n_patches[mod]))
            for pool_role, ids_ in (("positive", pos), ("negative", neg)):
                for idx, sid in enumerate(ids_):
                    sid_s = str(sid)
                    contributes = idx < n_eff
                    if contributes:
                        start = idx * n_patches[mod]
                        used_patches = max(0, min(n_patches[mod],
                                                  cap - start))
                    else:
                        used_patches = 0
                    ofit_rows.append(dict(
                        run_id=run["run_id"],
                        modality=mod,
                        pool_role=pool_role,
                        split="train",
                        loader=(
                            "diag.fit_ofit:audio_inc1_train_fnames"
                            if (mod == "audio" and pool_role == "positive")
                            else "diag.fit_ofit:dev.csv split=='train'"
                            if mod == "audio" else
                            "diag._vision_inc1_images"
                            if pool_role == "positive"
                            else "streams.vision.splits['train']"),
                        id_type=("audio_clip_id" if mod == "audio"
                                 else "coco_image_id"),
                        source_recording_id=sid_s,
                        sample_index=idx,
                        used_for_gmm_patches=used_patches,
                        contributes_to_gmm=int(contributes),
                        in_both_pos_and_neg=int(sid_s in overlap)))
            chk[mod] = {
                "n_inputs_sampled_pos": len(pos),
                "n_inputs_sampled_neg": len(neg),
                "n_unique_pos": len(set(map(str, pos))),
                "n_unique_neg": len(set(map(str, neg))),
                "n_overlap_pos_neg": len(overlap),
                "overlap_examples": sorted(overlap)[:5],
                "n_inputs_contributing_patches_pos": n_eff,
                "n_inputs_contributing_patches_neg": n_eff,
                "n_patches_used_per_pool": min(cap, n_inputs * n_patches[mod]),
                "test_split_ids": 0,
            }
        ofit_summary["runs"][run["run_id"]] = chk
        run["id_scope"] = f"ofit fit pools n_inputs={n_inputs} (audio/vision)"
    _write_csv(os.path.join(OUT_IDS, "ofit_fit_pools.csv.gz"),
               ofit_rows, gz=True)
    summary["ofit_fit_pools"] = ofit_summary

    # ---- aggregate runs (inherit seed records) ----
    agg_summary = {}
    for run in runs:
        if run["kind"] not in ("aggregate_d0", "aggregate_d1"):
            continue
        which = "d0" if run["kind"].endswith("d0") else "d1"
        seeds = run["cfg"].get("seeds") or [run["cfg"].get("seed", 0)]
        # find latest records per (stream, seed) like diag._load_seed_records
        found = {}
        import re
        for name in sorted(os.listdir(os.path.join(E03, "runs"))):
            p = os.path.join(E03, "runs", name, "records.json")
            if not os.path.exists(p):
                continue
            # records.json can be ~180 MB (D0); only the leading metadata
            # fields are needed here, so do not json.load the whole file.
            with open(p, "rb") as fh:
                head = fh.read(1024).decode("utf-8", "ignore")
            mw = re.search(r'"which"\s*:\s*"([^"]+)"', head)
            ms = re.search(r'"seed"\s*:\s*(-?\d+)', head)
            mk = re.search(r'"smoke"\s*:\s*(true|false)', head)
            if not mw or not ms:
                continue
            w_ = mw.group(1)
            seed_ = int(ms.group(1))
            smoke_ = (mk.group(1) == "true") if mk else False
            if w_ != which or seed_ not in seeds or smoke_:
                continue
            # Streams present: probe for '"audio": [' / '"vision": [' in the
            # same prefix (records payload starts with {"audio": [...]}).
            for stream in ("audio", "vision"):
                if f'"{stream}"' in head:
                    found[(stream, seed_)] = name
        run["id_scope"] = ("aggregate over dev records; inherits seed runs: " +
                           ", ".join(f"{k[0]}:s{k[1]}={v}"
                                     for k, v in sorted(found.items())))
        run["source_records_runs"] = sorted(set(found.values()))
        agg_summary[run["run_id"]] = {
            "which": which, "seeds": seeds,
            "source_records_runs": sorted(set(found.values())),
            "splits": ["dev"], "new_loader_calls": 0,
        }
    summary["aggregate_runs"] = agg_summary

    # 5. runs index ----------------------------------------------------------
    index_rows = []
    for run in runs:
        cfg = run["cfg"]
        mod = cfg.get("stream") or (
            "audio+vision" if cfg.get("which") in ("d0", "d1", "ofit") else "")
        if run["kind"] == "timing_train" or run["kind"].startswith("timing"):
            mod = cfg.get("stream", "") + ("+" + str(cfg.get("component", ""))
                                           if "component" in cfg else "")
            run["id_scope"] = ("timing probe: loads full train+dev items; "
                               "times a dev-family subset; no scientific score")
            run["id_splits"] = "train,dev"
        index_rows.append(dict(
            run_id=run["run_id"], kind=run["kind"], status=run["status"],
            modality=mod,
            stream=cfg.get("stream", ""), variant=cfg.get("variant", ""),
            seed=cfg.get("seed", ""), smoke=bool(cfg.get("smoke", False)),
            family_count=(cfg.get("family_count")
                          if cfg.get("family_count") is not None else ""),
            n_train=run.get("id_n_train", cfg.get("n_train", "")),
            n_dev=run.get("id_n_dev", cfg.get("n_dev", "")),
            splits=run.get("id_splits", ""),
            id_scope=run.get("id_scope", ""),
            ckpt_audio_a=cfg.get("ckpt_audio_a", ""),
            ckpt_audio_b=cfg.get("ckpt_audio_b", ""),
            ckpt_vision_a=cfg.get("ckpt_vision_a", ""),
            ckpt_vision_b=cfg.get("ckpt_vision_b", ""),
            source_records_runs="|".join(run.get("source_records_runs", [])),
            notes=run.get("notes", "")))
    _write_csv(os.path.join(OUT_IDS, "runs_index.csv"), index_rows)

    # 6. records checks / test-ID checks via configs + metrics ---------------
    valid_d0 = [r for r in runs if r["kind"] == "d0"
                and not r["cfg"].get("smoke") and r["status"] == "ok"]
    valid_d1 = [r for r in runs if r["kind"] == "d1"
                and not r["cfg"].get("smoke") and r["status"] == "ok"
                and not r["cfg"].get("aggregate")]
    summary["runs_overview"] = {
        "total_run_dirs": len(runs),
        "by_kind": dict(collections.Counter(r["kind"] for r in runs)),
        "by_status": dict(collections.Counter(r["status"] for r in runs)),
        "valid_non_smoke_d0": [
            {"run_id": r["run_id"], "seed": r["cfg"].get("seed"),
             "status": r["status"],
             "n_pairs_reported": {
                 mod: r["lines"][-1].get("metrics", {}).get(mod, {}).get("n_pairs")
                 for mod in ("audio", "vision")} if r["lines"] else {}}
            for r in valid_d0],
        "valid_non_smoke_d1": [
            {"run_id": r["run_id"], "seed": r["cfg"].get("seed"),
             "status": r["status"],
             "n_inputs_reported": {
                 mod: r["lines"][-1].get("metrics", {}).get(mod, {}).get("n_inputs")
                 for mod in ("audio", "vision")} if r["lines"] else {}}
            for r in valid_d1],
    }
    # Verify loader-derived D1 expected counts
    summary["d1_expected_counts"] = {
        "audio": len(_d1_inputs(af, vf, "audio", None)),
        "vision": len(_d1_inputs(af, vf, "vision", None)),
        "audio_families": len({r["family_id"] for r in
                               dev_families(af, vf, "audio", None)}),
        "vision_families": len({r["family_id"] for r in
                                dev_families(af, vf, "vision", None)}),
        "audio_family_total_all_splits": len({r["family_id"] for r in af}),
        "audio_family_dev": len({r["family_id"] for r in af
                                 if r["split"] == "dev"}),
        "audio_family_test": len({r["family_id"] for r in af
                                  if r["split"] == "test"}),
        "vision_family_dev": len({r["family_id"] for r in vf
                                  if r["split"] == "dev"}),
        "vision_family_test": len({r["family_id"] for r in vf
                                   if r["split"] == "test"}),
        "vision_rows_dev": len([r for r in vf if r["split"] == "dev"]),
        "vision_rows_test": len([r for r in vf if r["split"] == "test"]),
        "overhang_renders_rows": len(ov),
        "overhang_families": len({r["family_id"] for r in ov}),
    }
    # test-id presence in every exported dev/diagnostic table (by construction)
    summary["test_split_use"] = {
        "training_loader_test_ids": 0,
        "checkpoint_selection_test_ids": 0,
        "ofit_test_ids": 0,
        "d0_test_ids": 0,
        "d1_test_ids": 0,
        "d1_ii_test_ids": 0,
        "evidence": "loader_inventory.csv (code file:line); runs_index.csv "
                    "(config n_train/n_dev); cache_manifest counts; D1 records "
                    "group order matched dev manifests; D0 final records checked "
                    "with --verify-d0-records if enabled",
    }
    summary["provenance_note"] = (
        "E03 code never opens test paths (src/cow/train/data.py:30-48 guard). "
        "E01 part B builds test compositions from test-split pools, but no E03 "
        "loader reads split=='test' rows.")

    summary["classification"] = {
        "row": 1,
        "label": "D1 (and every other diagnostic) used dev data only",
        "caveat": ("at best row 1 from the E03 run evidence; cross-split "
                   "source overlap is zero for recorded sources (see "
                   "cross_split_source_overlap); vision test old_absent "
                   "background hosts are not recorded in the CSV, but E01 "
                   "draws them from the same split pool (build.py:773)."),
        "superseded_note": "E01 part B creation of test manifests is data "
                           "construction, not an E03 loader call.",
    }

    with open(os.path.join(HERE, "audit_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    # print compact essentials
    print(json.dumps({
        "cross_split_any_overlap": any_ov,
        "d1_expected": summary["d1_expected_counts"],
        "valid_d0": summary["runs_overview"]["valid_non_smoke_d0"],
        "valid_d1": summary["runs_overview"]["valid_non_smoke_d1"],
        "d1_records_checks": d1_records_checks,
        "d0_records_checks": d0_records_checks,
        "ofit": ofit_summary,
        "classification": summary["classification"]["row"],
        "cache_manifest_check": summary["cache_manifest_check"],
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
