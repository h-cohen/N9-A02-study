"""E03_phase1_diag — diagnostics entrypoint.

Usage:
    uv run --env-file .env python experiments/E03_phase1_diag/diag.py \
        --which {ofit,d0,d1} [--smoke] [--ckpt-audio-a PATH] ...

``ofit`` fits and caches the LSL layer-0 diagonal GMMs (both streams).
``d0`` / ``d1`` load the cached O-fit models and the phase-1 checkpoints and
write ``d0_table.csv`` / ``d1_table.csv`` + ``report.md``.

Every invocation creates ``runs/<run_id>/{config.json,log.txt,metrics.json}``
and appends one ``experiments/results.jsonl`` line.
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

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TIMM_FUSED_ATTN", "0")

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False   # fp32 diagnostics are fp32
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(16)

from cow.backbones import wrap_backbone  # noqa: E402
from cow.loaders import load_beats, load_vit  # noqa: E402
from cow.train import data as td  # noqa: E402
from cow.train.model import load_checkpoint  # noqa: E402
from cow.diag.ofit import DiagonalGMM, OfitModel  # noqa: E402
from cow.diag import common as C  # noqa: E402
from cow.diag import d0 as D0  # noqa: E402
from cow.diag import d1 as D1  # noqa: E402

EXP_ID = "E03_phase1_diag"
EXP_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.dirname(EXP_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(EXP_DIR))
N_AUDIO_PATCHES = 496
N_VISION_PATCHES = 196
SMOKE_FAMILIES = 32
Q0 = ("At zero backward drift and a fixed latency budget, does giving a later "
      "phase access to sparse historical patch states buy more new-class "
      "accuracy than the strongest exact baseline?")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--which", choices=["ofit", "d0", "d1"], default=None)
    p.add_argument("--aggregate", action="store_true",
                   help="mean over training seeds with the grouped bootstrap CI "
                        "(reads existing d0/d1 runs; needs --which d0|d1)")
    p.add_argument("--seeds", default=None,
                   help="comma-separated training seeds to aggregate (default: all found)")
    p.add_argument("--seed", type=int, default=0,
                   help="training seed of the checkpoints evaluated by this run")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--family-count", type=int, default=None,
                   help="limit dev families (default: 32 for smoke, all otherwise)")
    p.add_argument("--ofit-n-inputs", type=int, default=None)
    p.add_argument("--n-draws", type=int, default=5)
    p.add_argument("--n-ii", type=int, default=None,
                   help="D1 (ii) inputs per stream per draw (default 500, "
                        "smoke 32)")
    p.add_argument("--calib-inputs", type=int, default=None,
                   help="D1 scale-calibration inputs (default 64, smoke 16)")
    p.add_argument("--chunk", type=int, default=256,
                   help="D1 (i) batched-forward chunk size (bounds GPU memory)")
    p.add_argument("--check-restricted", type=int, default=None,
                   help="D0 run-time ref_restricted pairs (default 64, smoke 8)")
    p.add_argument("--ckpt-audio-a", default=None)
    p.add_argument("--ckpt-audio-b", default=None)
    p.add_argument("--ckpt-vision-a", default=None)
    p.add_argument("--ckpt-vision-b", default=None)
    return p.parse_args()


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def _ofit_path(stream):
    return os.path.join(os.environ["N9_CKPT"], "E03", f"ofit_{stream}.pt")


def _load_backbone(stream, device=None):
    # Construct on CPU: ``load_checkpoint`` builds ``Phase1CowModel`` whose
    # register init reads backbone tensors, so both must share a device.  The
    # caller moves the backbone (and model) to ``device`` afterwards.
    if stream == "audio":
        model, _, _ = load_beats("cpu")
    else:
        model, _ = load_vit("cpu")
    return wrap_backbone(model)


def _move(bb, *models, device):
    bb.model.to(device)
    for m in models:
        if m is not None:
            m.to(device)


def _front_patches(bb, raw_list, device):
    """Flatten front-end patches of a list of single-input tensors -> ``[M, d]``."""
    out = []
    with torch.no_grad():
        for raw in raw_list:
            h0, _, _ = bb.front_end(raw.unsqueeze(0).to(device))
            out.append(h0[0].cpu().numpy())
    return np.concatenate(out, axis=0)


def _audio_inputs(fnames, fsd_root, data_root, target_seconds, limit):
    from cow.train.data import load_audio_target
    return [load_audio_target(f, fsd_root, data_root,
                              target_seconds=target_seconds, crop="center")
            for f in fnames[:limit]]


def fit_ofit(stream, bb, streams, device, n_inputs, target_seconds):
    data_root = os.environ["N9_DATA"]
    fsd_root = os.path.join(data_root, "fsd50k")
    coco_root = os.path.join(data_root, "coco")
    rng = np.random.default_rng(0)
    if stream == "audio":
        inc1 = td.audio_inc1_train_fnames(streams)
        # Negative pool: label-agnostic sample of ALL FSD50K train-split clips
        # (any labels, not only stems), review R2 item 2 / RESEARCH.md R2 (2).
        pool = sorted(f for f, row in td._read_dev_gt(fsd_root).items()
                      if row["split"] == "train")
        inc1 = [inc1[i] for i in rng.permutation(len(inc1))[:n_inputs]]
        neg = [pool[i] for i in rng.permutation(len(pool))[:n_inputs]]
        pos_raws = _audio_inputs(inc1, fsd_root, data_root, target_seconds, n_inputs)
        neg_raws = _audio_inputs(neg, fsd_root, data_root, target_seconds, n_inputs)
    else:
        _img2cats, file_names = td.load_coco_base_labels(coco_root, streams)
        inc1_ids = _vision_inc1_images(coco_root, streams)
        # Negative pool: label-agnostic sample of ALL phase-1 train images
        # (not just base-labelled ones), review R1 item d.
        train_ids = sorted(streams["vision"]["splits"]["train"])
        inc1_ids = [inc1_ids[i] for i in rng.permutation(len(inc1_ids))[:n_inputs]]
        neg = [train_ids[i] for i in rng.permutation(len(train_ids))[:n_inputs]]
        pos_raws = [td.load_vision_tensor(i, coco_root, file_names[i]) for i in inc1_ids]
        neg_raws = [td.load_vision_tensor(i, coco_root, file_names[i]) for i in neg]

    cap = 200_000
    pos_patches = _front_patches(bb, pos_raws, device)[:cap]
    neg_patches = _front_patches(bb, neg_raws, device)[:cap]
    pos_gmm = DiagonalGMM(K=16, seed=0).fit(pos_patches)
    neg_gmm = DiagonalGMM(K=16, seed=0).fit(neg_patches)
    model = OfitModel(pos_gmm, neg_gmm)
    record = {"stream": stream, "n_pos_patches": int(pos_patches.shape[0]),
              "n_neg_patches": int(neg_patches.shape[0]),
              "n_pos_inputs": len(pos_raws), "n_neg_inputs": len(neg_raws),
              "gmm": ("sklearn.mixture.GaussianMixture(covariance_type='diag', "
                      "n_components=16, random_state=0)")}
    os.makedirs(os.path.dirname(_ofit_path(stream)), exist_ok=True)
    torch.save({"model": model, "record": record}, _ofit_path(stream))
    return model, record


def _vision_inc1_images(coco_root, streams):
    ann = os.path.join(coco_root, "annotations", "instances_train2017.json")
    with td._open_text(ann) as f:
        data = json.load(f)
    inc1 = [c["name"] for c in streams["vision"]["classes"] if c["role"] == "inc1"]
    name2id = {c["name"]: c["id"] for c in data["categories"]}
    inc1_ids = {name2id[n] for n in inc1}
    train_ids = set(streams["vision"]["splits"]["train"])
    hit = {}
    for a in data["annotations"]:
        if a["category_id"] in inc1_ids and a["image_id"] in train_ids:
            hit[a["image_id"]] = True
    return sorted(hit.keys())


def _base_idx(streams, stream):
    names = td.audio_base_classes(streams) if stream == "audio" \
        else td.vision_base_classes(streams)
    return {n: i for i, n in enumerate(names)}, names


def _overlap_class(streams_pairs, old, new):
    key = f"{old}|{new}"
    if key in streams_pairs["overlapping"]:
        return "overlapping"
    if key in streams_pairs["separable"]:
        return "separable"
    return "mid"


def _occ_bin(occ):
    if occ <= 0.0:
        return "0"
    if occ <= 0.30:
        return "1-30"
    return "30-60"


def build_pairs(stream, streams, family_count, n_audio=N_AUDIO_PATCHES):
    """D0 pairs (with u/y/labels/orc/stratum/group).

    Vision old-absent rows use the host image recorded by
    ``rerecord_absent_hosts.py`` (``absent_image``) as ``u``; they contribute
    negatives for the old class.
    """
    data_root = os.environ["N9_DATA"]
    fsd_root = os.path.join(data_root, "fsd50k")
    coco_root = os.path.join(data_root, "coco")
    with open(os.path.join(EXP_ROOT, "E01_compositions", "pairs.json")) as f:
        pairs_json = json.load(f)
    base_idx, _ = _base_idx(streams, stream)
    pairs = []
    if stream == "audio":
        for row in C.load_audio_families(EXP_ROOT, family_count):
            members, isolated = C._load_audio_members(row)
            oi = base_idx[row["pair_old"]]
            lp = np.zeros(len(base_idx), dtype=np.float64)
            lp[oi] = 1.0
            la = np.zeros(len(base_idx), dtype=np.float64)
            orc_p = (isolated["n"] > isolated["bg"]) & (isolated["n"] > isolated["o"])
            orc_a = isolated["n"] > isolated["bg"]
            # E01 masks are on the 10 s patch grid; a 4 s smoke input keeps the
            # first n_audio positions.
            assert len(orc_p) >= n_audio, (len(orc_p), n_audio)
            orc_p, orc_a = orc_p[:n_audio], orc_a[:n_audio]
            stratum = _overlap_class(pairs_json["audio"], row["pair_old"], row["pair_new"])
            group = f'{row["o_source"]}|{row["n_source"]}'
            pairs.append(dict(labels=lp, u_raw=torch.from_numpy(members["10"]),
                              y_raw=torch.from_numpy(members["11"]), n=n_audio,
                              orc_claim=orc_p, o=row["pair_old"], stratum=stratum,
                              group=group, pair_id=f'{row["family_id"]}:old'))
            pairs.append(dict(labels=la, u_raw=torch.from_numpy(members["00"]),
                              y_raw=torch.from_numpy(members["01"]), n=n_audio,
                              orc_claim=orc_a, o=row["pair_old"], stratum=stratum,
                              group=group, pair_id=f'{row["family_id"]}:absent'))
    else:
        img2cats, file_names = td.load_coco_base_labels(coco_root, streams)
        for row in C.load_vision_families(EXP_ROOT, family_count):
            old_absent = row["kind"] == "old_absent"
            iid = int(row["absent_image"] if old_absent else row["target_image"])
            labels = np.zeros(len(base_idx), dtype=np.float64)
            for name in img2cats.get(iid, set()):
                if name in base_idx:
                    labels[base_idx[name]] = 1.0
            u = td.load_vision_tensor(iid, coco_root, file_names[iid])
            y, patches = C._load_vision_composite(row)
            orc = C.orc_mask_vision(patches, N_VISION_PATCHES)
            overlap = _overlap_class(pairs_json["vision"], row["pair_old"],
                                     row["pair_new"])
            # old-absent composites are negatives *within* their pair's
            # (overlap class x occlusion bin) stratum (review R1 item e).
            stratum = f"{overlap}|occ{_occ_bin(float(row['occlusion']))}"
            pairs.append(dict(labels=labels, u_raw=u, y_raw=y, n=N_VISION_PATCHES,
                              orc_claim=orc, o=row["pair_old"], stratum=stratum,
                              group=f"{iid}|{row['donor_image']}",
                              pair_id=f"{row['family_id']}:{row['kind']}"))
    return pairs


def build_d1_pairs(stream, family_count, n_audio=N_AUDIO_PATCHES):
    """D1 inputs = all D0 dev inputs (y members)."""
    data_root = os.environ["N9_DATA"]
    coco_root = os.path.join(data_root, "coco")
    pairs = []
    if stream == "audio":
        for row in C.load_audio_families(EXP_ROOT, family_count):
            members, _ = C._load_audio_members(row)
            group = f'{row["o_source"]}|{row["n_source"]}'
            for m in ("11", "01"):
                pairs.append(dict(y_raw=torch.from_numpy(members[m]),
                                  n=n_audio, group=group,
                                  pair_id=f'{row["family_id"]}:{m}'))
    else:
        for row in C.load_vision_families(EXP_ROOT, family_count):
            y, _ = C._load_vision_composite(row)
            host = int(row["absent_image"]) if row["kind"] == "old_absent" \
                else int(row["target_image"])
            pairs.append(dict(y_raw=y, n=N_VISION_PATCHES,
                              group=f"{host}|{row['donor_image']}",
                              pair_id=f"{row['family_id']}:{row['kind']}"))
    return pairs


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy().tolist()
    return obj


def _save_records(args, results, kind):
    """Persist per-pair (d0) / per-input (d1) records for cross-seed aggregation."""
    if kind == "d0":
        payload = {stream: rep.pop("_records", []) for stream, rep in results.items()}
    else:
        payload = {stream: rep.get("per_input", []) for stream, rep in results.items()}
    path = os.path.join(EXP_DIR, "runs", args.run_id, "records.json")
    with open(path, "w") as f:
        json.dump({"which": kind, "seed": args.seed, "run_id": args.run_id,
                   "smoke": args.smoke, "family_count": args.family_count,
                   "records": _jsonable(payload)}, f)


def _load_seed_records(which, seeds):
    """Newest records.json per (stream, seed) for ``which`` in ``seeds``."""
    runs_dir = os.path.join(EXP_DIR, "runs")
    found = {}
    for name in sorted(os.listdir(runs_dir)):
        path = os.path.join(runs_dir, name, "records.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            payload = json.load(f)
        if payload.get("which") != which or payload.get("seed") not in seeds:
            continue
        for stream, recs in payload["records"].items():
            if recs:
                found[(stream, payload["seed"])] = (name, recs)
    return found


def run_aggregate(args):
    which = args.which
    found = _load_seed_records(which, args.seed_list)
    if not found:
        raise SystemExit(f"no {which} records.json found for seeds {args.seed_list} "
                         f"(run diag.py --which {which} --seed S for each seed first)")
    streams = sorted({s for s, _ in found})
    out = {}
    for stream in streams:
        per_seed = [found[(stream, s)][1] for s in sorted(k[1] for k in found if k[0] == stream)]
        seed_ids = sorted(k[1] for k in found if k[0] == stream)
        if which == "d0":
            rep = D0.aggregate_seeds(per_seed)
        else:
            rep = D1.aggregate_seeds(per_seed)
        rep["stream"] = stream
        rep["seed_ids"] = seed_ids
        rep["source_runs"] = [found[(stream, s)][0] for s in seed_ids]
        out[stream] = rep
        print(json.dumps({"which": f"{which}_aggregate", "stream": stream,
                          "n_seeds": rep["n_seeds"], **{
                              k: v for k, v in rep.items()
                              if k in ("metrics", "i_mean", "ii_mean")}},
                         default=str))
    seed_label = "mean(" + ",".join(str(s) for s in sorted(
        {s for _, s in found})) + ")"
    if which == "d0":
        rows = _aggregate_rows_d0(args.run_id, out, args, seed_label)
        _merge_csv(os.path.join(EXP_DIR, "d0_table.csv"), args.run_id, rows,
                   D0_COLUMNS, replace_mean=True)
    else:
        rows = _aggregate_rows_d1(args.run_id, out, args, seed_label)
        _merge_csv(os.path.join(EXP_DIR, "d1_table.csv"), args.run_id, rows,
                   D1_COLUMNS, replace_mean=True)
    _write_report(out, args)
    return out


def _table_rows_d0(run_id, results, args):
    rows = []
    for stream, rep in results.items():
        ckpt_a = {"audio": args.ckpt_audio_a, "vision": args.ckpt_vision_a}[stream]
        ckpt_b = {"audio": args.ckpt_audio_b, "vision": args.ckpt_vision_b}[stream]
        for mask, block in rep["per_mask"].items():
            entries = [("all", block["overall"], block["overall_ci95"],
                        rep["n_pairs"])]
            for name, sb in block["strata"].items():
                entries.append((name, sb["metrics"], sb["ci95"], sb["n_pairs"]))
            for name, mets, ci, n_pairs in entries:
                row = {"diag_run_id": run_id, "stream": stream, "variant": "A",
                       "mask": mask, "stratum": name, "n_pairs": n_pairs,
                       "seed": args.seed_a, "ckpt_a": ckpt_a, "ckpt_b": "",
                       "n_classes": rep["num_classes"],
                       "n_defined": mets.get("n_defined", ""),
                       "restricted_check_max_diff_fp64":
                           rep.get("restricted_check_max_diff", ""),
                       "restricted_check_max_diff_fp32":
                           rep.get("restricted_check_max_diff_fp32", "")}
                row.update({k: mets[k] for k in D0.LOSS_KEYS})
                for k, v in ci.items():
                    row[f"{k}_ci_lo"] = "" if v is None else v[0]
                    row[f"{k}_ci_hi"] = "" if v is None else v[1]
                rows.append(row)
        if "variantB" in rep:
            vb = rep["variantB"]
            row = {"diag_run_id": run_id, "stream": stream, "variant": "B",
                   "mask": "none", "stratum": "all", "n_pairs": vb["n_pairs"],
                   "seed": args.seed_b, "ckpt_a": "", "ckpt_b": ckpt_b,
                   "n_classes": rep["num_classes"], "a": vb["a"], "b": "",
                   "c": "", "d": vb["d"], "evidence_loss": "",
                   "interference": "", "restriction_cost": "",
                   "interaction": "", "physical_loss": vb["physical_loss"]}
            for k in D0.LOSS_KEYS:
                row.setdefault(f"{k}_ci_lo", "")
                row.setdefault(f"{k}_ci_hi", "")
            rows.append(row)
    return rows


D0_COLUMNS = ["diag_run_id", "stream", "variant", "mask", "stratum", "n_pairs",
              "n_classes", "n_defined", "seed", "ckpt_a", "ckpt_b",
              *D0.LOSS_KEYS,
              *[f"{k}_ci_{e}" for k in D0.LOSS_KEYS for e in ("lo", "hi")],
              "restricted_check_max_diff_fp64",
              "restricted_check_max_diff_fp32", "n_seeds"]
D1_COLUMNS = ["diag_run_id", "stream", "seed", "draw_seeds", "ckpt_a",
              "n_inputs", "n_ii_inputs", "n_draws",
              "scale", "i_mean", "i_max", "ii_mean", "ii_max", "ii_exact_zero",
              "i_mean_ci_lo", "i_mean_ci_hi", "i_max_ci_lo", "i_max_ci_hi",
              "ii_mean_ci_lo", "ii_mean_ci_hi", "ii_max_ci_lo", "ii_max_ci_hi",
              "n_seeds"]


def _aggregate_rows_d0(run_id, results, args, seed_label):
    rows = []
    for stream, rep in results.items():
        for mask, block in rep["per_mask"].items():
            entries = [("all", block["overall"], block["overall_ci95"], rep["n_pairs"])]
            for name, sb in block["strata"].items():
                entries.append((name, sb["metrics"], sb["ci95"], sb["n_pairs"]))
            for name, mets, ci, n_pairs in entries:
                nd = (block["n_defined"] if name == "all"
                      else block["strata"][name]["n_defined"])
                row = {"diag_run_id": run_id, "stream": stream, "variant": "A",
                       "mask": mask, "stratum": name, "n_pairs": n_pairs,
                       "seed": seed_label, "n_seeds": rep["n_seeds"],
                       "ckpt_a": "", "ckpt_b": "", "n_classes": "",
                       "n_defined": nd}
                row.update({k: mets[k] for k in D0.LOSS_KEYS})
                for k, v in ci.items():
                    row[f"{k}_ci_lo"] = "" if v is None else v[0]
                    row[f"{k}_ci_hi"] = "" if v is None else v[1]
                rows.append(row)
    return rows


def _aggregate_rows_d1(run_id, results, args, seed_label):
    rows = []
    for stream, rep in results.items():
        m, ci = rep["metrics"], rep["ci95"]
        row = {"diag_run_id": run_id, "stream": stream, "seed": seed_label,
               "n_seeds": rep["n_seeds"], "ckpt_a": "",
               "n_inputs": rep["n_inputs"], "n_ii_inputs": "",
               "draw_seeds": "", "n_draws": "",
               "scale": "", "ii_exact_zero": rep["ii_exact_zero"]}
        for k in D1.D1_KEYS:
            row[k] = m[k]
            row[f"{k}_ci_lo"] = ci[k][0]
            row[f"{k}_ci_hi"] = ci[k][1]
        rows.append(row)
    return rows


def _merge_csv(path, run_id, rows, columns, replace_mean=False):
    """Replace this run's rows in ``path`` (other runs are kept).

    ``replace_mean`` also drops earlier cross-seed ``seed="mean(...)"`` rows for
    the streams in ``rows`` (the table holds one aggregate row set per stream).
    """
    streams = {r["stream"] for r in rows}
    old = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r["diag_run_id"] == run_id:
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


def _aggregate_section_text(results, args):
    """Report section for ``--aggregate`` (mean over training seeds + CI)."""
    seeds = ",".join(str(s) for s in args.seed_list)
    lines = [f"## {args.which.upper()} — mean over training seeds {{{seeds}}}"
             f" (run `{args.run_id}`)", ""]
    for stream, rep in results.items():
        lines.append(f"### {stream} ({rep['n_seeds']} seeds, runs "
                     f"{', '.join('`' + r + '`' for r in rep.get('source_runs', []))})")
        if args.which == "d0":
            lines += ["", "| mask | stratum | n | n_cls | a | evidence (b-a) | "
                          "interference (c-b) | restriction (c-d) | interaction | "
                          "physical (d-a) |",
                      "|---|---|---|---|---|---|---|---|---|---|"]
            for mask, block in rep["per_mask"].items():
                entries = [("all", block["overall"], block["overall_ci95"], rep["n_pairs"])]
                for name, sb in block["strata"].items():
                    entries.append((name, sb["metrics"], sb["ci95"], sb["n_pairs"]))
                for name, m, ci, n in entries:
                    nd = (block["n_defined"] if name == "all"
                          else block["strata"][name]["n_defined"])
                    lines.append(
                        f"| {mask} | {name} | {n} | {nd} | {m['a']:.4f} | "
                        f"{m['evidence_loss']:.4f} "
                        f"[{ci['evidence_loss'][0]:.4f},{ci['evidence_loss'][1]:.4f}] | "
                        f"{m['interference']:.4f} "
                        f"[{ci['interference'][0]:.4f},{ci['interference'][1]:.4f}] | "
                        f"{m['restriction_cost']:.4f} | {m['interaction']:.4f} | "
                        f"{m['physical_loss']:.4f} |")
        else:
            m, ci = rep["metrics"], rep["ci95"]
            lines += ["",
                      f"- (i) full attention: mean |Δlogit| {m['i_mean']:.5f} "
                      f"[{ci['i_mean'][0]:.5f},{ci['i_mean'][1]:.5f}], max {m['i_max']:.5f}",
                      f"- (ii) CoW read rule: mean |Δlogit| {m['ii_mean']:.5f}, "
                      f"max {m['ii_max']:.5f}, exactly 0 = **{rep['ii_exact_zero']}**"]
        lines.append("")
    return "\n".join(lines)


def _section_text(results, args):
    """Report section for one ``--which`` invocation (d0 or d1)."""
    if getattr(args, "aggregate", False):
        return _aggregate_section_text(results, args)
    lines = [f"## {args.which.upper()} — run `{args.run_id}`"
             f"{' (smoke)' if args.smoke else ''}, device `{args.device}`", "",
             f"- families: {args.family_count if args.family_count else 'all'}",
             f"- checkpoints: audio A=`{args.ckpt_audio_a}` B=`{args.ckpt_audio_b}`; "
             f"vision A=`{args.ckpt_vision_a}` B=`{args.ckpt_vision_b}`", ""]
    if args.which in ("d0", "d1"):
        for stream, rep in results.items():
            lines.append(f"### {stream}")
            if args.which == "d0":
                rc = rep.get("restricted_check") or {}
                if rep.get("restricted_check_pairs"):
                    lines.append(
                        f"- run-time restricted check vs ref_restricted on "
                        f"{rep['restricted_check_pairs']} pairs: fp64 max |diff| = "
                        f"`{rc.get('fp64_max_diff'):.2e}` (tol {rc.get('tol_fp64'):.0e}); "
                        f"fp32 max |diff| = `{rc.get('fp32_max_diff'):.2e}`")
                else:
                    lines.append("- run-time restricted check: not run")
                lines.append("")
                lines.append("| mask | stratum | n | a | b | c | d | evidence (b-a) | "
                             "interference (c-b) | restriction (c-d) | interaction | physical (d-a) |")
                lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
                for mask, block in rep["per_mask"].items():
                    entries = [("all", block["overall"], rep["n_pairs"])]
                    for name, sb in block["strata"].items():
                        entries.append((name, sb["metrics"], sb["n_pairs"]))
                    for name, m, n in entries:
                        ci = block["overall_ci95"] if name == "all" else block["strata"][name]["ci95"]
                        lines.append(
                            f"| {mask} | {name} | {n} | {m['a']:.4f} | {m['b']:.4f} | "
                            f"{m['c']:.4f} | {m['d']:.4f} | "
                            f"{m['evidence_loss']:.4f} "
                            f"[{ci['evidence_loss'][0]:.4f},{ci['evidence_loss'][1]:.4f}] | "
                            f"{m['interference']:.4f} "
                            f"[{ci['interference'][0]:.4f},{ci['interference'][1]:.4f}] | "
                            f"{m['restriction_cost']:.4f} | {m['interaction']:.4f} | "
                            f"{m['physical_loss']:.4f} |")
                if "variantB" in rep:
                    vb = rep["variantB"]
                    lines.append(f"- Variant B: a={vb['a']:.4f} d={vb['d']:.4f} "
                                 f"physical={vb['physical_loss']:.4f} "
                                 f"(n={vb['n_pairs']})")
            else:
                lines.append(f"- n_inputs={rep['n_inputs']} "
                             f"(ii subset={rep.get('n_ii_inputs')}) "
                             f"draws={rep['n_draws']} scale={rep['scale']:.5f}")
                lines.append(f"- (i) full attention: mean |Δlogit|={rep['i_mean']:.5f}, "
                             f"max={rep['i_max']:.5f}")
                lines.append(f"- (ii) CoW read rule: mean |Δlogit|={rep['ii_mean']:.5f}, "
                             f"max={rep['ii_max']:.5f}, exactly 0 = "
                             f"**{rep['ii_exact_zero']}**")
            lines.append("")
    return "\n".join(lines)


def _write_report(results, args):
    """Merge this invocation's section into ``report.md`` (Q0 always first)."""
    path = os.path.join(EXP_DIR, "report.md")
    sections_path = os.path.join(EXP_DIR, "report_sections.json")
    sections = {}
    if os.path.exists(sections_path):
        with open(sections_path) as f:
            sections = json.load(f)
    key = args.which + ("_aggregate" if getattr(args, "aggregate", False) else "")
    sections[key] = _section_text(results, args)
    with open(sections_path, "w") as f:
        json.dump(sections, f, indent=2)
    lines = [f"> **Q0.** {Q0}", "",
             "# E03_phase1_diag — diagnostics", ""]
    for key in ("d0", "d1", "d0_aggregate", "d1_aggregate"):
        if key in sections:
            lines += [sections[key], ""]
    lines += ["## Artifacts", "",
              "- `d0_table.csv`, `d1_table.csv` (per mask / stratum, 95% "
              "family-clustered bootstrap CI, 2000 resamples seed 0)",
              "- checkpoints under `$N9_CKPT/E03/<train_run_id>/`",
              "- results lines in `experiments/results.jsonl`", ""]
    with open(path, "w") as f:
        f.write("\n".join(lines))


def _append_results(args, status, metrics, duration, notes=""):
    record = {
        "run_id": args.run_id, "exp_id": EXP_ID,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "git_commit": _git_commit(), "status": status,
        "params": {"which": args.which, "smoke": args.smoke,
                   "aggregate": getattr(args, "aggregate", False),
                   "seed": getattr(args, "seed", 0),
                   "seeds": getattr(args, "seed_list", None),
                   "device": args.device, "family_count": args.family_count,
                   "ckpt_audio_a": args.ckpt_audio_a, "ckpt_audio_b": args.ckpt_audio_b,
                   "ckpt_vision_a": args.ckpt_vision_a,
                   "ckpt_vision_b": args.ckpt_vision_b},
        "metrics": metrics,
        "seeds": (args.seed_list if getattr(args, "aggregate", False)
                  else [args.seed]),
        "draw_seeds": (list(range(getattr(args, "n_draws", 0)))
                       if getattr(args, "which", None) == "d1" else []),
        "hardware": args.device, "duration_sec": round(duration, 1),
        "notes": notes,
    }
    path = os.path.join(REPO_ROOT, "experiments", "results.jsonl")
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(json.dumps(record, default=str) + "\n")
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def main():
    args = parse_args()
    if args.family_count is None:
        args.family_count = SMOKE_FAMILIES if args.smoke else None
    if args.ofit_n_inputs is None:
        args.ofit_n_inputs = 8 if args.smoke else 512
    if args.n_ii is None:
        args.n_ii = 32 if args.smoke else 500
    if args.calib_inputs is None:
        args.calib_inputs = 16 if args.smoke else 64
    if args.check_restricted is None:
        args.check_restricted = 8 if args.smoke else 64
    args.seed_a = args.seed
    args.seed_b = args.seed
    if args.aggregate:
        if args.which not in ("d0", "d1"):
            raise SystemExit("--aggregate needs --which d0 or d1")
        args.seed_list = ([int(s) for s in args.seeds.split(",")] if args.seeds
                          else list(range(0, 10)))
        configs = _load_seed_records(args.which, args.seed_list)
        args.seed_list = sorted({s for _, s in configs}) or args.seed_list
    tag = ("aggregate_" if args.aggregate else "") + f"{args.which}" + \
        ("_smoke" if args.smoke else "")
    args.run_id = f"{EXP_ID}_{_dt.datetime.now():%Y%m%d-%H%M}_{tag}"
    run_dir = os.path.join(EXP_DIR, "runs", args.run_id)
    os.makedirs(run_dir, exist_ok=True)
    cfg = {"run_id": args.run_id, "exp_id": EXP_ID, "which": args.which,
           "aggregate": args.aggregate,
           "seeds": getattr(args, "seed_list", [args.seed]),
           "seed": args.seed,
           "smoke": args.smoke, "device": args.device,
           "family_count": args.family_count,
           "ofit_n_inputs": args.ofit_n_inputs, "n_draws": args.n_draws,
           "n_ii": args.n_ii, "calib_inputs": args.calib_inputs,
           "chunk": args.chunk,
           "check_restricted": args.check_restricted,
           "ckpt_audio_a": args.ckpt_audio_a, "ckpt_audio_b": args.ckpt_audio_b,
           "ckpt_vision_a": args.ckpt_vision_a, "ckpt_vision_b": args.ckpt_vision_b,
           "git_commit": _git_commit(),
           "started_at": _dt.datetime.now(_dt.timezone.utc).isoformat()}
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    log_fh = open(os.path.join(run_dir, "log.txt"), "w")
    out, err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _Tee(out, log_fh), _Tee(err, log_fh)

    status, metrics = "ok", {}
    t0 = time.time()
    try:
        streams = td.read_streams(EXP_ROOT)
        if args.aggregate:
            metrics = run_aggregate(args)
        elif args.which == "ofit":
            metrics = run_ofit(args, streams)
        elif args.which == "d0":
            metrics = run_d0(args, streams)
        else:
            metrics = run_d1(args, streams)
        duration = time.time() - t0
        with open(os.path.join(run_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2, default=str)
        _append_results(args, status, metrics, duration)
        print(f"[done {duration:.1f}s] run_id={args.run_id}")
    except Exception as e:  # noqa: BLE001
        duration = time.time() - t0
        print(f"\nDIAG FAILED: {type(e).__name__}: {e}")
        _append_results(args, "failed", {}, duration,
                        notes=f"failed: {type(e).__name__}: {e}")
        raise
    finally:
        sys.stdout, sys.stderr = out, err
        log_fh.close()


def run_ofit(args, streams):
    results = {}
    tgt = 10.0   # E01 renders are 10 s; O-fit and D0/D1 must share that grid
    for stream in ("audio", "vision"):
        bb = _load_backbone(stream)
        bb.model.to(args.device)
        _, record = fit_ofit(stream, bb, streams, args.device,
                             args.ofit_n_inputs, tgt)
        results[stream] = record
        print(json.dumps({"which": "ofit", "stream": stream, **record}))
    return results


def run_d0(args, streams):
    results = {}
    for stream in ("audio", "vision"):
        bb = _load_backbone(stream)
        ofit = torch.load(_ofit_path(stream), map_location="cpu",
                          weights_only=False)["model"]
        ckpt_a = {"audio": args.ckpt_audio_a, "vision": args.ckpt_vision_a}[stream]
        ckpt_b = {"audio": args.ckpt_audio_b, "vision": args.ckpt_vision_b}[stream]
        modelA = load_checkpoint(bb, ckpt_a)
        modelB = load_checkpoint(bb, ckpt_b) if ckpt_b else None
        _move(bb, modelA, modelB, device=args.device)
        n_tok = C.assert_tokens(bb, stream, 10.0 if stream == "audio" else None,
                                device=args.device)
        pairs = build_pairs(stream, streams, args.family_count, n_audio=n_tok)
        assert all(p["n"] == n_tok for p in pairs), (
            f"{stream}: pair token count != front-end n_tokens={n_tok}")
        rep = D0.run_d0(bb, modelA, ofit, pairs, device=args.device,
                        random_seed=args.seed_a,
                        check_restricted=args.check_restricted)
        rep["_records"] = rep.pop("records", [])
        rep["stream"] = stream
        if modelB is not None:
            rep["variantB"] = D0.run_d0_frozen(bb, modelB, pairs, device=args.device)
        results[stream] = rep
        print(json.dumps({"which": "d0", "stream": stream,
                          "n_pairs": rep["n_pairs"],
                          "restricted_check_max_diff":
                              rep["restricted_check_max_diff"],
                          "overall": {m: rep["per_mask"][m]["overall"]
                                      for m in rep["per_mask"]},
                          "variantB": rep.get("variantB")}, default=str))
    _save_records(args, results, kind="d0")
    _merge_csv(os.path.join(EXP_DIR, "d0_table.csv"), args.run_id,
               _table_rows_d0(args.run_id, results, args), D0_COLUMNS)
    _write_report(results, args)
    return results


def run_d1(args, streams):
    results = {}
    for stream in ("audio", "vision"):
        bb = _load_backbone(stream)
        ofit = torch.load(_ofit_path(stream), map_location="cpu",
                          weights_only=False)["model"]
        ckpt_a = {"audio": args.ckpt_audio_a, "vision": args.ckpt_vision_a}[stream]
        modelA = load_checkpoint(bb, ckpt_a)
        _move(bb, modelA, device=args.device)
        n_tok = C.assert_tokens(bb, stream, 10.0 if stream == "audio" else None,
                                device=args.device)
        pairs = build_d1_pairs(stream, args.family_count, n_audio=n_tok)
        assert all(p["n"] == n_tok for p in pairs), (
            f"{stream}: pair token count != front-end n_tokens={n_tok}")
        rep = D1.run_d1(bb, modelA, ofit, pairs, device=args.device,
                        n_draws=args.n_draws, n_ii=args.n_ii,
                        calib_inputs=args.calib_inputs, chunk=args.chunk)
        rep["stream"] = stream
        results[stream] = rep
        print(json.dumps({"which": "d1", "stream": stream,
                          "report": {k: v for k, v in rep.items()
                                     if k != "per_input"}}, default=str))
    _save_records(args, results, kind="d1")
    rows = [{"diag_run_id": args.run_id, "stream": stream,
             "seed": args.seed_a,
             "draw_seeds": "|".join(str(s) for s in range(args.n_draws)),
             "ckpt_a": {"audio": args.ckpt_audio_a,
                        "vision": args.ckpt_vision_a}[stream],
             "n_inputs": rep["n_inputs"],
             "n_ii_inputs": rep["n_ii_inputs"], "n_draws": rep["n_draws"],
             "scale": rep["scale"], "i_mean": rep["i_mean"], "i_max": rep["i_max"],
             "ii_mean": rep["ii_mean"], "ii_max": rep["ii_max"],
             "ii_exact_zero": rep["ii_exact_zero"]}
            for stream, rep in results.items()]
    _merge_csv(os.path.join(EXP_DIR, "d1_table.csv"), args.run_id, rows, D1_COLUMNS)
    _write_report(results, args)
    return results


if __name__ == "__main__":
    main()
