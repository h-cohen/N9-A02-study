"""E01_compositions — build part A (streams, splits, class pairs).

Usage:
    uv run --env-file .env python experiments/E01_compositions/build.py --part A [--smoke]

CPU only, at most ``--workers`` (default 16) processes. Produces
``streams.json``, ``splits_summary.md``, ``pairs.json`` and ``stats.md`` under
``experiments/E01_compositions/`` and appends one line to
``experiments/results.jsonl``.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Bound BLAS/OMP thread counts *before* torch is imported: the multiprocessing
# workers each inherit torch, and unbounded per-process threads oversubscribe the
# shared 64-core machine.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

from cow.data import (  # noqa: E402
    build_hierarchy,
    compute_stems,
    select_stream_classes,
    load_vocabulary,
    load_ground_truth,
    load_clip_info,
    read_durations,
    background_pool,
    source_disjointness,
    coco_hash_split,
    coco_order_alphabetical,
    COCO_ORDER_VOC_FIRST,
    pair_quartiles,
    load_ontology,
    sha256_file,
    ensure_ontology,
)
from cow.data.audio import load_wav_mono, resample, trim_active, log_mel  # noqa: E402
from cow.data.coco import compute_mask_cooccurrence  # noqa: E402
from cow.data import fsd50k as fsd  # noqa: E402
from cow.data import renders as R  # noqa: E402
from cow.data import composites as C  # noqa: E402

EXP_ID = "E01_compositions"
EXP_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["A", "B"], default="A")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--config", default=None)
    return p.parse_args()


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _stem_mean_logmel(path: str) -> np.ndarray:
    import torch

    torch.set_num_threads(1)
    samples, sr = load_wav_mono(path)
    samples = resample(samples, sr, 16000)
    samples = trim_active(samples, 16000)
    fb = log_mel(samples, 16000)
    if fb.shape[0] == 0:
        return np.zeros(128, dtype=np.float32)
    return fb.mean(axis=0).astype(np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def compute_audio_pairs(
    audio_dir: str, stems: dict, base: list[str], inc1: list[str], workers: int, cap: int | None
) -> dict:
    """Class-average log-mel cosine over train stems for base x inc1 pairs."""
    import multiprocessing as mp

    tasks: list[tuple[str, str]] = []
    for c in base + inc1:
        fnames = stems[c]["train"]
        if cap is not None:
            fnames = fnames[:cap]
        for f in fnames:
            tasks.append((c, os.path.join(audio_dir, f + ".wav")))
    paths = [p for _, p in tasks]
    with mp.Pool(processes=workers) as pool:
        vecs = pool.map(_stem_mean_logmel, paths, chunksize=4)

    sums: dict[str, np.ndarray] = {c: np.zeros(128, np.float32) for c in base + inc1}
    counts: dict[str, int] = {c: 0 for c in base + inc1}
    for (c, _), v in zip(tasks, vecs):
        sums[c] = sums[c] + v
        counts[c] += 1
    avg = {c: sums[c] / counts[c] for c in base + inc1}

    scores: dict[tuple[str, str], float] = {}
    for o in base:
        for n in inc1:
            scores[(o, n)] = _cosine(avg[o], avg[n])
    return {"scores": scores, "class_mean_logmel": {c: avg[c].tolist() for c in base + inc1}}


def run_part_a(args: argparse.Namespace) -> int:
    data_root = os.environ["N9_DATA"]
    derived = os.path.join(data_root, "derived", "E01")
    fsd_root = os.path.join(data_root, "fsd50k")
    coco_root = os.path.join(data_root, "coco")
    smoke = args.smoke
    workers = args.workers

    t0 = time.time()

    def _log(msg: str) -> None:
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    # 1. Ontology + hierarchy.
    ontology_path = os.path.join(derived, "ontology.json")
    ensure_ontology(ontology_path)
    nodes = load_ontology(ontology_path)
    vocabulary = load_vocabulary(fsd_root)
    hierarchy = build_hierarchy(vocabulary, nodes)
    _log("ontology + hierarchy built")

    # 2. Ground truth + clip info.
    gt = load_ground_truth(fsd_root)
    dev_info = load_clip_info(fsd_root, "dev")
    eval_info = load_clip_info(fsd_root, "eval")
    clip_info = {**dev_info, **eval_info}
    _log("ground truth + clip info loaded")

    # 3. Source disjointness (stop condition if any overlap).
    disc = source_disjointness(gt, clip_info)
    stop_conditions: list[str] = []
    if disc["uploader_overlap_train_dev"] > 0:
        stop_conditions.append(
            f"train/dev share {disc['uploader_overlap_train_dev']} Freesound uploaders "
            "(official FSD50K split is not uploader-disjoint within dev; not re-split)"
        )
    if disc["uploader_overlap_dev_test"] > 0:
        stop_conditions.append(
            f"dev/eval share {disc['uploader_overlap_dev_test']} Freesound uploaders"
        )
    _log("source disjointness: " + json.dumps(disc))

    # 4. Stems + class selection (50 classes).
    stems = compute_stems(gt, hierarchy)
    ordered, eligible = select_stream_classes(stems, hierarchy)
    if len(ordered) < 50:
        stop_conditions.append(
            f"only {len(ordered)} eligible audio classes (< 50); stopping class selection"
        )
    base = ordered[:30]
    incs = [ordered[30 + 5 * i: 30 + 5 * (i + 1)] for i in range(4)]
    inc1 = incs[0]
    _log(f"stems computed; eligible={len(eligible)}; 50 classes selected")

    # 5. Background pools (need durations). Dev clips live in FSD50K.dev_audio,
    # eval clips in FSD50K.eval_audio.
    dev_fnames = sorted(f for f, r in gt.items() if r["split"] in ("train", "val"))
    eval_fnames = sorted(f for f, r in gt.items() if r["split"] == "test")
    if smoke:
        dev_fnames = dev_fnames[:4000]
        eval_fnames = eval_fnames[:500]
    durations = read_durations(fsd_root, dev_fnames, "FSD50K.dev_audio", workers=workers)
    durations.update(read_durations(fsd_root, eval_fnames, "FSD50K.eval_audio", workers=workers))
    pools = background_pool(gt, durations, hierarchy, ordered)
    _log(f"durations read; background pools " + json.dumps({k: len(v) for k, v in pools.items()}))

    # 6. Audio pairs (log-mel on train stems).
    audio_pair_cap = 5 if smoke else None
    audio_pairs = compute_audio_pairs(
        os.path.join(fsd_root, "FSD50K.dev_audio"), stems, base, inc1, workers, audio_pair_cap
    )
    _log("audio pairs computed")

    # 7. COCO image counts + hash split + mask co-occurrence.
    ann_train = os.path.join(coco_root, "annotations", "instances_train2017.json")
    with open(ann_train) as f:
        train_data = json.load(f)
    n_train2017 = len(train_data["images"])
    train_ids = []
    dev_ids = []
    for img in train_data["images"]:
        (dev_ids if coco_hash_split(img["id"]) == "dev" else train_ids).append(img["id"])
    ann_val = os.path.join(coco_root, "annotations", "instances_val2017.json")
    with open(ann_val) as f:
        val_data = json.load(f)
    n_val2017 = len(val_data["images"])
    test_ids = [img["id"] for img in val_data["images"]]

    vision_base = COCO_ORDER_VOC_FIRST[:40]
    vision_inc1 = COCO_ORDER_VOC_FIRST[40:50]
    limit = 200 if smoke else None
    cooc = compute_mask_cooccurrence(
        train_data, vision_base, vision_inc1, set(train_ids), limit_images=limit, workers=workers
    )
    del train_data, val_data
    name2id = cooc["name_to_id"]
    vision_scores = {
        (o, n): cooc["scores"][(name2id[o], name2id[n])] for o in vision_base for n in vision_inc1
    }
    _log(f"coco mask co-occurrence done (train2017={n_train2017}, val2017={n_val2017})")

    # 8. Quartiles + overlapping/separable.
    audio_q = pair_quartiles(audio_pairs["scores"])
    vision_q = pair_quartiles(vision_scores)

    # 9. Assemble streams.json.
    streams = {
        "meta": {
            "exp_id": EXP_ID,
            "part": "A",
            "built_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "fsd50k_root": fsd_root,
            "coco_root": coco_root,
            "ontology_url": "https://raw.githubusercontent.com/audioset/ontology/master/ontology.json",
            "ontology_sha256": sha256_file(ontology_path),
            "audio_class_seed": fsd.RNG_SEED,
            "n_audio_classes": 50,
            "n_audio_base": 30,
            "n_audio_inc": 5,
            "n_vision_base": 40,
            "n_vision_inc": 10,
            "smoke": smoke,
            "stop_conditions": stop_conditions,
        },
        "audio": {
            "source_disjointness": disc,
            "split_sizes": {"train": disc["n_train"], "dev": disc["n_dev"], "test": disc["n_test"]},
            "n_eligible_classes": len(eligible),
            "classes": [
                {
                    "name": c,
                    "mid": hierarchy.vocab[c],
                    "phase": 0 if i < 30 else (i - 30) // 5 + 1,
                    "role": "base" if i < 30 else f"inc{(i - 30) // 5 + 1}",
                    "train_stems": len(stems[c]["train"]),
                    "dev_stems": len(stems[c]["dev"]),
                    "test_stems": len(stems[c]["test"]),
                }
                for i, c in enumerate(ordered)
            ],
            "stems": {c: stems[c] for c in ordered},
            "background_pool_sizes": {k: len(v) for k, v in pools.items()},
            "backgrounds": pools,
        },
        "vision": {
            "order": "voc_first",
            "order_alphabetical": coco_order_alphabetical(COCO_ORDER_VOC_FIRST),
            "classes": [
                {
                    "name": c,
                    "phase": 0 if i < 40 else (i - 40) // 10 + 1,
                    "role": "base" if i < 40 else f"inc{(i - 40) // 10 + 1}",
                }
                for i, c in enumerate(COCO_ORDER_VOC_FIRST)
            ],
            "image_counts": {"train2017": n_train2017, "val2017": n_val2017},
            "split_sizes": {"train": len(train_ids), "dev": len(dev_ids), "test": len(test_ids)},
            "splits": {
                "train": sorted(train_ids),
                "dev": sorted(dev_ids),
                "test": sorted(test_ids),
            },
        },
    }

    # 10. pairs.json.
    def _pairs_json(scores, q):
        return {
            "scores": {f"{o}|{n}": (round(v, 9) if v is not None else None)
                       for (o, n), v in scores.items()},
            "q25": q["q25"],
            "q75": q["q75"],
            "overlapping": [f"{o}|{n}" for (o, n) in q["overlapping"]],
            "separable": [f"{o}|{n}" for (o, n) in q["separable"]],
            "undefined": [f"{o}|{n}" for (o, n) in q["undefined"]],
            "n_defined": len(q["defined"]),
            "n_overlapping": len(q["overlapping"]),
            "n_separable": len(q["separable"]),
        }

    pairs = {
        "audio": _pairs_json(audio_pairs["scores"], audio_q),
        "vision": _pairs_json(vision_scores, vision_q),
    }

    # 11. Write artifacts.
    (EXP_DIR / "streams.json").write_text(json.dumps(streams, indent=2) + "\n")
    (EXP_DIR / "pairs.json").write_text(json.dumps(pairs, indent=2) + "\n")
    (EXP_DIR / "splits_summary.md").write_text(_splits_summary_md(streams, stop_conditions))
    (EXP_DIR / "stats.md").write_text(
        _stats_md(streams, pairs, audio_pairs, cooc, stop_conditions)
    )

    duration = time.time() - t0

    # 12. results.jsonl line.
    run_id = f"{EXP_ID}_{_dt.datetime.now().strftime('%Y%m%d-%H%M')}_{'smoke' if smoke else 'partA'}"
    metrics = {
        "n_eligible_audio_classes": len(eligible),
        "audio_train": disc["n_train"],
        "audio_dev": disc["n_dev"],
        "audio_test": disc["n_test"],
        "vision_train": len(train_ids),
        "vision_dev": len(dev_ids),
        "vision_test": len(test_ids),
        "coco_train2017": n_train2017,
        "coco_val2017": n_val2017,
        "uploader_overlap_train_dev": disc["uploader_overlap_train_dev"],
        "uploader_overlap_dev_test": disc["uploader_overlap_dev_test"],
        "audio_overlapping_pairs": len(audio_q["overlapping"]),
        "audio_separable_pairs": len(audio_q["separable"]),
        "vision_overlapping_pairs": len(vision_q["overlapping"]),
        "vision_separable_pairs": len(vision_q["separable"]),
        "background_pool_train": len(pools["train"]),
        "background_pool_dev": len(pools["dev"]),
        "background_pool_test": len(pools["test"]),
    }
    line = {
        "run_id": run_id,
        "exp_id": EXP_ID,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "status": "ok",
        "params": {"part": "A", "smoke": smoke, "workers": workers},
        "metrics": metrics,
        "seeds": [fsd.RNG_SEED],
        "hardware": "cpu",
        "duration_sec": round(duration, 1),
        "notes": ("; ".join(stop_conditions) if stop_conditions else "no stop conditions"),
    }
    append_results_line(line, enabled=not smoke)

    print(json.dumps({"run_id": run_id, "stop_conditions": stop_conditions,
                      "metrics": metrics, "duration_sec": round(duration, 1)},
                     indent=2))
    return 0


def _splits_summary_md(streams: dict, stop_conditions: list[str]) -> str:
    a = streams["audio"]
    v = streams["vision"]
    lines = [
        "# E01_compositions — splits summary (part A)",
        "",
        "## Split decision (research-lead 2026-12-11)",
        "",
        "- Official FSD50K split **kept as-is** (not re-split).",
    ]
    lines += [
        "",
        "## Source disjointness (FSD50K)",
        "",
        f"- train clips: {a['split_sizes']['train']}; dev clips: {a['split_sizes']['dev']}; "
        f"test clips: {a['split_sizes']['test']}",
        f"- train/dev shared Freesound uploaders: {a['source_disjointness']['uploader_overlap_train_dev']}",
        f"- dev/eval shared Freesound uploaders: {a['source_disjointness']['uploader_overlap_dev_test']}",
    ]
    if a["source_disjointness"]["uploader_overlap_train_dev"] > 0:
        lines.append(
            "- **Limitation (accepted):** train/dev are not uploader-disjoint "
            f"({a['source_disjointness']['uploader_overlap_train_dev']} shared uploaders); "
            "the grouped bootstrap must account for it."
        )
    lines += [
        "",
        "## Audio class order (50 classes, seed-0 shuffle)",
        "",
    ]
    for c in a["classes"]:
        lines.append(
            f"- phase {c['phase']} [{c['role']}] {c['name']} "
            f"(train {c['train_stems']} / dev {c['dev_stems']} / test {c['test_stems']} stems)"
        )
    lines += [
        "",
        "## Vision (COCO) class order (VOC-first)",
        "",
    ]
    for c in v["classes"]:
        lines.append(f"- phase {c['phase']} [{c['role']}] {c['name']}")
    lines += [
        "",
        "## Vision split sizes",
        "",
        f"- train2017: {v['image_counts']['train2017']} -> train {v['split_sizes']['train']} / "
        f"dev {v['split_sizes']['dev']} (sha1 hash)",
        f"- val2017 (test): {v['image_counts']['val2017']}",
    ]
    return "\n".join(lines) + "\n"


def _stats_md(streams, pairs, audio_pairs, cooc, stop_conditions) -> str:
    a = streams["audio"]
    v = streams["vision"]
    lines = [
        "# E01_compositions — stats (part A)",
        "",
        "## Stop conditions",
        "",
    ]
    lines += [f"- {s}" for s in stop_conditions] if stop_conditions else ["- none"]
    lines += [
        "",
        f"- eligible audio classes: {a['n_eligible_classes']}",
        f"- COCO train2017 / val2017 images: {v['image_counts']['train2017']} / "
        f"{v['image_counts']['val2017']}",
        f"- audio split sizes: train {a['split_sizes']['train']} / dev {a['split_sizes']['dev']} / "
        f"test {a['split_sizes']['test']}",
        f"- vision split sizes: train {v['split_sizes']['train']} / dev {v['split_sizes']['dev']} / "
        f"test {v['split_sizes']['test']}",
        f"- background pool sizes: train {a['background_pool_sizes']['train']} / "
        f"dev {a['background_pool_sizes']['dev']} / test {a['background_pool_sizes']['test']}",
        "",
        "## Class pairs",
        "",
        f"- audio: {pairs['audio']['n_defined']} defined pairs, "
        f"{pairs['audio']['n_overlapping']} overlapping (> q75), "
        f"{pairs['audio']['n_separable']} separable (< q25)",
        f"- vision: {pairs['vision']['n_defined']} defined pairs, "
        f"{pairs['vision']['n_overlapping']} overlapping (> q75), "
        f"{pairs['vision']['n_separable']} separable (< q25), "
        f"{len(pairs['vision']['undefined'])} undefined (no co-occurring images)",
        "",
        "Note (vision): mask-touch scores are zero-inflated; if q25 == 0.0 then no pair is",
        "strictly below the 25th percentile and the score-0 pairs are the de-facto separable set.",
    ]
    return "\n".join(lines) + "\n"


def append_results_line(line: dict, enabled: bool = True) -> None:
    if not enabled:
        return
    results_path = EXP_DIR.parent / "results.jsonl"
    cmd = ["flock", str(results_path), "-c", "cat >> " + str(results_path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, text=True)
    proc.communicate(json.dumps(line) + "\n")


def _load_audio_16k(path: str, trim: bool = False) -> np.ndarray:
    samples, sr = load_wav_mono(path)
    samples = resample(samples, sr, R.SR)
    if trim:
        samples = trim_active(samples, R.SR)
    return samples.numpy().astype(np.float32)


def _cv_worker(path: str) -> float:
    sig = _load_audio_16k(path, trim=True)
    return R.frame_rms_cv(sig, R.SR)


def _stationary_classes(inc1: list[str], stems: dict, fsd_root: str, workers: int) -> list[str]:
    """inc1 classes whose median frame-RMS CV over train stems is <= the median
    across all inc1 classes."""
    import multiprocessing as mp

    tasks = [(c, f) for c in inc1 for f in stems[c]["train"]]
    paths = [os.path.join(fsd_root, "FSD50K.dev_audio", f + ".wav") for _, f in tasks]
    with mp.Pool(processes=workers) as pool:
        cvs = pool.map(_cv_worker, paths, chunksize=8)
    med: dict[str, float] = {}
    for c in inc1:
        idx = [i for i, (cc, _) in enumerate(tasks) if cc == c]
        if idx:
            med[c] = float(np.median([cvs[i] for i in idx]))
    if not med:
        return []
    thr = float(np.median(list(med.values())))
    return [c for c, m in med.items() if m <= thr]


def run_part_b(args: argparse.Namespace) -> int:
    data_root = os.environ["N9_DATA"]
    derived = os.path.join(data_root, "derived", "E01")
    fsd_root = os.path.join(data_root, "fsd50k")
    coco_root = os.path.join(data_root, "coco")
    smoke = args.smoke
    workers = args.workers
    t0 = time.time()

    def _log(msg):
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    streams = json.load(open(EXP_DIR / "streams.json"))
    pairs = json.load(open(EXP_DIR / "pairs.json"))
    os.makedirs(derived, exist_ok=True)

    audio_classes = {c["name"]: c for c in streams["audio"]["classes"]}
    stems = streams["audio"]["stems"]
    backgrounds = streams["audio"]["backgrounds"]
    base = [c["name"] for c in streams["audio"]["classes"] if c["role"] == "base"]
    inc1 = [c["name"] for c in streams["audio"]["classes"] if c["role"] == "inc1"]

    n_dev = 40 if not smoke else 2
    n_test = 40 if not smoke else 2

    # ---- Audio factorial renders ----
    audio_sel = [tuple(x.split("|")) for x in pairs["audio"]["overlapping"] + pairs["audio"]["separable"]]
    if smoke:
        audio_sel = audio_sel[:4]
    factorial_rows: list[dict] = []
    skipped_audio: list[dict] = []
    audio_dirs = {
        "dev": os.path.join(fsd_root, "FSD50K.dev_audio"),
        "test": os.path.join(fsd_root, "FSD50K.eval_audio"),
    }
    for (o, n) in audio_sel:
        ok = (
            len(stems[o]["dev"]) >= n_dev and len(stems[n]["dev"]) >= n_dev
            and len(stems[o]["test"]) >= n_test and len(stems[n]["test"]) >= n_test
            and len(backgrounds["dev"]) >= n_dev and len(backgrounds["test"]) >= n_test
        )
        if not ok:
            skipped_audio.append({"pair": f"{o}|{n}", "reason": "pool too small",
                                  "dev_o": len(stems[o]["dev"]), "dev_n": len(stems[n]["dev"]),
                                  "test_o": len(stems[o]["test"]), "test_n": len(stems[n]["test"])})
            continue
        for split in ("dev", "test"):
            n_fam = n_dev if split == "dev" else n_test
            prng = np.random.default_rng(R.family_seed((o, n), split, -1))
            o_pool = list(stems[o][split]); n_pool = list(stems[n][split]); bg_pool = list(backgrounds[split])
            prng.shuffle(o_pool); prng.shuffle(n_pool); prng.shuffle(bg_pool)
            for idx in range(n_fam):
                frng = np.random.default_rng(R.family_seed((o, n), split, idx))
                adir = audio_dirs[split]
                bg = _load_audio_16k(os.path.join(adir, bg_pool[idx % len(bg_pool)] + ".wav"))
                o_sig = _load_audio_16k(os.path.join(adir, o_pool[idx] + ".wav"), trim=True)
                n_sig = _load_audio_16k(os.path.join(adir, n_pool[idx] + ".wav"), trim=True)
                onset = frng.uniform(*R.O_ONSET)
                cb = frng.uniform(*R.COVER_BEFORE)
                ca = frng.uniform(*R.COVER_AFTER)
                ecr = frng.uniform(*R.ECR_DB)
                r = R.render_factorial(bg, o_sig, n_sig, onset, cb, ca, ecr)
                out_dir = os.path.join(derived, "audio", "factorial", f"{o}__{n}", split, str(idx))
                os.makedirs(out_dir, exist_ok=True)
                for m, sig in r["members"].items():
                    _write_wav(os.path.join(out_dir, f"member_{m}.wav"), sig)
                pe = R.isolated_patch_energies(r["isolated"])
                np.savez_compressed(os.path.join(out_dir, "patches.npz"),
                                    bg=pe["bg"], o=pe["o"], n=pe["n"])
                factorial_rows.append({
                    "family_id": f"{o}__{n}__{split}__{idx}",
                    "pair_old": o, "pair_new": n, "split": split, "index": idx,
                    "seed": R.family_seed((o, n), split, idx),
                    "bg_source": bg_pool[idx % len(bg_pool)], "o_source": o_pool[idx],
                    "n_source": n_pool[idx], "o_onset": round(onset, 6),
                    "cover_before": round(cb, 6), "cover_after": round(ca, 6),
                    "ecr_db": round(ecr, 6), "peak_scale": round(r["peak_scale"], 9),
                    "out_dir": out_dir,
                })
    _log(f"audio factorial: {len(factorial_rows)} families, {len(skipped_audio)} skipped pairs")

    # ---- Overhang renders ----
    stationary = _stationary_classes(inc1, stems, fsd_root, workers)
    overhang_rows: list[dict] = []
    overhang_old = "Electric_guitar"  # gap-fill: largest test-stem base class (spec silent)
    if overhang_old not in base:
        overhang_old = base[0]
    n_overhang = 30 if not smoke else 2
    for n in stationary:
        if len(stems[overhang_old]["test"]) < n_overhang or len(stems[n]["test"]) < n_overhang:
            continue
        prng = np.random.default_rng(R.family_seed((overhang_old, n), "test", -1))
        o_pool = list(stems[overhang_old]["test"]); n_pool = list(stems[n]["test"])
        prng.shuffle(o_pool); prng.shuffle(n_pool)
        for idx in range(n_overhang):
            frng = np.random.default_rng(R.family_seed((overhang_old, n), "test", idx))
            o_sig = _load_audio_16k(os.path.join(audio_dirs["test"], o_pool[idx] + ".wav"), trim=True)
            n_sig = _load_audio_16k(os.path.join(audio_dirs["test"], n_pool[idx] + ".wav"), trim=True)
            t_o = frng.uniform(4.0, 5.0)
            for d in (-1.0, 0.0, 0.5, 1.0, 2.0, 3.0):
                r = R.render_overhang(o_sig, n_sig, t_o, d)
                out_dir = os.path.join(derived, "audio", "overhang", n, str(idx))
                os.makedirs(out_dir, exist_ok=True)
                _write_wav(os.path.join(out_dir, f"d{d}_with_o.wav"), r["with_o"])
                _write_wav(os.path.join(out_dir, f"d{d}_without_o.wav"), r["without_o"])
                overhang_rows.append({"family_id": f"{n}__{idx}", "new": n, "old": overhang_old,
                                      "index": idx, "seed": R.family_seed((overhang_old, n), "test", idx),
                                      "o_source": o_pool[idx], "n_source": n_pool[idx],
                                      "t_o": round(t_o, 6), "d": d,
                                      "with_o": f"d{d}_with_o.wav", "without_o": f"d{d}_without_o.wav",
                                      "out_dir": out_dir})
    _log(f"overhang: {len(stationary)} stationary classes ({stationary}), {len(overhang_rows)} renders")

    # ---- Vision composites ----
    vision_sel = [tuple(x.split("|")) for x in pairs["vision"]["overlapping"] + pairs["vision"]["separable"]]
    if smoke:
        vision_sel = vision_sel[:4]
    vision_rows: list[dict] = []
    skipped_vision: list[dict] = []
    vision_dir = os.path.join(coco_root, "train2017")
    val_dir = os.path.join(coco_root, "val2017")
    dev_ids = set(streams["vision"]["splits"]["dev"])
    test_ids = set(streams["vision"]["splits"]["test"])
    vc = _load_vision_pools(coco_root, dev_ids, test_ids)
    tasks: list[tuple] = []
    for (o, n) in vision_sel:
        for split in ("dev", "test"):
            n_fam = n_dev if split == "dev" else n_test
            donor_pool = sorted(vc["cat2imgs"][split].get(vc["name2id"][n], set()))
            target_pool = sorted(vc["cat2imgs"][split].get(vc["name2id"][o], set()))
            if len(donor_pool) < n_fam or len(target_pool) < n_fam:
                skipped_vision.append({"pair": f"{o}|{n}", "split": split, "reason": "pool too small",
                                       "donor": len(donor_pool), "target": len(target_pool)})
                continue
            prng = np.random.default_rng(R.family_seed((o, n), split, -1))
            d_pool = donor_pool[:]; t_pool = target_pool[:]
            prng.shuffle(d_pool); prng.shuffle(t_pool)
            imgdir = vision_dir if split == "dev" else val_dir
            for idx in range(n_fam):
                tasks.append((o, n, split, idx, d_pool[idx], t_pool[idx], imgdir))

    if tasks:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(processes=workers, initializer=_vision_init,
                                         initargs=(vc, derived)) as pool:
            for chunk in pool.imap_unordered(_vision_worker, tasks, chunksize=4):
                vision_rows.extend(chunk)
    _log(f"vision: {len(vision_rows)} composites, {len(skipped_vision)} skipped (pair, split)")

    # ---- Manifests ----
    _write_csv(EXP_DIR / "audio_families.csv", factorial_rows)
    _write_csv(EXP_DIR / "overhang_families.csv", overhang_rows)
    _write_csv(EXP_DIR / "vision_families.csv", vision_rows)
    stats = {
        "audio_factorial_families": len(factorial_rows),
        "audio_skipped_pairs": len(skipped_audio),
        "stationary_classes": stationary,
        "overhang_renders": len(overhang_rows),
        "vision_families": len({r["family_id"] for r in vision_rows}),
        "vision_composites": len(vision_rows),
        "vision_skipped": len(skipped_vision),
    }
    (EXP_DIR / "partb_stats.json").write_text(json.dumps({
        "stats": stats, "skipped_audio": skipped_audio, "skipped_vision": skipped_vision,
        "stationary_classes": stationary, "overhang_old": overhang_old,
    }, indent=2) + "\n")
    _append_partb_stats_md(stats, skipped_audio, skipped_vision, stationary, overhang_old)

    duration = time.time() - t0
    run_id = f"{EXP_ID}_{_dt.datetime.now().strftime('%Y%m%d-%H%M')}_{'smoke' if smoke else 'partB'}"
    line = {
        "run_id": run_id, "exp_id": EXP_ID,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "git_commit": _git_commit(), "status": "ok",
        "params": {"part": "B", "smoke": smoke, "workers": workers},
        "metrics": stats, "seeds": [fsd.RNG_SEED], "hardware": "cpu",
        "duration_sec": round(duration, 1),
        "notes": f"overhang old class (gap-fill) = {overhang_old}; skipped_audio={len(skipped_audio)}",
    }
    append_results_line(line, enabled=not smoke)
    print(json.dumps({"run_id": run_id, "stats": stats, "duration_sec": round(duration, 1)}, indent=2))
    return 0


def _write_wav(path: str, sig: np.ndarray) -> None:
    import wave
    pcm = np.clip(np.rint(sig * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(R.SR)
        w.writeframes(pcm.tobytes())


def _write_csv(path, rows: list[dict]) -> None:
    import csv
    if not rows:
        Path(path).write_text("")
        return
    cols = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)


def _load_vision_pools(coco_root: str, dev_ids: set, test_ids: set) -> dict:
    import json as _json
    pools = {"cat2imgs": {"dev": {}, "test": {}}, "name2id": {}, "img2anns": {},
             "image_sizes": {}, "file_names": {}, "all_ids": {}}
    for split, ann, ids in [("dev", "instances_train2017.json", dev_ids),
                            ("test", "instances_val2017.json", test_ids)]:
        data = _json.load(open(os.path.join(coco_root, "annotations", ann)))
        pools["name2id"] = {c["name"]: c["id"] for c in data["categories"]}
        relevant = set(pools["name2id"].values())
        cat2imgs = {}
        img2anns = {}
        image_sizes = {}
        file_names = {}
        all_ids = set()
        for img in data["images"]:
            if img["id"] in ids:
                all_ids.add(img["id"])
                image_sizes[img["id"]] = (img["height"], img["width"])
                file_names[img["id"]] = (img["file_name"],)
        for a in data["annotations"]:
            if a["category_id"] not in relevant:
                continue
            iid = a["image_id"]
            if iid not in ids:
                continue
            cat2imgs.setdefault(a["category_id"], set()).add(iid)
            img2anns.setdefault(iid, []).append(a)
        pools["cat2imgs"][split] = cat2imgs
        pools["img2anns"][split] = img2anns
        pools["image_sizes"][split] = image_sizes
        pools["file_names"][split] = file_names
        pools["all_ids"][split] = all_ids
    return pools


def _render_vision_family(vc, o, n, split, idx, donor_img_id, target_img_id, frng, imgdir, derived) -> list[dict]:
    from PIL import Image as _Image
    from cow.data.coco import ann_to_mask

    oid, nid = vc["name2id"][o], vc["name2id"][n]
    sizes = vc["image_sizes"][split]

    def load_rgb(iid):
        return np.asarray(_Image.open(os.path.join(imgdir, vc["file_names"][split][iid][0])).convert("RGB"))

    d_anns = [a for a in vc["img2anns"][split].get(donor_img_id, []) if a["category_id"] == nid and not a["iscrowd"]]
    t_anns = [a for a in vc["img2anns"][split].get(target_img_id, []) if a["category_id"] == oid and not a["iscrowd"]]
    if not d_anns or not t_anns:
        return []
    d_ann = d_anns[int(frng.integers(0, len(d_anns)))]
    t_ann = t_anns[int(frng.integers(0, len(t_anns)))]
    dh, dw = sizes[donor_img_id]
    d_img = load_rgb(donor_img_id)
    d_mask = ann_to_mask(d_ann, dh, dw)
    x, y, w, h = d_ann["bbox"]
    x, y, w, h = int(x), int(y), int(w), int(h)
    pad = 2
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(dw, x + w + pad), min(dh, y + h + pad)
    donor_rgb = d_img[y0:y1, x0:x1]
    donor_mask = d_mask[y0:y1, x0:x1]
    if donor_mask.sum() == 0:
        return []
    th, tw = sizes[target_img_id]
    t_img = load_rgb(target_img_id)
    t_mask = ann_to_mask(t_ann, th, tw)
    target_224, tform, old_mask_224 = C.transform_to_224(t_img, t_mask)
    coverage = frng.uniform(*C.COVERAGE)

    out_dir = os.path.join(derived, "vision", f"{o}__{n}", split, str(idx))
    os.makedirs(out_dir, exist_ok=True)
    seed = R.family_seed((o, n), split, idx)
    rows: list[dict] = []

    def _emit(kind, composite, pasted, occ, px, py, tform_):
        _Image.fromarray(composite).save(os.path.join(out_dir, f"{kind}.png"))
        rec = C.per_patch_records(old_mask_224, pasted)
        np.savez_compressed(os.path.join(out_dir, f"{kind}_patches.npz"),
                            visible_old_frac=rec["visible_old_frac"],
                            boundary=rec["boundary"], o_orc_owner=rec["o_orc_owner"])
        rows.append({"family_id": f"{o}__{n}__{split}__{idx}", "pair_old": o, "pair_new": n,
                     "split": split, "index": idx, "seed": seed, "kind": kind,
                     "donor_image": donor_img_id, "target_image": target_img_id,
                     "coverage": round(coverage, 6), "occlusion": round(occ, 6),
                     "x": px, "y": py, "transform": tform_, "out_dir": out_dir})

    for bin_idx, occ_bin in enumerate(C.OCCLUSION_BINS):
        r = C.make_composite(target_224, old_mask_224, donor_rgb, donor_mask, coverage, occ_bin, frng)
        if r is not None:
            _emit(f"occ{bin_idx}", r["composite"], r["pasted_mask"], r["occlusion"],
                  r["x"], r["y"], tform)
    # old-absent composite onto an image without the old class.
    o_imgs = vc["cat2imgs"][split].get(oid, set())
    absent_pool = sorted(vc["all_ids"][split] - o_imgs)
    if absent_pool:
        absent_id = absent_pool[int(frng.integers(0, len(absent_pool)))]
        a_img = load_rgb(absent_id)
        absent_224, atform = C.transform_to_224(a_img, None)
        r = C.make_composite(absent_224, np.zeros((224, 224), dtype=bool),
                             donor_rgb, donor_mask, coverage, (0.0, 0.0), frng)
        if r is not None:
            _emit("old_absent", r["composite"], r["pasted_mask"], r["occlusion"],
                  r["x"], r["y"], atform)
    return rows


def _append_partb_stats_md(stats, skipped_audio, skipped_vision, stationary, overhang_old) -> None:
    lines = [
        "",
        "# Part B — controlled compositions",
        "",
        f"- audio factorial families: {stats['audio_factorial_families']} "
        f"({stats['audio_skipped_pairs']} pairs skipped: pool too small)",
        f"- stationary inc1 classes: {stationary}",
        f"- overhang renders: {stats['overhang_renders']} (old class = {overhang_old})",
        f"- vision composites: {stats['vision_composites']} ({stats['vision_skipped']} pair/split skipped)",
    ]
    with open(EXP_DIR / "stats.md", "a") as f:
        f.write("\n".join(lines) + "\n")


_VC: dict | None = None
_DERIVED: str | None = None


def _vision_init(vc: dict, derived: str) -> None:
    global _VC, _DERIVED
    _VC = vc
    _DERIVED = derived


def _vision_worker(task: tuple) -> list[dict]:
    o, n, split, idx, donor_id, target_id, imgdir = task
    frng = np.random.default_rng(R.family_seed((o, n), split, idx))
    return _render_vision_family(_VC, o, n, split, idx, donor_id, target_id, frng, imgdir, _DERIVED)


def main() -> int:
    args = parse_args()
    if args.part == "B":
        return run_part_b(args)
    return run_part_a(args)


if __name__ == "__main__":
    raise SystemExit(main())
