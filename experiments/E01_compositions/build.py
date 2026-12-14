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
from cow.data.audio import (  # noqa: E402
    load_wav_mono,
    resample,
    trim_active,
    log_mel,
    beats_spectrum,
)
from cow.data.coco import compute_mask_cooccurrence  # noqa: E402
from cow.data import fsd50k as fsd  # noqa: E402
from cow.data import renders as R  # noqa: E402
from cow.data import composites as C  # noqa: E402
from cow.data.ontology import AUDIOSET_ONTOLOGY_URL, AUDIOSET_ONTOLOGY_COMMIT  # noqa: E402

EXP_ID = "E01_compositions"
EXP_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["A", "B"], default="A")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--workers", type=int, default=16)
    return p.parse_args()


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _stem_mean_beats(path: str) -> np.ndarray:
    import torch

    torch.set_num_threads(1)
    samples, sr = load_wav_mono(path)
    samples = resample(samples, sr, 16000)
    samples = trim_active(samples, 16000)
    fb = beats_spectrum(samples, 16000)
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
    """Class-average BEATs-spectrum cosine over train stems for base x inc1 pairs."""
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
        vecs = pool.map(_stem_mean_beats, paths, chunksize=4)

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
    return {"scores": scores, "class_mean_beats": {c: avg[c].tolist() for c in base + inc1}}


class _Tee:
    def __init__(self, stream, log):
        self.stream = stream
        self.log = log

    def write(self, s):
        self.stream.write(s)
        self.log.write(s)

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def isatty(self):
        return getattr(self.stream, "isatty", lambda: False)()


def _setup_run_dir(args: argparse.Namespace) -> tuple[str, str]:
    tag = "smoke" if args.smoke else {"A": "partA", "B": "partB"}[args.part]
    run_id = f"{EXP_ID}_{_dt.datetime.now().strftime('%Y%m%d-%H%M')}_{tag}"
    run_dir = EXP_DIR / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "run_id": run_id, "part": args.part, "smoke": args.smoke, "workers": args.workers,
        "built_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
    }
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    log_path = run_dir / "log.txt"
    log = open(log_path, "w")
    sys.stdout = _Tee(sys.stdout, log)
    sys.stderr = _Tee(sys.stderr, log)
    return run_id, str(run_dir)


def _write_artifacts(artifacts_dir, contents: dict[str, str], commit: bool) -> None:
    """Write artifacts atomically: to ``*.tmp``, then ``os.replace`` into place
    only when ``commit`` is True (a failed run leaves existing artifacts intact)."""
    tmps: dict[str, Path] = {}
    for name, text in contents.items():
        p = artifacts_dir / (name + ".tmp")
        p.write_text(text)
        tmps[name] = p
    if commit:
        for name, p in tmps.items():
            os.replace(p, artifacts_dir / name)
    else:
        for p in tmps.values():
            if p.exists():
                p.unlink()


def build_phase_clips(gt: dict, phases: list[list[str]], names: set[str]) -> dict:
    """Materialize per-phase train clip lists (restricted labels) for the
    multi-label CIL stream. A train clip is included in phase p iff its smeared
    labels intersect C_p; its labels are restricted to C_p (ancestor propagation
    is already in the smeared labels)."""
    phase_clips: dict = {}
    for p, C in enumerate(phases):
        Cset = set(C)
        clips: dict[str, list[str]] = {}
        for fname, row in gt.items():
            if row["split"] != "train":
                continue
            restricted = sorted(row["labels"] & names & Cset)
            if restricted:
                clips[fname] = restricted
        phase_clips[str(p)] = {"classes": list(C), "clips": clips}
    return phase_clips


def run_part_a(args: argparse.Namespace) -> int:
    data_root = os.environ["N9_DATA"]
    derived = os.path.join(data_root, "derived", "E01")
    fsd_root = os.path.join(data_root, "fsd50k")
    coco_root = os.path.join(data_root, "coco")
    smoke = args.smoke
    workers = args.workers

    run_id, run_dir = _setup_run_dir(args)
    artifacts_dir = EXP_DIR / "smoke" if smoke else EXP_DIR
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    def _log(msg: str) -> None:
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    # 1. Ontology + hierarchy (derived from smeared labels, 99% rule).
    ontology_path = os.path.join(derived, "ontology.json")
    ensure_ontology(ontology_path)
    nodes = load_ontology(ontology_path)
    vocabulary = load_vocabulary(fsd_root)
    gt = load_ground_truth(fsd_root)
    hierarchy = build_hierarchy(vocabulary, nodes, gt)
    n_leaves = len(hierarchy.leaves)
    edge_removed = sorted(hierarchy.removed_edges)
    edge_added = sorted(hierarchy.added_edges)
    _log(f"hierarchy built: {n_leaves} leaves (README 144); "
         f"removed {len(edge_removed)} edges, added {len(edge_added)} edges")

    # 2. Clip info.
    dev_info = load_clip_info(fsd_root, "dev")
    eval_info = load_clip_info(fsd_root, "eval")
    clip_info = {**dev_info, **eval_info}
    _log("ground truth + clip info loaded")

    # 3. Source disjointness (recorded limitation, split kept).
    disc = source_disjointness(gt, clip_info)
    _log("source disjointness: " + json.dumps(disc))

    # 4. Stems + class selection (50 classes).
    stems = compute_stems(gt, hierarchy)
    ordered, eligible = select_stream_classes(stems, hierarchy)
    failed = len(ordered) < 50
    base = ordered[:30]
    incs = [ordered[30 + 5 * i: 30 + 5 * (i + 1)] for i in range(4)]
    inc1 = incs[0]
    phases = [base, *incs]
    _log(f"stems computed; eligible={len(eligible)}; {len(ordered)} classes selected")

    # 5. Background pools (need durations).
    dev_fnames = sorted(f for f, r in gt.items() if r["split"] in ("train", "val"))
    eval_fnames = sorted(f for f, r in gt.items() if r["split"] == "test")
    if smoke:
        dev_fnames = dev_fnames[:4000]
        eval_fnames = eval_fnames[:500]
    durations = read_durations(fsd_root, dev_fnames, "FSD50K.dev_audio", workers=workers)
    durations.update(read_durations(fsd_root, eval_fnames, "FSD50K.eval_audio", workers=workers))
    pools = background_pool(gt, durations, hierarchy, ordered)
    _log(f"durations read; background pools " + json.dumps({k: len(v) for k, v in pools.items()}))

    # 6. Audio pairs (BEATs input representation on train stems).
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

    # 9. Phase training clip lists (multi-label CIL).
    phase_clips = build_phase_clips(gt, phases, set(hierarchy.names))

    # 10. Assemble streams.json.
    streams = {
        "meta": {
            "exp_id": EXP_ID,
            "part": "A",
            "fsd50k_root": fsd_root,
            "coco_root": coco_root,
            "ontology_url": AUDIOSET_ONTOLOGY_URL,
            "ontology_commit": AUDIOSET_ONTOLOGY_COMMIT,
            "ontology_sha256": sha256_file(ontology_path),
            "audio_class_seed": fsd.RNG_SEED,
            "n_audio_classes": 50,
            "n_audio_base": 30,
            "n_audio_inc": 5,
            "n_vision_base": 40,
            "n_vision_inc": 10,
            "smoke": smoke,
            "hierarchy_leaf_count": n_leaves,
            "hierarchy_removed_edges": [f"{p}->{c}" for p, c in edge_removed],
            "hierarchy_added_edges": [f"{p}->{c}" for p, c in edge_added],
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
        "phase_clips": phase_clips,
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

    # 11. pairs.json.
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

    # 12. Write artifacts (to temp; rename into place only on success, so a
    # failed run never clobbers the previous artifacts).
    duration = time.time() - t0
    _write_artifacts(artifacts_dir, {
        "streams.json": json.dumps(streams, indent=2) + "\n",
        "pairs.json": json.dumps(pairs, indent=2) + "\n",
        "splits_summary.md": _splits_summary_md(streams, hierarchy),
        "stats.md": _stats_md(streams, pairs, hierarchy),
    }, commit=not failed)

    # 13. results.jsonl line.
    metrics = {
        "n_leaves": n_leaves,
        "n_removed_edges": len(edge_removed),
        "n_added_edges": len(edge_added),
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
    status = "failed" if failed else "ok"
    notes = []
    if failed:
        notes.append(f"only {len(ordered)} eligible audio classes (< 50)")
    if disc["uploader_overlap_train_dev"] > 0:
        notes.append(
            f"train/dev share {disc['uploader_overlap_train_dev']} uploaders (limitation, split kept)"
        )
    line = {
        "run_id": run_id,
        "exp_id": EXP_ID,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "status": status,
        "params": {"part": "A", "smoke": smoke, "workers": workers},
        "metrics": metrics,
        "seeds": [fsd.RNG_SEED],
        "hardware": "cpu",
        "duration_sec": round(duration, 1),
        "notes": ("; ".join(notes) if notes else "no stop conditions"),
    }
    append_results_line(line, enabled=not smoke)

    print(json.dumps({"run_id": run_id, "status": status, "metrics": metrics,
                      "duration_sec": round(duration, 1)}, indent=2))
    return 1 if failed else 0


def _splits_summary_md(streams: dict, hierarchy) -> str:
    a = streams["audio"]
    v = streams["vision"]
    lines = [
        "# E01_compositions — splits summary (part A)",
        "",
        "## Split decision (research-lead 2026-12-11)",
        "",
        "- Official FSD50K split **kept as-is** (not re-split).",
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
            "- **Limitation (accepted, not a stop condition):** train/dev are not "
            f"uploader-disjoint ({a['source_disjointness']['uploader_overlap_train_dev']} shared "
            "uploaders); the grouped bootstrap must account for it."
        )
    lines += [
        "",
        "## Hierarchy (smeared labels, 99% rule)",
        "",
        f"- leaf count: {streams['meta']['hierarchy_leaf_count']} (README: 144)",
        f"- removed ontology edges: {len(streams['meta']['hierarchy_removed_edges'])}; "
        f"added smeared edges: {len(streams['meta']['hierarchy_added_edges'])}",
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


def _stats_md(streams, pairs, hierarchy) -> str:
    a = streams["audio"]
    v = streams["vision"]
    m = streams["meta"]
    lines = [
        "# E01_compositions — stats (part A)",
        "",
        "## Hierarchy",
        "",
        f"- leaf count: {m['hierarchy_leaf_count']} (README: 144)",
        f"- removed ontology edges: {len(m['hierarchy_removed_edges'])}",
        f"- added smeared edges: {len(m['hierarchy_added_edges'])}",
        f"- ontology commit: {m['ontology_commit']}",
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
        f"{pairs['audio']['n_separable']} separable (<= q25, ties included)",
        f"- vision: {pairs['vision']['n_defined']} defined pairs, "
        f"{pairs['vision']['n_overlapping']} overlapping (> q75), "
        f"{pairs['vision']['n_separable']} separable (<= q25, ties included), "
        f"{len(pairs['vision']['undefined'])} undefined (no co-occurring images)",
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


def _usage(sources: list) -> dict:
    from collections import Counter
    c = Counter(sources)
    return {"distinct": len(c), "max_reuse": (max(c.values()) if c else 0)}


def _seeded_shuffle(lst: list, seed: int) -> list:
    out = list(lst)
    np.random.default_rng(seed).shuffle(out)
    return out


def _audio_factorial_worker(task: tuple) -> dict:
    o, n, split, idx, o_src, n_src, bg_src, adir, derived = task
    import torch
    torch.set_num_threads(1)
    frng = np.random.default_rng(R.family_seed((o, n), split, idx))
    bg = _load_audio_16k(os.path.join(adir, bg_src + ".wav"))
    o_sig = _load_audio_16k(os.path.join(adir, o_src + ".wav"), trim=True)
    n_sig = _load_audio_16k(os.path.join(adir, n_src + ".wav"), trim=True)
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
    return {
        "family_id": f"{o}__{n}__{split}__{idx}", "pair_old": o, "pair_new": n,
        "split": split, "index": idx, "seed": R.family_seed((o, n), split, idx),
        "bg_source": bg_src, "o_source": o_src, "n_source": n_src,
        "o_onset": round(onset, 6), "cover_before": round(cb, 6),
        "cover_after": round(ca, 6), "ecr_db": round(ecr, 6),
        "peak_scale": round(r["peak_scale"], 9), "out_dir": out_dir,
    }


def run_part_b(args: argparse.Namespace) -> int:
    data_root = os.environ["N9_DATA"]
    # Smoke renders/composites go to a separate dir so they never contaminate the
    # real (full-run) derived outputs.
    derived = os.path.join(data_root, "derived", "E01_smoke" if args.smoke else "E01")
    fsd_root = os.path.join(data_root, "fsd50k")
    coco_root = os.path.join(data_root, "coco")
    smoke = args.smoke
    workers = args.workers
    run_id, run_dir = _setup_run_dir(args)
    t0 = time.time()

    def _log(msg):
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    streams = json.load(open(EXP_DIR / "streams.json"))
    if streams.get("meta", {}).get("smoke", False):
        print("ERROR: refusing to read smoke artifacts (streams.json meta.smoke is True); "
              "run part A without --smoke first", flush=True)
        return 1
    pairs = json.load(open(EXP_DIR / "pairs.json"))
    os.makedirs(derived, exist_ok=True)

    audio_classes = {c["name"]: c for c in streams["audio"]["classes"]}
    stems = streams["audio"]["stems"]
    backgrounds = streams["audio"]["backgrounds"]
    base = [c["name"] for c in streams["audio"]["classes"] if c["role"] == "base"]
    inc1 = [c["name"] for c in streams["audio"]["classes"] if c["role"] == "inc1"]

    n_dev = 40 if not smoke else 2
    n_test = 40 if not smoke else 2

    # ---- Audio factorial renders (source reuse allowed: round-robin) ----
    audio_sel = [tuple(x.split("|")) for x in pairs["audio"]["overlapping"] + pairs["audio"]["separable"]]
    if smoke:
        audio_sel = audio_sel[:4]
    factorial_rows: list[dict] = []
    skipped_audio: list[dict] = []
    source_stats: list[dict] = []
    audio_dirs = {
        "dev": os.path.join(fsd_root, "FSD50K.dev_audio"),
        "test": os.path.join(fsd_root, "FSD50K.eval_audio"),
    }
    audio_tasks: list[tuple] = []
    for (o, n) in audio_sel:
        for split in ("dev", "test"):
            n_fam = n_dev if split == "dev" else n_test
            seed = R.family_seed((o, n), split, -1)
            o_pool = _seeded_shuffle(stems[o][split], seed)
            n_pool = _seeded_shuffle(stems[n][split], seed)
            bg_pool = _seeded_shuffle(backgrounds[split], seed)
            if not o_pool or not n_pool or not bg_pool:
                skipped_audio.append({"pair": f"{o}|{n}", "split": split, "reason": "empty pool",
                                      "o": len(o_pool), "n": len(n_pool), "bg": len(bg_pool)})
                continue
            if len(o_pool) * len(n_pool) < n_fam:
                skipped_audio.append({"pair": f"{o}|{n}", "split": split, "reason": "too few combinations",
                                      "o": len(o_pool), "n": len(n_pool)})
                continue
            o_srcs = [o_pool[i % len(o_pool)] for i in range(n_fam)]
            n_srcs = [n_pool[i % len(n_pool)] for i in range(n_fam)]
            bg_srcs = [bg_pool[i % len(bg_pool)] for i in range(n_fam)]
            source_stats.append({"kind": "audio", "pair": f"{o}|{n}", "split": split,
                                 "o": _usage(o_srcs), "n": _usage(n_srcs), "bg": _usage(bg_srcs)})
            adir = audio_dirs[split]
            for idx in range(n_fam):
                audio_tasks.append((o, n, split, idx, o_srcs[idx], n_srcs[idx], bg_srcs[idx], adir, derived))

    if audio_tasks:
        import multiprocessing as mp
        with mp.Pool(processes=workers) as pool:
            for row in pool.imap_unordered(_audio_factorial_worker, audio_tasks, chunksize=8):
                factorial_rows.append(row)
    _log(f"audio factorial: {len(factorial_rows)} families, "
         f"{len(skipped_audio)} skipped pair/split")

    # ---- Overhang renders (source reuse allowed) ----
    stationary = _stationary_classes(inc1, stems, fsd_root, workers)
    overhang_rows: list[dict] = []
    overhang_skipped: list[dict] = []
    overhang_old = "Electric_guitar"  # gap-fill: largest test-stem base class (spec silent)
    if overhang_old not in base:
        overhang_old = base[0]
    n_overhang = 30 if not smoke else 2
    overhang_seed = R.family_seed((overhang_old, "overhang"), "test", -1)
    o_pool_all = _seeded_shuffle(stems[overhang_old]["test"], overhang_seed)
    for n in stationary:
        seed = R.family_seed((overhang_old, n), "test", -1)
        o_pool = _seeded_shuffle(stems[overhang_old]["test"], seed)
        n_pool = _seeded_shuffle(stems[n]["test"], seed)
        if not o_pool or not n_pool:
            overhang_skipped.append({"class": n, "reason": "empty pool"})
            continue
        if len(o_pool) * len(n_pool) < n_overhang:
            overhang_skipped.append({"class": n, "reason": "too few combinations",
                                     "o": len(o_pool), "n": len(n_pool)})
            continue
        o_srcs = [o_pool[i % len(o_pool)] for i in range(n_overhang)]
        n_srcs = [n_pool[i % len(n_pool)] for i in range(n_overhang)]
        source_stats.append({"kind": "overhang", "pair": f"{overhang_old}|{n}", "split": "test",
                             "o": _usage(o_srcs), "n": _usage(n_srcs)})
        for idx in range(n_overhang):
            frng = np.random.default_rng(R.family_seed((overhang_old, n), "test", idx))
            o_sig = _load_audio_16k(os.path.join(audio_dirs["test"], o_srcs[idx] + ".wav"), trim=True)
            n_sig = _load_audio_16k(os.path.join(audio_dirs["test"], n_srcs[idx] + ".wav"), trim=True)
            t_o = frng.uniform(4.0, 5.0)
            for d in (-1.0, 0.0, 0.5, 1.0, 2.0, 3.0):
                r = R.render_overhang(o_sig, n_sig, t_o, d)
                out_dir = os.path.join(derived, "audio", "overhang", n, str(idx))
                os.makedirs(out_dir, exist_ok=True)
                _write_wav(os.path.join(out_dir, f"d{d}_with_o.wav"), r["with_o"])
                _write_wav(os.path.join(out_dir, f"d{d}_without_o.wav"), r["without_o"])
                overhang_rows.append({"family_id": f"{n}__{idx}", "new": n, "old": overhang_old,
                                      "index": idx, "seed": R.family_seed((overhang_old, n), "test", idx),
                                      "o_source": o_srcs[idx], "n_source": n_srcs[idx],
                                      "t_o": round(t_o, 6), "d": d,
                                      "with_o": f"d{d}_with_o.wav", "without_o": f"d{d}_without_o.wav",
                                      "out_dir": out_dir})
    _log(f"overhang: {len(stationary)} stationary classes ({stationary}), "
         f"{len(overhang_rows)} renders, {len(overhang_skipped)} skipped classes")

    # ---- Vision composites (source reuse allowed) ----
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
            seed = R.family_seed((o, n), split, -1)
            donor_pool = _seeded_shuffle(sorted(vc["cat2imgs"][split].get(vc["name2id"][n], set())), seed)
            host_pool = _seeded_shuffle(sorted(vc["cat2imgs"][split].get(vc["name2id"][o], set())), seed)
            o_imgs = vc["cat2imgs"][split].get(vc["name2id"][o], set())
            absent_pool = _seeded_shuffle(sorted(vc["all_ids"][split] - o_imgs), seed)
            if not donor_pool or not host_pool:
                skipped_vision.append({"pair": f"{o}|{n}", "split": split, "reason": "empty pool",
                                       "donor": len(donor_pool), "host": len(host_pool)})
                continue
            if len(donor_pool) * len(host_pool) < n_fam:
                skipped_vision.append({"pair": f"{o}|{n}", "split": split, "reason": "too few combinations",
                                       "donor": len(donor_pool), "host": len(host_pool)})
                continue
            d_srcs = [donor_pool[i % len(donor_pool)] for i in range(n_fam)]
            h_srcs = [host_pool[i % len(host_pool)] for i in range(n_fam)]
            a_srcs = [absent_pool[i % len(absent_pool)] for i in range(n_fam)] if absent_pool else [None] * n_fam
            source_stats.append({"kind": "vision", "pair": f"{o}|{n}", "split": split,
                                 "donor": _usage(d_srcs), "host": _usage(h_srcs)})
            imgdir = vision_dir if split == "dev" else val_dir
            for idx in range(n_fam):
                tasks.append((o, n, split, idx, d_srcs[idx], h_srcs[idx], a_srcs[idx], imgdir))

    if tasks:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(processes=workers, initializer=_vision_init,
                                         initargs=(vc, derived)) as pool:
            for chunk in pool.imap_unordered(_vision_worker, tasks, chunksize=4):
                vision_rows.extend(chunk)
    _log(f"vision: {len(vision_rows)} composites, {len(skipped_vision)} skipped (pair, split)")

    # ---- Manifests ----
    artifacts_dir = EXP_DIR / "smoke" if smoke else EXP_DIR
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(artifacts_dir / "audio_families.csv", factorial_rows)
    _write_csv(artifacts_dir / "overhang_families.csv", overhang_rows)
    _write_csv(artifacts_dir / "vision_families.csv", vision_rows)

    def _agg(values):
        vals = sorted(values)
        return {"min": vals[0], "median": float(np.median(vals))} if vals else {"min": None, "median": None}

    reuse = {}
    for kind, roles in (("audio", ("o", "n", "bg")), ("overhang", ("o", "n")),
                        ("vision", ("donor", "host"))):
        for role in roles:
            distincts = [s[role]["distinct"] for s in source_stats if s["kind"] == kind and role in s]
            reuses = [s[role]["max_reuse"] for s in source_stats if s["kind"] == kind and role in s]
            reuse[f"{kind}_{role}"] = {"distinct": _agg(distincts), "max_reuse": _agg(reuses)}

    stats = {
        "audio_factorial_families": len(factorial_rows),
        "audio_skipped_pairs": len(skipped_audio),
        "stationary_classes": stationary,
        "overhang_renders": len(overhang_rows),
        "overhang_skipped": len(overhang_skipped),
        "vision_families": len({r["family_id"] for r in vision_rows}),
        "vision_composites": len(vision_rows),
        "vision_skipped": len(skipped_vision),
        "source_reuse": reuse,
    }
    (artifacts_dir / "partb_stats.json").write_text(json.dumps({
        "stats": stats, "skipped_audio": skipped_audio, "skipped_vision": skipped_vision,
        "overhang_skipped": overhang_skipped, "stationary_classes": stationary,
        "overhang_old": overhang_old, "source_stats": source_stats,
    }, indent=2) + "\n")
    if not smoke:
        _append_partb_stats_md(stats, skipped_audio, skipped_vision, overhang_skipped,
                               stationary, overhang_old)

    duration = time.time() - t0
    line = {
        "run_id": run_id, "exp_id": EXP_ID,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "git_commit": _git_commit(), "status": "ok",
        "params": {"part": "B", "smoke": smoke, "workers": workers},
        "metrics": stats, "seeds": [fsd.RNG_SEED], "hardware": "cpu",
        "duration_sec": round(duration, 1),
        "notes": f"source-reuse amendment; overhang old class = {overhang_old}; "
                 f"skipped_audio={len(skipped_audio)} skipped_vision={len(skipped_vision)}",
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


def _render_vision_family(vc, o, n, split, idx, donor_img_id, target_img_id, absent_img_id, frng, imgdir, derived) -> list[dict]:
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

    def _emit(kind, composite, pasted, occ, px, py, tform_, absent_image=""):
        _Image.fromarray(composite).save(os.path.join(out_dir, f"{kind}.png"))
        rec = C.per_patch_records(old_mask_224, pasted)
        np.savez_compressed(os.path.join(out_dir, f"{kind}_patches.npz"),
                            visible_old_frac=rec["visible_old_frac"],
                            boundary=rec["boundary"], o_orc_owner=rec["o_orc_owner"])
        rows.append({"family_id": f"{o}__{n}__{split}__{idx}", "pair_old": o, "pair_new": n,
                     "split": split, "index": idx, "seed": seed, "kind": kind,
                     "donor_image": donor_img_id, "target_image": target_img_id,
                     "coverage": round(coverage, 6), "occlusion": round(occ, 6),
                     "x": px, "y": py, "transform": tform_, "out_dir": out_dir,
                     # host image the old-absent composite was pasted onto
                     # (manifest only; "" for composites that keep the old class)
                     "absent_image": absent_image})

    for bin_idx, occ_bin in enumerate(C.OCCLUSION_BINS):
        r = C.make_composite(target_224, old_mask_224, donor_rgb, donor_mask, coverage, occ_bin, frng)
        if r is not None:
            _emit(f"occ{bin_idx}", r["composite"], r["pasted_mask"], r["occlusion"],
                  r["x"], r["y"], tform)
    # old-absent composite onto an image without the old class (round-robin host).
    if absent_img_id is not None:
        a_img = load_rgb(absent_img_id)
        absent_224, atform = C.transform_to_224(a_img, None)
        r = C.make_composite(absent_224, np.zeros((224, 224), dtype=bool),
                             donor_rgb, donor_mask, coverage, (0.0, 0.0), frng)
        if r is not None:
            _emit("old_absent", r["composite"], r["pasted_mask"], r["occlusion"],
                  r["x"], r["y"], atform, absent_image=str(absent_img_id))
    return rows


def _append_partb_stats_md(stats, skipped_audio, skipped_vision, overhang_skipped, stationary, overhang_old) -> None:
    reuse = stats.get("source_reuse", {})

    def _fmt(key):
        d = reuse.get(key, {}).get("distinct", {})
        r = reuse.get(key, {}).get("max_reuse", {})
        return (f"distinct min={d.get('min')} med={d.get('median')}, "
                f"max_reuse min={r.get('min')} med={r.get('median')}")

    lines = [
        "",
        "# Part B — controlled compositions (source-reuse amendment)",
        "",
        f"- audio factorial families: {stats['audio_factorial_families']} "
        f"({stats['audio_skipped_pairs']} pair/split skipped)",
        f"- stationary inc1 classes: {stationary}",
        f"- overhang renders: {stats['overhang_renders']} "
        f"({stats['overhang_skipped']} classes skipped; old class = {overhang_old})",
        f"- vision composites: {stats['vision_composites']} "
        f"({stats['vision_skipped']} pair/split skipped)",
        "",
        "## Source reuse (bootstrap groups; distinct sources + max reuse per role)",
    ]
    for kind, roles in (("audio", ("o", "n", "bg")), ("overhang", ("o", "n")),
                        ("vision", ("donor", "host"))):
        for role in roles:
            lines.append(f"- {kind}/{role}: {_fmt(f'{kind}_{role}')}")
    with open(EXP_DIR / "stats.md", "a") as f:
        f.write("\n".join(lines) + "\n")


_VC: dict | None = None
_DERIVED: str | None = None


def _vision_init(vc: dict, derived: str) -> None:
    global _VC, _DERIVED
    _VC = vc
    _DERIVED = derived


def _vision_worker(task: tuple) -> list[dict]:
    o, n, split, idx, donor_id, target_id, absent_id, imgdir = task
    frng = np.random.default_rng(R.family_seed((o, n), split, idx))
    return _render_vision_family(_VC, o, n, split, idx, donor_id, target_id, absent_id,
                                 frng, imgdir, _DERIVED)


def main() -> int:
    args = parse_args()
    if args.part == "B":
        return run_part_b(args)
    return run_part_a(args)


if __name__ == "__main__":
    raise SystemExit(main())
