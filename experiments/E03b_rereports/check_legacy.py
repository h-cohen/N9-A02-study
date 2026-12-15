"""Check E03b D0 re-report legacy masks against E03 D0 records.

Compares the per-seed ``orc``/``ofit``/``random`` D0 metrics (``a, b, c, d``)
overall and per stratum, computed from E03b ``d0r`` records and the matching
E03 ``d0`` records for the same stream/seed, at tolerance ``--tol`` (default
1e-6).  Exits nonzero on any mismatch or missing comparison.

Usage:
    uv run python experiments/E03b_rereports/check_legacy.py \
        [--seeds 0,1,2] [--tol 1e-6] [--smoke] \
        [--d0r-records PATH ...] [--e03-records PATH ...]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from cow.diag import d0 as D0  # noqa: E402

E03_RUNS = os.path.join(REPO_ROOT, "experiments", "E03_phase1_diag", "runs")
D0R_RUNS = os.path.join(REPO_ROOT, "experiments", "E03b_rereports", "runs")
LEGACY_MASKS = ("orc", "ofit", "random")
METRIC_KEYS = ("a", "b", "c", "d")


def _find_latest(runs_dir, which, seeds=None, smoke=False):
    found = {}
    for path in sorted(glob.glob(os.path.join(runs_dir, "*", "records.json"))):
        with open(path) as f:
            payload = json.load(f)
        if payload.get("which") != which:
            continue
        if bool(payload.get("smoke")) != bool(smoke):
            continue
        seed = int(payload.get("seed"))
        if seeds is not None and seed not in seeds:
            continue
        run_name = os.path.basename(os.path.dirname(path))
        for stream, recs in payload.get("records", {}).items():
            if recs:
                found[(stream, seed)] = (run_name, recs)
    return found


def _load_explicit(paths, which):
    found = {}
    for path in paths or []:
        with open(path) as f:
            payload = json.load(f)
        if payload.get("which") != which:
            raise ValueError(f"{path}: which={payload.get('which')!r}, expected {which!r}")
        seed = int(payload["seed"])
        run_name = payload.get("run_id", path)
        for stream, recs in payload.get("records", {}).items():
            if recs:
                found[(stream, seed)] = (run_name, recs)
    return found


def _same_meta(a, b):
    return (a.get("group") == b.get("group")
            and a.get("stratum") == b.get("stratum")
            and list(a.get("labels", [])) == list(b.get("labels", [])))


def _align(e03_recs, d0r_recs):
    """Use the prefix of ``e03_recs`` that matches ``d0r_recs`` inputs/order."""
    n = len(d0r_recs)
    if n > len(e03_recs):
        raise ValueError(f"d0r has {n} records but E03 has only {len(e03_recs)}")
    for i in range(n):
        if not _same_meta(e03_recs[i], d0r_recs[i]):
            raise ValueError(
                f"record {i} metadata differs between E03 and d0r "
                f"(stratum {e03_recs[i].get('stratum')!r} vs "
                f"{d0r_recs[i].get('stratum')!r})")
    return e03_recs[:n]


def compare_records(e03_recs, d0r_recs, stream, seed, tol=1e-6):
    """Return a list of mismatches between E03 and d0r legacy-mask metrics."""
    d0r_recs = list(d0r_recs)
    e03_sub = _align(list(e03_recs), d0r_recs)
    n = len(d0r_recs)
    all_idx = list(range(n))
    strata = {}
    for i, r in enumerate(d0r_recs):
        strata.setdefault(r["stratum"], []).append(i)

    mismatches = []
    for mask in LEGACY_MASKS:
        entries = [("all", all_idx)]
        entries += sorted(strata.items())
        for name, idx in entries:
            m_e03 = D0._metrics(e03_sub, idx, mask)
            m_d0r = D0._metrics(d0r_recs, idx, mask)
            for key in METRIC_KEYS:
                x, y = float(m_e03[key]), float(m_d0r[key])
                if np.isnan(x) and np.isnan(y):
                    continue
                if not (np.isfinite(x) and np.isfinite(y)):
                    diff = float("inf")
                else:
                    diff = abs(x - y)
                if not (diff <= tol):
                    mismatches.append({
                        "stream": stream, "seed": int(seed), "mask": mask,
                        "stratum": name, "metric": key,
                        "e03": x, "d0r": y, "abs_diff": diff,
                    })
    return mismatches


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default=None,
                   help="comma-separated training seeds (default: all found)")
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--smoke", action="store_true",
                   help="auto-discovery uses smoke runs (default: full runs)")
    p.add_argument("--d0r-records", action="append", default=None)
    p.add_argument("--e03-records", action="append", default=None)
    args = p.parse_args(argv)
    seeds = ({int(s) for s in args.seeds.split(",") if s.strip()}
             if args.seeds else None)

    if args.d0r_records:
        d0r_found = _load_explicit(args.d0r_records, "d0r")
    else:
        d0r_found = _find_latest(D0R_RUNS, "d0r", seeds=seeds, smoke=args.smoke)
    if args.e03_records:
        e03_found = _load_explicit(args.e03_records, "d0")
    else:
        e03_found = _find_latest(E03_RUNS, "d0", seeds=seeds, smoke=args.smoke)

    keys = sorted(d0r_found)
    if not keys:
        print("check_legacy: no d0r records found", file=sys.stderr)
        return 2
    all_mismatches = []
    missing = []
    checked = 0
    for stream, seed in keys:
        if (stream, seed) not in e03_found:
            missing.append((stream, seed))
            continue
        try:
            mismatches = compare_records(
                e03_found[(stream, seed)][1], d0r_found[(stream, seed)][1],
                stream, seed, tol=args.tol)
        except ValueError as exc:
            print(f"check_legacy: {stream} seed {seed}: {exc}", file=sys.stderr)
            return 2
        all_mismatches.extend(mismatches)
        checked += 1
        print(f"{stream} seed {seed}: "
              f"d0r={d0r_found[(stream, seed)][0]} "
              f"e03={e03_found[(stream, seed)][0]} "
              f"mismatches={len(mismatches)}")

    for stream, seed in missing:
        print(f"check_legacy: missing E03 d0 records for {stream} seed {seed}",
              file=sys.stderr)
    if missing:
        return 2
    if all_mismatches:
        for m in all_mismatches[:20]:
            print(
                f"MISMATCH {m['stream']} seed={m['seed']} mask={m['mask']} "
                f"stratum={m['stratum']} {m['metric']}: "
                f"e03={m['e03']:.12g} d0r={m['d0r']:.12g} "
                f"diff={m['abs_diff']:.3e}",
                file=sys.stderr)
        print(f"check_legacy: {len(all_mismatches)} mismatches > {args.tol:g}",
              file=sys.stderr)
        return 1
    print(f"check_legacy: OK ({checked} stream/seed comparisons, tol={args.tol:g})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
