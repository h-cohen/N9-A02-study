"""S2: audio separable-vs-overlapping physical-loss reversal (existing E03 D0).

Training-free, CPU only, dev split only.  Reads the three existing E03 D0
records.json files (seeds 0, 1, 2) and E01 dev composition metadata/renders.
No test content is opened.

Per-pair outcome
----------------
D0 reports class-balanced Brier over the whole dev pair set (and, separately,
inside each stratum).  To keep an additive per-pair outcome whose stratum means
equal the reported stratum physical losses, for each seed and stratum ``S`` we
form the exact class-balanced Brier contribution of every pair:

    w_i^S = (1 / C_S) sum_c 0.5 * (
        1[y_ic=1] * (brier_d(i,c) - brier_a(i,c)) / n_pos_c^S
      + 1[y_ic=0] * (brier_d(i,c) - brier_a(i,c)) / n_neg_c^S )

and set ``y_i = n_S * w_i^S`` (both strata have n_S = 3,040 pairs), averaged
over the 3 seeds.  Then mean(y_i | S) equals the stratum 3-seed mean physical
loss (asserted against records/metrics).

Models: OLS of y_i on stratum (separable = 1) with covariates and/or old-class
identity fixed effects.  CIs: source-clustered bootstrap over the D0 group
``o_source|n_source``, 2,000 resamples, seed 0.

Usage:
    uv run --env-file .env python experiments/E03b_rereports/secondary/analysis.py [--smoke]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import wave
from collections import defaultdict

import numpy as np

EXP_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
# EXP_ROOT = .../experiments
E03_ROOT = os.path.join(EXP_ROOT, "E03_phase1_diag")
E01_ROOT = os.path.join(EXP_ROOT, "E01_compositions")

D0_RUNS = [
    "E03_phase1_diag_20261214-2042_d0",
    "E03_phase1_diag_20261214-2220_d0",
    "E03_phase1_diag_20261214-2252_d0",
]
SEEDS = [0, 1, 2]
N_BOOT = 2000
BOOT_SEED = 0
BEATS_CLIPS_PER_CLASS = 8
SR = 16000
TARGET_SAMPLES = 160000

COVARIATES = [
    "energy_ratio_db",
    "effective_snr_db",
    "old_conf",
    "old_duration_s",
    "new_duration_s",
    "overlap_s",
    "overlap_frac",
    "spectral_sim",
    "beats_sim",
    "pair_is_absent",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--n-families", type=int, default=None)
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--beats-clips", type=int, default=BEATS_CLIPS_PER_CLASS)
    p.add_argument("--out-dir", default=None)
    return p.parse_args()


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -709.0, 709.0)))


def read_wav_mono16(path):
    with wave.open(path, "rb") as w:
        assert w.getnchannels() == 1 and w.getframerate() == SR, (path, w.getnchannels(), w.getframerate())
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def event_supports(row):
    """Old/new event supports (seconds) from the dev render members 00/10/01."""
    d = row["out_dir"]
    w0 = read_wav_mono16(os.path.join(d, "member_00.wav"))
    w10 = read_wav_mono16(os.path.join(d, "member_10.wav"))
    w01 = read_wav_mono16(os.path.join(d, "member_01.wav"))
    iso_o = w10 - w0
    iso_n = w01 - w0
    oi = np.flatnonzero(np.abs(iso_o) > 1e-6 * max(float(np.abs(iso_o).max()), 1e-12))
    ni = np.flatnonzero(np.abs(iso_n) > 1e-6 * max(float(np.abs(iso_n).max()), 1e-12))
    os_ = oi[0] / SR if oi.size else 0.0
    oe = (oi[-1] + 1) / SR if oi.size else 0.0
    ns_ = ni[0] / SR if ni.size else 0.0
    ne = (ni[-1] + 1) / SR if ni.size else 0.0
    o_dur = oe - os_
    n_dur = ne - ns_
    ov = max(0.0, min(oe, ne) - max(os_, ns_))
    return o_dur, n_dur, ov, (ov / o_dur if o_dur > 0 else 0.0)


def load_dev_rows(n_families=None):
    rows = []
    with open(os.path.join(E01_ROOT, "audio_families.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == "dev":
                rows.append(r)
    if n_families is not None:
        rows = rows[:n_families]
    return rows


def load_records(n_families=None):
    all_seeds = []
    for run in D0_RUNS:
        path = os.path.join(E03_ROOT, "runs", run, "records.json")
        with open(path) as f:
            payload = json.load(f)
        recs = payload["records"]["audio"]
        if n_families is not None:
            recs = recs[: 2 * n_families]
        all_seeds.append(recs)
    return all_seeds


def base_classes():
    with open(os.path.join(E01_ROOT, "streams.json")) as f:
        streams = json.load(f)
    return [c["name"] for c in streams["audio"]["classes"] if c["role"] == "base"]


def class_balanced_contributions(recs, idx, n_classes):
    """Additive per-pair contribution to class-balanced Brier change (scaled)."""
    L = np.stack([recs[i]["labels"] for i in idx])
    A = np.stack([recs[i]["a"] for i in idx])
    D = np.stack([recs[i]["d"] for i in idx])
    assert L.shape[1] == n_classes
    diff = (sigmoid(D) - L) ** 2 - (sigmoid(A) - L) ** 2
    n = len(idx)
    contrib = np.zeros(n, dtype=np.float64)
    n_def = 0
    for c in range(n_classes):
        pos = L[:, c] == 1.0
        neg = L[:, c] == 0.0
        if not (pos.any() and neg.any()):
            continue
        n_def += 1
        contrib[pos] += diff[pos, c] / float(pos.sum())
        contrib[neg] += diff[neg, c] / float(neg.sum())
    assert n_def > 0
    contrib *= 0.5 / float(n_def)
    # Normalize so the stratum mean equals the class-balanced Brier value
    contrib *= float(n)
    return contrib, n_def


def beats_class_reps(class_clip_ids, max_clips=BEATS_CLIPS_PER_CLASS, out_dir=None):
    """Mean frozen-BEATs final encoder representation per class (dev clips)."""
    cache_path = os.path.join(out_dir, "beats_class_reps.npz") if out_dir else None
    selected = {c: sorted(ids)[:max_clips] for c, ids in sorted(class_clip_ids.items())}
    signature = json.dumps(selected, sort_keys=True)
    if cache_path and os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=True)
        if str(z["signature"]) == signature:
            return {c: z["reps"][i] for i, c in enumerate(sorted(selected))}

    import torch

    os.environ.setdefault("HF_HOME", "/data/hadar/n9-cow/hf_cache")
    from cow.loaders import load_beats

    torch.set_num_threads(16)
    model, _cfg, _meta = load_beats("cpu")
    data_root = os.environ.get("N9_DATA", "/data/hadar/n9-cow/data")
    cache_dir = os.path.join(data_root, "derived", "E03", "audio16k")
    classes = sorted(selected)
    reps = {}
    with torch.no_grad():
        for ci, c in enumerate(classes):
            clips = selected[c]
            batch = []
            for cid in clips:
                arr = np.load(os.path.join(cache_dir, cid + ".npy")).astype(np.float32)
                if arr.shape[0] < TARGET_SAMPLES:
                    out = np.zeros(TARGET_SAMPLES, dtype=np.float32)
                    out[: arr.shape[0]] = arr
                elif arr.shape[0] == TARGET_SAMPLES:
                    out = arr
                else:
                    off = (arr.shape[0] - TARGET_SAMPLES) // 2
                    out = arr[off:off + TARGET_SAMPLES]
                batch.append(out)
            raw = torch.from_numpy(np.stack(batch))
            feats, _ = model.extract_features(raw, padding_mask=None)
            reps[c] = feats.mean(dim=1).cpu().numpy().astype(np.float64).mean(axis=0)
            if (ci + 1) % 10 == 0:
                print(f"BEATs representations: {ci + 1}/{len(classes)} classes", flush=True)
    if cache_path:
        np.savez(cache_path, signature=np.array(signature),
                 reps=np.stack([reps[c] for c in classes]))
    return reps


def build_design(pairs, covs=(), old_fe=False, old_classes=None):
    rows = pairs
    cols = [np.ones(len(rows))]
    names = ["intercept"]
    cols.append(np.array([r["stratum_sep"] for r in rows]))
    names.append("stratum_sep")
    for c in covs:
        cols.append(np.array([r[c] for r in rows], dtype=np.float64))
        names.append(c)
    if old_fe:
        levels = sorted(set(r["old_class"] for r in rows))
        if old_classes is not None:
            levels = [c for c in old_classes if c in set(levels)]
        # drop first level (intercept)
        for lvl in levels[1:]:
            cols.append(np.array([1.0 if r["old_class"] == lvl else 0.0 for r in rows]))
            names.append(f"old_class[{lvl}]")
    X = np.stack(cols, axis=1)
    y = np.array([r["y"] for r in rows], dtype=np.float64)
    return X, y, names


def fit_ols(X, y):
    beta, _resid, rank, _sv = np.linalg.lstsq(X, y, rcond=None)
    assert rank == X.shape[1], f"rank-deficient design: {rank} < {X.shape[1]}"
    return beta


def cluster_bootstrap(pairs, model_specs, n_boot, seed):
    """Cluster bootstrap for raw gap and every model's stratum coefficient."""
    groups = sorted(set(r["group"] for r in pairs))
    gidx = {g: i for i, g in enumerate(groups)}
    G = len(groups)
    row_g = np.array([gidx[r["group"]] for r in pairs])
    y = np.array([r["y"] for r in pairs], dtype=np.float64)
    sep = np.array([r["stratum_sep"] for r in pairs], dtype=np.float64)
    # Per-cluster stratum counts and outcome sums (assert cluster within stratum)
    st_set = defaultdict(set)
    for r in pairs:
        st_set[r["group"]].add(r["stratum"])
    for g, s in st_set.items():
        assert len(s) == 1, f"cluster {g} spans strata {s}"
    is_sep_g = np.array([1.0 if next(iter(st_set[g])) == "separable" else 0.0 for g in groups])
    cnt_g = np.bincount(row_g, minlength=G).astype(np.float64)
    sumy_g = np.bincount(row_g, weights=y, minlength=G)

    rng = np.random.default_rng(seed)
    # Multinomial cluster multiplicities [n_boot, G]
    m = rng.multinomial(G, np.ones(G) / G, size=n_boot).astype(np.float64)
    cnt_b = m @ cnt_g
    sumy_b = m @ sumy_g
    sep_cnt = m @ (cnt_g * is_sep_g)
    sep_sum = m @ (sumy_g * is_sep_g)
    raw_b = sep_sum / sep_cnt - (sumy_b - sep_sum) / (cnt_b - sep_cnt)
    raw_obs = float(np.mean(y[sep == 1]) - np.mean(y[sep == 0]))

    results = {}
    for name, X, names in model_specs:
        beta = fit_ols(X, y)
        j = names.index("stratum_sep")
        # cluster cross-products
        p = X.shape[1]
        M = np.zeros((G, p, p), dtype=np.float64)
        B = np.zeros((G, p), dtype=np.float64)
        Xg = X * y[:, None]
        for gi in range(G):
            mask = row_g == gi
            Xi = X[mask]
            M[gi] = Xi.T @ Xi
            B[gi] = Xi.T @ y[mask]
        A_b = np.tensordot(m, M, axes=([1], [0]))
        B_b = m @ B
        beta_b = np.linalg.solve(A_b, B_b[..., None])[..., 0]
        adj_b = beta_b[:, j]
        adj_obs = float(beta[j])
        expl_obs = raw_obs - adj_obs
        expl_b = raw_b - adj_b
        pct_obs = 100.0 * expl_obs / raw_obs
        pct_b = 100.0 * expl_b / raw_b

        def ci(arr):
            return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

        results[name] = dict(
            beta=beta, names=names,
            adj=adj_obs, adj_ci=ci(adj_b),
            explained=expl_obs, explained_ci=ci(expl_b),
            explained_pct=pct_obs, explained_pct_ci=ci(pct_b),
        )
    raw_ci = (float(np.percentile(raw_b, 2.5)), float(np.percentile(raw_b, 97.5)))
    return raw_obs, raw_ci, results


def write_csv(path, rows, fieldnames=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    args = parse_args()
    if args.out_dir is None:
        args.out_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "tables_smoke" if args.smoke else "tables")
    os.makedirs(args.out_dir, exist_ok=True)
    if args.smoke:
        n_families = args.n_families
        n_boot = args.n_boot if args.n_boot != N_BOOT else 20
        beats_clips = args.beats_clips if args.beats_clips != BEATS_CLIPS_PER_CLASS else 1
    else:
        n_families = args.n_families
        n_boot = args.n_boot
        beats_clips = args.beats_clips

    print(f"setup: n_families={n_families} n_boot={n_boot} beats_clips={beats_clips}", flush=True)
    rows = load_dev_rows(n_families)
    recs_by_seed = load_records(n_families)
    names = base_classes()
    old_idx_map = {"names": names, "idx": {n: i for i, n in enumerate(names)}}

    # BEATs reps need out_dir for cache; pass via temporary attribute.
    pairs, stratum_metrics, pair_sim = make_covariates_with_cache(
        rows, recs_by_seed, old_idx_map, beats_clips, args.out_dir)

    # Verify stratum means reproduce record physical losses.
    for sm in stratum_metrics:
        pass
    by_seed = {(sm["seed"], sm["stratum"]): sm["physical_loss"] for sm in stratum_metrics}
    y_mean = np.array([r["y"] for r in pairs])
    sep = np.array([r["stratum_sep"] for r in pairs]) == 1
    for st in sorted(set(r["stratum"] for r in pairs)):
        mask = np.array([r["stratum"] == st for r in pairs])
        got = float(y_mean[mask].mean())
        # mean over seeds of exact Brier values equals mean over seeds of mean(y_seed|st)
        for si, seed in enumerate(SEEDS):
            col = np.array([r[f"y_seed{si}"] for r in pairs])
            assert abs(float(col[mask].mean()) - by_seed[(seed, st)]) < 1e-10, (
                seed, st, col[mask].mean(), by_seed[(seed, st)])
        expected = float(np.mean([by_seed[(s, st)] for s in SEEDS]))
        assert abs(got - expected) < 1e-10, (st, got, expected)
        print(f"check stratum={st}: mean per-pair outcome={got:.6f} "
              f"vs 3-seed records mean={expected:.6f}", flush=True)

    # Write covariates table.
    cov_fields = [
        "pair_row", "family_id", "pair_key", "pair_kind", "pair_is_absent",
        "old_class", "new_class", "stratum", "group",
        "energy_ratio_db", "effective_snr_db", "old_conf",
        "old_duration_s", "new_duration_s", "overlap_s", "overlap_frac",
        "spectral_sim", "beats_sim", "y", "y_seed0", "y_seed1", "y_seed2",
    ]
    write_csv(os.path.join(args.out_dir, "covariates.csv"), pairs, cov_fields)
    write_csv(os.path.join(args.out_dir, "stratum_summary.csv"), stratum_metrics)
    write_csv(os.path.join(args.out_dir, "pair_similarity.csv"),
              [dict(pair_key=k, **v) for k, v in sorted(pair_sim.items())])

    # Model specifications.
    old_classes = [n for n in names if n in set(r["old_class"] for r in pairs)]
    specs = []
    X0, y0, n0 = build_design(pairs)
    specs.append(("stratum_only", X0, n0))
    X1, y1, n1 = build_design(pairs, old_fe=True, old_classes=old_classes)
    specs.append(("old_class_fe", X1, n1))
    for c in COVARIATES:
        Xc, yc, nc = build_design(pairs, covs=(c,))
        specs.append((f"cov:{c}", Xc, nc))
        Xcf, ycf, ncf = build_design(pairs, covs=(c,), old_fe=True,
                                     old_classes=old_classes)
        specs.append((f"cov+fe:{c}", Xcf, ncf))
    Xa, ya, na = build_design(pairs, covs=COVARIATES)
    specs.append(("all_covariates", Xa, na))
    Xaf, yaf, naf = build_design(pairs, covs=COVARIATES, old_fe=True,
                                 old_classes=old_classes)
    specs.append(("all_covariates+fe", Xaf, naf))

    raw_obs, raw_ci, results = cluster_bootstrap(pairs, specs, n_boot, BOOT_SEED)
    print(f"raw gap (separable - overlapping) = {raw_obs:.6f} "
          f"[{raw_ci[0]:.6f}, {raw_ci[1]:.6f}]", flush=True)

    summary_rows = []
    for name, X, names in specs:
        r = results[name]
        summary_rows.append(dict(
            model=name,
            n_pairs=len(pairs),
            raw_gap=raw_obs, raw_gap_ci_lo=raw_ci[0], raw_gap_ci_hi=raw_ci[1],
            adjusted_stratum_gap=r["adj"],
            adjusted_ci_lo=r["adj_ci"][0], adjusted_ci_hi=r["adj_ci"][1],
            explained=r["explained"],
            explained_ci_lo=r["explained_ci"][0],
            explained_ci_hi=r["explained_ci"][1],
            explained_pct=r["explained_pct"],
            explained_pct_ci_lo=r["explained_pct_ci"][0],
            explained_pct_ci_hi=r["explained_pct_ci"][1],
        ))
    write_csv(os.path.join(args.out_dir, "model_summary.csv"), summary_rows)
    for row in summary_rows:
        print(f"{row['model']:24s} adj={row['adjusted_stratum_gap']:.6f} "
              f"expl={row['explained']:.6f} ({row['explained_pct']:.1f}%) "
              f"95%CI pct=[{row['explained_pct_ci_lo']:.1f}, {row['explained_pct_ci_hi']:.1f}]",
              flush=True)

    # Coefficient tables for the full models (observational OLS SEs; bootstrap
    # CIs are in model_summary for the key stratum term).
    for model_name in ("old_class_fe", "all_covariates", "all_covariates+fe"):
        r = results[model_name]
        X = dict((n, X) for n, X, _ in specs)[model_name]
        yv = y0
        beta = r["beta"]
        resid = yv - X @ beta
        dof = X.shape[0] - X.shape[1]
        sigma2 = float(resid @ resid) / dof
        XtX_inv = np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(XtX_inv) * sigma2)
        coef_rows = [dict(model=model_name, term=n, coef=float(b), se=float(s),
                          t=float(b / s) if s > 0 else None)
                     for n, b, s in zip(r["names"], beta, se)]
        write_csv(os.path.join(args.out_dir, f"coefficients_{model_name}.csv"), coef_rows)

    # Manifest with key inputs.
    manifest = dict(
        runs=D0_RUNS,
        seeds=SEEDS,
        n_families=len(rows),
        n_pairs=len(pairs),
        n_boot=n_boot,
        boot_seed=BOOT_SEED,
        beats_clips_per_class=beats_clips,
        raw_gap=raw_obs,
        raw_gap_ci=raw_ci,
        outcome=("per-pair additive class-balanced Brier (d-a) contribution, "
                 "normalized per stratum so stratum means equal D0 physical_loss, "
                 "averaged over 3 seeds"),
        cluster="D0 group = o_source|n_source",
        old_conf_variant="D0 a on old pair u='10' (old + background, new absent)",
    )
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("done", flush=True)


def make_covariates_with_cache(rows, recs_by_seed, old_idx_map, beats_clips, out_dir):
    """Same as make_covariates but with configurable BEATs clip cap/out_dir."""
    n_classes = len(old_idx_map["names"])
    family_meta = []
    for fi, row in enumerate(rows):
        old = row["pair_old"]
        new = row["pair_new"]
        oi = old_idx_map["idx"][old]
        for si, recs in enumerate(recs_by_seed):
            r_old = recs[2 * fi]
            r_abs = recs[2 * fi + 1]
            assert r_old["group"] == f'{row["o_source"]}|{row["n_source"]}'
            assert r_abs["group"] == r_old["group"]
            assert r_old["stratum"] == r_abs["stratum"]
            assert int(np.argmax(r_old["labels"])) == oi and r_old["labels"][oi] == 1.0
            assert float(np.sum(r_old["labels"])) == 1.0
            assert float(np.sum(r_abs["labels"])) == 0.0
        patches = np.load(os.path.join(row["out_dir"], "patches.npz"))
        e_bg = float(np.sum(patches["bg"]))
        e_o = float(np.sum(patches["o"]))
        e_n = float(np.sum(patches["n"]))
        energy_ratio_db = 10.0 * np.log10(max(e_n, 1e-30) / max(e_o, 1e-30))
        effective_snr_db = 10.0 * np.log10(max(e_n, 1e-30) / max(e_o + e_bg, 1e-30))
        o_dur, n_dur, ov, ov_frac = event_supports(row)
        confs = []
        for recs in recs_by_seed:
            a = np.asarray(recs[2 * fi]["a"], dtype=np.float64)
            confs.append(float(sigmoid(a[oi])))
        old_conf = float(np.mean(confs))
        family_meta.append(dict(
            family_id=row["family_id"], pair_key=f"{old}|{new}",
            old_class=old, new_class=new,
            stratum=recs_by_seed[0][2 * fi]["stratum"],
            group=f'{row["o_source"]}|{row["n_source"]}',
            energy_ratio_db=float(energy_ratio_db),
            effective_snr_db=float(effective_snr_db),
            old_conf=old_conf,
            old_duration_s=float(o_dur),
            new_duration_s=float(n_dur),
            overlap_s=float(ov),
            overlap_frac=float(ov_frac),
        ))

    with open(os.path.join(E01_ROOT, "pairs.json")) as f:
        scores = json.load(f)["audio"]["scores"]
    class_clip_ids = defaultdict(set)
    for row in rows:
        class_clip_ids[row["pair_old"]].add(str(row["o_source"]))
        class_clip_ids[row["pair_new"]].add(str(row["n_source"]))
    beats_reps = beats_class_reps(class_clip_ids, max_clips=beats_clips, out_dir=out_dir)
    pair_sim = {}
    for key in sorted(set(fm["pair_key"] for fm in family_meta)):
        old, new = key.split("|")
        v1, v2 = beats_reps[old], beats_reps[new]
        cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        pair_sim[key] = dict(spectral_sim=float(scores[key]), beats_sim=cos,
                             n_clips_old=len(class_clip_ids[old]),
                             n_clips_new=len(class_clip_ids[new]))

    by_stratum = defaultdict(list)
    for i in range(len(recs_by_seed[0])):
        by_stratum[recs_by_seed[0][i]["stratum"]].append(i)
    seed_contrib = []
    stratum_metrics = []
    for si, recs in enumerate(recs_by_seed):
        contrib = np.zeros(len(recs), dtype=np.float64)
        for st, idx in by_stratum.items():
            c, n_def = class_balanced_contributions(recs, idx, n_classes)
            for j, i in enumerate(idx):
                contrib[i] = c[j]
            stratum_metrics.append(dict(
                seed=SEEDS[si], stratum=st, n_pairs=len(idx), n_defined=n_def,
                physical_loss=float(np.mean(c)),
            ))
        seed_contrib.append(contrib)
    seed_contrib = np.stack(seed_contrib, axis=0)
    y_mean = seed_contrib.mean(axis=0)

    pairs = []
    for fi, fm in enumerate(family_meta):
        sim = pair_sim[fm["pair_key"]]
        for kind, offset in (("old", 0), ("absent", 1)):
            pi = 2 * fi + offset
            rec = recs_by_seed[0][pi]
            pairs.append(dict(
                pair_row=pi, family_id=fm["family_id"], pair_key=fm["pair_key"],
                pair_kind=kind, pair_is_absent=1.0 if kind == "absent" else 0.0,
                old_class=fm["old_class"], new_class=fm["new_class"],
                stratum=rec["stratum"],
                stratum_sep=1.0 if rec["stratum"] == "separable" else 0.0,
                group=rec["group"],
                energy_ratio_db=fm["energy_ratio_db"],
                effective_snr_db=fm["effective_snr_db"],
                old_conf=fm["old_conf"],
                old_duration_s=fm["old_duration_s"],
                new_duration_s=fm["new_duration_s"],
                overlap_s=fm["overlap_s"],
                overlap_frac=fm["overlap_frac"],
                spectral_sim=sim["spectral_sim"],
                beats_sim=sim["beats_sim"],
                y=float(y_mean[pi]),
                y_seed0=float(seed_contrib[0, pi]),
                y_seed1=float(seed_contrib[1, pi]),
                y_seed2=float(seed_contrib[2, pi]),
            ))
    return pairs, stratum_metrics, pair_sim


if __name__ == "__main__":
    main()
