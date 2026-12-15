"""Old vs. fast ``aggregate_seeds``: identical metrics and bootstrap CIs."""

import numpy as np

from cow.diag import d0 as D0
from cow.diag import d1 as D1


def _old_d0_aggregate_seeds(per_seed, n_boot=2000, boot_seed=0):
    n_seeds = len(per_seed)
    ref = per_seed[0]
    by_group = [{g: [i for i, r in enumerate(recs) if r["group"] == g]
                 for g in dict.fromkeys(r["group"] for r in recs)}
                for recs in per_seed]
    strata = {}
    for i, r in enumerate(ref):
        strata.setdefault(r["stratum"], []).append(i)
    all_idx = list(range(len(ref)))

    def mean_over_seeds(idx_by_seed, mask):
        vals = [D0._metrics(per_seed[s], idx_by_seed[s], mask)
                for s in range(n_seeds)]
        return {k: float(np.nanmean([v[k] for v in vals]))
                for k in D0.LOSS_KEYS}, vals[0]["n_defined"]

    def boot(idx_lists, mask, groups):
        if n_boot <= 0 or not groups:
            return {k: None for k in D0.LOSS_KEYS}
        rng = np.random.default_rng(boot_seed)
        vals = {k: [] for k in D0.LOSS_KEYS}
        idx_sets = [set(idx) for idx in idx_lists]
        for _ in range(n_boot):
            pick = rng.choice(len(groups), size=len(groups), replace=True)
            idx_by_seed = [[i for j in pick for i in by_group[s][groups[j]]
                            if i in idx_sets[s]]
                           for s in range(n_seeds)]
            m, _ = mean_over_seeds(idx_by_seed, mask)
            for k in D0.LOSS_KEYS:
                vals[k].append(m[k])
        out = {}
        for k, v in vals.items():
            arr = np.asarray(v, dtype=np.float64)
            ok = np.isfinite(arr)
            out[k] = ([float(np.percentile(arr[ok], 2.5)),
                       float(np.percentile(arr[ok], 97.5))]
                      if ok.sum() >= 2 else None)
        return out

    out = {"n_seeds": n_seeds, "n_pairs": len(ref),
           "seeds": list(range(n_seeds)), "per_mask": {}}
    for mask in D0.MASK_TYPES:
        overall, n_def = mean_over_seeds([all_idx] * n_seeds, mask)
        all_groups = list(by_group[0])
        block = {"overall": overall,
                 "overall_ci95": boot([all_idx] * n_seeds, mask, all_groups),
                 "n_defined": n_def, "strata": {}}
        for name, idx in strata.items():
            m, nd = mean_over_seeds([idx] * n_seeds, mask)
            stratum_groups = [g for g in all_groups
                              if any(ref[i]["group"] == g for i in idx)]
            block["strata"][name] = {"n_pairs": len(idx), "metrics": m,
                                     "ci95": boot([idx] * n_seeds, mask,
                                                  stratum_groups),
                                     "n_defined": nd}
        out["per_mask"][mask] = block
    return out


def _old_d1_aggregate_seeds(per_seed, n_boot=2000, boot_seed=0):
    n_seeds = len(per_seed)
    ref = per_seed[0]

    def mean_over_seeds(idx_by_seed):
        vals = []
        for s in range(n_seeds):
            sub = [per_seed[s][i] for i in idx_by_seed[s]]
            vals.append({k: float(np.nanmean([r[k] for r in sub]))
                         for k in D1.D1_KEYS})
        return {k: float(np.nanmean([v[k] for v in vals]))
                for k in D1.D1_KEYS}

    groups = list(dict.fromkeys(r["group"] for r in ref))
    by_group = [{g: [i for i, r in enumerate(recs)
                     if r["group"] == g] for g in groups}
                for recs in per_seed]
    rng = np.random.default_rng(boot_seed)
    vals = {k: [] for k in D1.D1_KEYS}
    for _ in range(n_boot):
        pick = rng.choice(len(groups), size=len(groups), replace=True)
        idx_by_seed = [[i for j in pick for i in by_group[s][groups[j]]]
                       for s in range(n_seeds)]
        m = mean_over_seeds(idx_by_seed)
        for k in D1.D1_KEYS:
            vals[k].append(m[k])
    ci = {}
    for k, v in vals.items():
        arr = np.asarray(v, dtype=np.float64)
        ok = np.isfinite(arr)
        ci[k] = ([float(np.percentile(arr[ok], 2.5)),
                  float(np.percentile(arr[ok], 97.5))]
                 if ok.sum() >= 2 else [None, None])
    all_idx = list(range(len(ref)))
    return {"n_seeds": n_seeds, "n_inputs": len(ref),
            "metrics": mean_over_seeds([all_idx] * n_seeds), "ci95": ci,
            "ii_exact_zero": all(
                bool((not np.isfinite(r["ii_mean"])) or r["ii_mean"] == 0.0) and
                (not np.isfinite(r["ii_max"]) or r["ii_max"] == 0.0)
                for recs in per_seed for r in recs)}


def _make_d0_per_seed(which, n_seeds=3):
    rng = np.random.default_rng(7)
    n_cls = 30 if which == "audio" else 40
    strata = (["overlapping", "separable"] if which == "audio" else
              [f"{a}|{o}" for a in ("overlapping", "separable")
               for o in ("occ0", "occ1-30", "occ30-60")])
    meta = []
    for s_idx in range(4 if which == "audio" else 12):
        stratum = strata[s_idx % len(strata)]
        for _ in range(rng.integers(1, 4)):
            meta.append((f"{which}-g{s_idx}", stratum))
    labels = (rng.random((len(meta), n_cls)) > 0.5).astype(np.float64)
    # Rare class with a single positive -> undefined in some resamples.
    labels[:, 0] = 0.0
    labels[0, 0] = 1.0
    per_seed = []
    for s in range(n_seeds):
        srng = np.random.default_rng(100 + s)
        recs = []
        for i, (group, stratum) in enumerate(meta):
            z = srng.normal(size=n_cls)
            recs.append({
                "labels": labels[i],
                "a": z,
                "d": z + srng.normal(scale=0.1, size=n_cls),
                "b": {m: z + srng.normal(scale=0.1, size=n_cls)
                      for m in D0.MASK_TYPES},
                "c": {m: z + srng.normal(scale=0.1, size=n_cls)
                      for m in D0.MASK_TYPES},
                "stratum": stratum, "group": group,
            })
        per_seed.append(recs)
    return per_seed


def _assert_same(a, b):
    if isinstance(a, dict):
        assert set(a) == set(b)
        for k in a:
            _assert_same(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _assert_same(x, y)
    elif a is None or b is None:
        assert a is None and b is None
    elif isinstance(a, (bool, str)):
        assert a == b
    elif isinstance(a, (int, float, np.number)):
        a, b = float(a), float(b)
        if np.isnan(a) or np.isnan(b):
            assert np.isnan(a) and np.isnan(b)
        else:
            np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-10)
    else:
        assert a == b


def test_stratum_ci_resamples_only_stratum_groups():
    for which in ("audio", "vision"):
        per_seed = _make_d0_per_seed(which)
        new = D0.aggregate_seeds(per_seed, n_boot=50, boot_seed=0)
        old = _old_d0_aggregate_seeds(per_seed, n_boot=50, boot_seed=0)
        for mask in D0.MASK_TYPES:
            b_new = new["per_mask"][mask]
            b_old = old["per_mask"][mask]
            # Overall CI is unchanged by the stratum fix.
            _assert_same(b_new["overall_ci95"], b_old["overall_ci95"])
            # Strata have distinct group sets (and sizes): their CIs differ
            # both from each other and from the overall CI.
            names = list(b_new["strata"])
            cis = [b_new["strata"][n]["ci95"]["physical_loss"] for n in names]
            assert len({tuple(ci) for ci in cis}) > 1
            for n in names:
                assert b_new["strata"][n]["ci95"] != b_new["overall_ci95"]
                assert b_new["strata"][n]["metrics"] == \
                    b_old["strata"][n]["metrics"]


def test_aggregate_seeds_fast_matches_reference():
    for which in ("audio", "vision"):
        per_seed = _make_d0_per_seed(which)
        new = D0.aggregate_seeds(per_seed, n_boot=50, boot_seed=0)
        old = _old_d0_aggregate_seeds(per_seed, n_boot=50, boot_seed=0)
        _assert_same(new, old)

    rng = np.random.default_rng(11)
    per_seed = []
    for s in range(3):
        recs = []
        for i in range(24):
            rec = {"group": f"g{i // 2}",
                   "i_mean": float(rng.normal()), "i_max": float(rng.random()),
                   "ii_mean": 0.0, "ii_max": 0.0}
            if i % 5 == 0:
                rec["ii_mean"] = float("nan")
                rec["ii_max"] = float("nan")
            recs.append(rec)
        per_seed.append(recs)
    new = D1.aggregate_seeds(per_seed, n_boot=50, boot_seed=0)
    old = _old_d1_aggregate_seeds(per_seed, n_boot=50, boot_seed=0)
    _assert_same(new, old)
