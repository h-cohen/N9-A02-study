"""D1: attention leakage (spec §5.3 / E03 Method).

A random phase-2 LoRA (rank 16, all blocks) is applied to O-fit-claimed patches
of ``y``, scaled so the mean relative block-output change on those patches is
10% (calibrated once on 64 dev inputs, then fixed).  Compare old (phase-1) logit
change under:

- (i) full attention: old queries read the adapted states (LSL-like) -> leak;
  computed for **all** D0 dev inputs by a batched adapted forward;
- (ii) the CoW read rule (E02 versioned pass, patches claimed by phase 2) -> 0,
  computed on a fixed random subset of ``N_II`` inputs per stream per draw.

Metric: mean |Delta logit| and max |Delta logit| over base classes.  Pass
condition (sanity): (ii) is exactly 0 (bitwise) on every evaluated input.
"""

from __future__ import annotations

import numpy as np
import torch

from cow.versioned import versioned_forward
from cow.train.metrics import class_balanced_brier_n, macro_map, sigmoid
from cow.diag.common import (
    full_attention_adapted_batch,
    full_attention_states,
    make_p2_params,
    make_version_map,
    phase1_cow_params,
    scale_delta2,
)

N_DRAWS = 5
CALIB_INPUTS = 64
TARGET_REL = 0.10
N_II = 500          # D1 (ii) subset size per stream per draw (review R1 item b)


def _zero_delta(p1):
    return {k: (torch.zeros_like(v[0][0]), torch.zeros_like(v[0][1]))
            for k, v in p1.loras.items()}


def claimed_inputs(bb, ofit, pairs, device, batch=32):
    """Front-end outputs and O-fit claim sets for D1 inputs.

    Returns ``(h0 [N, n, d] float32 on CPU, claim [N, n] bool on CPU,
    claim_np list)``.  Keeping ``h0`` on the host bounds GPU memory: callers
    move ``--chunk`` slices to the device.
    """
    h0s, claims = [], []
    with torch.no_grad():
        for s in range(0, len(pairs), batch):
            chunk = pairs[s:s + batch]
            raw = torch.stack([p["y_raw"] for p in chunk]).to(device)
            h0s.append(bb.front_end(raw)[0].float().cpu())
    h0 = torch.cat(h0s, dim=0)
    for i, p in enumerate(pairs):
        if ofit is None:
            claims.append(np.zeros(p["n"], bool))
        else:
            claims.append(np.asarray(ofit.claim_mask(h0[i].numpy()), bool))
    return h0, torch.as_tensor(np.stack(claims)), claims


def _rel_change(base_layers, adapt_layers, claim):
    """Mean relative per-block output change on the claimed patches."""
    claim = torch.as_tensor(claim).bool()
    idx = claim.nonzero(as_tuple=True)[0]
    if idx.numel() == 0:
        return None
    rels = []
    for xb, xa in zip(base_layers, adapt_layers):
        denom = xb[idx].norm(dim=-1).mean()
        if float(denom) <= 1e-12:
            continue
        numer = (xa[idx] - xb[idx]).norm(dim=-1).mean()
        rels.append(float(numer / denom))
    return float(np.mean(rels)) if rels else None


def calibrate_scale_delta(bb, p1, h0, claims, delta2, device,
                          calibrate_inputs=CALIB_INPUTS, iters=3):
    """Fixed scalar on ``delta2``'s B factor for the 10% target (shared by
    the random D1 LoRA and the trained-adapter perturbation source)."""
    p2_zero, _ = make_p2_params(p1, delta2=_zero_delta(p1), seed=0, device=device)
    use = range(min(calibrate_inputs, h0.shape[0]))
    base = {}
    with torch.no_grad():
        for i in use:
            base[i] = full_attention_states(bb, p2_zero, claims[i],
                                            h0[i:i + 1].to(device),
                                            return_layers=True)
    delta2 = {k: (A.to(device), B.to(device)) for k, (A, B) in delta2.items()}

    scale = 1.0
    for _ in range(iters):
        p2d, _ = make_p2_params(p1, delta2=scale_delta2(delta2, scale),
                                seed=0, device=device)
        rels = []
        with torch.no_grad():
            for i in use:
                xa = full_attention_states(bb, p2d, claims[i],
                                           h0[i:i + 1].to(device),
                                           return_layers=True)
                r = _rel_change(base[i], xa, claims[i])
                if r is not None:
                    rels.append(r)
        if not rels or float(np.mean(rels)) <= 1e-12:
            return max(scale, 1.0)
        scale *= TARGET_REL / float(np.mean(rels))
    return scale


def calibrate_scale(bb, p1, h0, claims, device, calibrate_inputs=CALIB_INPUTS,
                    iters=3):
    """Fixed scalar on the phase-2 LoRA B factor making the mean relative
    block-output change on claimed patches 10% (calibrated on the first
    ``calibrate_inputs`` dev inputs, then fixed for every input and draw).

    ``scale_delta2`` scales only B, so the delta is linear in the scale; the
    fixed-point iteration therefore converges in one step and the remaining
    iterations verify it.
    """
    _, delta2 = make_p2_params(p1, seed=0, device=device)
    return calibrate_scale_delta(bb, p1, h0, claims, delta2, device,
                                 calibrate_inputs=calibrate_inputs, iters=iters)


def d1_ii_indices(n_inputs: int, n_ii: int = N_II, ii_seed: int = 0):
    """Fixed D1 (ii) input indices, shared by E03 D1 and the D1 re-report."""
    if not n_inputs:
        return []
    rng = np.random.default_rng(ii_seed)
    picked = rng.choice(n_inputs, size=min(n_ii, n_inputs), replace=False)
    return sorted(int(i) for i in picked)


def run_d1(bb, modelA, ofit, pairs, device="cpu", n_draws=N_DRAWS,
           calibrate=True, n_ii=N_II, ii_seed=0, batch=32,
           calib_inputs=CALIB_INPUTS, chunk=256):
    """Compute D1 (i)/(ii) old-logit changes over ``pairs`` (y members).

    ``pairs``: list of dicts with keys ``y_raw`` (single-input tensor), ``n``,
    and optionally ``group`` (family id, for the cross-seed bootstrap).
    (i) runs on every input; (ii) on ``min(n_ii, N)`` inputs chosen once
    (``ii_seed``).  Returns a report dict; ``per_input`` holds one record per
    input (i-metrics over all inputs, ii-metrics on the subset, NaN elsewhere).
    """
    p1 = phase1_cow_params(modelA)
    h0, claim, claims = claimed_inputs(bb, ofit, pairs, device, batch=batch)
    scale = (calibrate_scale(bb, p1, h0, claims, device,
                             calibrate_inputs=calib_inputs)
             if calibrate else 1.0)

    p2_zero, _ = make_p2_params(p1, delta2=_zero_delta(p1), seed=0, device=device)
    N = len(pairs)
    ii_idx = d1_ii_indices(N, n_ii=n_ii, ii_seed=ii_seed)
    ii_set = set(ii_idx)

    i_sum = np.zeros(N)
    i_max = np.zeros(N)
    ii_sum = np.zeros(N)
    ii_max = np.zeros(N)
    ii_exact = True
    per_draw_ii = []

    def _forward_chunked(params):
        """(i) logits for every input, in ``chunk`` slices (bounded memory)."""
        out = []
        with torch.no_grad():
            for s in range(0, N, max(1, chunk)):
                out.append(full_attention_adapted_batch(
                    bb, params, h0[s:s + chunk].to(device),
                    claim[s:s + chunk].to(device)).cpu())
        return torch.cat(out, dim=0)

    with torch.no_grad():
        base_full = _forward_chunked(p2_zero)
        for s in range(n_draws):
            _, delta2 = make_p2_params(p1, seed=s, device=device)
            p2d, _ = make_p2_params(p1, delta2=scale_delta2(delta2, scale),
                                    seed=0, device=device)
            # (i) all inputs, chunked.
            adapted = _forward_chunked(p2d)
            d_i = (adapted - base_full).abs()
            i_sum += d_i.mean(dim=1).numpy()
            i_max = np.maximum(i_max, d_i.max(dim=1).values.numpy())

            # (ii) fixed subset, versioned pass (per input).
            d_ii_vals = []
            for i in ii_idx:
                V_claimed = make_version_map(h0.shape[1], ~claims[i], device=device)
                hi = h0[i:i + 1].to(device)
                z0 = versioned_forward(bb, p2_zero, None, V_claimed,
                                       head_mode="register", h0=hi)[0]
                z1 = versioned_forward(bb, p2d, None, V_claimed,
                                       head_mode="register", h0=hi)[0]
                d = (z1 - z0).abs().cpu().numpy()[0]
                d_ii_vals.append(d)
                ii_exact = ii_exact and bool((d == 0.0).all())
            d_ii = np.stack(d_ii_vals) if d_ii_vals else np.zeros((0, 1))
            per_draw_ii.append({"draw": s, "mean": float(d_ii.mean()),
                                "max": float(d_ii.max()) if d_ii.size else 0.0})
            for j, i in enumerate(ii_idx):
                ii_sum[i] += float(d_ii[j].mean())
                ii_max[i] = max(ii_max[i], float(d_ii[j].max()))

    i_mean = i_sum / max(1, n_draws)
    ii_mean = np.full(N, np.nan)
    ii_max_out = np.full(N, np.nan)
    for i in ii_set:
        ii_mean[i] = ii_sum[i] / max(1, n_draws)
        ii_max_out[i] = ii_max[i]
    per_input = []
    for i, p in enumerate(pairs):
        rec = {"group": p.get("group", i),
               "i_mean": float(i_mean[i]), "i_max": float(i_max[i]),
               "ii_mean": float(ii_mean[i]) if i in ii_set else float("nan"),
               "ii_max": float(ii_max_out[i]) if i in ii_set else float("nan")}
        per_input.append(rec)

    ii_finite = np.isfinite(ii_mean)
    return {
        "n_inputs": N,
        "n_ii_inputs": len(ii_idx),
        "i_mean": float(i_mean.mean()) if N else 0.0,
        "i_max": float(i_max.max()) if N else 0.0,
        "ii_mean": float(np.nanmean(ii_mean)) if ii_finite.any() else float("nan"),
        "ii_max": float(np.nanmax(ii_max_out)) if ii_finite.any() else float("nan"),
        "ii_exact_zero": bool(ii_exact),
        "scale": float(scale),
        "n_draws": n_draws,
        "chunk": int(chunk),
        "per_draw_ii": per_draw_ii,
        "per_input": per_input,
    }


D1R_VARIANTS = ("intact", "restricted_before", "restricted_after", "fork_only")
D1R_SOURCES = ("random", "trained")
D1R_FORK_ONLY_NOTE = (
    "Base (unclaimed) patch states are recomputed under the fork-only read "
    "map, so fork_only - intact is a 'fork-only read-map' effect, not a clean "
    "leak measure.")


def _rel_change_batch(base_layers, adapt_layers, claims):
    """Per-input mean relative block-output change on the claimed patches."""
    out = np.full(len(claims), np.nan, dtype=np.float64)
    for i, claim in enumerate(claims):
        idx = np.asarray(claim, dtype=bool).nonzero()[0]
        if idx.size == 0:
            continue
        rels = []
        for xb, xa in zip(base_layers, adapt_layers):
            denom = xb[i, idx].norm(dim=-1).mean()
            if float(denom) <= 1e-12:
                continue
            numer = (xa[i, idx] - xb[i, idx]).norm(dim=-1).mean()
            rels.append(float(numer / denom))
        if rels:
            out[i] = float(np.mean(rels))
    return out


def _variant_metrics(logits, labels):
    brier, n_def = class_balanced_brier_n(logits, labels)
    return {"brier": float(brier), "brier_n_defined": int(n_def),
            "ap": float(macro_map(logits, labels))}


def _abs_logit_scales(logits):
    a = np.abs(np.asarray(logits, dtype=np.float64))
    return {"per_class_abs_logit_mean": a.mean(axis=0).tolist(),
            "per_class_abs_logit_std": a.std(axis=0).tolist()}


def _metrics_with_scales(logits, labels):
    return {**_variant_metrics(logits, labels), **_abs_logit_scales(logits)}


def _mean_metrics(metrics_list):
    out = {}
    for k in metrics_list[0]:
        vals = np.asarray([m[k] for m in metrics_list], dtype=np.float64)
        out[k] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
    return out


def run_d1r(bb, modelA, ofit, pairs, device="cpu", n_draws=N_DRAWS,
            calibrate=True, n_ii=N_II, ii_seed=0, batch=32,
            calib_inputs=CALIB_INPUTS, chunk=16, calib_pairs=None,
            n_dev_inputs=None):
    """D1 re-report (spec v2.4 §R1.3) on identical examples, one baseline.

    Pairs must carry ``labels`` (base label vector ``[C]``), ``y_raw``, ``n``
    and optionally ``group``, ``pair_id``, ``stratum``.  Four logit variants on
    the same inputs:

    - ``intact``: phase-1 model, no perturbation, no restriction (common
      baseline);
    - ``restricted_before``: P=2 read map with claimed patches version-2-only
      and visible patches version-1-only, zero LoRA delta;
    - ``restricted_after``: same map with the calibrated perturbation on the
      claimed patches (old queries read only version-1 states);
    - ``fork_only``: old (version-1) queries read only claimed/ forked
      version-2 patch states plus their own register, no base patch reads.

    Perturbation sources: ``random`` (E03 D1 random phase-2 LoRA, 5 draws,
    seeds 0..4, E03 calibration on seed 0's delta) and ``trained`` (the
    checkpoint's trained phase-1 adapters used as the phase-2 delta, calibrated
    to the same 10% relative block-output-change target).  Statements
    "fixed-map invariance" (restricted_before == restricted_after bitwise,
    asserted) and "equality to the intact model" (intact vs restricted_before,
    reported not assumed equal) are kept separate.  ``fork_only`` recomputes
    base states under the fork-only read map (see
    :func:`cow.diag.common.attention_mask_for_mode`), so ``fork_only - intact``
    is a "fork-only read-map" effect, not a clean leak measure (recorded in
    ``fork_only_note``).
    """
    assert pairs, "run_d1r needs at least one pair"
    assert all("labels" in p for p in pairs), "run_d1r pairs need base labels"
    p1 = phase1_cow_params(modelA)
    h0, claim_t, claims = claimed_inputs(bb, ofit, pairs, device, batch=batch)
    n = int(h0.shape[1])
    labels = np.stack([np.asarray(p["labels"], dtype=np.float64) for p in pairs])
    N, C = labels.shape
    claims_arr = np.stack([np.asarray(c, dtype=bool) for c in claims])
    assert claims_arr.shape == (N, n), (claims_arr.shape, (N, n))
    if calib_pairs is not None:
        calib_h0, _, calib_claims = claimed_inputs(
            bb, ofit, calib_pairs, device, batch=batch)
    else:
        calib_h0, calib_claims = h0, claims

    scale_rand = (calibrate_scale(bb, p1, calib_h0, calib_claims, device,
                                  calibrate_inputs=calib_inputs)
                  if calibrate else 1.0)
    trained_delta = {k: (v[0][0].detach().clone(), v[0][1].detach().clone())
                     for k, v in p1.loras.items()}
    scale_trained = (calibrate_scale_delta(
        bb, p1, calib_h0, calib_claims, trained_delta,
        device, calibrate_inputs=calib_inputs)
        if calibrate else 1.0)

    p2_zero, _ = make_p2_params(p1, delta2=_zero_delta(p1), seed=0, device=device)
    source_p2 = {"random": [], "trained": []}
    for s in range(n_draws):
        _, delta_s = make_p2_params(p1, seed=s, device=device)
        p2d, _ = make_p2_params(p1, delta2=scale_delta2(delta_s, scale_rand),
                                seed=0, device=device)
        source_p2["random"].append(p2d)
    p2_tr, _ = make_p2_params(
        p1, delta2=scale_delta2(trained_delta, scale_trained), seed=0, device=device)
    source_p2["trained"].append(p2_tr)
    source_scales = {"random": float(scale_rand), "trained": float(scale_trained)}

    ii_idx = d1_ii_indices(N, n_ii=n_ii, ii_seed=ii_seed)
    ii_set = set(ii_idx)

    # Per-variant logits over all inputs (chunks concatenated at the end).
    chunks = {"intact": [], "restricted_before": []}
    per_src = {src: {"ra": [[] for _ in source_p2[src]],
                     "fork": [[] for _ in source_p2[src]],
                     "ra_bitwise": [np.zeros(N, dtype=bool)
                                    for _ in source_p2[src]],
                     "norm": [np.empty(N, dtype=np.float64) for _ in source_p2[src]]}
               for src in D1R_SOURCES}
    invariant_exact = True
    invariant_max = 0.0
    n_inv_checks = 0
    eq_intact_bitwise = np.zeros(N, dtype=bool)
    eq_intact_max = np.zeros(N, dtype=np.float64)
    eq_intact_mean = np.zeros(N, dtype=np.float64)

    with torch.no_grad():
        for s in range(0, N, max(1, chunk)):
            e = min(N, s + max(1, chunk))
            h0c = h0[s:e].to(device)
            claimc = claim_t[s:e].to(device)
            claims_c = claims[s:e]
            z_intact, base_layers = full_attention_adapted_batch(
                bb, p2_zero, h0c, claimc, mode="dense", return_layers=True)
            z_rb = full_attention_adapted_batch(
                bb, p2_zero, h0c, claimc, mode="restricted")
            z_intact = z_intact.cpu()
            z_rb = z_rb.cpu()
            chunks["intact"].append(z_intact.numpy())
            chunks["restricted_before"].append(z_rb.numpy())
            diff = (z_intact - z_rb).abs()
            eq_intact_bitwise[s:e] = [bool(torch.equal(z_intact[i], z_rb[i]))
                                      for i in range(e - s)]
            eq_intact_max[s:e] = diff.max(dim=1).values.numpy()
            eq_intact_mean[s:e] = diff.mean(dim=1).numpy()

            for src in D1R_SOURCES:
                for d, p2d in enumerate(source_p2[src]):
                    _, adapt_layers = full_attention_adapted_batch(
                        bb, p2d, h0c, claimc, mode="dense", return_layers=True)
                    per_src[src]["norm"][d][s:e] = _rel_change_batch(
                        base_layers, adapt_layers, claims_c)
                    z_ra = full_attention_adapted_batch(
                        bb, p2d, h0c, claimc, mode="restricted").cpu()
                    z_fork = full_attention_adapted_batch(
                        bb, p2d, h0c, claimc, mode="fork_only").cpu()
                    n_inv_checks += e - s
                    ra_eq = np.array(
                        [bool(torch.equal(z_ra[i], z_rb[i]))
                         for i in range(e - s)], dtype=bool)
                    per_src[src]["ra_bitwise"][d][s:e] = ra_eq
                    ok = bool(ra_eq.all())
                    invariant_exact = invariant_exact and ok
                    dmax = float((z_ra - z_rb).abs().max()) if e > s else 0.0
                    invariant_max = max(invariant_max, dmax)
                    if not ok:
                        raise AssertionError(
                            "D1 re-report fixed-map invariance failed: restricted "
                            "before != after bitwise")
                    per_src[src]["ra"][d].append(z_ra.numpy())
                    per_src[src]["fork"][d].append(z_fork.numpy())

    def cat_chunks(cl):
        return np.concatenate(cl, axis=0)

    intact_arr = cat_chunks(chunks["intact"])
    rb_arr = cat_chunks(chunks["restricted_before"])
    src_arrays = {}
    for src in D1R_SOURCES:
        ra = [cat_chunks(c) for c in per_src[src]["ra"]]
        fork = [cat_chunks(c) for c in per_src[src]["fork"]]
        src_arrays[src] = {"ra": ra, "fork": fork,
                           "ra_bitwise": per_src[src]["ra_bitwise"],
                           "norm": per_src[src]["norm"]}

    summary = {
        "n_inputs": N,
        "n_dev_inputs": int(n_dev_inputs) if n_dev_inputs is not None else N,
        "n_ii_inputs": len(ii_idx),
        "n_draws": n_draws,
        "n_classes": C,
        "claim_fraction": float(claims_arr.mean()),
        "n_claimed_inputs": int((claims_arr.sum(axis=1) > 0).sum()),
        "n_claims_total": int(claims_arr.sum()),
        "intact": _metrics_with_scales(intact_arr, labels),
        "restricted_before": _metrics_with_scales(rb_arr, labels),
        "fork_only_note": D1R_FORK_ONLY_NOTE,
        "fixed_map_invariance": {
            "statement": "restricted_before == restricted_after bitwise under the read rule",
            "bitwise_equal": bool(invariant_exact),
            "n_inputs": N,
            "n_checks": int(n_inv_checks),
            "max_abs_diff": float(invariant_max),
        },
        "equality_to_intact": {
            "statement": "intact vs restricted_before (restriction may remove evidence)",
            "n_inputs": N,
            "n_bitwise_equal": int(eq_intact_bitwise.sum()),
            "max_abs_diff": float(eq_intact_max.max()) if N else 0.0,
            "mean_abs_diff": float(eq_intact_mean.mean()) if N else 0.0,
            "n_no_claim": int((claims_arr.sum(axis=1) == 0).sum()),
            "max_abs_diff_no_claim": (float(eq_intact_max[claims_arr.sum(axis=1) == 0].max())
                                      if (claims_arr.sum(axis=1) == 0).any() else None),
        },
        "sources": {},
    }
    for src in D1R_SOURCES:
        ra_list = src_arrays[src]["ra"]
        fork_list = src_arrays[src]["fork"]
        norms = src_arrays[src]["norm"]
        ra_metrics_by_draw = [_variant_metrics(ra_list[d], labels)
                              for d in range(len(ra_list))]
        fork_metrics_by_draw = [_variant_metrics(fork_list[d], labels)
                                for d in range(len(fork_list))]
        flat_ra = np.concatenate(ra_list, axis=0)
        flat_fork = np.concatenate(fork_list, axis=0)
        finite_norms = np.concatenate([nrm[np.isfinite(nrm)] for nrm in norms]) \
            if len(norms) else np.array([])
        summary["sources"][src] = {
            "scale": source_scales[src],
            "n_draws": len(ra_list),
            "perturbation_norm_mean": (float(finite_norms.mean())
                                       if finite_norms.size else float("nan")),
            "perturbation_norm_std": (float(finite_norms.std())
                                      if finite_norms.size else float("nan")),
            "perturbation_norm_n": int(finite_norms.size),
            "restricted_after": {**_mean_metrics(ra_metrics_by_draw),
                                 **_abs_logit_scales(flat_ra)},
            "restricted_after_by_draw": ra_metrics_by_draw,
            "fork_only": {**_mean_metrics(fork_metrics_by_draw),
                          **_abs_logit_scales(flat_fork)},
            "fork_only_by_draw": fork_metrics_by_draw,
        }

    per_input = []
    for i, p in enumerate(pairs):
        rec = {
            "dev_index": int(p.get("dev_index", i)),
            "dev_id": p.get("dev_id", p.get("pair_id")),
            "pair_id": p.get("pair_id"),
            "group": p.get("group", i),
            "stratum": p.get("stratum", "all"),
            "labels": labels[i].tolist(),
            "n_count": int(n),
            "claim_count": int(claims_arr[i].sum()),
            "claim_fraction": float(claims_arr[i].mean()),
            "in_ii_subset": i in ii_set,
            "intact": intact_arr[i].tolist(),
            "restricted_before": rb_arr[i].tolist(),
            "restricted_after": src_arrays["random"]["ra"][0][i].tolist(),
            "intact_eq_restricted_before_bitwise": bool(eq_intact_bitwise[i]),
            "max_abs_diff_intact_restricted_before": float(eq_intact_max[i]),
            "sources": {},
        }
        for src in D1R_SOURCES:
            nrm = src_arrays[src]["norm"]
            ra_bw = src_arrays[src]["ra_bitwise"]
            rec["sources"][src] = {
                "scale": source_scales[src],
                "perturbation_norm": [float(nrm[d][i]) for d in range(len(nrm))],
                "restricted_after_bitwise_equal": [
                    bool(ra_bw[d][i]) for d in range(len(ra_bw))],
                "restricted_after": [src_arrays[src]["ra"][d][i].tolist()
                                     for d in range(len(src_arrays[src]["ra"]))],
                "fork_only": [src_arrays[src]["fork"][d][i].tolist()
                              for d in range(len(src_arrays[src]["fork"]))],
            }
        per_input.append(rec)
    summary["per_input"] = per_input
    return summary


D1_KEYS = ("i_mean", "i_max", "ii_mean", "ii_max")


def aggregate_seeds(per_seed, n_boot: int = 2000, boot_seed: int = 0):
    """Mean over training seeds with a family-clustered bootstrap CI (D1)."""
    assert per_seed, "aggregate_seeds needs >=1 seed"
    n_seeds = len(per_seed)
    ref = per_seed[0]
    for s, recs in enumerate(per_seed[1:], start=1):
        assert [r["group"] for r in recs] == [r["group"] for r in ref], (
            f"seed {s} was evaluated on different inputs than seed 0")

    def mean_over_seeds(idx_by_seed):
        vals = []
        for s in range(n_seeds):
            sub = [per_seed[s][i] for i in idx_by_seed[s]]
            vals.append({k: float(np.nanmean([r[k] for r in sub])) for k in D1_KEYS})
        return {k: float(np.nanmean([v[k] for v in vals])) for k in D1_KEYS}

    groups = list(dict.fromkeys(r["group"] for r in ref))
    group_idx = {g: i for i, g in enumerate(groups)}
    n_groups = len(groups)

    # Per-seed per-group nan-aware sums and finite counts for every metric.
    stats = []
    for recs in per_seed:
        gid = np.asarray([group_idx[r["group"]] for r in recs], dtype=np.intp)
        mat = np.zeros((n_groups, 2 * len(D1_KEYS)), dtype=np.float64)
        for j, k in enumerate(D1_KEYS):
            v = np.asarray([r[k] for r in recs], dtype=np.float64)
            ok = ~np.isnan(v)
            mat[:, 2 * j] = np.bincount(gid[ok], weights=v[ok],
                                        minlength=n_groups)
            mat[:, 2 * j + 1] = np.bincount(gid[ok], minlength=n_groups)
        stats.append(mat)

    vals = {k: np.empty(n_boot, dtype=np.float64) for k in D1_KEYS}
    rng = np.random.default_rng(boot_seed)
    chunk = 128
    for start in range(0, n_boot, chunk):
        nb = min(chunk, n_boot - start)
        picks = np.stack([rng.choice(n_groups, size=n_groups, replace=True)
                          for _ in range(nb)])
        W = np.empty((nb, n_groups), dtype=np.float64)
        for row in range(nb):
            W[row] = np.bincount(picks[row], minlength=n_groups)
        per_key = {k: [] for k in D1_KEYS}
        for mat in stats:
            wm = W @ mat
            for j, k in enumerate(D1_KEYS):
                s_sum = wm[:, 2 * j]
                s_cnt = wm[:, 2 * j + 1]
                per_key[k].append(np.where(s_cnt > 0,
                                           s_sum / np.where(s_cnt > 0, s_cnt, 1.0),
                                           np.nan))
        for k in D1_KEYS:
            vals[k][start:start + nb] = np.nanmean(
                np.stack(per_key[k], axis=0), axis=0)

    all_idx = list(range(len(ref)))
    ci = {}
    for k, v in vals.items():
        arr = np.asarray(v, dtype=np.float64)
        ok = np.isfinite(arr)
        ci[k] = ([float(np.percentile(arr[ok], 2.5)),
                  float(np.percentile(arr[ok], 97.5))] if ok.sum() >= 2 else [None, None])
    return {
        "n_seeds": n_seeds,
        "n_inputs": len(ref),
        "metrics": mean_over_seeds([all_idx] * n_seeds),
        "ci95": ci,
        "ii_exact_zero": all(bool((not np.isfinite(r["ii_mean"]))
                                  or r["ii_mean"] == 0.0) and
                             (not np.isfinite(r["ii_max"]) or r["ii_max"] == 0.0)
                             for recs in per_seed for r in recs),
    }


def _brier_pre(logits, labels):
    brier = (sigmoid(logits) - labels) ** 2
    pos = (labels == 1).astype(np.float64)
    neg = (labels == 0).astype(np.float64)
    return {"bp": brier * pos, "bn": brier * neg, "p": pos, "n": neg}


def _weighted_brier(pre, Wm):
    tp = Wm @ pre["bp"]
    cp = Wm @ pre["p"]
    tn = Wm @ pre["bn"]
    cn = Wm @ pre["n"]
    defined = (cp > 0) & (cn > 0)
    per = 0.5 * (
        np.where(defined, tp / np.where(defined, cp, 1.0), 0.0)
        + np.where(defined, tn / np.where(defined, cn, 1.0), 0.0))
    nd = defined.sum(axis=1)
    return np.where(nd > 0, per.sum(axis=1) / np.maximum(nd, 1), np.nan)


def _ap_pre(logits, labels):
    orders, ys = [], []
    for c in range(labels.shape[1]):
        order = np.argsort(-np.asarray(logits[:, c], dtype=np.float64),
                           kind="mergesort")
        orders.append(order)
        ys.append(labels[order, c] == 1)
    return {"orders": orders, "ys": ys}


def _weighted_macro_ap(pre, Wm, H):
    nb = Wm.shape[0]
    total_w = Wm.sum(axis=1)
    ap_sum = np.zeros(nb, dtype=np.float64)
    n_defined = np.zeros(nb, dtype=np.float64)
    for order, y in zip(pre["orders"], pre["ys"]):
        w_order = Wm[:, order]
        tp = np.zeros(nb, dtype=np.float64)
        fp = np.zeros(nb, dtype=np.float64)
        ap_num = np.zeros(nb, dtype=np.float64)
        for j in range(order.size):
            w = w_order[:, j]
            if y[j]:
                n0 = tp + fp
                hi = np.rint(n0 + w).astype(np.int64)
                lo = np.rint(n0).astype(np.int64)
                ap_num += w - fp * (H[hi] - H[lo])
                tp = tp + w
            else:
                fp = fp + w
        pos = tp
        defined = (pos > 0) & ((total_w - pos) > 0)
        ap = np.where(defined, ap_num / np.where(defined, pos, 1.0), 0.0)
        ap_sum += ap
        n_defined += defined
    return np.where(n_defined > 0,
                    ap_sum / np.where(n_defined > 0, n_defined, 1.0),
                    np.nan)


def _mean_over_seeds(arrays):
    return np.nanmean(np.stack(arrays, axis=0), axis=0)


def aggregate_d1r_seeds(per_seed, n_boot: int = 2000, boot_seed: int = 0):
    """Mean over training seeds with a source/family-clustered bootstrap CI.

    ``per_seed`` is a list of per-input record lists (one per training seed,
    evaluated on the same dev subset).  Every Brier/AP metric is recomputed on
    each family/group bootstrap resample and averaged over seeds; scalar input
    statistics are weighted means.  Point metrics are the mean over seeds of
    each seed's metric on all inputs (draw-averaged for the random source).
    """
    assert per_seed, "aggregate_d1r_seeds needs >=1 seed"
    n_seeds = len(per_seed)
    ref = per_seed[0]
    assert ref, "aggregate_d1r_seeds needs records"
    for s, recs in enumerate(per_seed[1:], start=1):
        assert [r.get("dev_id", r.get("pair_id")) for r in recs] == \
               [r.get("dev_id", r.get("pair_id")) for r in ref], (
            f"seed {s} was evaluated on different inputs than seed 0")
        assert [r["group"] for r in recs] == [r["group"] for r in ref], (
            f"seed {s} has different input groups than seed 0")

    N = len(ref)
    labels_list = [np.asarray([r["labels"] for r in recs], dtype=np.float64)
                   for recs in per_seed]
    C = int(labels_list[0].shape[1])
    assert all(lab.shape == (N, C) for lab in labels_list), "label shape mismatch"

    groups = list(dict.fromkeys(r["group"] for r in ref))
    group_idx = {g: i for i, g in enumerate(groups)}
    n_groups = len(groups)
    gid = np.asarray([group_idx[r["group"]] for r in ref], dtype=np.intp)

    rand_draws = len(ref[0]["sources"]["random"]["fork_only"])
    trained_draws = len(ref[0]["sources"]["trained"]["fork_only"])
    n_draws_by_src = {"random": rand_draws, "trained": trained_draws}

    seed_data = []
    for s, recs in enumerate(per_seed):
        lab = labels_list[s]
        intact = np.asarray([r["intact"] for r in recs], dtype=np.float64)
        rb = np.asarray([r["restricted_before"] for r in recs], dtype=np.float64)
        sd = {
            "labels": lab,
            "intact": {"logits": intact, "b": _brier_pre(intact, lab),
                       "a": _ap_pre(intact, lab)},
            "rb": {"logits": rb, "b": _brier_pre(rb, lab),
                   "a": _ap_pre(rb, lab)},
            "claim_fraction_vec": np.asarray(
                [r["claim_fraction"] for r in recs], dtype=np.float64),
            "claim_count_vec": np.asarray(
                [r["claim_count"] for r in recs], dtype=np.float64),
            "src": {},
        }
        for src in D1R_SOURCES:
            nd = len(recs[0]["sources"][src]["fork_only"])
            for r in recs:
                assert len(r["sources"][src]["fork_only"]) == nd, (
                    f"seed {s}: inconsistent {src} fork_only draw count")
                assert len(r["sources"][src]["restricted_after"]) == nd, (
                    f"seed {s}: inconsistent {src} restricted_after draw count")
            fork_logits = [
                np.asarray([r["sources"][src]["fork_only"][d] for r in recs],
                           dtype=np.float64)
                for d in range(nd)]
            ra_logits = [
                np.asarray([r["sources"][src]["restricted_after"][d]
                            for r in recs], dtype=np.float64)
                for d in range(nd)]
            norm_vals = [
                np.asarray([r["sources"][src]["perturbation_norm"][d]
                            for r in recs], dtype=np.float64)
                for d in range(nd)]
            scales = [float(r["sources"][src]["scale"]) for r in recs]
            sd["src"][src] = {
                "n_draws": nd,
                "scale": float(np.mean(scales)),
                "fork_logits": fork_logits,
                "fork_b": [_brier_pre(x, lab) for x in fork_logits],
                "fork_a": [_ap_pre(x, lab) for x in fork_logits],
                "ra_logits": ra_logits,
                "ra_b": [_brier_pre(x, lab) for x in ra_logits],
                "ra_a": [_ap_pre(x, lab) for x in ra_logits],
                "norm_vals": norm_vals,
            }
        seed_data.append(sd)

    # Point estimates: mean over seeds of each seed's full-input metric.
    def seed_variant_metrics(logits, lab):
        m = _variant_metrics(logits, lab)
        return m["brier"], m["ap"]

    point = {}
    point["claim_fraction"] = float(np.mean([sd["claim_fraction_vec"].mean()
                                             for sd in seed_data]))
    for name in ("intact", "rb"):
        bvals, avals = [], []
        for s, sd in enumerate(seed_data):
            b, a = seed_variant_metrics(sd[name]["logits"], sd["labels"])
            bvals.append(b)
            avals.append(a)
        key = "intact" if name == "intact" else "restricted_before"
        point[f"{key}_brier"] = float(np.nanmean(bvals))
        point[f"{key}_ap"] = float(np.nanmean(avals))
    src_point = {}
    for src in D1R_SOURCES:
        b_fork_seeds, a_fork_seeds, norm_seeds = [], [], []
        b_ra_seeds, a_ra_seeds = [], []
        scales = []
        stds = []
        n_norms = []
        for sd in seed_data:
            ss = sd["src"][src]
            scales.append(ss["scale"])
            bdraws, adraws = [], []
            bradraws, aradraws = [], []
            for d in range(ss["n_draws"]):
                b, a = seed_variant_metrics(ss["fork_logits"][d], sd["labels"])
                bdraws.append(b)
                adraws.append(a)
                b, a = seed_variant_metrics(ss["ra_logits"][d], sd["labels"])
                bradraws.append(b)
                aradraws.append(a)
            b_fork_seeds.append(float(np.nanmean(bdraws)))
            a_fork_seeds.append(float(np.nanmean(adraws)))
            b_ra_seeds.append(float(np.nanmean(bradraws)))
            a_ra_seeds.append(float(np.nanmean(aradraws)))
            finite_vals = np.concatenate(
                [v[np.isfinite(v)] for v in ss["norm_vals"]]) \
                if ss["norm_vals"] else np.array([])
            norm_seeds.append(float(finite_vals.mean())
                              if finite_vals.size else float("nan"))
            stds.append(float(finite_vals.std())
                        if finite_vals.size else float("nan"))
            n_norms.append(int(finite_vals.size))
        point[f"{src}_perturbation_norm_mean"] = float(np.nanmean(norm_seeds))
        point[f"{src}_restricted_after_brier"] = float(np.nanmean(b_ra_seeds))
        point[f"{src}_restricted_after_ap"] = float(np.nanmean(a_ra_seeds))
        point[f"{src}_fork_only_brier"] = float(np.nanmean(b_fork_seeds))
        point[f"{src}_fork_only_ap"] = float(np.nanmean(a_fork_seeds))
        src_point[src] = {
            "scale": float(np.mean(scales)),
            "n_draws": int(seed_data[0]["src"][src]["n_draws"]),
            "perturbation_norm_std": float(np.nanmean(stds)),
            "perturbation_norm_n": int(round(float(np.mean(n_norms)))),
        }

    metric_keys = ["claim_fraction", "intact_brier", "intact_ap",
                   "restricted_before_brier", "restricted_before_ap"]
    for src in D1R_SOURCES:
        metric_keys += [
            f"{src}_perturbation_norm_mean",
            f"{src}_restricted_after_brier", f"{src}_restricted_after_ap",
            f"{src}_fork_only_brier", f"{src}_fork_only_ap"]

    vals = {k: np.empty(max(0, n_boot), dtype=np.float64) for k in metric_keys}
    H_cache = np.array([0.0], dtype=np.float64)
    ones = np.ones(N, dtype=np.float64)
    rng = np.random.default_rng(boot_seed)
    chunk = 256
    for start in range(0, max(0, n_boot), chunk):
        nb = min(chunk, n_boot - start)
        picks = np.stack([rng.choice(n_groups, size=n_groups, replace=True)
                          for _ in range(nb)])
        W = np.empty((nb, n_groups), dtype=np.float64)
        for row in range(nb):
            W[row] = np.bincount(picks[row], minlength=n_groups)
        Wm = W[:, gid]
        max_total = int(round(float(Wm.sum(axis=1).max())))
        if max_total >= len(H_cache):
            first = len(H_cache)
            tail = H_cache[-1] + np.cumsum(
                1.0 / np.arange(first, max_total + 1, dtype=np.float64))
            H_cache = np.concatenate([H_cache, tail])

        # Per-input scalar weighted means.
        cf_seeds = []
        for sd in seed_data:
            den = Wm @ ones
            cf_seeds.append(np.where(den > 0, (Wm @ sd["claim_fraction_vec"]) /
                                     np.where(den > 0, den, 1.0), np.nan))
        vals["claim_fraction"][start:start + nb] = _mean_over_seeds(cf_seeds)

        # Brier/AP per seed for the shared variants.
        b_intact, a_intact, b_rb, a_rb = [], [], [], []
        for sd in seed_data:
            b_intact.append(_weighted_brier(sd["intact"]["b"], Wm))
            a_intact.append(_weighted_macro_ap(sd["intact"]["a"], Wm, H_cache))
            b_rb.append(_weighted_brier(sd["rb"]["b"], Wm))
            a_rb.append(_weighted_macro_ap(sd["rb"]["a"], Wm, H_cache))
        vals["intact_brier"][start:start + nb] = _mean_over_seeds(b_intact)
        vals["intact_ap"][start:start + nb] = _mean_over_seeds(a_intact)
        vals["restricted_before_brier"][start:start + nb] = _mean_over_seeds(b_rb)
        vals["restricted_before_ap"][start:start + nb] = _mean_over_seeds(a_rb)

        for src in D1R_SOURCES:
            norm_num_seeds, norm_den_seeds = [], []
            fork_b_seeds, fork_a_seeds = [], []
            ra_b_seeds, ra_a_seeds = [], []
            for sd in seed_data:
                ss = sd["src"][src]
                num = np.zeros(nb, dtype=np.float64)
                den = np.zeros(nb, dtype=np.float64)
                for d in range(ss["n_draws"]):
                    v = ss["norm_vals"][d]
                    ok = np.isfinite(v)
                    vf = np.where(ok, v, 0.0)
                    num += Wm @ vf
                    den += Wm @ ok.astype(np.float64)
                norm_num_seeds.append(num)
                norm_den_seeds.append(den)
                bdraws = [_weighted_brier(ss["fork_b"][d], Wm)
                          for d in range(ss["n_draws"])]
                adraws = [_weighted_macro_ap(ss["fork_a"][d], Wm, H_cache)
                          for d in range(ss["n_draws"])]
                fork_b_seeds.append(_mean_over_seeds(bdraws))
                fork_a_seeds.append(_mean_over_seeds(adraws))
                bradraws = [_weighted_brier(ss["ra_b"][d], Wm)
                            for d in range(ss["n_draws"])]
                aradraws = [_weighted_macro_ap(ss["ra_a"][d], Wm, H_cache)
                            for d in range(ss["n_draws"])]
                ra_b_seeds.append(_mean_over_seeds(bradraws))
                ra_a_seeds.append(_mean_over_seeds(aradraws))
            tot_num = np.sum(np.stack(norm_num_seeds, axis=0), axis=0)
            tot_den = np.sum(np.stack(norm_den_seeds, axis=0), axis=0)
            vals[f"{src}_perturbation_norm_mean"][start:start + nb] = \
                np.where(tot_den > 0, tot_num / np.where(tot_den > 0, tot_den, 1.0),
                         np.nan)
            vals[f"{src}_restricted_after_brier"][start:start + nb] = \
                _mean_over_seeds(ra_b_seeds)
            vals[f"{src}_restricted_after_ap"][start:start + nb] = \
                _mean_over_seeds(ra_a_seeds)
            vals[f"{src}_fork_only_brier"][start:start + nb] = \
                _mean_over_seeds(fork_b_seeds)
            vals[f"{src}_fork_only_ap"][start:start + nb] = \
                _mean_over_seeds(fork_a_seeds)

    ci = {}
    for k in metric_keys:
        arr = vals[k]
        ok = np.isfinite(arr)
        ci[k] = ([float(np.percentile(arr[ok], 2.5)),
                  float(np.percentile(arr[ok], 97.5))]
                 if ok.sum() >= 2 else [None, None])

    fixed_map_per_seed = [
        all(bool(v) for r in recs for src in D1R_SOURCES
            for v in r["sources"][src]["restricted_after_bitwise_equal"])
        for recs in per_seed]
    fixed_map_equal = all(fixed_map_per_seed)
    n_ii_counts = [sum(bool(r["in_ii_subset"]) for r in recs) for recs in per_seed]
    n_claimed = [sum(int(r["claim_count"]) > 0 for r in recs) for recs in per_seed]
    n_claims_total = [sum(int(r["claim_count"]) for r in recs) for recs in per_seed]
    eq_counts = [sum(bool(r["intact_eq_restricted_before_bitwise"]) for r in recs)
                 for recs in per_seed]
    eq_max = [float(max(r["max_abs_diff_intact_restricted_before"] for r in recs))
              for recs in per_seed]
    eq_mean = [float(np.mean([r["max_abs_diff_intact_restricted_before"]
                              for r in recs])) for recs in per_seed]

    rep = {
        "n_seeds": n_seeds,
        "n_inputs": N,
        "n_ii_inputs": int(round(float(np.mean(n_ii_counts)))),
        "n_draws": int(rand_draws),
        "n_draws_by_source": n_draws_by_src,
        "n_classes": C,
        "seeds": list(range(n_seeds)),
        "claim_fraction": point["claim_fraction"],
        "claim_fraction_ci95": ci["claim_fraction"],
        "n_claimed_inputs": int(round(float(np.mean(n_claimed)))),
        "n_claims_total": int(round(float(np.mean(n_claims_total)))),
        "equality_to_intact": {
            "n_bitwise_equal": int(round(float(np.mean(eq_counts)))),
            "max_abs_diff": float(np.mean(eq_max)),
            "mean_abs_diff": float(np.mean(eq_mean)),
        },
        "fork_only_note": D1R_FORK_ONLY_NOTE,
        "fixed_map_invariance": {
            "statement": "restricted_before == restricted_after bitwise under the read rule",
            "bitwise_equal": bool(fixed_map_equal),
            "per_seed_bitwise_equal": [bool(v) for v in fixed_map_per_seed],
            "n_inputs": N,
        },
        "metrics": point,
        "ci95": ci,
        "intact": {
            "metrics": {"brier": point["intact_brier"],
                        "ap": point["intact_ap"]},
            "ci95": {"brier": ci["intact_brier"], "ap": ci["intact_ap"]},
        },
        "restricted_before": {
            "metrics": {"brier": point["restricted_before_brier"],
                        "ap": point["restricted_before_ap"]},
            "ci95": {"brier": ci["restricted_before_brier"],
                     "ap": ci["restricted_before_ap"]},
        },
        "sources": {},
    }
    for src in D1R_SOURCES:
        rep["sources"][src] = {
            **src_point[src],
            "metrics": {
                "perturbation_norm_mean":
                    point[f"{src}_perturbation_norm_mean"],
                "restricted_after_brier":
                    point[f"{src}_restricted_after_brier"],
                "restricted_after_ap":
                    point[f"{src}_restricted_after_ap"],
                "fork_only_brier": point[f"{src}_fork_only_brier"],
                "fork_only_ap": point[f"{src}_fork_only_ap"],
            },
            "ci95": {
                "perturbation_norm_mean":
                    ci[f"{src}_perturbation_norm_mean"],
                "restricted_after_brier":
                    ci[f"{src}_restricted_after_brier"],
                "restricted_after_ap":
                    ci[f"{src}_restricted_after_ap"],
                "fork_only_brier": ci[f"{src}_fork_only_brier"],
                "fork_only_ap": ci[f"{src}_fork_only_ap"],
            },
        }
    return rep
