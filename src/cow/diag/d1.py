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


def calibrate_scale(bb, p1, h0, claims, device, calibrate_inputs=CALIB_INPUTS,
                    iters=3):
    """Fixed scalar on the phase-2 LoRA B factor making the mean relative
    block-output change on claimed patches 10% (calibrated on the first
    ``calibrate_inputs`` dev inputs, then fixed for every input and draw).

    ``scale_delta2`` scales only B, so the delta is linear in the scale; the
    fixed-point iteration therefore converges in one step and the remaining
    iterations verify it.
    """
    p2_zero, _ = make_p2_params(p1, delta2=_zero_delta(p1), seed=0, device=device)
    use = range(min(calibrate_inputs, h0.shape[0]))
    base = {}
    with torch.no_grad():
        for i in use:
            base[i] = full_attention_states(bb, p2_zero, claims[i],
                                            h0[i:i + 1].to(device),
                                            return_layers=True)
    _, delta2 = make_p2_params(p1, seed=0, device=device)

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
    rng = np.random.default_rng(ii_seed)
    ii_idx = (rng.choice(N, size=min(n_ii, N), replace=False) if N else [])
    ii_idx = sorted(int(i) for i in ii_idx)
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
