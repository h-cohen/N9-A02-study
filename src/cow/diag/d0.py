"""D0: interference vs. evidence loss (spec §5.2 / E03 Method).

Four conditions on each composition ``(u, y)``: ``a = (u, all)``, ``b = (u, M)``,
``c = (y, M)``, ``d = (y, all)``, with ``M`` the visible set (all patches minus
the claim set on ``y``).  "Restricted to M" is the batched plain forward with a
key mask (invisible patch keys removed for every query, register always
visible), which equals the E02 restricted reference (checked at run time on the
first ``check_restricted`` pairs via ``cow.refs.ref_restricted``).

Mask types: O-orc, O-fit, and a random mask with the same count as O-fit drawn
per pair (seeded from the base seed and the pair id, so every input gets its own
positions).

Reports evidence loss ``b-a``, interference ``c-b``, restriction cost ``c-d``,
interaction ``(c-d)-(b-a)`` and physical loss ``d-a`` per mask type and stratum,
using class-balanced Brier over base classes (NaN, excluded and counted, when a
class pool is undefined).

CIs: a bootstrap over families, clustered by both source roles (audio:
``(o_source, n_source)``; vision: ``(host, donor)``), 2000 resamples, seed 0.
"""

from __future__ import annotations

import zlib

import numpy as np
import torch

from cow.train.metrics import class_balanced_brier_n, sigmoid
from cow.train.model import plain_forward
from cow.diag.common import make_p2_params, phase1_cow_params

MASK_TYPES = ("orc", "ofit", "random")
D0R_MASK_TYPES = ("orc", "ofit", "random", "rand_oc", "shape")
N_BOOT = 2000
BOOT_SEED = 0
RESTRICTION_TOL = 1e-4
LOSS_KEYS = ("a", "b", "c", "d", "evidence_loss", "interference",
             "restriction_cost", "interaction", "physical_loss")


def random_claim(count: int, n: int, pair_id, base_seed: int = 0) -> np.ndarray:
    """Random claim mask of ``count`` positions for one pair.

    Seeded from ``(base_seed, zlib.crc32(pair_id))`` so different inputs get
    different positions (the third mask type must be a genuine random control)
    and the mask is identical across processes (``hash()`` is salted by
    ``PYTHONHASHSEED``).
    """
    seed = int(zlib.crc32(str(pair_id).encode("utf-8")))
    rng = np.random.default_rng([int(base_seed), seed])
    idx = rng.choice(n, size=min(count, n), replace=False)
    m = np.zeros(n, dtype=bool)
    m[idx] = True
    return m


def shape_claim(oracle_claim, n, pair_id, valid_support=None, grid_shape=None,
                base_seed=0):
    """Shape-matched contiguous control mask (D0 re-report, §R1.4).

    A translated contiguous block (2D rectangle on a ``grid_shape`` patch grid,
    otherwise a 1D interval) with the oracle mask's coverage count, placed
    wholly inside ``valid_support``.  When no valid contiguous placement exists
    (e.g. a vision oracle count with no factorisation fitting the grid), fall
    back to a seeded random permutation of ``valid_support`` positions with the
    same count; the returned mode is then ``"permuted"`` (flagged per input).
    Matches the oracle on count and valid support exactly (asserted).
    """
    oracle = np.asarray(oracle_claim, dtype=bool)
    assert oracle.shape == (n,), f"oracle_claim must be [{n}], got {oracle.shape}"
    valid = (np.ones(n, dtype=bool) if valid_support is None
             else np.asarray(valid_support, dtype=bool))
    assert valid.shape == (n,), f"valid_support must be [{n}], got {valid.shape}"
    assert not (oracle & ~valid).any(), "oracle claim outside valid support"
    k = int(oracle.sum())
    seed = int(zlib.crc32(str(pair_id).encode("utf-8")))
    tag = int(zlib.crc32(b"shape"))
    rng = np.random.default_rng([int(base_seed), seed, tag])
    if k == 0:
        return np.zeros(n, dtype=bool), "translated"
    valid_idx = np.flatnonzero(valid)
    assert valid_idx.size >= k, (
        f"oracle coverage {k} exceeds valid support size {valid_idx.size}")

    if grid_shape is not None:
        H, W = int(grid_shape[0]), int(grid_shape[1])
        assert H * W == n, f"grid_shape {grid_shape} does not match n={n}"
        vg = valid.reshape(H, W)
        placements = []
        for h in range(1, H + 1):
            if k % h:
                continue
            w = k // h
            if w < 1 or w > W:
                continue
            for r0 in range(H - h + 1):
                for c0 in range(W - w + 1):
                    if vg[r0:r0 + h, c0:c0 + w].all():
                        placements.append((h, w, r0, c0))
        if placements:
            best = min({(h, w) for h, w, _, _ in placements},
                       key=lambda hw: (abs(hw[0] - hw[1]), hw[0], hw[1]))
            cand = [pl for pl in placements if (pl[0], pl[1]) == best]
            h, w, r0, c0 = cand[int(rng.integers(len(cand)))]
            mask = np.zeros((H, W), dtype=bool)
            mask[r0:r0 + h, c0:c0 + w] = True
            mask = mask.reshape(-1)
            assert mask.sum() == k and not (mask & ~valid).any()
            return mask, "translated"
        mode = "permuted"
    else:
        cs = np.concatenate([[0], np.cumsum(valid.astype(np.int32))])
        placements = [s for s in range(0, n - k + 1) if cs[s + k] - cs[s] == k]
        if placements:
            st = placements[int(rng.integers(len(placements)))]
            mask = np.zeros(n, dtype=bool)
            mask[st:st + k] = True
            assert mask.sum() == k and not (mask & ~valid).any()
            return mask, "translated"
        mode = "permuted"

    idx = rng.choice(valid_idx, size=k, replace=False)
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    assert mask.sum() == k and not (mask & ~valid).any()
    return mask, mode


def _claim_masks_with_info(ofit, y_patches, p, random_seed, mask_types=MASK_TYPES):
    n = p["n"]
    claim_orc = np.asarray(p["orc_claim"], dtype=bool)
    assert "orc" in mask_types, "orc mask is the reference for count controls"
    masks = {"orc": claim_orc}
    info = {}
    need_ofit = any(m in mask_types for m in ("ofit", "random"))
    claim_ofit = (ofit.claim_mask(y_patches) if ofit is not None
                  else np.zeros(n, bool)) if need_ofit else None
    if "ofit" in mask_types:
        masks["ofit"] = claim_ofit
    if "random" in mask_types:
        masks["random"] = random_claim(int(claim_ofit.sum()), n,
                                       p.get("pair_id", "pair"),
                                       base_seed=random_seed)
    if "rand_oc" in mask_types:
        m = random_claim(int(claim_orc.sum()), n,
                         f"{p.get('pair_id', 'pair')}:rand_oc",
                         base_seed=random_seed)
        assert int(m.sum()) == int(claim_orc.sum()), "rand_oc count != oracle count"
        masks["rand_oc"] = m
    if "shape" in mask_types:
        valid = p.get("valid_support")
        if valid is not None:
            valid = np.asarray(valid, dtype=bool)
            assert valid.shape == (n,), f"valid_support must be [{n}], got {valid.shape}"
            assert int(claim_orc.sum()) <= int(valid.sum()), (
                f"oracle coverage {int(claim_orc.sum())} exceeds valid support "
                f"size {int(valid.sum())}")
        m, mode = shape_claim(claim_orc, n, p.get("pair_id", "pair"),
                              valid_support=valid,
                              grid_shape=p.get("grid_shape"),
                              base_seed=random_seed)
        assert int(m.sum()) == int(claim_orc.sum()), "shape count != oracle count"
        if valid is not None:
            assert not (m & ~valid).any(), "shape mask outside valid support"
        masks["shape"] = m
        info["shape_mode"] = mode
        info["shape_fallback"] = (mode == "permuted")
    return masks, info


def _claim_masks(ofit, y_patches, p, random_seed, mask_types=MASK_TYPES):
    masks, _ = _claim_masks_with_info(ofit, y_patches, p, random_seed, mask_types)
    return masks


def _logits_batch(bb, params2, h0, keep=None):
    return plain_forward(bb, params2, None, h0=h0, keep=keep)


def _pair_chunk(bb, params2, ofit, pairs, device, random_seed,
                mask_types=MASK_TYPES):
    """All four conditions for a chunk of pairs, batched."""
    n = pairs[0]["n"]
    mask_types = tuple(mask_types)
    with torch.no_grad():
        h0_u = torch.cat([bb.front_end(p["u_raw"].unsqueeze(0).to(device))[0]
                          for p in pairs], dim=0).float()
        h0_y = torch.cat([bb.front_end(p["y_raw"].unsqueeze(0).to(device))[0]
                          for p in pairs], dim=0).float()
        a = _logits_batch(bb, params2, h0_u)
        d = _logits_batch(bb, params2, h0_y)
        claims, infos = [], []
        for i, p in enumerate(pairs):
            cl, info = _claim_masks_with_info(ofit, h0_y[i].cpu().numpy(), p,
                                              random_seed, mask_types)
            claims.append(cl)
            infos.append(info)
        b, c = {}, {}
        for m in mask_types:
            keep = torch.as_tensor(np.stack([~cl[m] for cl in claims]), device=device)
            b[m] = _logits_batch(bb, params2, h0_u, keep=keep)
            c[m] = _logits_batch(bb, params2, h0_y, keep=keep)
    recs = []
    for i, p in enumerate(pairs):
        rec = {
            "labels": np.asarray(p["labels"], dtype=np.float64),
            "a": a[i].cpu().numpy(), "d": d[i].cpu().numpy(),
            "b": {m: b[m][i].cpu().numpy() for m in mask_types},
            "c": {m: c[m][i].cpu().numpy() for m in mask_types},
            "stratum": p.get("stratum", "all"),
            "group": p.get("group", i),
            "valid_support_size": int(np.asarray(
                p["valid_support"], dtype=bool).sum())
                if p.get("valid_support") is not None else int(n),
        }
        if "shape" in mask_types:
            rec["shape_mode"] = infos[i].get("shape_mode")
            rec["shape_fallback"] = bool(infos[i].get("shape_fallback"))
        recs.append(rec)
    return recs


def _params_on(params, device):
    """Copy ``CowParams`` to ``device`` (heads included)."""
    from cow.params import CowParams

    return CowParams(params.P, params.rank, params.dim, params.ffn_dim,
                     params.num_classes, params.adapter_mode,
                     {k: [(A.to(device), B.to(device)) for A, B in v]
                      for k, v in params.loras.items()},
                     [r.to(device) for r in params.registers],
                     params.heads.to(device))


def _restriction_diffs(bb, params2, pairs, dtype):
    """Max |masked plain forward - ref_restricted| over the check pairs."""
    from cow.refs import ref_restricted
    from cow.diag.common import make_version_map

    dev = next(bb.model.parameters()).device
    move = dev.type != "cpu"
    if move:
        bb.model.to("cpu")
        p2 = _params_on(params2, "cpu")
    else:
        p2 = params2
    from cow.fixtures import fp64_gelu_override

    try:
        bb.model.to(dtype)
        p2.heads.to(dtype)
        worst, worst_pair = 0.0, None
        # The vendored BEATs GELU casts to fp32; for the fp64 comparison both
        # sides must use the dtype-preserving activation (as the E02 fixtures
        # do).  No-op in fp32, so production behaviour is unchanged.
        with fp64_gelu_override(bb):
            for p in pairs:
                if p.get("check_mask") is None:
                    continue
                claim = p["check_mask"]
                n = p["n"]
                u = p["u_raw"].unsqueeze(0).cpu().to(dtype)
                with torch.no_grad():
                    h0 = bb.front_end(u)[0]
                    keep = torch.as_tensor(~claim)[None]
                    got = _logits_batch(bb, p2, h0, keep=keep)[0]
                    V = make_version_map(n, ~claim, device="cpu")
                    ref = ref_restricted(bb, p2, u.to(dtype), V, 1,
                                         head_mode="register")[0]
                diff = float((got - ref).abs().max())
                if diff > worst:
                    worst, worst_pair = diff, p.get("pair_id")
        return worst, worst_pair
    finally:
        bb.model.to(torch.float32)
        p2.heads.to(torch.float32)
        # ``CowParams.heads`` is the live ModuleList: move it back too.
        params2.heads.to(torch.float32)
        if move:
            params2.heads.to(dev)
            bb.model.to(dev)


def check_restriction(bb, params2, ofit, pairs, device, tol=RESTRICTION_TOL,
                      tol_fp64=1e-9):
    """Run-time check: masked plain forward == ``ref_restricted`` (P=1, V).

    Both sides are computed in **fp64** on the check pairs (the implementations
    are mathematically identical, so the only difference is accumulation); the
    assertion tolerance is ``tol_fp64``.  The fp32 difference is measured too
    and returned for the log (it is informative about fp32 noise, not a pass
    criterion).  ``cow.refs.ref_restricted`` is CPU-only, so the check
    temporarily moves the backbone to the CPU.
    """
    fp32_worst, fp32_pair = _restriction_diffs(bb, params2, pairs, torch.float32)
    fp64_worst, fp64_pair = _restriction_diffs(bb, params2, pairs, torch.float64)
    assert fp64_worst <= tol_fp64, (
        f"D0 restriction != ref_restricted in fp64 on pair {fp64_pair!r}: "
        f"max |diff| = {fp64_worst:.3e} > {tol_fp64:.0e} "
        f"(fp32 max |diff| = {fp32_worst:.3e})")
    return {"fp32_max_diff": fp32_worst, "fp32_pair": fp32_pair,
            "fp64_max_diff": fp64_worst, "fp64_pair": fp64_pair,
            "tol_fp64": tol_fp64}


def _metrics(recs, idx, mask):
    """Class-balanced Brier for the four conditions over the pair subset ``idx``."""
    L = np.stack([recs[i]["labels"] for i in idx])
    A = np.stack([recs[i]["a"] for i in idx])
    D = np.stack([recs[i]["d"] for i in idx])
    B = np.stack([recs[i]["b"][mask] for i in idx])
    C = np.stack([recs[i]["c"][mask] for i in idx])
    a, n_def = class_balanced_brier_n(A, L)
    b, _ = class_balanced_brier_n(B, L)
    c, _ = class_balanced_brier_n(C, L)
    d, _ = class_balanced_brier_n(D, L)
    return {"a": a, "b": b, "c": c, "d": d,
            "evidence_loss": b - a, "interference": c - b,
            "restriction_cost": c - d,
            "interaction": (c - d) - (b - a), "physical_loss": d - a,
            "n_defined": n_def}


def _bootstrap(recs, idx, mask, n_boot, seed):
    """Group-clustered bootstrap CI for every loss key (NaN resamples dropped)."""
    by_group: dict = {}
    for i in idx:
        by_group.setdefault(recs[i]["group"], []).append(i)
    groups = list(by_group)
    if not groups or n_boot <= 0:
        return {k: None for k in LOSS_KEYS}, {k: 0 for k in LOSS_KEYS}
    rng = np.random.default_rng(seed)
    vals = {k: [] for k in LOSS_KEYS}
    for _ in range(n_boot):
        pick = rng.choice(len(groups), size=len(groups), replace=True)
        idx_r = [i for j in pick for i in by_group[groups[j]]]
        m = _metrics(recs, idx_r, mask)
        for k in LOSS_KEYS:
            vals[k].append(m[k])
    ci, n_valid = {}, {}
    for k, v in vals.items():
        arr = np.asarray(v, dtype=np.float64)
        ok = np.isfinite(arr)
        n_valid[k] = int(ok.sum())
        ci[k] = ([float(np.percentile(arr[ok], 2.5)), float(np.percentile(arr[ok], 97.5))]
                 if ok.sum() >= 2 else None)
    return ci, n_valid


def _paired_location(recs, idx, n_boot=N_BOOT, boot_seed=BOOT_SEED):
    """Paired c(random_oc) - c(orc) on ``idx``, family-clustered bootstrap."""
    if not idx:
        return {"value": float("nan"), "ci95": [None, None]}
    val = (_metrics(recs, idx, "rand_oc")["c"] - _metrics(recs, idx, "orc")["c"])
    by_group = {}
    for i in idx:
        by_group.setdefault(recs[i]["group"], []).append(i)
    groups = list(by_group)
    if n_boot <= 0 or not groups:
        return {"value": float(val), "ci95": [None, None]}
    labels = np.stack([recs[i]["labels"] for i in idx]).astype(np.float64)
    gid = np.asarray([groups.index(recs[i]["group"]) for i in idx], dtype=np.intp)
    n_groups = len(groups)
    counts = _label_group_counts(labels, gid, n_groups)
    sums_o = _brier_group_sums([recs[i]["c"]["orc"] for i in idx],
                               labels, gid, n_groups)
    sums_r = _brier_group_sums([recs[i]["c"]["rand_oc"] for i in idx],
                               labels, gid, n_groups)
    rng = np.random.default_rng(boot_seed)
    vals = np.empty(n_boot, dtype=np.float64)
    chunk = 128
    for start in range(0, n_boot, chunk):
        nb = min(chunk, n_boot - start)
        W = np.zeros((nb, n_groups), dtype=np.float64)
        for row in range(nb):
            pick = rng.choice(n_groups, size=n_groups, replace=True)
            W[row] = np.bincount(pick, minlength=n_groups)
        wc = W @ counts
        co = _weighted_class_balanced_brier(W @ sums_o, wc)
        cr = _weighted_class_balanced_brier(W @ sums_r, wc)
        vals[start:start + nb] = cr - co
    ok = np.isfinite(vals)
    ci = ([float(np.percentile(vals[ok], 2.5)),
           float(np.percentile(vals[ok], 97.5))] if ok.sum() >= 2 else [None, None])
    return {"value": float(val), "ci95": ci}


def run_d0(bb, modelA, ofit, pairs, device="cpu", random_seed=0,
           n_boot=N_BOOT, boot_seed=BOOT_SEED, check_restricted=64,
           batch_pairs=32, mask_types=MASK_TYPES):
    """Compute D0 conditions over ``pairs``.

    ``pairs``: list of dicts with keys ``labels`` (base label vector ``[C]``),
    ``u_raw``/``y_raw`` (single-input tensors), ``n`` (patch count),
    ``orc_claim`` (bool ``[n]``), and optionally ``stratum``, ``group`` and
    ``pair_id`` (the last two drive the random mask and the bootstrap).
    Returns a report dict with ``overall`` and ``strata`` blocks per mask.
    """
    mask_types = tuple(mask_types)
    p1 = phase1_cow_params(modelA)
    params2, _ = make_p2_params(p1, seed=0, device=device)
    assert pairs, "run_d0 needs at least one pair"
    assert all(p["n"] == pairs[0]["n"] for p in pairs), "all pairs must share n"

    # Run-time restriction check (stop on failure) on the first pairs.
    checked = []
    with torch.no_grad():
        for p in pairs[: max(0, check_restricted)]:
            p = dict(p)
            h0y = bb.front_end(p["y_raw"].unsqueeze(0).to(device))[0][0].cpu().numpy()
            p["check_mask"] = _claim_masks(ofit, h0y, p, random_seed,
                                           mask_types=mask_types)["ofit"]
            checked.append(p)
    restriction = (check_restriction(bb, params2, ofit, checked, device)
                   if checked else None)

    recs = []
    for s in range(0, len(pairs), batch_pairs):
        recs.extend(_pair_chunk(bb, params2, ofit, pairs[s:s + batch_pairs],
                                device, random_seed, mask_types=mask_types))

    all_idx = list(range(len(recs)))
    strata: dict[str, list[int]] = {}
    for i, r in enumerate(recs):
        strata.setdefault(r["stratum"], []).append(i)

    vs_sizes = [int(r["valid_support_size"]) for r in recs]
    out = {
        "num_classes": int(recs[0]["labels"].shape[0]),
        "n_pairs": len(recs),
        "valid_support_summary": {
            "n_pairs": len(vs_sizes),
            "n_tokens": int(pairs[0]["n"]),
            "min": int(min(vs_sizes)) if vs_sizes else 0,
            "max": int(max(vs_sizes)) if vs_sizes else 0,
            "mean": float(np.mean(vs_sizes)) if vs_sizes else 0.0,
            "n_reduced": int(sum(s < int(pairs[0]["n"]) for s in vs_sizes)),
        },
        "restricted_check_pairs": len(checked),
        "restricted_check": restriction,
        "restricted_check_max_diff": (restriction or {}).get("fp64_max_diff"),
        "restricted_check_max_diff_fp32": (restriction or {}).get("fp32_max_diff"),
        "per_mask": {},
        "records": recs,
    }
    for mask in mask_types:
        overall = _metrics(recs, all_idx, mask)
        ci, n_valid = _bootstrap(recs, all_idx, mask, n_boot, boot_seed)
        block = {"overall": overall, "overall_ci95": ci,
                 "overall_ci_n_valid": n_valid, "strata": {}}
        for name, idx in strata.items():
            sci, sn = _bootstrap(recs, idx, mask, n_boot, boot_seed)
            block["strata"][name] = {
                "n_pairs": len(idx),
                "metrics": _metrics(recs, idx, mask),
                "ci95": sci,
                "ci_n_valid": sn,
            }
        out["per_mask"][mask] = block
    if "orc" in mask_types and "rand_oc" in mask_types:
        out["location_rand_oc_minus_orc"] = {
            "overall": _paired_location(recs, all_idx, n_boot, boot_seed),
            "strata": {name: _paired_location(recs, idx, n_boot, boot_seed)
                       for name, idx in strata.items()},
        }
    return out


def run_d0_frozen(bb, modelB, pairs, device="cpu"):
    """Variant B: report a, d, d-a only (no restriction in the frozen variant)."""
    from cow.train.model import frozen_pooled_features

    def _logits(raw):
        with torch.no_grad():
            pooled = frozen_pooled_features(bb, raw)
            return modelB(pooled)

    a_log, d_log, lab = [], [], []
    for p in pairs:
        a_log.append(_logits(p["u_raw"].unsqueeze(0).to(device)).cpu().numpy())
        d_log.append(_logits(p["y_raw"].unsqueeze(0).to(device)).cpu().numpy())
        lab.append(np.asarray(p["labels"], dtype=np.float64).reshape(1, -1))
    A = np.concatenate(a_log, axis=0)
    D = np.concatenate(d_log, axis=0)
    L = np.concatenate(lab, axis=0)
    a_b, n_def = class_balanced_brier_n(A, L)
    d_b, _ = class_balanced_brier_n(D, L)
    return {"a": a_b, "d": d_b, "physical_loss": d_b - a_b, "n_defined": n_def,
            "n_pairs": len(pairs)}


def _brier_group_sums(logits, labels, group_ids, n_groups):
    """Per-group Brier sums per class and label pool, shape ``[G, 2*C]``.

    Column ``2*c`` sums positives of class ``c``, ``2*c+1`` sums negatives,
    matching ``class_balanced_brier_n`` (labels other than 0/1 ignored).
    """
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    assert logits.shape == labels.shape and logits.ndim == 2
    brier = (sigmoid(logits) - labels) ** 2
    out = np.zeros((n_groups, 2 * labels.shape[1]), dtype=np.float64)
    for c in range(labels.shape[1]):
        pos = labels[:, c] == 1
        neg = labels[:, c] == 0
        if pos.any():
            out[:, 2 * c] = np.bincount(group_ids[pos], weights=brier[pos, c],
                                        minlength=n_groups)
        if neg.any():
            out[:, 2 * c + 1] = np.bincount(group_ids[neg], weights=brier[neg, c],
                                            minlength=n_groups)
    return out


def _label_group_counts(labels, group_ids, n_groups):
    """Per-group positive/negative counts per class, shape ``[G, 2*C]``."""
    labels = np.asarray(labels, dtype=np.float64)
    out = np.zeros((n_groups, 2 * labels.shape[1]), dtype=np.float64)
    for c in range(labels.shape[1]):
        pos = labels[:, c] == 1
        neg = labels[:, c] == 0
        if pos.any():
            out[:, 2 * c] = np.bincount(group_ids[pos], minlength=n_groups)
        if neg.any():
            out[:, 2 * c + 1] = np.bincount(group_ids[neg], minlength=n_groups)
    return out


def _weighted_class_balanced_brier(weighted_sums, weighted_counts):
    """Class-balanced Brier from weighted per-group sufficient statistics."""
    nb = weighted_sums.shape[0]
    n_cls = weighted_sums.shape[1] // 2
    ws = weighted_sums.reshape(nb, n_cls, 2)
    wc = weighted_counts.reshape(nb, n_cls, 2)
    pos_cnt, neg_cnt = wc[..., 0], wc[..., 1]
    defined = (pos_cnt > 0) & (neg_cnt > 0)
    safe_pos = np.where(defined, pos_cnt, 1.0)
    safe_neg = np.where(defined, neg_cnt, 1.0)
    per_class = 0.5 * (ws[..., 0] / safe_pos + ws[..., 1] / safe_neg)
    n_def = defined.sum(axis=1)
    total = np.where(defined, per_class, 0.0).sum(axis=1)
    return np.where(n_def > 0, total / np.maximum(n_def, 1), np.nan)


def aggregate_seeds(per_seed, n_boot: int = N_BOOT, boot_seed: int = BOOT_SEED,
                    masks=None):
    """Mean over training seeds with a family-clustered bootstrap CI.

    ``per_seed`` is a list of per-pair record lists (one per training seed, all
    evaluated on the same dev pairs/families).  Each reported metric is the mean
    over seeds (NaN-aware); the 95% CI comes from resampling families (grouped
    by both source roles) and averaging over seeds within each resample.
    """
    assert per_seed, "aggregate_seeds needs >=1 seed"
    masks = tuple(MASK_TYPES if masks is None else masks)
    n_seeds = len(per_seed)
    ref = per_seed[0]
    for s, recs in enumerate(per_seed[1:], start=1):
        assert [(r["group"], r["stratum"]) for r in recs] == \
               [(r["group"], r["stratum"]) for r in ref], (
            f"seed {s} was evaluated on different pairs than seed 0")

    groups = list(dict.fromkeys(r["group"] for r in ref))
    group_idx = {g: i for i, g in enumerate(groups)}
    n_groups = len(groups)
    strata = {}
    for i, r in enumerate(ref):
        strata.setdefault(r["stratum"], []).append(i)
    all_idx = list(range(len(ref)))

    def mean_over_seeds(idx_by_seed, mask):
        vals = [_metrics(per_seed[s], idx_by_seed[s], mask) for s in range(n_seeds)]
        return {k: float(np.nanmean([v[k] for v in vals])) for k in LOSS_KEYS}, \
            vals[0]["n_defined"]

    # Precompute per-seed per-group sufficient statistics (Brier sums/counts).
    n_cls = len(ref[0]["labels"]) if ref else 0
    seed_data = []
    for recs in per_seed:
        labels = np.asarray([r["labels"] for r in recs], dtype=np.float64)
        assert labels.shape[1] == n_cls, "seeds disagree on class count"
        gid = np.asarray([group_idx[r["group"]] for r in recs], dtype=np.intp)
        seed_data.append({"recs": recs, "labels": labels, "gid": gid})

    def stats_for(idx, mask):
        """Per-seed sufficient statistics restricted to the pairs ``idx``."""
        stats = []
        for sd in seed_data:
            recs = sd["recs"]
            labels = sd["labels"][idx]
            gid = sd["gid"][idx]
            counts = _label_group_counts(labels, gid, n_groups)
            sums_a = _brier_group_sums([recs[i]["a"] for i in idx], labels,
                                       gid, n_groups)
            sums_d = _brier_group_sums([recs[i]["d"] for i in idx], labels,
                                       gid, n_groups)
            sums_b = _brier_group_sums([recs[i]["b"][mask] for i in idx],
                                       labels, gid, n_groups)
            sums_c = _brier_group_sums([recs[i]["c"][mask] for i in idx],
                                       labels, gid, n_groups)
            stats.append((counts, sums_a, sums_d, sums_b, sums_c))
        return stats

    def boot(mask, idx, group_ids):
        if n_boot <= 0 or len(group_ids) == 0:
            return {k: None for k in LOSS_KEYS}
        stats = stats_for(idx, mask)
        vals = {k: np.empty(n_boot, dtype=np.float64) for k in LOSS_KEYS}
        rng = np.random.default_rng(boot_seed)
        chunk = 128
        group_ids = np.asarray(group_ids, dtype=np.intp)
        for start in range(0, n_boot, chunk):
            nb = min(chunk, n_boot - start)
            picks = np.stack([rng.choice(len(group_ids), size=len(group_ids),
                                        replace=True)
                              for _ in range(nb)])
            W = np.zeros((nb, n_groups), dtype=np.float64)
            for row in range(nb):
                W[row, group_ids] = np.bincount(picks[row],
                                                minlength=len(group_ids))
            per_key = {k: [] for k in LOSS_KEYS}
            for counts, sums_a, sums_d, sums_b, sums_c in stats:
                wc = W @ counts
                a = _weighted_class_balanced_brier(W @ sums_a, wc)
                b = _weighted_class_balanced_brier(W @ sums_b, wc)
                c = _weighted_class_balanced_brier(W @ sums_c, wc)
                d = _weighted_class_balanced_brier(W @ sums_d, wc)
                terms = {"a": a, "b": b, "c": c, "d": d,
                         "evidence_loss": b - a, "interference": c - b,
                         "restriction_cost": c - d,
                         "interaction": (c - d) - (b - a),
                         "physical_loss": d - a}
                for k in LOSS_KEYS:
                    per_key[k].append(terms[k])
            for k in LOSS_KEYS:
                vals[k][start:start + nb] = np.nanmean(
                    np.stack(per_key[k], axis=0), axis=0)
        out = {}
        for k, arr in vals.items():
            ok = np.isfinite(arr)
            out[k] = ([float(np.percentile(arr[ok], 2.5)),
                       float(np.percentile(arr[ok], 97.5))] if ok.sum() >= 2 else None)
        return out

    def copy_ci(ci):
        return {k: (list(v) if v is not None else None) for k, v in ci.items()}

    out = {"n_seeds": n_seeds, "n_pairs": len(ref),
           "seeds": list(range(n_seeds)), "per_mask": {}}
    all_groups = list(range(n_groups))
    for mask in masks:
        overall, n_def = mean_over_seeds([all_idx] * n_seeds, mask)
        ci = boot(mask, all_idx, all_groups)
        block = {"overall": overall, "overall_ci95": copy_ci(ci),
                 "n_defined": n_def, "strata": {}}
        for name, idx in strata.items():
            m, nd = mean_over_seeds([idx] * n_seeds, mask)
            stratum_groups = list(dict.fromkeys(
                group_idx[ref[i]["group"]] for i in idx))
            sci = boot(mask, idx, stratum_groups)
            block["strata"][name] = {"n_pairs": len(idx), "metrics": m,
                                     "ci95": copy_ci(sci),
                                     "n_defined": nd}
        out["per_mask"][mask] = block

    if "orc" in masks and "rand_oc" in masks:
        def pair_stats_for(idx):
            stats = []
            for sd in seed_data:
                recs = sd["recs"]
                labels = sd["labels"][idx]
                gid = sd["gid"][idx]
                counts = _label_group_counts(labels, gid, n_groups)
                s_o = _brier_group_sums([recs[i]["c"]["orc"] for i in idx],
                                        labels, gid, n_groups)
                s_r = _brier_group_sums([recs[i]["c"]["rand_oc"] for i in idx],
                                        labels, gid, n_groups)
                stats.append((counts, s_o, s_r))
            return stats

        def location_boot(idx, group_ids):
            point = float(np.nanmean([
                _metrics(per_seed[s], idx, "rand_oc")["c"] -
                _metrics(per_seed[s], idx, "orc")["c"]
                for s in range(n_seeds)]))
            if n_boot <= 0 or len(group_ids) == 0:
                return {"value": point, "ci95": [None, None]}
            stats = pair_stats_for(idx)
            vals = np.empty(n_boot, dtype=np.float64)
            rng = np.random.default_rng(boot_seed)
            group_ids = np.asarray(group_ids, dtype=np.intp)
            chunk = 128
            for start in range(0, n_boot, chunk):
                nb = min(chunk, n_boot - start)
                picks = np.stack([rng.choice(len(group_ids), size=len(group_ids),
                                             replace=True) for _ in range(nb)])
                W = np.zeros((nb, n_groups), dtype=np.float64)
                for row in range(nb):
                    W[row, group_ids] = np.bincount(picks[row],
                                                    minlength=len(group_ids))
                diffs = []
                for counts, sums_o, sums_r in stats:
                    wc = W @ counts
                    co = _weighted_class_balanced_brier(W @ sums_o, wc)
                    cr = _weighted_class_balanced_brier(W @ sums_r, wc)
                    diffs.append(cr - co)
                vals[start:start + nb] = np.nanmean(np.stack(diffs, axis=0), axis=0)
            ok = np.isfinite(vals)
            ci = ([float(np.percentile(vals[ok], 2.5)),
                   float(np.percentile(vals[ok], 97.5))] if ok.sum() >= 2 else [None, None])
            return {"value": point, "ci95": ci}

        out["location_rand_oc_minus_orc"] = {
            "overall": location_boot(all_idx, all_groups),
            "strata": {
                name: location_boot(idx, list(dict.fromkeys(
                    group_idx[ref[i]["group"]] for i in idx)))
                for name, idx in strata.items()
            },
        }
    return out
