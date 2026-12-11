"""Fixtures F0-F10 on both backbones (parts A and B).

Each ``run_*`` function takes a wrapped backbone, shared random per-phase
parameters, a random input, the token count ``n``, and a seed, and returns a
dict ``{"pass": bool, "max_diff": float}`` (plus optional extra fields).

The equality fixtures are dtype-agnostic: run them with float64 params/weights
for the pass/fail check (identities hold to ~1e-12) and float32 for the
reported diffs.  ``FIXTURE_MODES`` lists the (adapter_mode, head_mode) combos
each fixture must run in.
"""

from __future__ import annotations

import contextlib
import copy
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .maps import init_version_map, rho_map
from .versioned import versioned_forward, versioned_states, pack_states
from .refs import ref_full_pass, ref_restricted, ref_pcdr
from .params import (PROJ_KEYS, Head, truncate_params, precompute_lora,
                     merged_cached, make_params)


def make_input(bb, seed: int, short: bool):
    """Return ``(raw, n)``: a random input and its token count."""
    g = torch.Generator().manual_seed(seed)
    if bb.kind == "beats":
        samples = 16000 if short else 160000   # 1 s vs 10 s
        raw = torch.randn(1, samples, generator=g)
        from .loaders import beats_n_tokens
        n = beats_n_tokens(1.0 if short else 10.0, bb.cfg)
        return raw, n
    raw = torch.randn(1, 3, 224, 224, generator=g)
    return raw, bb.model.patch_embed.num_patches


# ---------------------------------------------------------------- map builders

def all_reuse_map(n: int, P: int) -> torch.Tensor:
    return init_version_map(1, n, P)


def fork_everywhere_map(n: int, P: int) -> torch.Tensor:
    V = torch.zeros(1, n, P, dtype=torch.bool)
    V[:] = True
    return V


def build_stream(n: int, P: int, seed: int, fork_rate: float = 0.1,
                 claim_rate: float = 0.05, no_claim_from: int | None = None,
                 idle_phase: int | None = None, force_claim: bool = True):
    """Random 5-phase stream.  By default phase 2 always claims >=1 position
    (hiding it from phase 1).  ``no_claim_from`` disables claims for phases >=
    that value; ``idle_phase`` forces that phase to reuse everywhere (F10);
    ``force_claim=False`` disables the guaranteed phase-2 claim (F0 extra).
    """
    g = torch.Generator().manual_seed(seed)
    V = init_version_map(1, n, P)[0]
    perm = torch.randperm(n, generator=g)
    if P >= 2 and force_claim:
        V[perm[0], 0] = False
        V[perm[0], 1] = True                    # hide perm[0] from phase 1
    for p in range(2, P + 1):
        if idle_phase is not None and p == idle_phase:
            continue                            # phase p reuses everywhere
        claim_ok = (no_claim_from is None) or (p < no_claim_from)
        r = torch.rand(n, generator=g)
        fork = r < fork_rate
        claim = (r >= fork_rate) & (r < fork_rate + claim_rate)
        if p == 2 and force_claim:
            fork[perm[0]] = False
            claim[perm[0]] = False
        if not claim_ok:
            claim[:] = False
        V[fork, p - 1] = True
        V[claim, : p - 1] = False
        V[claim, p - 1] = True
    return V.unsqueeze(0)


def no_fork_map(n: int, P: int, seed: int, claim_rate: float = 0.1):
    """Reuse/claim only (no forks): each position has exactly one version."""
    g = torch.Generator().manual_seed(seed)
    V = init_version_map(1, n, P)[0]
    for p in range(2, P + 1):
        r = torch.rand(n, generator=g)
        claim = r < claim_rate
        V[claim, : p - 1] = False
        V[claim, p - 1] = True
    return V.unsqueeze(0)


def owner_from_map(V: torch.Tensor) -> torch.Tensor:
    """For a no-fork map: the single owning version of each position (1-indexed)."""
    Vn = V[0]
    return Vn.float().argmax(dim=1) + 1


def build_stream_counted(n: int, P: int, seed: int, fork_rate: float = 0.1,
                         claim_rate: float = 0.05):
    """Like build_stream but returns (V, n_forks, net_removed)."""
    g = torch.Generator().manual_seed(seed)
    V = init_version_map(1, n, P)[0]
    perm = torch.randperm(n, generator=g)
    n_forks = 0
    net_removed = 0
    if P >= 2:
        V[perm[0], 0] = False
        V[perm[0], 1] = True
    for p in range(2, P + 1):
        r = torch.rand(n, generator=g)
        fork = r < fork_rate
        claim = (r >= fork_rate) & (r < fork_rate + claim_rate)
        if p == 2:
            fork[perm[0]] = False
            claim[perm[0]] = False
        V[fork, p - 1] = True
        n_forks += int(fork.sum())
        before = V[claim, : p - 1].sum(dim=1)
        V[claim, : p - 1] = False
        V[claim, p - 1] = True
        net_removed += int((before - 1).clamp(min=0).sum())
    return V.unsqueeze(0), n_forks, net_removed


def beats_padding_mask(bb, duration: float, total: float = 10.0):
    """Patch-level padding mask for a clip of ``duration`` s padded to ``total`` s."""
    from .loaders import beats_n_tokens
    n_full = beats_n_tokens(total, bb.cfg)
    n_sig = beats_n_tokens(duration, bb.cfg)
    pad = torch.zeros(n_full, dtype=torch.bool)
    pad[n_sig:] = True
    return pad


# ------------------------------------------------------------ param helpers

def _rerandomize(bb, params, phases, seed, re_head=True, scale=0.02):
    """Copy params with the given 0-indexed phases' LoRA/register/head re-drawn.

    Registers are re-drawn from the SAME distribution as initialisation
    (``bb.register_init``): for ViT that is ``cls_token + pos_embed[0] + N(0,
    scale^2)``, for BEATs ``N(0, scale^2)`` -- NOT from ``N(0, scale^2)``
    alone (review R2 note 3).
    """
    g = torch.Generator().manual_seed(seed)
    p2 = copy.copy(params)
    loras = {k: [list(t) for t in v] for k, v in params.loras.items()}
    for key in PROJ_KEYS:
        for s in phases:
            A, B = params.loras[key][s]
            loras[key][s] = (torch.randn(A.shape, generator=g, device=A.device, dtype=A.dtype) * scale,
                             torch.randn(B.shape, generator=g, device=B.device, dtype=B.dtype) * scale)
    p2.loras = loras
    regs = [r.clone() for r in params.registers]
    for s in phases:
        regs[s] = bb.register_init(g, scale, params.registers[s].dtype)
    p2.registers = regs
    if re_head:
        heads = list(params.heads)
        for s in phases:
            h = Head(params.dim, params.num_classes).to(params.registers[0].dtype)
            with torch.no_grad():
                for par in h.parameters():
                    par.normal_(generator=g).mul_(scale)
            heads[s] = h
        p2.heads = nn.ModuleList(heads)
    return p2


def upstream_patch_states(bb, raw):
    """Unmodified upstream forward on the patch tokens (no adapters, no register).

    BEATs: ``model.extract_features(raw)`` encoder output.  ViT: timm's forward
    with the CLS token removed, built from timm modules only (``patch_embed``,
    ``pos_embed[:, 1:]``, ``pos_drop``, ``blocks``, ``norm``).  ``forward_features``
    cannot be used directly because it always prepends the CLS token and adds the
    full ``pos_embed`` (including the CLS row) to the ``[CLS; patches]`` sequence,
    so its patch states mix in the CLS token -- removing CLS changes the result.
    """
    if bb.kind == "beats":
        return bb.model.extract_features(raw)[0]
    m = bb.model
    for blk in m.blocks:
        blk.attn.fused_attn = False
    x = m.patch_embed(raw)
    x = x + m.pos_embed[:, 1:]
    x = m.pos_drop(x)
    for blk in m.blocks:
        x = blk(x)
    return m.norm(x)


# ------------------------------------------------------------------ fixtures

def run_f0(bb, params, raw, n, seed, head_mode="register"):
    P = params.P
    out = {}

    V = build_stream(n, P, seed)
    with torch.no_grad():
        z1 = versioned_forward(bb, params, raw, V, head_mode=head_mode)
        z2 = versioned_forward(bb, params, raw, V, head_mode=head_mode)
    det = max((a - b).abs().max().item() for a, b in zip(z1, z2))
    out["det_max_diff"] = det
    out["det_pass"] = (det == 0.0)

    # (b) upstream anchor: all Delta=0, registers excluded, single version.
    pz = params.__class__(P, params.rank, params.dim, params.ffn_dim,
                          params.num_classes, params.adapter_mode,
                          {k: [(torch.zeros_like(A), torch.zeros_like(B)) for A, B in v]
                           for k, v in params.loras.items()},
                          [torch.zeros_like(r) for r in params.registers],
                          nn.ModuleList([Head(params.dim, params.num_classes) for _ in range(P)]))
    V1 = all_reuse_map(n, P)
    with torch.no_grad():
        x, _, _, _, _, n_patch = versioned_states(bb, pz, raw, V1, n_reg=0)
        upstream = upstream_patch_states(bb, raw)
    d_anchor = (x[:n_patch].unsqueeze(0) - upstream).abs().max().item()
    out["anchor_max_diff"] = d_anchor
    out["anchor_pass"] = d_anchor <= 1e-6

    # (b-extra) no-claim map -> phase 1 output equals ref_full_pass(1).
    V_vis = build_stream(n, P, seed, claim_rate=0.0, force_claim=False)
    with torch.no_grad():
        z = versioned_forward(bb, params, raw, V_vis, head_mode=head_mode)
        ref = ref_full_pass(bb, params, raw, 1, head_mode=head_mode)
    d_b = (z[0] - ref).abs().max().item()
    out["restricted_max_diff"] = d_b
    out["restricted_pass"] = d_b <= 1e-6

    # (c) perturbing masked / invisible positions leaves phase-1 outputs unchanged.
    V_c = build_stream(n, P, seed, fork_rate=0.05, claim_rate=0.2)
    with torch.no_grad():
        z_base = versioned_forward(bb, params, raw, V_c, head_mode=head_mode)
    Vn = V_c[0]
    rho = rho_map(Vn.unsqueeze(0))[0][:, 0]
    invisible = (rho == -1).nonzero(as_tuple=True)[0]
    h0, _, _ = bb.front_end(raw)
    d = h0.shape[-1]
    pert = torch.zeros(1, n, d, device=raw.device, dtype=raw.dtype)
    if invisible.numel():
        pert[0, invisible] = torch.randn(invisible.numel(), d, device=raw.device, dtype=raw.dtype)
    with torch.no_grad():
        z_pert_pos = versioned_forward(bb, params, raw, V_c, perturb=pert, head_mode=head_mode)
    d_pos = (z_base[0] - z_pert_pos[0]).abs().max().item()

    params2 = _rerandomize(bb, params, list(range(1, P)), seed + 777, re_head=False)
    with torch.no_grad():
        z_pert_reg = versioned_forward(bb, params2, raw, V_c, head_mode=head_mode)
    d_reg = (z_base[0] - z_pert_reg[0]).abs().max().item()

    out["perturb_max_diff"] = max(d_pos, d_reg)
    out["perturb_pass"] = (d_pos == 0.0) and (d_reg == 0.0)
    out["pass"] = out["det_pass"] and out["anchor_pass"] and out["restricted_pass"] and out["perturb_pass"]
    out["max_diff"] = max(det, d_anchor, d_b, d_pos, d_reg)
    return out


def run_f1(bb, params, raw, n, seed, head_mode="register"):
    V = build_stream(n, params.P, seed)
    with torch.no_grad():
        z = versioned_forward(bb, params, raw, V, head_mode=head_mode)
        diffs = []
        for q in range(1, params.P + 1):
            rr = ref_restricted(bb, params, raw, V, q, head_mode=head_mode)
            diffs.append((z[q - 1] - rr).abs().max().item())
    d = max(diffs)
    return {"pass": d <= 1e-5, "max_diff": d, "per_q": diffs}


def run_f2(bb, params, raw, n, seed, head_mode="register"):
    V = all_reuse_map(n, params.P)
    with torch.no_grad():
        z = versioned_forward(bb, params, raw, V, head_mode=head_mode)
        ref = ref_full_pass(bb, params, raw, 1, head_mode=head_mode)
    d = (z[0] - ref).abs().max().item()
    return {"pass": d <= 1e-6, "max_diff": d}


def run_f3(bb, params, raw, n, seed, head_mode="register"):
    V = fork_everywhere_map(n, params.P)
    with torch.no_grad():
        z = versioned_forward(bb, params, raw, V, head_mode=head_mode)
        diffs = []
        for p in range(1, params.P + 1):
            ref = ref_full_pass(bb, params, raw, p, head_mode=head_mode)
            diffs.append((z[p - 1] - ref).abs().max().item())
    d = max(diffs)
    return {"pass": d <= 1e-5, "max_diff": d, "per_phase": diffs}


def run_f4(bb, params, raw, n, seed, head_mode="register"):
    V = no_fork_map(n, params.P, seed)
    owner = owner_from_map(V)
    with torch.no_grad():
        z = versioned_forward(bb, params, raw, V, head_mode=head_mode)
        rp = ref_pcdr(bb, params, raw, owner, params.P, head_mode=head_mode)
        diffs = [(z[p - 1] - rp[p - 1]).abs().max().item() for p in range(1, params.P + 1)]
    d = max(diffs)
    return {"pass": d <= 1e-5, "max_diff": d, "per_phase": diffs}


def run_f5(bb, params, raw, n, seed, head_mode="register", n_iters=10):
    q = 2
    V = build_stream(n, params.P, seed)
    with torch.no_grad():
        zq = versioned_forward(bb, params, raw, V, head_mode=head_mode)[q - 1]
    diffs = []
    bitwise = 0
    for t in range(n_iters):
        p2 = _rerandomize(bb, params, list(range(q, params.P)), seed + 1000 + t)
        with torch.no_grad():
            zt = versioned_forward(bb, p2, raw, V, head_mode=head_mode)[q - 1]
        diffs.append((zt - zq).abs().max().item())
        if torch.equal(zt, zq):
            bitwise += 1
    d = max(diffs)
    rate = bitwise / n_iters
    return {"pass": d <= 1e-6, "max_diff": d, "bitwise_rate": rate}


def run_f6(bb, params, raw, n, seed, head_mode="register"):
    q = 2
    V = build_stream(n, params.P, seed, no_claim_from=q + 1)
    V_q = V[:, :, :q].clone()                     # map restricted to <= q
    params_q = truncate_params(params, q)         # a genuine end-of-phase-q model (P=q)
    with torch.no_grad():
        z = versioned_forward(bb, params, raw, V, head_mode=head_mode)
        zq_snap = versioned_forward(bb, params_q, raw, V_q, head_mode=head_mode)
    d = (z[q - 1] - zq_snap[q - 1]).abs().max().item()
    return {"pass": d <= 1e-6, "max_diff": d}


def run_f7(bb, params, raw, n, seed):
    P = params.P
    out = {}
    V = build_stream(n, P, seed, fork_rate=0.05, claim_rate=0.2)
    h0, pad, positions = bb.front_end(raw)
    Vn = V[0]
    pos, vers, is_reg, allowed, n_patch = pack_states(Vn, pad[0], P)

    # (a) exactly one key per visible position per query; visibility derived
    #     independently (brute force from V), not via rho_map/pack_states.
    ok = True
    for r in range(1, P + 1):
        row = allowed[r - 1]
        if int(row[n_patch:].sum()) != 1:
            ok = False
        for k in range(n):
            vis = any(bool(Vn[k, s - 1]) for s in range(1, r + 1))
            cnt = int(row[(pos == k)].sum())
            if cnt != (1 if vis else 0):
                ok = False
        nvis = sum(1 for k in range(n) if any(bool(Vn[k, s - 1]) for s in range(1, r + 1)))
        if int(row.sum()) != nvis + 1:
            ok = False
    out["mask_pass"] = ok

    # (b) permutation invariance of the gated bias used inside the pass (BEATs).
    if bb.kind == "beats":
        Vf = build_stream(n, P, seed, claim_rate=0.0)
        pos, vers, is_reg, allowed, n_patch = pack_states(Vf[0], pad[0], P)
        N = pos.numel()
        d = bb.dim
        x = torch.empty((N, d), device=h0.device, dtype=h0.dtype)
        x[:n_patch] = h0[0, pos[:n_patch]]
        for s in range(1, P + 1):
            x[n_patch + (s - 1)] = params.registers[s - 1].to(x.dtype)
        Wq, bq = bb.proj(0, "q")
        q = F.linear(x, Wq, bq)
        q_bh = q.view(1, N, bb.num_heads, bb.head_dim).permute(0, 2, 1, 3)
        q_s = q_bh * bb.scale
        q_s = q_s * (1.0 / bb.alpha)
        bias1 = bb.attention_bias(0, pos, pos, q_s)     # [1, H, N, N]
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(N, generator=g)
        pos2 = pos[perm]
        q_s2 = q_s[:, :, perm, :]
        bias2 = bb.attention_bias(0, pos2, pos2, q_s2)
        ref = bias1[:, :, perm][:, :, :, perm]
        diff = (bias2 - ref).abs().max().item()
        out["bias_perm_max_diff"] = diff
        out["bias_perm_pass"] = (diff == 0.0)
    else:
        out["bias_perm_pass"] = True
        out["bias_perm_max_diff"] = 0.0

    out["pass"] = out["mask_pass"] and out["bias_perm_pass"]
    out["max_diff"] = out.get("bias_perm_max_diff", 0.0)
    return out


def _params_to(params, device, dtype):
    from .params import CowParams
    loras = {k: [(A.to(device, dtype), B.to(device, dtype)) for A, B in v]
             for k, v in params.loras.items()}
    regs = [r.to(device, dtype) for r in params.registers]
    heads = nn.ModuleList([h.to(device, dtype) for h in params.heads])
    return CowParams(params.P, params.rank, params.dim, params.ffn_dim, params.num_classes,
                     params.adapter_mode, loras, regs, heads)


@contextlib.contextmanager
def fp64_gelu_override(bb):
    """Make the MLP activation dtype-preserving for fp64 fixture runs.

    The vendored BEATs GELU is ``F.gelu(x.float()).type_as(x)`` (fp32 even when
    the model runs in fp64), which leaves a ~1e-9 residual instead of the
    ~1e-15 the fp64 pass/fail check expects.  During fp64 runs we override the
    activation on both the versioned and reference paths with a dtype-preserving
    ``F.gelu``: ``Backbone.act`` (used by ``versioned.py`` and the state-by-state
    references) and each BEATs encoder layer's ``activation_fn`` (used by
    ``ref_full_pass``, which runs the real backbone layers).  Production
    fp32/bf16 behaviour is unchanged: the override is a no-op unless the model
    is float64, and it restores everything on exit.
    """
    model = bb.model
    if next(model.parameters()).dtype != torch.float64:
        yield
        return
    saved_act = bb.act
    saved_layer_fns = None
    bb.act = lambda x: F.gelu(x)                       # dtype-preserving
    if bb.kind == "beats":
        layers = bb.model.encoder.layers
        saved_layer_fns = [l.activation_fn for l in layers]
        for l in layers:
            l.activation_fn = lambda x: F.gelu(x)
    try:
        yield
    finally:
        bb.act = saved_act
        if saved_layer_fns is not None:
            for l, fn in zip(bb.model.encoder.layers, saved_layer_fns):
                l.activation_fn = fn


def _frozen_encoder(bb, h0):
    """Frozen-backbone W0 full pass over the T1 input ``h0`` ``[B, n, d]``.

    No adapters, no registers, batch 1.  This is the F8 latency/memory ratio
    denominator (the "W0 full pass"; the fp32 front end is shared with every
    versioned config and runs once per input, see ``measure_f8_latency``).
    """
    if bb.kind == "beats":
        x = h0.transpose(0, 1)                     # [T, B, C]
        pos_bias = None
        for i, layer in enumerate(bb.model.encoder.layers):
            x, _, pos_bias = layer(x, need_weights=False, pos_bias=pos_bias)
        return x.transpose(0, 1)                   # [B, n, d]
    x = h0
    for blk in bb.model.blocks:
        x = blk(x)
    return bb.model.norm(x)


def _params_bytes(bb, params, dtype):
    """Persistent parameter bytes (backbone + adapters + registers + heads).

    Computed analytically (numel x element size); the frozen backbone's LoRA /
    register / head tensors are counted by the callers that pass them.
    """
    es = torch.tensor([], dtype=dtype).element_size()
    total = sum(p.numel() for p in bb.model.parameters()) * es
    if params is not None:
        for key in PROJ_KEYS:
            for A, B in params.loras[key]:
                total += (A.numel() + B.numel()) * es
        for r in params.registers:
            total += r.numel() * es
        for h in params.heads:
            for p in h.parameters():
                total += p.numel() * es
    return total


def _merge_workspace_bytes(bb, params, device, merge_mode):
    """Z4 "workspace": peak bytes of the transient LoRA-merge buffers.

    ``merged`` mode materialises ``W0 + sum(BA)`` per (layer, key, version),
    held one layer at a time (all layers have the same shapes, so layer 0 is
    representative).  ``onthefly`` keeps W0 and applies ``B(A(x))``; its only
    extra allocation is the precomputed ``B @ A`` cache shared across layers.
    """
    torch.cuda.reset_peak_memory_stats(device)
    lora_cache = precompute_lora(params)
    if merge_mode == "onthefly":
        return torch.cuda.max_memory_allocated(device)
    for key in PROJ_KEYS:
        W0, _ = bb.proj(0, key)
        for s in range(1, params.P + 1):
            merged_cached(params, key, W0, s, lora_cache)
    return torch.cuda.max_memory_allocated(device)


def _time_fn(fn, device, n_warmup, n_iter):
    """Return ``(p50, p95)`` seconds over ``n_iter`` timed runs of ``fn()``."""
    for _ in range(n_warmup):
        fn()
        torch.cuda.synchronize(device)
    ts = []
    for _ in range(n_iter):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize(device)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2], ts[int(0.95 * (len(ts) - 1))]


# The frozen baseline (the ratio denominator) is fast, so it gets the full
# >=200 timed iterations the latency rule asks for.  The versioned configs run
# the naive (unoptimized) dense pass, which is ~40-150x slower than the frozen
# backbone, so they use the caller-supplied n_iter (30 in the full run).
_FROZEN_ITERS = 200
_FROZEN_WARMUP = 10


def measure_f8_latency(bb, params, raw, n, n_iter=30, n_warmup=5):
    """F8 latency/memory sweep on the (single visible) GPU ``cuda:0``.

    Returns a list of CSV row dicts.  Errors raise (no silent failure): a
    measurement problem fails the fixture.  "No GPU available" is reported by
    the caller as a distinct status, not here.

    Notes on what is measured (kept in the CSV header comment too):
    - Latency is the **transformer only** (post front end): the front end runs
      once per input in fp32 (BEATs kaldi fbank rfft has no bf16) and is
      bit-identical for the frozen baseline and every versioned config, so the
      transformer-only p95 ratio is a conservative upper bound on the
      end-to-end ratio.  The timed dtype (fp32 / bf16) is the `dtype` column.
    - Memory, per Z4, three separate quantities:
      * params_bytes: persistent parameters (analytic, numel x element size);
      * workspace_bytes: transient LoRA-merge buffers (see _merge_workspace);
      * peak_memory_bytes: torch.cuda.max_memory_allocated over one forward;
      * activations_bytes = peak_memory_bytes - workspace_bytes.
    """
    device = torch.device("cuda:0")                # visible ordinal, not the
    # physical nvidia-smi index (CUDA_VISIBLE_DEVICES maps physical -> cuda:0).
    orig_device = next(bb.model.parameters()).device
    orig_dtype = next(bb.model.parameters()).dtype

    try:
        # Build the reference params while the backbone is still on CPU:
        # make_params (and ViT's register_init, which reads cls_token /
        # pos_embed) creates CPU tensors; they are moved per config by
        # _params_to.
        p_cpu = {P_: make_params(bb, P_, 16, 4, "cumulative", 0) for P_ in (2, 3, 5)}
        dtypes = ((torch.float32, "float32"), (torch.bfloat16, "bfloat16"))
        rows = []

        bb.model.to(device)
        bb.model.float()                           # front end runs in fp32
        raw_g = raw.float().to(device)
        h0_fp32, _, _ = bb.front_end(raw_g)        # computed once, in fp32

        # Frozen-backbone baseline (denominator), per dtype (>=200 timed iters).
        frozen = {}
        for dtype, dname in dtypes:
            bb.model.to(dtype)
            h0_d = h0_fp32.to(dtype)
            p50, p95 = _time_fn(lambda: _frozen_encoder(bb, h0_d), device,
                                _FROZEN_WARMUP, _FROZEN_ITERS)
            frozen[dname] = (p50, p95)
            torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad():
                _frozen_encoder(bb, h0_d)
            peak = torch.cuda.max_memory_allocated(device)
            rows.append({
                "backbone": bb.kind, "dtype": dname, "merge_mode": "frozen",
                "F": "frozen", "P": "frozen",
                "p50_s": p50, "p95_s": p95, "p95_ratio_vs_frozen": None,
                "pass_latency_1p3x": None,
                "params_bytes": _params_bytes(bb, None, dtype),
                "activations_bytes": peak,
                "workspace_bytes": 0,
                "peak_memory_bytes": peak,
            })
            bb.model.float()

        for F_ in (0, 2, 4, 8, 16, 32):
            for P_ in (2, 3, 5):
                V = init_version_map(1, n, P_)
                if F_ > 0:
                    gg = torch.Generator().manual_seed(0)
                    for p in range(2, P_ + 1):
                        perm = torch.randperm(n, generator=gg)
                        V[0, perm[:F_], p - 1] = True
                V = V.to(device)
                for dtype, dname in dtypes:
                    bb.model.to(dtype)
                    h0_d = h0_fp32.to(dtype)
                    p_dev = _params_to(p_cpu[P_], device, dtype)
                    pbytes = _params_bytes(bb, p_dev, dtype)
                    for merge_mode in ("merged", "onthefly"):
                        ws = _merge_workspace_bytes(bb, p_dev, device, merge_mode)
                        torch.cuda.reset_peak_memory_stats(device)
                        with torch.no_grad():
                            versioned_forward(bb, p_dev, raw_g, V,
                                              merge_mode=merge_mode, h0=h0_d)
                        peak = torch.cuda.max_memory_allocated(device)
                        p50, p95 = _time_fn(
                            lambda: versioned_forward(bb, p_dev, raw_g, V,
                                                      merge_mode=merge_mode, h0=h0_d),
                            device, n_warmup, n_iter)
                        fp50, fp95 = frozen[dname]
                        rows.append({
                            "backbone": bb.kind, "dtype": dname,
                            "merge_mode": merge_mode, "F": F_, "P": P_,
                            "p50_s": p50, "p95_s": p95,
                            "p95_ratio_vs_frozen": p95 / fp95,
                            "pass_latency_1p3x": (p95 / fp95) <= 1.3,
                            "params_bytes": pbytes,
                            "activations_bytes": peak - ws,
                            "workspace_bytes": ws,
                            "peak_memory_bytes": peak,
                        })
                bb.model.float()
        return rows
    finally:
        bb.model.to(orig_device).to(orig_dtype)


_LATENCY_CACHE: dict = {}


def _f8_latency_once(bb, params, raw, n, n_iter, n_warmup):
    """Measure F8 latency once per backbone (it is seed-independent)."""
    key = bb.kind
    if key in _LATENCY_CACHE:
        return _LATENCY_CACHE[key]
    if not torch.cuda.is_available():
        res = (None, "no_gpu_available")
    else:
        rows = measure_f8_latency(bb, params, raw, n, n_iter, n_warmup)
        res = (rows, "measured")
    _LATENCY_CACHE[key] = res
    return res


def run_f8(bb, params, raw, n, seed, n_iter=30, n_warmup=5):
    P = params.P
    V, n_forks, net_removed = build_stream_counted(n, P, seed)
    h0, pad, positions = bb.front_end(raw)
    pos, vers, is_reg, allowed, n_patch = pack_states(V[0], pad[0], P)
    measured = n_patch + P
    formula = n + n_forks - net_removed + P
    count_pass = (measured == formula)
    latency, status = _f8_latency_once(bb, params, raw, n, n_iter, n_warmup)
    return {
        "pass": count_pass,
        "max_diff": float(measured != formula),
        "count_pass": count_pass,
        "count": {"measured": measured, "formula": formula,
                  "n_forks": n_forks, "net_removed": net_removed},
        "latency_status": status,
        "latency_rows": latency,
    }


def run_f9(bb, params, raw, n, seed, head_mode="register"):
    P = params.P
    V = build_stream(n, P, seed)
    g = torch.Generator().manual_seed(seed + 999)
    j = int(torch.randint(0, n, (1,), generator=g))
    fork_phase = 4
    V_fork = V.clone()
    V_fork[0, j, fork_phase - 1] = True
    with torch.no_grad():
        zf = versioned_forward(bb, params, raw, V_fork, head_mode=head_mode)
        zr = versioned_forward(bb, params, raw, V, head_mode=head_mode)
    diffs = [(zf[p - 1] - zr[p - 1]).abs().max().item() for p in range(1, fork_phase)]
    d = max(diffs)
    return {"pass": d <= 1e-6, "max_diff": d, "forked_pos": j, "older_phases": diffs}


def run_f10(bb, params, raw, n, seed, n_iters=10):
    P = params.P
    p = 3
    V = build_stream(n, P, seed, idle_phase=p)
    with torch.no_grad():
        z_base = versioned_forward(bb, params, raw, V)[p - 1]
    recorded = {}
    for scale in (0.02, 1.0):
        changes = []
        for t in range(n_iters):
            p2 = _rerandomize(bb, params, [p - 1], seed + 2000 + t, re_head=False, scale=scale)
            with torch.no_grad():
                zt = versioned_forward(bb, p2, raw, V)[p - 1]
            changes.append((zt - z_base).abs().max().item())
        recorded[str(scale)] = {"max_change": max(changes),
                                "mean_change": float(torch.tensor(changes).mean().item())}
    return {"pass": True, "max_diff": recorded["0.02"]["max_change"], "recorded": recorded}


def run_padding(bb, params, raw, n, seed):
    """BEATs padding: padded positions create no state and are never read.

    ``raw``/``n`` are unused (this builds its own 8 s->10 s padded input)."""
    if bb.kind != "beats":
        return {"pass": True, "max_diff": 0.0, "n_patch": None}
    duration = 8.0
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn(1, int(8 * 16000), generator=g)
    raw = F.pad(raw, (0, int(2 * 16000)))          # zero-pad to 10 s
    pad = beats_padding_mask(bb, duration)          # [n_full]
    n = pad.numel()
    V = all_reuse_map(n, params.P)
    with torch.no_grad():
        z_base = versioned_forward(bb, params, raw, V, pad=pad.unsqueeze(0))
    h0, _, _ = bb.front_end(raw)
    pos, vers, is_reg, allowed, n_patch = pack_states(V[0], pad, params.P)
    ok = (n_patch == int((~pad).sum()))
    d = bb.dim
    pert = torch.zeros(1, n, d, device=raw.device, dtype=raw.dtype)
    if int(pad.sum()):
        pert[0, pad] = torch.randn(int(pad.sum()), d, device=raw.device, dtype=raw.dtype)
    with torch.no_grad():
        z_pert = versioned_forward(bb, params, raw, V, pad=pad.unsqueeze(0), perturb=pert)
    dpos = max((a - b).abs().max().item() for a, b in zip(z_base, z_pert))
    return {"pass": ok and dpos == 0.0, "max_diff": dpos, "n_patch": n_patch,
            "n_sig": int((~pad).sum())}


FIXTURES = {
    "F0": run_f0, "F1": run_f1, "F2": run_f2, "F3": run_f3, "F4": run_f4,
    "F5": run_f5, "F6": run_f6, "F7": run_f7, "F8": run_f8, "F9": run_f9,
    "F10": run_f10, "PAD": run_padding,
}

# (adapter_mode, head_mode) combos each fixture must run in.
# F0/F2/F3/F4 run in both head modes (the full-pass / PCDR references support a
# pool head); F7/F8/F10/PAD are register-headed only.
FIXTURE_MODES = {
    "F0": [("cumulative", "register"), ("cumulative", "pool"),
           ("own", "register"), ("own", "pool")],
    "F1": [("cumulative", "register"), ("cumulative", "pool"),
           ("own", "register"), ("own", "pool")],
    "F2": [("cumulative", "register"), ("cumulative", "pool"),
           ("own", "register"), ("own", "pool")],
    "F3": [("cumulative", "register"), ("cumulative", "pool"),
           ("own", "register"), ("own", "pool")],
    "F4": [("cumulative", "register"), ("cumulative", "pool"),
           ("own", "register"), ("own", "pool")],
    "F5": [("cumulative", "register"), ("cumulative", "pool"),
           ("own", "register"), ("own", "pool")],
    "F6": [("cumulative", "register"), ("cumulative", "pool"),
           ("own", "register"), ("own", "pool")],
    "F7": [("cumulative", None)],
    "F8": [("cumulative", None)],
    "F9": [("cumulative", "register"), ("cumulative", "pool"),
           ("own", "register"), ("own", "pool")],
    "F10": [("cumulative", None)],
    "PAD": [("cumulative", None)],
}

# Equality fixtures: float64 is the pass/fail dtype; fp32 reported alongside.
FP64_FIXTURES = {"F0", "F1", "F2", "F3", "F4", "F5", "F6", "F9"}
