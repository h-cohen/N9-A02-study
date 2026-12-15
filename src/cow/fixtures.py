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


# ============================================================================
# Packed-pass fixtures (E02b_packed): same F0-F10 + PAD on the packed pass,
# plus the four R2 reader-specific tests.  References stay versioned.py/refs.py
# and the independent state-by-state packed_ref.py.
# ============================================================================

from .packed import (packed_forward, packed_states, pack_states_packed,
                     fixed_reads, build_packed_weights)
from .packed_ref import ref_reader_specific


def run_f0_packed(bb, params, raw, n, seed, head_mode="register"):
    P = params.P
    out = {}

    V = build_stream(n, P, seed)
    with torch.no_grad():
        z1 = packed_forward(bb, params, raw, V, head_mode=head_mode)
        z2 = packed_forward(bb, params, raw, V, head_mode=head_mode)
    det = max((a - b).abs().max().item() for a, b in zip(z1, z2))
    out["det_max_diff"] = det
    out["det_pass"] = (det == 0.0)

    # (b) upstream anchor: zero adapters, no registers, single version.
    pz = params.__class__(P, params.rank, params.dim, params.ffn_dim,
                          params.num_classes, params.adapter_mode,
                          {k: [(torch.zeros_like(A), torch.zeros_like(B)) for A, B in v]
                           for k, v in params.loras.items()},
                          [torch.zeros_like(r) for r in params.registers],
                          nn.ModuleList([Head(params.dim, params.num_classes) for _ in range(P)]))
    V1 = all_reuse_map(n, P)
    with torch.no_grad():
        x, meta = packed_states(bb, pz, raw, V1, n_reg=0)
        upstream = upstream_patch_states(bb, raw)
    patch_x = x[~meta.is_reg]
    d_anchor = (patch_x.unsqueeze(0) - upstream).abs().max().item()
    out["anchor_max_diff"] = d_anchor
    out["anchor_pass"] = d_anchor <= 1e-6

    V_vis = build_stream(n, P, seed, claim_rate=0.0, force_claim=False)
    with torch.no_grad():
        z = packed_forward(bb, params, raw, V_vis, head_mode=head_mode)
        ref = ref_full_pass(bb, params, raw, 1, head_mode=head_mode)
    d_b = (z[0] - ref).abs().max().item()
    out["restricted_max_diff"] = d_b
    out["restricted_pass"] = d_b <= 1e-6

    V_c = build_stream(n, P, seed, fork_rate=0.05, claim_rate=0.2)
    with torch.no_grad():
        z_base = packed_forward(bb, params, raw, V_c, head_mode=head_mode)
    Vn = V_c[0]
    rho = rho_map(Vn.unsqueeze(0))[0][:, 0]
    invisible = (rho == -1).nonzero(as_tuple=True)[0]
    h0, _, _ = bb.front_end(raw)
    d = h0.shape[-1]
    pert = torch.zeros(1, n, d, device=raw.device, dtype=raw.dtype)
    if invisible.numel():
        pert[0, invisible] = torch.randn(invisible.numel(), d, device=raw.device, dtype=raw.dtype)
    with torch.no_grad():
        z_pert_pos = packed_forward(bb, params, raw, V_c, perturb=pert, head_mode=head_mode)
    d_pos = (z_base[0] - z_pert_pos[0]).abs().max().item()

    params2 = _rerandomize(bb, params, list(range(1, P)), seed + 777, re_head=False)
    with torch.no_grad():
        z_pert_reg = packed_forward(bb, params2, raw, V_c, head_mode=head_mode)
    d_reg = (z_base[0] - z_pert_reg[0]).abs().max().item()

    out["perturb_max_diff"] = max(d_pos, d_reg)
    out["perturb_pass"] = (d_pos == 0.0) and (d_reg == 0.0)
    out["pass"] = (out["det_pass"] and out["anchor_pass"] and
                   out["restricted_pass"] and out["perturb_pass"])
    out["max_diff"] = max(det, d_anchor, d_b, d_pos, d_reg)
    return out


def run_f1_packed(bb, params, raw, n, seed, head_mode="register"):
    V = build_stream(n, params.P, seed)
    with torch.no_grad():
        z = packed_forward(bb, params, raw, V, head_mode=head_mode)
        diffs = []
        for q in range(1, params.P + 1):
            rr = ref_restricted(bb, params, raw, V, q, head_mode=head_mode)
            diffs.append((z[q - 1] - rr).abs().max().item())
    d = max(diffs)
    return {"pass": d <= 1e-5, "max_diff": d, "per_q": diffs}


def run_f2_packed(bb, params, raw, n, seed, head_mode="register"):
    V = all_reuse_map(n, params.P)
    with torch.no_grad():
        z = packed_forward(bb, params, raw, V, head_mode=head_mode)
        ref = ref_full_pass(bb, params, raw, 1, head_mode=head_mode)
    d = (z[0] - ref).abs().max().item()
    return {"pass": d <= 1e-6, "max_diff": d}


def run_f3_packed(bb, params, raw, n, seed, head_mode="register"):
    V = fork_everywhere_map(n, params.P)
    with torch.no_grad():
        z = packed_forward(bb, params, raw, V, head_mode=head_mode)
        diffs = []
        for p in range(1, params.P + 1):
            ref = ref_full_pass(bb, params, raw, p, head_mode=head_mode)
            diffs.append((z[p - 1] - ref).abs().max().item())
    d = max(diffs)
    return {"pass": d <= 1e-5, "max_diff": d, "per_phase": diffs}


def run_f4_packed(bb, params, raw, n, seed, head_mode="register"):
    V = no_fork_map(n, params.P, seed)
    owner = owner_from_map(V)
    with torch.no_grad():
        z = packed_forward(bb, params, raw, V, head_mode=head_mode)
        rp = ref_pcdr(bb, params, raw, owner, params.P, head_mode=head_mode)
        diffs = [(z[p - 1] - rp[p - 1]).abs().max().item() for p in range(1, params.P + 1)]
    d = max(diffs)
    return {"pass": d <= 1e-5, "max_diff": d, "per_phase": diffs}


def run_f5_packed(bb, params, raw, n, seed, head_mode="register", n_iters=10):
    q = 2
    V = build_stream(n, params.P, seed)
    with torch.no_grad():
        zq = packed_forward(bb, params, raw, V, head_mode=head_mode)[q - 1]
    diffs = []
    bitwise = 0
    for t in range(n_iters):
        p2 = _rerandomize(bb, params, list(range(q, params.P)), seed + 1000 + t)
        with torch.no_grad():
            zt = packed_forward(bb, p2, raw, V, head_mode=head_mode)[q - 1]
        diffs.append((zt - zq).abs().max().item())
        if torch.equal(zt, zq):
            bitwise += 1
    d = max(diffs)
    return {"pass": d <= 1e-6, "max_diff": d, "bitwise_rate": bitwise / n_iters}


def run_f6_packed(bb, params, raw, n, seed, head_mode="register"):
    q = 2
    V = build_stream(n, params.P, seed, no_claim_from=q + 1)
    V_q = V[:, :, :q].clone()
    params_q = truncate_params(params, q)
    with torch.no_grad():
        z = packed_forward(bb, params, raw, V, head_mode=head_mode)
        zq_snap = versioned_forward(bb, params_q, raw, V_q, head_mode=head_mode)
    d = (z[q - 1] - zq_snap[q - 1]).abs().max().item()
    return {"pass": d <= 1e-6, "max_diff": d}


def run_f7_packed(bb, params, raw, n, seed):
    P = params.P
    out = {}
    V = build_stream(n, P, seed, fork_rate=0.05, claim_rate=0.2)
    h0, pad, positions = bb.front_end(raw)
    meta = pack_states_packed(V[0], pad[0], P)
    Vn = V[0]

    # (a) one key per visible position per query, latest rule, plus own reg.
    ok = True
    for r in range(1, P + 1):
        keys = meta.key_idx[r - 1]
        key_pos = meta.positions[keys]
        if int((key_pos == -1).sum()) != 1:
            ok = False
        for k in range(n):
            vis = any(bool(Vn[k, s - 1]) for s in range(1, r + 1))
            cnt = int((key_pos == k).sum())
            if cnt != (1 if vis else 0):
                ok = False
            if vis:
                # producer version must be the latest visible <= r
                versions_k = [int(meta.versions[j]) for j in keys.tolist()
                              if int(meta.positions[j]) == k]
                if len(versions_k) != 1:
                    ok = False
                else:
                    lat = max(s for s in range(1, r + 1) if bool(Vn[k, s - 1]))
                    if versions_k[0] != lat:
                        ok = False
        nvis = sum(1 for k in range(n)
                   if any(bool(Vn[k, s - 1]) for s in range(1, r + 1)))
        if int(key_pos.numel()) != nvis + 1:
            ok = False
    out["mask_pass"] = ok

    # (b) relative bias permutation invariance through the packed pass: run the
    # actual packed attention twice with an internal permutation of states
    # inside each version block, capture the bias from the packed pass and
    # align it back to the canonical state order.
    if bb.kind == "beats":
        Vf = build_stream(n, P, seed, claim_rate=0.0)
        padf = torch.zeros(n, dtype=torch.bool)
        records = {}
        current = {"tag": None}
        orig_raw = bb.raw_relative_bias

        def _record_raw(q_pos, k_pos):
            bias = orig_raw(q_pos, k_pos)
            if bias is not None:
                records.setdefault(current["tag"], []).append(
                    (q_pos.clone(), k_pos.clone(), bias.detach().clone()))
            return bias

        bb.raw_relative_bias = _record_raw
        try:
            with torch.no_grad():
                current["tag"] = "canon"
                _, meta1 = packed_states(bb, params, raw, Vf, pad=padf)
                current["tag"] = "perm"
                _, meta2 = packed_states(bb, params, raw, Vf, pad=padf,
                                         permute_seed=seed + 4242)
        finally:
            bb.raw_relative_bias = orig_raw

        def _state_ids(m):
            return [(int(m.positions[i]), int(m.versions[i]), bool(m.is_reg[i]))
                    for i in range(m.N)]

        ids1, ids2 = _state_ids(meta1), _state_ids(meta2)
        max_diff = 0.0
        compared = 0
        # Compare per (layer, phase) using the exact record order of phases
        # that call attention_bias in _packed_attention.
        def _called_phases(m):
            st, en = m.starts.tolist(), m.ends.tolist()
            return [r for r in range(P)
                    if en[r] > st[r] and m.key_idx[r].numel() > 0]

        phases = _called_phases(meta1)
        assert phases == _called_phases(meta2)
        for layer in range(bb.num_layers):
            rec1 = records["canon"][layer * len(phases):(layer + 1) * len(phases)]
            rec2 = records["perm"][layer * len(phases):(layer + 1) * len(phases)]
            assert len(rec1) == len(phases) == len(rec2)
            for r, (qpos1, kpos1, b1), (qpos2, kpos2, b2) in zip(phases, rec1, rec2):
                sa, sb = int(meta1.starts[r]), int(meta1.ends[r])
                sa2, sb2 = int(meta2.starts[r]), int(meta2.ends[r])
                qids1 = ids1[sa:sb]
                k_ids1 = [ids1[j] for j in meta1.key_idx[r].tolist()]
                qids2 = ids2[sa2:sb2]
                k_ids2 = [ids2[j] for j in meta2.key_idx[r].tolist()]
                qmap = {sid: i for i, sid in enumerate(qids2)}
                kmap = {sid: i for i, sid in enumerate(k_ids2)}
                rperm = torch.tensor([qmap[s] for s in qids1], dtype=torch.long)
                cperm = torch.tensor([kmap[s] for s in k_ids1], dtype=torch.long)
                aligned = b2.index_select(1, rperm).index_select(2, cperm)
                d = (b1 - aligned).abs().max().item()
                max_diff = max(max_diff, d)
                compared += 1
        out["bias_perm_max_diff"] = max_diff
        out["bias_perm_pass"] = (max_diff == 0.0) and compared > 0
        out["bias_perm_calls_compared"] = compared
    else:
        out["bias_perm_pass"] = True
        out["bias_perm_max_diff"] = 0.0

    out["pass"] = out["mask_pass"] and out["bias_perm_pass"]
    out["max_diff"] = out.get("bias_perm_max_diff", 0.0)
    return out


def _front_end_params_numel(bb):
    if bb.kind == "beats":
        m = bb.model
        mods = [m.patch_embedding, m.layer_norm, m.post_extract_proj,
                m.encoder.pos_conv, m.encoder.layer_norm]
    else:
        m = bb.model
        mods = [m.patch_embed]
    seen = set()
    total = 0
    for mod in mods:
        for p in mod.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
    if bb.kind == "vit":
        total += bb.model.pos_embed[:, 1:].numel()
    return total


def _projection_numel(bb):
    total = 0
    for layer in range(bb.num_layers):
        for key in PROJ_KEYS:
            W, b = bb.proj(layer, key)
            total += W.numel() + (b.numel() if b is not None else 0)
    return total


def _frozen_activation_bytes(bb, n, dtype):
    es = torch.tensor([], dtype=dtype).element_size()
    d, H, ffn = bb.dim, bb.num_heads, bb.ffn_dim
    # h0 + per-layer q/k/v + logits/bias/attn vs MLP hidden peak.
    attn = (n * d * 5 + H * n * n) * es
    mlp = (n * d + n * ffn + n * d) * es
    return max(attn, mlp)


def packed_memory_breakdown(bb, params, meta, n, dtype, merge_mode):
    """Z4 memory accounting for the packed pass vs the frozen backbone.

    Analytic byte counts (numel x element size), reported separately:
    - params: frozen backbone + adapters/registers/heads; for ``merged`` the
      materialised per-version weights are **P copies of every projection**
      (W0 projections are replaced by the P merged copies; the hoisted front
      end is included and reported separately);
    - workspace: metadata/gather index buffers and the largest per-phase K/V
      gather copies (plus the on-the-fly B@A cache when applicable);
    - activations: peak working tensor set of one forward (packed vs frozen).
    ``peak_memory_bytes`` = params + workspace + activations.
    """
    es = torch.tensor([], dtype=dtype).element_size()
    model_numel = sum(p.numel() for p in bb.model.parameters())
    proj_numel = _projection_numel(bb)
    front_numel = _front_end_params_numel(bb)
    adapters_numel = sum(A.numel() + B.numel() for key in PROJ_KEYS
                         for A, B in params.loras[key])
    regs_numel = sum(r.numel() for r in params.registers)
    heads_numel = sum(p.numel() for h in params.heads for p in h.parameters())
    P, d, H, hd, ffn = params.P, bb.dim, bb.num_heads, bb.head_dim, bb.ffn_dim
    N = meta.N

    if merge_mode == "merged":
        merged_copies_bytes = P * proj_numel * es
        params_bytes = ((model_numel - proj_numel) + P * proj_numel +
                        adapters_numel + regs_numel + heads_numel) * es
        adapter_cache_bytes = 0
    elif merge_mode == "onthefly":
        merged_copies_bytes = 0
        params_bytes = (model_numel + adapters_numel + regs_numel +
                        heads_numel) * es
        # transient B@A merge cache (same shapes as projections, P copies)
        adapter_cache_bytes = P * proj_numel * es
    else:
        raise ValueError(merge_mode)

    meta_bytes = sum(t.numel() * t.element_size() for t in (
        meta.positions, meta.versions, meta.is_reg, meta.state_index,
        meta.reads, meta.starts, meta.ends, meta.reg_idx))
    meta_bytes += sum(t.numel() * t.element_size()
                      for lst in (meta.key_idx, meta.pool_idx, meta.q_pos,
                                  meta.key_pos) for t in lst)
    max_gather = 0
    max_logits = 0
    for r in range(P):
        nk = meta.key_idx[r].numel()
        max_gather = max(max_gather, 2 * H * nk * hd * es)
        nq = meta.ends[r].item() - meta.starts[r].item()
        max_logits = max(max_logits, H * nq * nk * es)
    workspace_bytes = meta_bytes + max_gather + adapter_cache_bytes
    attn_peak = (3 * N * d + 3 * N * d + N * d + N * d) * es + max_logits
    mlp_peak = (N * ffn + N * d) * es
    activations_bytes = (N * d + n * d) * es + max(attn_peak, mlp_peak)

    frozen_params_bytes = model_numel * es
    frozen_act = _frozen_activation_bytes(bb, n, dtype)
    return {
        "frozen": {
            "params_bytes": frozen_params_bytes,
            "front_end_params_bytes": front_numel * es,
            "workspace_bytes": 0,
            "activations_bytes": frozen_act,
            "peak_memory_bytes": frozen_params_bytes + frozen_act,
        },
        "packed": {
            "merge_mode": merge_mode,
            "params_bytes": params_bytes,
            "backbone_nonproj_bytes": (model_numel - proj_numel) * es,
            "merged_weight_copies_bytes": merged_copies_bytes,
            "projection_numel": proj_numel,
            "front_end_params_bytes": front_numel * es,
            "adapters_bytes": adapters_numel * es,
            "registers_bytes": regs_numel * es,
            "heads_bytes": heads_numel * es,
            "workspace_bytes": workspace_bytes,
            "metadata_gather_bytes": meta_bytes,
            "max_gather_bytes": max_gather,
            "adapter_cache_bytes": adapter_cache_bytes,
            "activations_bytes": activations_bytes,
            "peak_memory_bytes": params_bytes + workspace_bytes + activations_bytes,
        },
        "ratios_vs_frozen": {
            "params_ratio": params_bytes / frozen_params_bytes,
            "activation_ratio": activations_bytes / frozen_act,
            "peak_memory_ratio": (params_bytes + workspace_bytes +
                                  activations_bytes) /
                                 (frozen_params_bytes + frozen_act),
        },
    }


def measure_f8_packed_latency(bb, params, raw, n, n_iter=30, n_warmup=5):
    """F8 latency sweep for the packed pass (transformer-only, like E02 F8).

    Runs only on CUDA; returns ``(rows, status)``.  ``status`` is
    ``no_gpu_available`` on CPU, never a deferred stub.
    """
    device = next(bb.model.parameters()).device
    if device.type != "cuda":
        return [], "no_gpu_available"
    orig_device = device
    orig_dtype = next(bb.model.parameters()).dtype
    try:
        bb.model.to(torch.device("cpu"))
        p_cpu = {P_: make_params(bb, P_, 16, 4, "cumulative", 0) for P_ in (2, 3, 5)}
        dtypes = ((torch.float32, "float32"), (torch.bfloat16, "bfloat16"))
        rows = []
        dev = torch.device("cuda:0")
        bb.model.to(dev)
        bb.model.float()
        raw_g = raw.float().to(dev)
        h0_fp32, _, _ = bb.front_end(raw_g)
        frozen = {}
        for dtype, dname in dtypes:
            bb.model.to(dtype)
            h0_d = h0_fp32.to(dtype)
            p50, p95 = _time_fn(lambda: _frozen_encoder(bb, h0_d), dev,
                                _FROZEN_WARMUP, _FROZEN_ITERS)
            frozen[dname] = (p50, p95)
            bb.model.float()
        for F_ in (0, 2, 4, 8, 16, 32):
            for P_ in (2, 3, 5):
                V = init_version_map(1, n, P_)
                if F_ > 0:
                    gg = torch.Generator().manual_seed(0)
                    for p in range(2, P_ + 1):
                        perm = torch.randperm(n, generator=gg)
                        V[0, perm[:F_], p - 1] = True
                V = V.to(dev)
                for dtype, dname in dtypes:
                    bb.model.to(dtype)
                    h0_d = h0_fp32.to(dtype)
                    p_dev = _params_to(p_cpu[P_], dev, dtype)
                    for merge_mode in ("merged", "onthefly"):
                        weights = build_packed_weights(bb, p_dev, merge_mode) \
                            if merge_mode == "merged" else None
                        p50, p95 = _time_fn(
                            lambda: packed_forward(
                                bb, p_dev, raw_g, V, h0=h0_d,
                                merge_mode=merge_mode, weights=weights),
                            dev, n_warmup, n_iter)
                        fp50, fp95 = frozen[dname]
                        rows.append({
                            "backbone": bb.kind, "dtype": dname,
                            "merge_mode": merge_mode, "F": F_, "P": P_,
                            "p50_s": p50, "p95_s": p95,
                            "p95_ratio_vs_frozen": p95 / fp95,
                            "pass_latency_1p3x": (p95 / fp95) <= 1.3,
                        })
                bb.model.float()
        return rows, "measured"
    finally:
        bb.model.to(orig_device).to(orig_dtype)


_PACKED_LATENCY_CACHE: dict = {}


def _f8_packed_latency_once(bb, params, raw, n, n_iter, n_warmup):
    key = bb.kind
    if key in _PACKED_LATENCY_CACHE:
        return _PACKED_LATENCY_CACHE[key]
    rows, status = measure_f8_packed_latency(bb, params, raw, n, n_iter, n_warmup)
    _PACKED_LATENCY_CACHE[key] = (rows, status)
    return rows, status


def run_f8_packed(bb, params, raw, n, seed, n_iter=30, n_warmup=5):
    P = params.P
    V, n_forks, net_removed = build_stream_counted(n, P, seed)
    _, pad, _ = bb.front_end(raw)
    meta = pack_states_packed(V[0], pad[0], P)
    measured = meta.N
    formula = n + n_forks - net_removed + P
    count_pass = (measured == formula) and (meta.n_patch + P == measured)
    dtype = next(bb.model.parameters()).dtype
    mem = {
        "merged": packed_memory_breakdown(bb, params, meta, n, dtype, "merged"),
        "onthefly": packed_memory_breakdown(bb, params, meta, n, dtype, "onthefly"),
    }
    # Assert the key Z4 invariants (raise on violation, not silently pass).
    for mode, d in mem.items():
        assert d["packed"]["merged_weight_copies_bytes"] > 0 or mode == "onthefly"
        assert d["packed"]["front_end_params_bytes"] > 0
        assert d["packed"]["activations_bytes"] > 0
        assert d["packed"]["params_bytes"] > 0
    latency, status = _f8_packed_latency_once(bb, params, raw, n, n_iter, n_warmup)
    return {
        "pass": count_pass,
        "max_diff": float(measured != formula),
        "count_pass": count_pass,
        "count": {"measured": measured, "formula": formula,
                  "n_forks": n_forks, "net_removed": net_removed,
                  "n_patch": meta.n_patch, "P": P},
        "memory": mem,
        "latency_status": status,
        "latency_rows": latency,
    }


def run_f9_packed(bb, params, raw, n, seed, head_mode="register"):
    P = params.P
    V = build_stream(n, P, seed)
    g = torch.Generator().manual_seed(seed + 999)
    j = int(torch.randint(0, n, (1,), generator=g))
    fork_phase = 4
    V_fork = V.clone()
    V_fork[0, j, fork_phase - 1] = True
    with torch.no_grad():
        zf = packed_forward(bb, params, raw, V_fork, head_mode=head_mode)
        zr = packed_forward(bb, params, raw, V, head_mode=head_mode)
    diffs = [(zf[p - 1] - zr[p - 1]).abs().max().item() for p in range(1, fork_phase)]
    d = max(diffs)
    return {"pass": d <= 1e-6, "max_diff": d, "forked_pos": j, "older_phases": diffs}


def run_f10_packed(bb, params, raw, n, seed, n_iters=10):
    P = params.P
    p = 3
    V = build_stream(n, P, seed, idle_phase=p)
    with torch.no_grad():
        z_base = packed_forward(bb, params, raw, V)[p - 1]
    recorded = {}
    for scale in (0.02, 1.0):
        changes = []
        for t in range(n_iters):
            p2 = _rerandomize(bb, params, [p - 1], seed + 2000 + t,
                              re_head=False, scale=scale)
            with torch.no_grad():
                zt = packed_forward(bb, p2, raw, V)[p - 1]
            changes.append((zt - z_base).abs().max().item())
        recorded[str(scale)] = {"max_change": max(changes),
                                "mean_change": float(torch.tensor(changes).mean().item())}
    return {"pass": True, "max_diff": recorded["0.02"]["max_change"], "recorded": recorded}


def run_padding_packed(bb, params, raw, n, seed):
    if bb.kind != "beats":
        return {"pass": True, "max_diff": 0.0, "n_patch": None}
    duration = 8.0
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn(1, int(8 * 16000), generator=g)
    raw = F.pad(raw, (0, int(2 * 16000)))
    pad = beats_padding_mask(bb, duration)
    n = pad.numel()
    V = all_reuse_map(n, params.P)
    meta = pack_states_packed(V[0], pad, params.P)
    ok = (meta.n_patch == int((~pad).sum()))
    with torch.no_grad():
        z_base = packed_forward(bb, params, raw, V, pad=pad.unsqueeze(0))
    h0, _, _ = bb.front_end(raw)
    d = bb.dim
    pert = torch.zeros(1, n, d, device=raw.device, dtype=raw.dtype)
    if int(pad.sum()):
        pert[0, pad] = torch.randn(int(pad.sum()), d, device=raw.device, dtype=raw.dtype)
    with torch.no_grad():
        z_pert = packed_forward(bb, params, raw, V, pad=pad.unsqueeze(0), perturb=pert)
    dpos = max((a - b).abs().max().item() for a, b in zip(z_base, z_pert))
    return {"pass": ok and dpos == 0.0, "max_diff": dpos, "n_patch": meta.n_patch,
            "n_sig": int((~pad).sum())}


# ---------------------------------------------------------------- R2 tests

def _find_forked_position(Vn, P):
    """A position live at versions {1,2} and not forked at phases 3,4."""
    ok = Vn[:, 0] & Vn[:, 1]
    if P >= 3:
        ok = ok & (~Vn[:, 2])
    if P >= 4:
        ok = ok & (~Vn[:, 3])
    idx = ok.nonzero(as_tuple=True)[0]
    return int(idx[0]) if idx.numel() else None


def run_r2_distinct_packed(bb, params, raw, n, seed, head_mode="register"):
    """R2(a): different readers choose different producers at one position."""
    P = params.P
    V = build_stream(n, P, seed)
    Vn = V[0]
    k0 = _find_forked_position(Vn, P)
    if k0 is None:
        Vn = init_version_map(1, n, P)[0]
        Vn[0, 1] = True
        k0 = 0
        V = Vn.unsqueeze(0)
    reads = fixed_reads(Vn, "latest")
    # Phase 3 reads base (1) while phase 4 reads latest (2) at the same reused
    # position k0; phase 1 reads 1 and phase 2 reads its own version 2.
    reads[2, k0] = 1
    reads[3, k0] = 2
    meta = pack_states_packed(Vn, torch.zeros(n, dtype=torch.bool), P, reads=reads)
    at_k0 = []
    for r in range(1, P + 1):
        keys = meta.key_idx[r - 1]
        ks = [int(meta.versions[j]) for j in keys.tolist()
              if int(meta.positions[j]) == k0]
        at_k0.append(ks[0] if len(ks) == 1 else None)
    distinct_ok = (len(set(v for v in at_k0 if v is not None)) >= 2 and
                   at_k0[2] != at_k0[3])
    with torch.no_grad():
        z = packed_forward(bb, params, raw, V, reads=reads, head_mode=head_mode)
        ref = ref_reader_specific(bb, params, raw, V, reads=reads, head_mode=head_mode)
    diffs = [(z[q] - ref[q]).abs().max().item() for q in range(P)]
    d = max(diffs)
    return {"pass": (d <= 1e-5) and distinct_ok, "max_diff": d,
            "per_phase": diffs, "position": k0, "producer_versions": at_k0,
            "distinct_ok": distinct_ok}


def run_r2_forced_packed(bb, params, raw, n, seed, head_mode="register"):
    """R2(b): forced-latest equals versioned; forced-base equals reference.

    Also explicitly tests the forced-base semantics: a fork still wins over the
    base read (at every position where phase r's own version r is live), and
    the packed gather uses the expected producer; readers whose base/latest
    maps differ must produce different logits (and unchanged maps exact 0).
    """
    P = params.P
    V = build_stream(n, P, seed)
    Vn = V[0]
    latest = fixed_reads(Vn, "latest")
    base = fixed_reads(Vn, "base")
    # Independent expected forced-base map (fork wins; else base if live).
    expected_base = latest.clone()
    for r in range(1, P + 1):
        own = Vn[:, r - 1]
        can_base = Vn[:, 0]
        row = expected_base[r - 1]
        row = torch.where(own, torch.full_like(row, r), row)
        row = torch.where((~own) & can_base, torch.ones_like(row), row)
        expected_base[r - 1] = row
    base_semantics_ok = bool(torch.equal(base, expected_base))

    # Check packed gather producer versions directly against the base map.
    meta = pack_states_packed(Vn, torch.zeros(n, dtype=torch.bool), P, reads=base)
    key_versions = []
    gather_ok = True
    for r in range(1, P + 1):
        prod = {}
        for j in meta.key_idx[r - 1].tolist():
            pos = int(meta.positions[j])
            ver = int(meta.versions[j])
            if pos >= 0:
                if pos in prod and prod[pos] != ver:
                    gather_ok = False
                prod[pos] = ver
        key_versions.append(prod)
        for k in range(n):
            s = int(expected_base[r - 1, k])
            if s >= 1:
                if prod.get(k) != s:
                    gather_ok = False
            elif k in prod:
                gather_ok = False

    # (i) fork wins over forced base at a position where both base and a fork
    # (phase r's own version r) are live.
    fork_positions = []
    fork_win_all = True
    for r in range(2, P + 1):
        both = Vn[:, r - 1] & Vn[:, 0]
        for k in both.nonzero(as_tuple=True)[0].tolist():
            fork_positions.append([r, k])
            if int(base[r - 1, k]) != r or key_versions[r - 1].get(k) != r:
                fork_win_all = False
    fork_win_ok = bool(fork_positions) and fork_win_all

    with torch.no_grad():
        z_latest = packed_forward(bb, params, raw, V, reads=latest, head_mode=head_mode)
        z_ver = versioned_forward(bb, params, raw, V, head_mode=head_mode)
        z_base = packed_forward(bb, params, raw, V, reads=base, head_mode=head_mode)
        z_ref_base = ref_reader_specific(bb, params, raw, V, reads=base,
                                         head_mode=head_mode)
    d_latest = max((a - b).abs().max().item() for a, b in zip(z_latest, z_ver))
    d_base = max((a - b).abs().max().item() for a, b in zip(z_base, z_ref_base))
    d_base_vs_latest = max((a - b).abs().max().item()
                           for a, b in zip(z_base, z_latest))
    # (ii) producer choice matters: per-reader logits differ exactly where the
    # reader's producer map differs (and are exact 0 where it does not).
    reader_diffs = [(a - b).abs().max().item() for a, b in zip(z_base, z_latest)]
    reads_differ = [bool((base[r] != latest[r]).any()) for r in range(P)]
    reader_semantics_ok = (
        any(reads_differ) and
        all((d > 0.0) if diff_map else (d == 0.0)
            for d, diff_map in zip(reader_diffs, reads_differ)))
    return {
        "pass": ((d_latest <= 1e-5) and (d_base <= 1e-5) and
                 base_semantics_ok and gather_ok and fork_win_ok and
                 reader_semantics_ok),
        "max_diff": max(d_latest, d_base),
        "forced_latest_max_diff": d_latest,
        "forced_base_max_diff": d_base,
        "base_vs_latest_max_diff": d_base_vs_latest,
        "base_semantics_ok": base_semantics_ok,
        "gather_versions_ok": gather_ok,
        "fork_win_ok": fork_win_ok,
        "n_fork_base_positions": len(fork_positions),
        "fork_positions": fork_positions[:8],
        "reads_differ": reads_differ,
        "reader_logit_diffs": reader_diffs,
        "reader_semantics_ok": reader_semantics_ok,
    }


def run_r2_missing_packed(bb, params, raw, n, seed, head_mode="register"):
    """R2(c): missing histories (no visible positions / absent selection)."""
    P = params.P
    # (i) every position claimed at phase 2 -> phase 1 invisible everywhere;
    #     register-only attention and an empty pool read set.
    V_all_claimed = torch.zeros(1, n, P, dtype=torch.bool)
    V_all_claimed[0, :, 1] = True
    with torch.no_grad():
        z1 = packed_forward(bb, params, raw, V_all_claimed, head_mode=head_mode)
        r1 = ref_reader_specific(bb, params, raw, V_all_claimed, head_mode=head_mode)
    d1 = max((a - b).abs().max().item() for a, b in zip(z1, r1))

    # (ii) explicit absent selections: phase 2 reads base where base was
    #      claimed away; phase 4 reads are all missing (-1).
    V = build_stream(n, P, seed)
    Vn = V[0]
    absent = (~Vn[:, 0]).nonzero(as_tuple=True)[0]
    reads = fixed_reads(Vn, "latest")
    k_abs = int(absent[0]) if absent.numel() else 0
    if absent.numel():
        reads[1, k_abs] = 1
    reads[3, :] = -1
    meta = pack_states_packed(Vn, torch.zeros(n, dtype=torch.bool), P, reads=reads)
    missing_ok = (reads[3] == -1).all()
    if absent.numel():
        keys2 = meta.key_idx[1]
        missing_ok = missing_ok and not any(
            int(meta.positions[j]) == k_abs for j in keys2.tolist())
    missing_ok = missing_ok and meta.pool_idx[3].numel() == 0
    with torch.no_grad():
        z2 = packed_forward(bb, params, raw, V, reads=reads, head_mode=head_mode)
        r2 = ref_reader_specific(bb, params, raw, V, reads=reads, head_mode=head_mode)
    d2 = max((a - b).abs().max().item() for a, b in zip(z2, r2))
    d = max(d1, d2)
    return {"pass": (d <= 1e-5) and missing_ok, "max_diff": d,
            "all_claimed_max_diff": d1, "absent_selection_max_diff": d2,
            "missing_ok": missing_ok, "absent_pos": k_abs}


def run_r2_policy_perturb_packed(bb, params, raw, n, seed, head_mode="register",
                                 p0=3):
    """R2(d): changing a later phase's policy/params leaves earlier output exact."""
    P = params.P
    V = build_stream(n, P, seed)
    reads = fixed_reads(V[0], "latest")
    with torch.no_grad():
        z0 = packed_forward(bb, params, raw, V, reads=reads, head_mode=head_mode)

    # Perturb the later policy: add forks at phase p0, change later readers'
    # selections, and re-randomize all phase >= p0 parameters.
    Vp = V.clone()
    live_p0 = Vp[0, :, p0 - 1]
    free = (~live_p0).nonzero(as_tuple=True)[0]
    if free.numel():
        sel = free[:min(3, free.numel())]
        Vp[0, sel, p0 - 1] = True
    base_p = fixed_reads(Vp[0], "base")
    reads_p = reads.clone()
    reads_p[p0 - 1:] = base_p[p0 - 1:]
    params2 = _rerandomize(bb, params, list(range(p0 - 1, P)), seed + 555)
    with torch.no_grad():
        z1 = packed_forward(bb, params2, raw, Vp, reads=reads_p, head_mode=head_mode)
    d_old = max((z0[r] - z1[r]).abs().max().item() for r in range(p0 - 1))
    d_later = max((z0[r] - z1[r]).abs().max().item() for r in range(p0 - 1, P))
    return {"pass": d_old == 0.0, "max_diff": d_old,
            "old_phases_max_diff": d_old, "later_phase_change_max_diff": d_later}


PACKED_FIXTURES = {
    "F0": run_f0_packed, "F1": run_f1_packed, "F2": run_f2_packed,
    "F3": run_f3_packed, "F4": run_f4_packed, "F5": run_f5_packed,
    "F6": run_f6_packed, "F7": run_f7_packed, "F8": run_f8_packed,
    "F9": run_f9_packed, "F10": run_f10_packed, "PAD": run_padding_packed,
    "R2_distinct": run_r2_distinct_packed,
    "R2_forced": run_r2_forced_packed,
    "R2_missing": run_r2_missing_packed,
    "R2_policy": run_r2_policy_perturb_packed,
}
