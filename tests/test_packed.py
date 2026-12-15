"""Packed-pass correctness tests (E02b): F0-F10 + PAD and R2 reader tests.

The packed pass is compared against the existing versioned/refs oracle and an
independent state-by-state reader-specific reference.  Equality fixtures run
in float64 for pass/fail (fp32 reported alongside in the runner), across ALL
FIXTURE_MODES entries and the spec draws/seeds (0, 1, 2).

Fast subset: short inputs, seed 0, all modes.  The full spec draws/seeds/full
inputs are marked ``slow`` so they can be selected explicitly with
``pytest -m slow`` and recorded once.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

from cow.backbones import wrap_backbone  # noqa: E402
from cow.loaders import load_beats, load_vit  # noqa: E402
from cow.params import make_params  # noqa: E402
from cow import fixtures  # noqa: E402


@pytest.fixture(scope="session", params=["beats", "vit"])
def bb(request):
    torch.manual_seed(0)
    np.random.seed(0)
    if request.param == "beats":
        model, _, _ = load_beats("cpu")
    else:
        model, _ = load_vit("cpu")
    return wrap_backbone(model)


@pytest.fixture(scope="session")
def raw(bb):
    return fixtures.make_input(bb, 0, short=True)


def _run(fn, bb, raw, n, seed, mode, head, dtype):
    params = make_params(bb, P=5, rank=16, num_classes=4, adapter_mode=mode,
                         seed=seed, dtype=dtype)
    if head is None:
        return fixtures.PACKED_FIXTURES[fn](bb, params, raw, n, seed)
    return fixtures.PACKED_FIXTURES[fn](bb, params, raw, n, seed,
                                        head_mode=head)


EQUALITY = ["F0", "F1", "F2", "F3", "F4", "F5", "F6", "F9"]
R2 = ["R2_distinct", "R2_forced", "R2_missing", "R2_policy"]
HEAD_MODES = [("cumulative", "register"), ("cumulative", "pool"),
              ("own", "register"), ("own", "pool")]


def _run_fp64(bb, raw0, fn, n, seed, mode, head):
    model = bb.model
    model.double()
    try:
        with fixtures.fp64_gelu_override(bb):
            return _run(fn, bb, raw0.double(), n, seed, mode, head,
                        torch.float64)
    finally:
        model.float()


# ------------------------------------------------- fast subset (short, seed 0)

@pytest.mark.parametrize("fid", EQUALITY)
def test_packed_equality_fp64_primary(bb, raw, fid):
    raw0, n = raw
    r = _run_fp64(bb, raw0, fid, n, 0, "cumulative", "register")
    assert r["pass"], (fid, r)


@pytest.mark.slow
@pytest.mark.parametrize("fid", EQUALITY)
def test_packed_modes_fp32(bb, raw, fid):
    raw0, n = raw
    for mode, head in HEAD_MODES:
        r = _run(fid, bb, raw0, n, 0, mode, head, torch.float32)
        assert r["pass"], (fid, mode, head, r)


@pytest.mark.parametrize("fid", ["F7", "F8", "F10", "PAD"])
def test_packed_exact_fp32(bb, raw, fid):
    raw0, n = raw
    mode, head = fixtures.FIXTURE_MODES[fid][0]
    r = _run(fid, bb, raw0, n, 0, mode, head, torch.float32)
    assert r["pass"], (fid, r)
    if fid == "F7" and bb.kind == "beats":
        assert r.get("bias_perm_calls_compared", 0) > 0
        assert r["bias_perm_max_diff"] == 0.0


@pytest.mark.parametrize("fid", R2)
@pytest.mark.parametrize("head", ["register", "pool"])
def test_packed_r2_fp64_primary(bb, raw, fid, head):
    raw0, n = raw
    r = _run_fp64(bb, raw0, fid, n, 0, "cumulative", head)
    assert r["pass"], (fid, head, r)
    if fid == "R2_forced":
        assert r["base_semantics_ok"] and r["gather_versions_ok"]
        assert r["fork_win_ok"] and r["n_fork_base_positions"] > 0
        assert r["reader_semantics_ok"]
        assert any(r["reads_differ"])


@pytest.mark.slow
@pytest.mark.parametrize("fid", R2)
@pytest.mark.parametrize("mode", ["cumulative", "own"])
def test_packed_r2_fp32(bb, raw, fid, mode):
    raw0, n = raw
    r = _run(fid, bb, raw0, n, 0, mode, "register", torch.float32)
    assert r["pass"], (fid, mode, r)


# ------------------------------------------------------------ negative tests

def test_r2_forced_base_mutation_fails(bb, raw, monkeypatch):
    """Negative test: the packed.py:~95 mutation (base read replaces a fork on
    ``fixed_reads(mode='base')``) must make R2_forced FAIL."""
    raw0, n = raw
    params = make_params(bb, P=5, rank=16, num_classes=4,
                         adapter_mode="cumulative", seed=0)
    orig = fixtures.fixed_reads

    def mutated(V, mode="latest"):
        if mode != "base":
            return orig(V, mode)
        Vn = V[0] if V.dim() == 3 else V
        _, P_ = Vn.shape
        latest = orig(V, "latest")
        base = latest.clone()
        for r in range(1, P_ + 1):
            row = base[r - 1]
            own = Vn[:, r - 1]
            can_base = Vn[:, 0]
            # MUTATION of packed.py:95: own fork replaced by base (1).
            row = torch.where(own, torch.ones_like(row), row)
            row = torch.where((~own) & can_base, torch.ones_like(row), row)
            base[r - 1] = row
        return base

    monkeypatch.setattr(fixtures, "fixed_reads", mutated)
    r = fixtures.run_r2_forced_packed(bb, params, raw0, n, 0,
                                      head_mode="register")
    assert not r["pass"], r
    assert not r["base_semantics_ok"] or not r["fork_win_ok"] or \
        not r["reader_semantics_ok"]


# -------------------------------------------------- slow spec draws / inputs

@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("fid", EQUALITY)
@pytest.mark.parametrize("mode,head", HEAD_MODES)
def test_packed_equality_fp64_spec_draws(bb, fid, seed, mode, head):
    raw0, n = fixtures.make_input(bb, seed, short=False)
    r = _run_fp64(bb, raw0, fid, n, seed, mode, head)
    assert r["pass"], (fid, seed, mode, head, r)


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("fid", R2)
@pytest.mark.parametrize("mode,head", HEAD_MODES)
def test_packed_r2_fp64_spec_draws(bb, fid, seed, mode, head):
    raw0, n = fixtures.make_input(bb, seed, short=False)
    r = _run_fp64(bb, raw0, fid, n, seed, mode, head)
    assert r["pass"], (fid, seed, mode, head, r)


# ---------------------------------------------------------------- F8 + count

def test_packed_f8_count_and_memory(bb, raw):
    raw0, n = raw
    params = make_params(bb, P=5, rank=16, num_classes=4,
                         adapter_mode="cumulative", seed=0)
    r = fixtures.run_f8_packed(bb, params, raw0, n, 0, n_iter=1, n_warmup=0)
    assert r["count_pass"], r
    assert r["count"]["measured"] == r["count"]["formula"]
    assert r["latency_status"] in ("measured", "no_gpu_available")
    assert r["latency_status"] != "deferred_to_bench_smoke"
    for mode in ("merged", "onthefly"):
        d = r["memory"][mode]
        assert d["packed"]["front_end_params_bytes"] > 0
        assert d["packed"]["activations_bytes"] > 0
        assert d["packed"]["workspace_bytes"] > 0
        if mode == "merged":
            assert d["packed"]["merged_weight_copies_bytes"] == (
                params.P * d["packed"]["projection_numel"]
                * torch.tensor([], dtype=torch.float32).element_size())
            assert d["packed"]["params_bytes"] > d["frozen"]["params_bytes"]
        else:
            assert d["packed"]["merged_weight_copies_bytes"] == 0
            assert d["packed"]["adapter_cache_bytes"] > 0
    assert r["memory"]["merged"]["frozen"]["front_end_params_bytes"] > 0


def test_packed_state_count_formula():
    from cow.packed import pack_states_packed
    from cow.versioned import pack_states
    # 3 positions, P=2: pos0 {1}, pos1 {1,2}, pos2 {2}
    V = torch.zeros(3, 2, dtype=torch.bool)
    V[0, 0] = True
    V[1, 0] = True
    V[1, 1] = True
    V[2, 1] = True
    pad = torch.zeros(3, dtype=torch.bool)
    pos, vers, _, _, n_patch = pack_states(V, pad, 2)
    meta = pack_states_packed(V, pad, 2)
    assert meta.N == pos.numel() == meta.n_patch + 2
    assert meta.n_patch == n_patch == 4
    # higher versions always come after lower ones in the packed layout
    for s in range(2):
        block = meta.versions[meta.starts[s]:meta.ends[s]]
        assert bool((block == s + 1).all())
