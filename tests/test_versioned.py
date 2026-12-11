"""Unit tests for the versioned-pass machinery (maps, read rule, LoRA, packing)."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

torch.use_deterministic_algorithms(True)

from cow.maps import (  # noqa: E402
    init_version_map, apply_action, rho_map, REUSE, FORK, CLAIM,
)
from cow.params import merge_weight  # noqa: E402


def test_init_version_map():
    V = init_version_map(2, 3, 4)
    assert V.shape == (2, 3, 4)
    assert V[:, :, 0].all()
    assert not V[:, :, 1:].any()


def test_apply_action_fork_and_claim():
    V = init_version_map(1, 4, 3)[0]  # [4, 3], versions {1} everywhere
    pos = torch.tensor([0, 1])
    apply_action(V, pos, phase=2, action=FORK)
    assert bool(V[0, 1]) and bool(V[1, 1])          # version 2 added
    assert bool(V[0, 0]) and bool(V[1, 0])          # version 1 kept
    apply_action(V, torch.tensor([0]), phase=2, action=CLAIM)
    assert not bool(V[0, 0]) and bool(V[0, 1])      # version 1 replaced
    # reuse leaves V unchanged
    V2 = V.clone()
    apply_action(V2, torch.tensor([2]), phase=2, action=REUSE)
    assert torch.equal(V2, V)


def test_rho_map_read_rule():
    # position 0: {1}; position 1: {1,2}; position 2: {2} (claimed at phase 2)
    V = init_version_map(1, 3, 3)[0]
    V[1, 1] = True          # fork at position 1 (version 2 added)
    V[2, 0] = False         # claim at position 2
    V[2, 1] = True
    rho = rho_map(V.unsqueeze(0))[0]   # [3, 3]
    assert int(rho[0, 0]) == 1 and int(rho[0, 1]) == 1 and int(rho[0, 2]) == 1
    assert int(rho[1, 0]) == 1 and int(rho[1, 1]) == 2 and int(rho[1, 2]) == 2
    assert int(rho[2, 0]) == -1 and int(rho[2, 1]) == 2 and int(rho[2, 2]) == 2


def test_merge_weight_own_vs_cumulative():
    W0 = torch.randn(4, 5)
    A1 = torch.randn(2, 5)
    B1 = torch.randn(4, 2)
    A2 = torch.randn(2, 5)
    B2 = torch.randn(4, 2)
    # own: W0 + B2 A2
    own = merge_weight(W0, [(A2, B2)])
    assert torch.allclose(own, W0 + B2 @ A2, atol=1e-6)
    # cumulative: W0 + B1 A1 + B2 A2
    cum = merge_weight(W0, [(A1, B1), (A2, B2)])
    assert torch.allclose(cum, W0 + B1 @ A1 + B2 @ A2, atol=1e-6)


def test_pack_states_counts():
    from cow.versioned import pack_states
    # 3 positions, P=2: pos0 {1}, pos1 {1,2}, pos2 {2}
    V = torch.zeros(3, 2, dtype=torch.bool)
    V[0, 0] = True
    V[1, 0] = True
    V[1, 1] = True
    V[2, 1] = True
    pad = torch.zeros(3, dtype=torch.bool)
    pos, vers, is_reg, allowed, n_patch = pack_states(V, pad, 2)
    assert n_patch == 4                      # 1 + 2 + 1 live patch states
    assert vers.numel() == 6                 # + 2 registers
    # phase 1: pos0, pos1 visible (pos2 claimed away) + 1 register = 3
    # phase 2: pos0, pos1, pos2 visible + 1 register = 4
    assert int(allowed.sum()) == 7
    # phase 1 reads pos0{v1}, pos1{v1}, reg1; not pos2 (invisible)
    r1 = allowed[0]
    assert int(r1.sum()) == 3
    assert int(r1[n_patch:].sum()) == 1


def test_pool_read_set_excludes_other_versions():
    """The pool head reads only phase r's read set {h^(rho_r(k))}, never other
    versions.  A fork adds a second version at a position; phase 1's read set
    still contains exactly one state per position (the version-1 state)."""
    from cow.versioned import pack_states
    # 2 positions, P=2: pos0 {1,2} (forked), pos1 {1}
    V = torch.zeros(2, 2, dtype=torch.bool)
    V[0, 0] = True
    V[0, 1] = True
    V[1, 0] = True
    pad = torch.zeros(2, dtype=torch.bool)
    pos, vers, is_reg, allowed, n_patch = pack_states(V, pad, 2)
    # packed patch states: [pos0{v1}, pos0{v2}, pos1{v1}]
    assert n_patch == 3
    assert vers[:n_patch].tolist() == [1, 2, 1]
    # phase 1 read set = {pos0{v1}, pos1{v1}} -- NOT pos0{v2}
    read1 = allowed[0][:n_patch]
    assert read1.tolist() == [True, False, True]
    # phase 2 read set = {pos0{v2}, pos1{v1}}
    read2 = allowed[1][:n_patch]
    assert read2.tolist() == [False, True, True]
