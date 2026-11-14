"""Tests for the buried-unpaired-polars term and the cavity penalty.

Both are surrogates and both are named for what they compute rather than for
the PyRosetta statistic they are meant to track, so the tests here pin the
mechanism -- which atoms are candidates, what counts as a partner, what counts
as core -- and leave the agreement with PyRosetta to
``tools/validate_nudge_terms.py`` and the two guard tests at the bottom.
"""

import json
import os

import numpy as np
import pytest
from conftest import FakeAFModel, fake_complex, load_module

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


@pytest.fixture(scope="module")
def bur():
    return load_module("burial_losses")


@pytest.fixture(scope="module")
def hyd():
    return load_module("hydrophobicity")


def _chain(n_res, seed=0, spread=6.0):
    rng = np.random.default_rng(seed)
    p = rng.normal(0, spread, (n_res, 3)).astype(np.float32)
    def j(s):
        return jnp.asarray(p + rng.normal(0, s, p.shape).astype(np.float32))
    return j(0.4), jnp.asarray(p), j(0.4), j(0.5)


def _onehot(seq, restypes):
    idx = {a: i for i, a in enumerate(restypes)}
    out = np.zeros((len(seq), 20), np.float32)
    for i, a in enumerate(seq):
        out[i, idx[a]] = 1.0
    return jnp.asarray(out)


# ---------------------------------------------------------------------------
# The chemistry tables
# ---------------------------------------------------------------------------


def test_the_sidechain_polar_counts_are_right(hyd):
    """A wrong count silently changes how satisfiable a residue looks."""
    v = hyd.sidechain_polar_vector()
    by_aa = dict(zip(hyd.RESTYPES, v, strict=False))
    assert by_aa["R"] == 3        # NE, NH1, NH2
    assert by_aa["N"] == by_aa["Q"] == by_aa["D"] == by_aa["E"] == 2
    assert by_aa["S"] == by_aa["T"] == by_aa["Y"] == by_aa["W"] == by_aa["K"] == 1
    for aa in "AGVLIFPMC":
        assert by_aa[aa] == 0
    assert v.shape == (20,)


def test_the_proline_vector_selects_proline_alone(hyd):
    v = hyd.proline_vector()
    assert v.sum() == 1.0
    assert v[hyd.RESTYPES.index("P")] == 1.0


# ---------------------------------------------------------------------------
# Buried unpaired polars
# ---------------------------------------------------------------------------


def _lattice(side=4, spacing=5.0):
    """Residues on a cubic lattice: buried, but no two backbone polar atoms of
    *different* residues within the 3.5 A partner distance."""
    g = np.arange(side) * spacing
    p = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    ca = jnp.asarray(p)
    return (jnp.asarray(p + np.array([1.3, 0.3, 0.0], np.float32)), ca,
            jnp.asarray(p + np.array([0.0, 1.3, 0.3], np.float32)),
            jnp.asarray(p + np.array([1.5, 0.6, 0.0], np.float32)))


def test_an_extended_isolated_chain_is_essentially_unburied(bur, hyd):
    """Nothing is buried when every residue is 30 A from every other. A soft
    count has a sigmoid tail rather than an exact zero, so what is pinned is
    that it stays a small fraction of a genuinely buried structure's count."""
    ca = jnp.asarray((np.arange(64)[:, None] * np.array([[30.0, 0, 0]])).astype(np.float32))
    n = ca + jnp.asarray(np.array([[1.3, 0.3, 0.0]], np.float32))
    c = ca + jnp.asarray(np.array([[0.0, 1.3, 0.3]], np.float32))
    o = ca + jnp.asarray(np.array([[1.5, 0.6, 0.0]], np.float32))
    seq = _onehot("A" * 64, hyd.RESTYPES)
    extended = float(bur.buried_unpaired_polars(seq, n, ca, c, o))
    buried = float(bur.buried_unpaired_polars(seq, *_lattice()))
    assert extended < 0.05 * buried


def test_compacting_the_chain_raises_the_count(bur, hyd):
    n, ca, c, o = _chain(70, seed=3, spread=9.0)
    loose = float(bur.buried_unpaired_polars(_onehot("A" * 70, hyd.RESTYPES), n, ca, c, o))
    tight = float(bur.buried_unpaired_polars(_onehot("A" * 70, hyd.RESTYPES),
                                             n * 0.55, ca * 0.55, c * 0.55, o * 0.55))
    assert tight > loose


def test_polar_side_chains_satisfy_buried_backbone_polars(bur, hyd):
    """The sequence gradient the term has: an all-arginine chain offers three
    side-chain partners per residue, an all-alanine chain offers none."""
    n, ca, c, o = _chain(60, seed=5, spread=4.5)
    apolar = float(bur.buried_unpaired_polars(_onehot("A" * 60, hyd.RESTYPES), n, ca, c, o))
    polar = float(bur.buried_unpaired_polars(_onehot("R" * 60, hyd.RESTYPES), n, ca, c, o))
    assert polar < apolar


def test_the_backbone_only_variant_is_sequence_independent(bur, hyd):
    """With both side-chain switches off the term sees backbone N and O alone,
    so nothing but proline can change it."""
    n, ca, c, o = _chain(50, seed=7, spread=4.5)
    off = {"include_sidechain_partners": False, "include_sidechain_candidates": False}
    a = float(bur.buried_unpaired_polars(_onehot("A" * 50, hyd.RESTYPES), n, ca, c, o, **off))
    r = float(bur.buried_unpaired_polars(_onehot("R" * 50, hyd.RESTYPES), n, ca, c, o, **off))
    assert a == pytest.approx(r, abs=1e-4)


def test_the_backbone_only_variant_counts_far_fewer_atoms(bur, hyd):
    """Backbone N and O in a helical binder are nearly all satisfied by the
    i -> i+4 hydrogen bond, which is why the default counts side-chain polars
    as candidates too."""
    n, ca, c, o = _chain(50, seed=7, spread=4.5)
    seq = _onehot("R" * 50, hyd.RESTYPES)
    backbone_only = float(bur.buried_unpaired_polars(
        seq, n, ca, c, o, include_sidechain_partners=False,
        include_sidechain_candidates=False))
    default = float(bur.buried_unpaired_polars(seq, n, ca, c, o))
    assert default > backbone_only


def test_proline_backbone_nitrogen_is_not_a_candidate(bur, hyd):
    """Proline's ring nitrogen carries no hydrogen and cannot donate, so it
    must not be counted as an unsatisfied donor."""
    n, ca, c, o = _chain(50, seed=9, spread=4.5)
    ala = float(bur.buried_unpaired_polars(_onehot("A" * 50, hyd.RESTYPES), n, ca, c, o,
                                           include_sidechain_partners=False))
    pro = float(bur.buried_unpaired_polars(_onehot("P" * 50, hyd.RESTYPES), n, ca, c, o,
                                           include_sidechain_partners=False))
    assert pro < ala


def test_a_partner_on_the_same_residue_does_not_count(bur, hyd):
    """The reference requires the partner to belong to a *different* residue;
    a residue's own N and O are 2.2 A apart and would otherwise satisfy each
    other everywhere, making the term identically zero."""
    n, ca, c, o = _lattice()                       # N and O 0.36 A apart
    L = int(np.asarray(ca).shape[0])
    v = float(bur.buried_unpaired_polars(_onehot("A" * L, hyd.RESTYPES), n, ca, c, o,
                                         include_sidechain_partners=False))

    # put O exactly on top of N. Without the different-residue rule every
    # candidate would then be satisfied by its own partner and the count would
    # collapse to ~0; with it, nothing changes.
    overlapped = float(bur.buried_unpaired_polars(
        _onehot("A" * L, hyd.RESTYPES), n, ca, c, n,
        include_sidechain_partners=False))
    assert v > 0.25 * 2 * L, "the lattice fixture is not buried enough to test this"
    assert overlapped == pytest.approx(v, rel=0.02)


def test_the_count_is_translation_and_rotation_invariant(bur, hyd):
    n, ca, c, o = _chain(45, seed=13, spread=5.0)
    seq = _onehot(("LKALKFWKDEALIVMPKRSTNQGHYW" * 2)[:45], hyd.RESTYPES)
    a = float(bur.buried_unpaired_polars(seq, n, ca, c, o))
    t = 0.6
    R = jnp.asarray(np.array([[np.cos(t), -np.sin(t), 0],
                              [np.sin(t), np.cos(t), 0], [0, 0, 1]], np.float32))
    s = jnp.asarray(np.array([7.0, -2.0, 5.0], np.float32))
    b = float(bur.buried_unpaired_polars(seq, n @ R.T + s, ca @ R.T + s,
                                         c @ R.T + s, o @ R.T + s))
    assert a == pytest.approx(b, abs=1e-3)


def test_buried_unsat_gradient_reaches_sequence_and_coordinates(bur, hyd):
    n, ca, c, o = _chain(40, seed=17, spread=5.0)
    logits = jax.random.normal(jax.random.PRNGKey(1), (40, 20))

    def f(x, ca_):
        return bur.buried_unpaired_polars(jax.nn.softmax(x), n, ca_, c, o)

    g_seq, g_xyz = jax.grad(jax.jit(f), argnums=(0, 1))(logits, ca)
    for g in (np.asarray(g_seq), np.asarray(g_xyz)):
        assert np.isfinite(g).all() and np.abs(g).max() > 0


def test_descent_lowers_the_count(bur, hyd):
    n, ca, c, o = _chain(50, seed=19, spread=4.5)
    x = jax.random.normal(jax.random.PRNGKey(2), (50, 20)) * 0.5

    def f(v):
        return bur.buried_unpaired_polars(jax.nn.softmax(v), n, ca, c, o)

    grad_fn = jax.jit(jax.value_and_grad(f))
    start = float(grad_fn(x)[0])
    for _ in range(30):
        x = x - 5.0 * grad_fn(x)[1]
    assert float(grad_fn(x)[0]) < start


def test_the_loss_registers_normalised_and_logs_the_raw_count(bur):
    """Two divisions: by binder length, then by the across-trajectory sd."""
    model = FakeAFModel()
    bur.add_buried_unsat_loss(model, weight=0.2)
    outputs, seq, _ = fake_complex()
    total, losses = model._model(outputs, seq)
    assert model.opt["weights"]["buried_unsat"] == 0.2
    assert float(losses["buried_unsat"]) == pytest.approx(
        float(losses["bup_count"]) / model._binder_len
        / bur.BURIED_UNSAT_TRAJECTORY_SD, rel=1e-5)
    assert float(losses["bup_per_res"]) == pytest.approx(
        float(losses["bup_count"]) / model._binder_len, rel=1e-5)
    assert float(total) == pytest.approx(0.2 * float(losses["buried_unsat"]), rel=1e-5)


# ---------------------------------------------------------------------------
# Cavity penalty
# ---------------------------------------------------------------------------


def test_a_well_packed_core_is_penalised_less_than_a_loose_one(bur):
    n, ca, c, _ = _chain(90, seed=23, spread=7.0)
    loose, dl = bur.cavity_penalty(n, ca, c)
    tight, dt = bur.cavity_penalty(n * 0.75, ca * 0.75, c * 0.75)
    assert float(dt) > float(dl)
    assert float(tight) < float(loose)


def test_the_shortfall_is_one_sided(bur):
    """A structure already above the target density must sit near zero, so the
    term cannot keep pulling the fold tighter against ``rg``."""
    n, ca, c, _ = _chain(90, seed=29, spread=7.0)
    penalty, density = bur.cavity_penalty(n * 0.5, ca * 0.5, c * 0.5, target_density=3.0)
    assert float(density) > 3.0
    assert float(penalty) < 0.2


def test_the_penalty_rises_with_the_target_density(bur):
    n, ca, c, _ = _chain(80, seed=31, spread=6.5)
    values = [float(bur.cavity_penalty(n, ca, c, target_density=t)[0])
              for t in (4.0, 7.0, 12.0)]
    assert values == sorted(values)


def test_core_membership_carries_no_gradient(bur, hyd):
    """Core membership is derived from the same density as the shortfall.
    Without ``stop_gradient`` the cheapest descent direction is to stop
    counting the offending residue as core rather than to fill the void."""
    n, ca, c, _ = _chain(70, seed=37, spread=6.5)

    def with_stop(x):
        return bur.cavity_penalty(n, x, c)[0]

    def without_stop(x):
        rho = hyd.sidechain_neighbour_burial(n, x, c)
        core = jax.nn.sigmoid((rho - bur.CORE_CUTOFF) / bur.CORE_TEMP)
        short = bur.SHORTFALL_TEMP * jax.nn.softplus(
            (bur.TARGET_DENSITY - rho) / bur.SHORTFALL_TEMP)
        return (core * short).sum() / (core.sum() + 1e-8)

    a = np.asarray(jax.grad(with_stop)(ca))
    b = np.asarray(jax.grad(without_stop)(ca))
    assert np.isfinite(a).all() and np.abs(a).max() > 0
    assert not np.allclose(a, b, atol=1e-6), "stop_gradient is not taking effect"


def test_descent_raises_the_core_density(bur):
    n, ca, c, _ = _chain(70, seed=41, spread=7.0)
    x = ca

    def f(v):
        return bur.cavity_penalty(n, v, c)[0]

    grad_fn = jax.jit(jax.value_and_grad(f))
    start_density = float(bur.cavity_penalty(n, x, c)[1])
    for _ in range(25):
        x = x - 3.0 * grad_fn(x)[1]
    assert float(bur.cavity_penalty(n, x, c)[1]) > start_density


def test_the_cavity_loss_registers_its_key_and_metrics(bur):
    model = FakeAFModel()
    bur.add_core_packing_loss(model, weight=0.5)
    outputs, seq, _ = fake_complex()
    total, losses = model._model(outputs, seq)
    assert model.opt["weights"]["cavity"] == 0.5
    assert model.opt["weights"]["core_density"] == 0
    assert float(losses["cavity"]) >= 0
    assert float(losses["n_core"]) >= 0
    assert float(total) == pytest.approx(0.5 * float(losses["cavity"]), rel=1e-5)


def test_only_the_binder_chain_is_scored(bur):
    """Both terms are monomer statistics. Reading the target block would bury
    every interface residue and silently change what is optimised."""
    outputs, seq, _ = fake_complex(target_len=40, binder_len=45)
    small = FakeAFModel(target_len=40, binder_len=45)
    bur.add_core_packing_loss(small, weight=1.0, add_metric=False)
    a = float(small._model(outputs, seq)[1]["cavity"])

    # move the target far away: a binder-only term must not notice
    xyz = np.array(outputs["structure_module"]["final_atom_positions"])
    xyz[:40] += np.array([900.0, 0, 0], np.float32)
    moved = {"structure_module": {"final_atom_positions": jnp.asarray(xyz)},
             "distogram": outputs["distogram"]}
    b = float(small._model(moved, seq)[1]["cavity"])
    assert a == pytest.approx(b, abs=1e-5)


# ---------------------------------------------------------------------------
# Agreement with the references on real designs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["buried_unsat_polars", "core_packing"])
def test_agreement_with_the_reference_on_real_designs(key):
    """Regression guard on the measured agreement. Produced by
    ``tools/validate_nudge_terms.py``; both terms are pre-registered to be
    renamed if Spearman against PyRosetta falls below 0.8, so the recorded
    value is what the arm name rests on."""
    path = os.environ.get("NUDGE_VALIDATION_JSON")
    if not path:
        pytest.skip("set NUDGE_VALIDATION_JSON to the validation artefact to run this")
    if not os.path.exists(path):
        pytest.skip(f"validation artefact not present: {path}")
    with open(path) as handle:
        report = json.load(handle)[key]
    assert report["n"] >= 50
    assert report["spearman"] >= report["recorded_spearman"] - 0.05
