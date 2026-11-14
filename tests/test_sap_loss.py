"""Tests for the differentiable spatial-aggregation-propensity term.

The term is a surrogate: it substitutes a graded burial count for relative
side-chain SASA and a soft CB-CB shell for the reference's 5 A side-chain-atom
neighbourhood. So the tests pin the parts that are *not* substituted -- the
hydrophobicity scale, the chain split, where the mask lands -- and the
behaviours that make it usable as a loss. Agreement with the reference
statistic on real designs is measured by ``tools/validate_nudge_terms.py`` and
guarded here by ``test_agreement_with_the_reference_on_real_designs``.
"""

import json
import os

import numpy as np
import pytest
from conftest import load_module

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


@pytest.fixture(scope="module")
def sapmod():
    return load_module("sap_loss")


@pytest.fixture(scope="module")
def hyd():
    return load_module("hydrophobicity")


def _globule(n_res, seed=0, spread=6.0):
    rng = np.random.default_rng(seed)
    p = rng.normal(0, spread, (n_res, 3)).astype(np.float32)
    return (jnp.asarray(p + rng.normal(0, 0.4, p.shape).astype(np.float32)),
            jnp.asarray(p),
            jnp.asarray(p + rng.normal(0, 0.4, p.shape).astype(np.float32)))


def _onehot(seq, restypes):
    idx = {a: i for i, a in enumerate(restypes)}
    out = np.zeros((len(seq), 20), np.float32)
    for i, a in enumerate(seq):
        out[i, idx[a]] = 1.0
    return jnp.asarray(out)


# ---------------------------------------------------------------------------
# The scale, which the reference does NOT let us substitute
# ---------------------------------------------------------------------------


def test_black_mould_table_matches_the_reference_metrics_library(hyd):
    """A wrong entry silently changes which residues SAP calls hydrophobic and
    nothing else fails."""
    ref = {
        "A": 0.616, "R": 0.000, "N": 0.236, "D": 0.028, "C": 0.680, "Q": 0.251,
        "E": 0.043, "G": 0.501, "H": 0.165, "I": 0.943, "L": 0.943, "K": 0.283,
        "M": 0.738, "F": 1.000, "P": 0.711, "S": 0.359, "T": 0.450, "W": 0.878,
        "Y": 0.880, "V": 0.825,
    }
    assert ref == hyd.BLACK_MOULD


def test_the_scale_is_centred_on_glycine(hyd):
    v = hyd.black_mould_vector()
    g = hyd.RESTYPES.index("G")
    assert float(v[g]) == pytest.approx(0.0, abs=1e-6)
    assert float(v[hyd.RESTYPES.index("F")]) > 0
    assert float(v[hyd.RESTYPES.index("R")]) < 0
    assert v.shape == (20,)


def test_a_polar_chain_scores_below_a_hydrophobic_one(sapmod, hyd):
    n, ca, c = _globule(60, seed=1)
    lo = sapmod.per_residue_sap(_onehot("R" * 60, hyd.RESTYPES), n, ca, c)
    hi = sapmod.per_residue_sap(_onehot("F" * 60, hyd.RESTYPES), n, ca, c)
    assert float(lo.max()) < 0 < float(hi.max())
    assert float(hi.max()) > float(lo.max())


# ---------------------------------------------------------------------------
# The soft maximum
# ---------------------------------------------------------------------------


def test_the_soft_max_is_bounded_by_the_hard_max_and_converges_to_it(sapmod):
    """A logsumexp would exceed max(x) by T log L and so track binder length."""
    x = jnp.asarray(np.random.default_rng(3).normal(0, 0.2, 90).astype(np.float32))
    hard = float(x.max())
    previous = -np.inf
    for T in (1.0, 0.3, 0.1, 0.02):
        v = float(sapmod.soft_max(x, T))
        assert v <= hard + 1e-5
        assert v > previous
        previous = v
    assert previous == pytest.approx(hard, abs=1e-3)


def test_the_soft_max_does_not_grow_with_chain_length(sapmod):
    """Padding with clearly-lower values must not move the answer."""
    rng = np.random.default_rng(5)
    short = jnp.asarray(rng.normal(0, 0.2, 40).astype(np.float32))
    long = jnp.concatenate([short, jnp.full((200,), float(short.min()) - 1.0)])
    assert float(sapmod.soft_max(long)) == pytest.approx(
        float(sapmod.soft_max(short)), abs=1e-3)


def test_the_mask_removes_a_residue_from_the_maximum(sapmod):
    x = jnp.asarray(np.array([0.1, 1.0, 5.0, 0.15], np.float32))
    mask = jnp.asarray(np.array([1.0, 1.0, 0.0, 1.0], np.float32))
    assert float(sapmod.soft_max(x, 0.05)) == pytest.approx(5.0, abs=1e-3)
    assert float(sapmod.soft_max(x, 0.05, mask)) == pytest.approx(1.0, abs=1e-3)


# ---------------------------------------------------------------------------
# Geometry: exposure and the neighbourhood
# ---------------------------------------------------------------------------


def test_exposure_reuses_the_shared_helper(sapmod, hyd):
    """Not a second burial implementation: the graded exposure must be
    ``exposure_weight`` at SAP's midpoint and width."""
    burial = jnp.asarray(np.linspace(0, 12, 25).astype(np.float32))
    direct = hyd.exposure_weight(burial, surface_cutoff=sapmod.EXPOSURE_MIDPOINT,
                                 temperature=sapmod.EXPOSURE_SCALE)
    np.testing.assert_array_equal(np.asarray(sapmod.graded_exposure(burial)),
                                  np.asarray(direct))


def test_exposure_falls_with_burial(sapmod):
    b = jnp.asarray(np.linspace(0, 12, 30).astype(np.float32))
    e = np.asarray(sapmod.graded_exposure(b))
    assert np.all(np.diff(e) < 0)
    assert e[0] > 0.9 and e[-1] < 0.01


def test_per_residue_sap_equals_the_written_formula(sapmod, hyd):
    """Direct recomputation of ``SAP_i = sum_j w_ij e_j h_j``, self included.

    The formula is the whole term, so this is what stops a refactor quietly
    changing which quantity is being optimised.
    """
    n, ca, c = _globule(35, seed=23)
    seq = _onehot(("LKALKFWKDEALIVMPKRSTNQGHYW" * 2)[:35], hyd.RESTYPES)

    burial = np.asarray(hyd.sidechain_neighbour_burial(n, ca, c))
    e = 1.0 / (1.0 + np.exp((burial - sapmod.EXPOSURE_MIDPOINT) / sapmod.EXPOSURE_SCALE))
    h = np.asarray(seq) @ hyd.black_mould_vector()
    cb = np.asarray(hyd.virtual_cb(n, ca, c))
    d = np.linalg.norm(cb[:, None, :] - cb[None, :, :], axis=-1)
    w = 1.0 / (1.0 + np.exp((d - sapmod.SAP_RADIUS) / sapmod.SAP_TEMP))
    np.fill_diagonal(w, 1.0)
    expected = w @ (e * h)

    got = np.asarray(sapmod.per_residue_sap(seq, n, ca, c))
    np.testing.assert_allclose(got, expected, atol=1e-4)


def test_making_a_neighbourhood_more_hydrophobic_raises_its_sap(sapmod, hyd):
    """SAP is a patch statistic: it must respond to the residues *around* a
    position, not only to the residue at it."""
    n, ca, c = _globule(60, seed=7)
    polar = _onehot("R" * 60, hyd.RESTYPES)
    centre = int(np.argmin(np.linalg.norm(
        np.asarray(ca) - np.asarray(ca).mean(0), axis=-1)))
    near = np.argsort(np.linalg.norm(
        np.asarray(ca) - np.asarray(ca)[centre], axis=-1))[:10]

    patchy = np.asarray(polar).copy()
    patchy[near] = 0.0
    patchy[near, hyd.RESTYPES.index("F")] = 1.0

    before = np.asarray(sapmod.per_residue_sap(polar, n, ca, c))
    after = np.asarray(sapmod.per_residue_sap(jnp.asarray(patchy), n, ca, c))
    assert after[centre] > before[centre]
    far = np.argmax(np.linalg.norm(np.asarray(ca) - np.asarray(ca)[centre], axis=-1))
    assert after[far] - before[far] < after[centre] - before[centre]


def test_sap_is_translation_and_rotation_invariant(sapmod, hyd):
    n, ca, c = _globule(50, seed=11)
    seq = _onehot(("LKALKFWKDEALIVMPKRSTNQGHYW" * 2)[:50], hyd.RESTYPES)
    a = np.asarray(sapmod.per_residue_sap(seq, n, ca, c))
    t = 0.9
    R = jnp.asarray(np.array([[np.cos(t), -np.sin(t), 0],
                              [np.sin(t), np.cos(t), 0], [0, 0, 1]], np.float32))
    s = jnp.asarray(np.array([11.0, -3.0, 4.0], np.float32))
    b = np.asarray(sapmod.per_residue_sap(seq, n @ R.T + s, ca @ R.T + s, c @ R.T + s))
    np.testing.assert_allclose(a, b, atol=1e-3)


def test_a_residue_counts_itself_with_weight_one(sapmod, hyd):
    """The reference includes residue i in its own neighbourhood. An isolated
    residue must therefore score its own exposure-weighted hydrophobicity."""
    far = jnp.asarray((np.arange(4)[:, None] * np.array([[400.0, 0, 0]])).astype(np.float32))
    n = far + jnp.asarray(np.array([[0.1, 0.2, 0.0]], np.float32))
    c = far + jnp.asarray(np.array([[0.0, 0.1, 0.2]], np.float32))
    seq = _onehot("FFFF", hyd.RESTYPES)
    sap = np.asarray(sapmod.per_residue_sap(seq, n, far, c))
    expected = float(sapmod.graded_exposure(jnp.zeros(1))[0]
                     * hyd.black_mould_vector()[hyd.RESTYPES.index("F")])
    np.testing.assert_allclose(sap, expected, atol=1e-4)


# ---------------------------------------------------------------------------
# Gradients: what the design loop consumes
# ---------------------------------------------------------------------------


def test_gradient_flows_to_sequence_and_coordinates(sapmod, hyd):
    n, ca, c = _globule(45, seed=13)
    logits = jax.random.normal(jax.random.PRNGKey(1), (45, 20))

    def f(x, ca_):
        return sapmod.soft_max(sapmod.per_residue_sap(jax.nn.softmax(x), n, ca_, c))

    g_seq, g_xyz = jax.grad(jax.jit(f), argnums=(0, 1))(logits, ca)
    for g in (np.asarray(g_seq), np.asarray(g_xyz)):
        assert np.isfinite(g).all() and np.abs(g).max() > 0


def test_descent_lowers_the_worst_patch(sapmod, hyd):
    """The end-to-end claim the loss makes."""
    n, ca, c = _globule(50, seed=17)
    x = jax.random.normal(jax.random.PRNGKey(2), (50, 20)) * 0.5

    def f(v):
        return sapmod.soft_max(sapmod.per_residue_sap(jax.nn.softmax(v), n, ca, c))

    grad_fn = jax.jit(jax.value_and_grad(f))
    start = float(grad_fn(x)[0])
    for _ in range(40):
        x = x - 30.0 * grad_fn(x)[1]
    assert float(grad_fn(x)[0]) < start


# ---------------------------------------------------------------------------
# Interface masking -- the lesson the hydrophobicity pilot paid for
# ---------------------------------------------------------------------------


def _two_chains(n_b=45, n_t=45, gap=15.0, seed=41):
    rng = np.random.default_rng(seed)
    pb = rng.normal(0, 5.0, (n_b, 3)).astype(np.float32)
    pt = rng.normal(0, 5.0, (n_t, 3)).astype(np.float32) + np.array([gap, 0, 0], np.float32)
    def mk(p):
        return (jnp.asarray(p + rng.normal(0, .4, p.shape).astype(np.float32)),
                jnp.asarray(p),
                jnp.asarray(p + rng.normal(0, .4, p.shape).astype(np.float32)))
    return mk(pb), mk(pt)


def test_the_masked_term_barely_moves_for_a_patch_on_the_binding_face(sapmod, hyd):
    """Masking takes interface residues out of the *maximum*, not out of their
    neighbours' neighbourhoods -- SAP is a monomer patch statistic and the
    reference sums over the whole binder chain. So a hydrophobic patch placed
    on the binding face moves the masked term a little, through the
    non-interface residues that see it, and the unmasked term a lot."""
    (nb, cab, cbb), (nt, cat, ctt) = _two_chains()
    iface = hyd.interface_weight(hyd.virtual_cb(nb, cab, cbb),
                                 hyd.virtual_cb(nt, cat, ctt))
    assert float(iface.max()) > 0.9, "fixture has no interface"

    L = int(np.asarray(cab).shape[0])
    idx = {a: i for i, a in enumerate(hyd.RESTYPES)}
    base = np.zeros((L, 20), np.float32)
    base[:, idx["R"]] = 1.0
    top = np.argsort(np.asarray(iface))[-8:]
    hot = base.copy()
    hot[top] = 0.0
    hot[top, idx["F"]] = 1.0

    def masked(seq):
        return float(sapmod.soft_max(
            sapmod.per_residue_sap(jnp.asarray(seq), nb, cab, cbb),
            mask=1.0 - iface))

    def unmasked(seq):
        return float(sapmod.soft_max(
            sapmod.per_residue_sap(jnp.asarray(seq), nb, cab, cbb)))

    moved_masked = abs(masked(hot) - masked(base))
    moved_unmasked = unmasked(hot) - unmasked(base)
    assert moved_unmasked > 0.5
    assert moved_masked < 0.25 * moved_unmasked


def test_the_masked_gradient_does_not_push_on_interface_residues(sapmod, hyd):
    """Masking removes interface residues from the maximum, which is all it can do.

    What remains is indirect and correct: SAP is a patch statistic, so an interface
    residue still contributes to the patches of the non-interface residues near it,
    and those are in the maximum. The reference sums over the whole binder chain for
    the same reason. The assertion is therefore that masking substantially reduces
    the push, not that it removes it.

    The bound here was 0.25 while ``soft_max`` subtracted ``1e6 * (1 - mask)``. That
    excluded every residue with any interface weight at all -- ``iface`` above about
    1e-6, i.e. anything within roughly 25-30 A of the target -- so almost nothing
    adjacent to the interface survived to carry a gradient back to it. The 8 A
    cutoff the mask is actually defined at leaves those neighbours in, which is the
    point of the term: hydrophobic surface 10 A from the interface still drives
    aggregation and should still be penalised.
    """
    (nb, cab, cbb), (nt, cat, ctt) = _two_chains()
    iface = hyd.interface_weight(hyd.virtual_cb(nb, cab, cbb),
                                 hyd.virtual_cb(nt, cat, ctt))
    L = int(np.asarray(cab).shape[0])
    x = jax.random.normal(jax.random.PRNGKey(3), (L, 20))

    def make(mask):
        def f(v):
            return sapmod.soft_max(
                sapmod.per_residue_sap(jax.nn.softmax(v), nb, cab, cbb), mask=mask)
        return f

    gm = np.abs(np.asarray(jax.grad(make(1.0 - iface))(x))).sum(-1)
    gu = np.abs(np.asarray(jax.grad(make(None))(x))).sum(-1)
    core = np.asarray(iface) > 0.9
    assert core.sum() >= 3
    assert gm[core].mean() < 0.75 * gu[core].mean()

    # The direct half of the property, which the ratio above only implies: no
    # interface residue carries any of the softmax weight that selects the maximum.
    sap = sapmod.per_residue_sap(jax.nn.softmax(x), nb, cab, cbb)
    kept = np.asarray(1.0 - iface) > 0.5
    z = np.where(kept, np.asarray(sap) / sapmod.SOFTMAX_TEMP, -np.inf)
    weights = np.exp(z - z.max())
    weights /= weights.sum()
    assert weights[core].sum() == pytest.approx(0.0, abs=1e-12)


def test_including_the_target_would_change_the_answer(sapmod, hyd):
    """The reference computes SASA on the isolated binder. Passing the complex
    would bury every interface residue and shift the statistic."""
    (nb, cab, cbb), (nt, cat, ctt) = _two_chains()
    alone = np.asarray(hyd.sidechain_neighbour_burial(nb, cab, cbb))
    both = np.asarray(hyd.sidechain_neighbour_burial(
        jnp.concatenate([nt, nb]), jnp.concatenate([cat, cab]),
        jnp.concatenate([ctt, cbb])))[-len(alone):]
    assert both.mean() > alone.mean()


# ---------------------------------------------------------------------------
# Agreement with the reference statistic on real designs
# ---------------------------------------------------------------------------


def test_agreement_with_the_reference_on_real_designs():
    """Regression guard on the measured surrogate/reference agreement.

    Produced by ``tools/validate_nudge_terms.py`` against
    ``tools/nudge_metrics_lib.py`` on real design complexes. Skipped when the
    artefact is absent.
    """
    path = os.environ.get("NUDGE_VALIDATION_JSON")
    if not path:
        pytest.skip("set NUDGE_VALIDATION_JSON to the validation artefact to run this")
    if not os.path.exists(path):
        pytest.skip(f"validation artefact not present: {path}")
    with open(path) as handle:
        report = json.load(handle)["sap_max"]
    assert report["n"] >= 50
    assert report["spearman"] >= report["recorded_spearman"] - 0.05, (
        f"SAP surrogate/reference Spearman fell to {report['spearman']:.3f} "
        f"from the recorded {report['recorded_spearman']:.3f}")
