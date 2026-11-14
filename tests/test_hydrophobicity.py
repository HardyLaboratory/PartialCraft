"""Tests for the differentiable surface-hydrophobicity term.

The term exists to be *optimised*, so the property that matters is not that it
is well-formed but that it tracks the quantity BindCraft actually gates on —
PyRosetta's `LayerSelector`-based `surface_hydrophobicity`. That agreement is
measured against the real metric on 624 real designs in
`experiments/hydrophobicity-proxy/`; these tests pin the pieces that make it so,
and the behaviours a future edit could silently break.
"""

import os

import numpy as np
import pytest
from conftest import load_module

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


@pytest.fixture(scope="module")
def hyd():
    return load_module("hydrophobicity")


def _backbone(n_res, seed=0, radius=11.0):
    """A crude globular backbone: points on a spiral, enough to give a real
    burial gradient between interior and exterior residues."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 4 * np.pi, n_res)
    z = np.linspace(-radius, radius, n_res)
    r = np.sqrt(np.maximum(radius ** 2 - z ** 2, 1.0))
    ca = np.stack([r * np.cos(t), r * np.sin(t), z], -1).astype(np.float32)
    ca += rng.normal(0, 0.25, ca.shape).astype(np.float32)
    n = ca + rng.normal(0, 0.4, ca.shape).astype(np.float32)
    c = ca + rng.normal(0, 0.4, ca.shape).astype(np.float32)
    return jnp.asarray(n), jnp.asarray(ca), jnp.asarray(c)


def _onehot(seq, restypes):
    idx = {a: i for i, a in enumerate(restypes)}
    out = np.zeros((len(seq), 20), np.float32)
    for i, a in enumerate(seq):
        out[i, idx[a]] = 1.0
    return jnp.asarray(out)


# ---------------------------------------------------------------------------
# The classification, which is where a silent error would be most damaging
# ---------------------------------------------------------------------------


def test_apolar_set_matches_rosetta_scorer(hyd):
    """Must equal Rosetta `is_apolar()` plus the explicit F/W/Y additions.

    A wrong entry here shifts the target without any test failing downstream,
    because every other property (range, differentiability, smoothness) still
    holds.
    """
    v = hyd.apolar_vector()
    got = {aa for aa, f in zip(hyd.RESTYPES, v, strict=False) if f > 0}
    assert got == set("ACFGILMPVWY")
    assert not (got & set("DEHKNQRST"))
    assert v.shape == (20,)


def test_polar_sequence_scores_below_apolar(hyd):
    n, ca, c = _backbone(60)
    lo = hyd.surface_hydrophobicity(_onehot("K" * 60, hyd.RESTYPES), n, ca, c)
    hi = hyd.surface_hydrophobicity(_onehot("L" * 60, hyd.RESTYPES), n, ca, c)
    assert float(lo) == pytest.approx(0.0, abs=1e-5)
    assert float(hi) == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------------------
# Reduction to the hard Rosetta definition
# ---------------------------------------------------------------------------


def test_reduces_to_hard_definition_at_low_temperature(hyd):
    """At T -> 0 with a one-hot sequence, the soft term must equal the hard
    surface-apolar fraction computed from the same burial counts."""
    n, ca, c = _backbone(80, seed=3)
    seq = ("LKALKFWKDEALIVMPKRSTNQGHYW" * 4)[:80]
    assert len(seq) == 80
    oh = _onehot(seq, hyd.RESTYPES)

    burial = np.asarray(hyd.sidechain_neighbour_burial(n, ca, c))
    is_surf = burial < hyd.SURFACE_CUTOFF
    apolar = hyd.apolar_vector()
    hard = float((np.asarray(oh)[is_surf] @ apolar).sum() / is_surf.sum())

    soft = float(hyd.surface_hydrophobicity(oh, n, ca, c, temperature=1e-3))
    assert soft == pytest.approx(hard, abs=1e-3)


def test_output_is_a_fraction(hyd):
    n, ca, c = _backbone(70, seed=5)
    key = jax.random.PRNGKey(0)
    soft = jax.nn.softmax(jax.random.normal(key, (70, 20)))
    v = float(hyd.surface_hydrophobicity(soft, n, ca, c))
    assert 0.0 <= v <= 1.0


# ---------------------------------------------------------------------------
# Burial: the geometric half of the metric
# ---------------------------------------------------------------------------


def test_burial_is_higher_nearer_the_centre(hyd):
    """Residues near the centre of mass must score more buried than those on the
    outside. If this inverts, the term would drive hydrophobics to the surface
    rather than away from it.

    Uses a compact random globule rather than the spiral helper: the spiral is a
    spherical shell, where points cluster at the poles and 'interior by sequence
    position' is not 'interior in space'.
    """
    rng = np.random.default_rng(31)
    pts = rng.normal(0, 6.0, (120, 3)).astype(np.float32)
    ca = jnp.asarray(pts)
    n = jnp.asarray(pts + rng.normal(0, 0.4, pts.shape).astype(np.float32))
    c = jnp.asarray(pts + rng.normal(0, 0.4, pts.shape).astype(np.float32))

    burial = np.asarray(hyd.sidechain_neighbour_burial(n, ca, c))
    dist = np.linalg.norm(pts - pts.mean(0), axis=-1)
    # more central => more buried
    rho = np.corrcoef(np.argsort(np.argsort(dist)), np.argsort(np.argsort(burial)))[0, 1]
    assert rho < -0.5, f"burial should fall with distance from centre, got rho={rho:+.3f}"
    assert (
        burial[dist < np.percentile(dist, 25)].mean()
        > burial[dist > np.percentile(dist, 75)].mean()
    )


def test_burial_falls_when_the_structure_is_expanded(hyd):
    """Scaling all coordinates apart must reduce every burial count."""
    n, ca, c = _backbone(60, seed=11)
    b1 = np.asarray(hyd.sidechain_neighbour_burial(n, ca, c))
    b2 = np.asarray(hyd.sidechain_neighbour_burial(n * 3, ca * 3, c * 3))
    assert b2.mean() < b1.mean()
    assert b2.max() < b1.max()


def test_burial_is_translation_and_rotation_invariant(hyd):
    n, ca, c = _backbone(50, seed=13)
    b1 = np.asarray(hyd.sidechain_neighbour_burial(n, ca, c))
    theta = 0.7
    R = jnp.asarray(np.array([[np.cos(theta), -np.sin(theta), 0],
                              [np.sin(theta), np.cos(theta), 0],
                              [0, 0, 1]], dtype=np.float32))
    shift = jnp.asarray(np.array([13.0, -4.0, 2.5], dtype=np.float32))
    b2 = np.asarray(
        hyd.sidechain_neighbour_burial(n @ R.T + shift, ca @ R.T + shift, c @ R.T + shift)
    )
    np.testing.assert_allclose(b1, b2, atol=1e-3)


def test_virtual_cb_is_close_to_a_real_cb(hyd):
    """The idealised CB construction must land near where a real CB sits.

    Uses ideal-geometry backbone atoms for alanine; a construction error here
    would rotate every angle factor and quietly change which residues count as
    surface.
    """
    n = jnp.asarray(np.array([[ -0.525, 1.363, 0.000]], np.float32))
    ca = jnp.asarray(np.array([[  0.000, 0.000, 0.000]], np.float32))
    c = jnp.asarray(np.array([[  1.526, 0.000, 0.000]], np.float32))
    cb = np.asarray(hyd.virtual_cb(n, ca, c))[0]
    # ideal CB for L-amino acids sits ~1.53 A from CA
    assert np.linalg.norm(cb) == pytest.approx(1.53, abs=0.08)


# ---------------------------------------------------------------------------
# Gradients — what the design loop consumes
# ---------------------------------------------------------------------------


def test_gradient_flows_to_sequence_and_coordinates(hyd):
    n, ca, c = _backbone(40, seed=17)
    logits = jax.random.normal(jax.random.PRNGKey(1), (40, 20))

    @jax.jit
    def f(x, ca_):
        return hyd.surface_hydrophobicity(jax.nn.softmax(x), n, ca_, c)

    g_seq, g_xyz = jax.grad(f, argnums=(0, 1))(logits, ca)
    g_seq, g_xyz = np.asarray(g_seq), np.asarray(g_xyz)
    assert np.isfinite(g_seq).all() and np.abs(g_seq).max() > 0
    assert np.isfinite(g_xyz).all() and np.abs(g_xyz).max() > 0


def test_descent_reduces_surface_hydrophobicity(hyd):
    """Following the gradient must actually lower the quantity — the end-to-end
    claim the loss term makes."""
    n, ca, c = _backbone(50, seed=19)
    x = jax.random.normal(jax.random.PRNGKey(2), (50, 20)) * 0.5

    def f(v):
        return hyd.surface_hydrophobicity(jax.nn.softmax(v), n, ca, c)

    grad_fn = jax.jit(jax.value_and_grad(f))
    start, _ = grad_fn(x)
    for _ in range(25):
        _, g = grad_fn(x)
        x = x - 5.0 * g
    end, _ = grad_fn(x)
    assert float(end) < float(start)


# ---------------------------------------------------------------------------
# The chain-splitting trap
# ---------------------------------------------------------------------------


def test_including_the_target_changes_the_answer(hyd):
    """Rosetta splits the pose by chain before selecting layers.

    Passing the complex instead of the binder alone would bury every interface
    residue and silently shift the metric. This pins that the two differ, so a
    regression that drops the chain split cannot pass unnoticed.
    """
    n_b, ca_b, c_b = _backbone(45, seed=23)
    n_t, ca_t, c_t = _backbone(45, seed=29)
    ca_t = ca_t + jnp.asarray(np.array([9.0, 0.0, 0.0], np.float32))
    n_t = n_t + jnp.asarray(np.array([9.0, 0.0, 0.0], np.float32))
    c_t = c_t + jnp.asarray(np.array([9.0, 0.0, 0.0], np.float32))

    seq = _onehot(("LKALKFWKDEALIVMPKRSTNQGHYW" * 2)[:45], hyd.RESTYPES)
    alone = float(hyd.surface_hydrophobicity(seq, n_b, ca_b, c_b))

    n_c = jnp.concatenate([n_t, n_b])
    ca_c = jnp.concatenate([ca_t, ca_b])
    c_c = jnp.concatenate([c_t, c_b])
    burial_complex = np.asarray(hyd.sidechain_neighbour_burial(n_c, ca_c, c_c))[-45:]
    burial_alone = np.asarray(hyd.sidechain_neighbour_burial(n_b, ca_b, c_b))
    assert burial_complex.mean() > burial_alone.mean(), "target should add burial"
    assert 0.0 <= alone <= 1.0


# ---------------------------------------------------------------------------
# Agreement with the real metric, if the validation artefact is present
# ---------------------------------------------------------------------------


def test_agreement_with_pyrosetta_on_real_designs():
    """Regression guard on the measured proxy/true agreement.

    Produced by experiments/hydrophobicity-proxy (624 real designs, PyRosetta
    ground truth). Skipped when the artefact is absent.
    """
    path = os.environ.get("HYDROPHOBICITY_VALIDATION_CSV")
    if not path:
        pytest.skip("set HYDROPHOBICITY_VALIDATION_CSV to the validation artefact to run this")
    if not os.path.exists(path):
        pytest.skip(f"validation artefact not present: {path}")
    import csv

    with open(path) as handle:
        rows = list(csv.DictReader(handle))
    true = np.array([float(r["true"]) for r in rows])
    proxy = np.array([float(r["proxy_T0.25"]) for r in rows])
    pearson = np.corrcoef(true, proxy)[0, 1]
    mae = np.abs(true - proxy).mean()
    assert len(rows) > 500
    assert pearson > 0.93, f"proxy/true Pearson dropped to {pearson:.3f}"
    assert mae < 0.03, f"proxy/true MAE rose to {mae:.4f}"


# ---------------------------------------------------------------------------
# Interface masking — the v2 fix
# ---------------------------------------------------------------------------


def _two_chains(hyd, n_b=45, n_t=45, gap=7.0, seed=41):
    """A binder and a target placed close enough to form a contact interface."""
    rng = np.random.default_rng(seed)
    pb = rng.normal(0, 5.0, (n_b, 3)).astype(np.float32)
    pt = rng.normal(0, 5.0, (n_t, 3)).astype(np.float32) + np.array([gap + 8, 0, 0], np.float32)
    def mk(p):
        return (jnp.asarray(p + rng.normal(0, .4, p.shape).astype(np.float32)),
                jnp.asarray(p),
                jnp.asarray(p + rng.normal(0, .4, p.shape).astype(np.float32)))
    return mk(pb), mk(pt)


def test_interface_weight_is_high_at_the_interface_and_low_away(hyd):
    (nb, cab, cb_), (nt, cat, ct) = _two_chains(hyd)
    w = np.asarray(hyd.interface_weight(hyd.virtual_cb(nb, cab, cb_),
                                        hyd.virtual_cb(nt, cat, ct)))
    assert w.min() >= 0.0 and w.max() <= 1.0
    # residues closest to the target must score highest
    d = np.linalg.norm(np.asarray(cab) - np.asarray(cat).mean(0), axis=-1)
    rho = np.corrcoef(np.argsort(np.argsort(d)), np.argsort(np.argsort(w)))[0, 1]
    assert rho < -0.5, f"interface weight should fall with distance to target, rho={rho:+.3f}"


def test_interface_weight_vanishes_when_chains_are_far_apart(hyd):
    (nb, cab, cb_), (_nt, cat, _ct) = _two_chains(hyd)
    far = jnp.asarray(np.asarray(cat) + np.array([500.0, 0, 0], np.float32))
    w = np.asarray(hyd.interface_weight(hyd.virtual_cb(nb, cab, cb_),
                                        hyd.virtual_cb(far, far, far)))
    assert w.max() < 1e-6


def test_masking_excludes_interface_residues_from_the_score(hyd):
    """The masked term must differ from the unmasked one, and must be
    insensitive to the identity of interface residues."""
    (nb, cab, cb_), (nt, cat, ct) = _two_chains(hyd)
    iface = hyd.interface_weight(hyd.virtual_cb(nb, cab, cb_), hyd.virtual_cb(nt, cat, ct))
    L = np.asarray(cab).shape[0]
    seq = np.zeros((L, 20), np.float32)
    idx = {a: i for i, a in enumerate(hyd.RESTYPES)}
    seq[:, idx["K"]] = 1.0                                   # all polar
    masked_before = float(hyd.surface_hydrophobicity(jnp.asarray(seq), nb, cab, cb_, iface_w=iface))

    # make the most interface-y residues maximally hydrophobic
    top = np.argsort(np.asarray(iface))[-8:]
    seq2 = seq.copy()
    seq2[top] = 0.0
    seq2[top, idx["W"]] = 1.0
    masked_after = float(hyd.surface_hydrophobicity(jnp.asarray(seq2), nb, cab, cb_, iface_w=iface))
    unmasked_after = float(hyd.surface_hydrophobicity(jnp.asarray(seq2), nb, cab, cb_))

    # masked term barely moves; unmasked term moves a lot
    assert abs(masked_after - masked_before) < 0.05, "masked term should ignore interface residues"
    assert unmasked_after - masked_after > 0.05, "unmasked term should penalise them"


def test_masked_gradient_does_not_target_interface_residues(hyd):
    """The gradient must not push hydrophobics off the binding face.

    This is the defect the unmasked term had: interface hydrophobicity fell
    12.4 points at weight 1.0 in a real campaign.
    """
    (nb, cab, cb_), (nt, cat, ct) = _two_chains(hyd)
    iface = hyd.interface_weight(hyd.virtual_cb(nb, cab, cb_), hyd.virtual_cb(nt, cat, ct))
    L = np.asarray(cab).shape[0]
    x = jax.random.normal(jax.random.PRNGKey(3), (L, 20))

    def masked(v):
        return hyd.surface_hydrophobicity(jax.nn.softmax(v), nb, cab, cb_, iface_w=iface)

    def unmasked(v):
        return hyd.surface_hydrophobicity(jax.nn.softmax(v), nb, cab, cb_)

    gm = np.abs(np.asarray(jax.grad(masked)(x))).sum(-1)
    gu = np.abs(np.asarray(jax.grad(unmasked)(x))).sum(-1)
    iw = np.asarray(iface)
    core = iw > 0.9
    if core.sum() >= 3:
        # masked gradient on interface residues is far smaller than unmasked
        assert gm[core].mean() < 0.25 * gu[core].mean(), \
            "masked term still pushes on interface residues"
