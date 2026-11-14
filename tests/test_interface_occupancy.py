"""Tests for the interface interstitial-occupancy penalty.

The term is a hallucination loss, so what these tests pin is the behaviour a
trajectory depends on: that it is inert at weight zero, that its gradient acts
on the interface, that descending it raises interface occupancy, and that a
larger interface does not buy a lower penalty. Its agreement with BindCraft's
``PackStat`` column is a measurement on real structures, not a test; it is made
by ``tools/validate_interface_occupancy.py`` and reported in
``docs/interface_occupancy.md``.
"""

import numpy as np
import pytest
from conftest import FakeAFModel, fake_complex, load_module

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


@pytest.fixture(scope="module")
def io():
    return load_module("interface_occupancy")


@pytest.fixture(scope="module")
def hyd():
    return load_module("hydrophobicity")


def _globule(n_res, centre, seed, spread=6.0):
    """``(n, ca, c)`` of a compact random globule, as float32 JAX arrays."""
    rng = np.random.default_rng(seed)
    ca = (rng.normal(0, spread, (n_res, 3)) + np.asarray(centre)).astype(np.float32)
    n = ca + rng.normal(0, 0.45, ca.shape).astype(np.float32)
    c = ca + rng.normal(0, 0.45, ca.shape).astype(np.float32)
    return jnp.asarray(n), jnp.asarray(ca), jnp.asarray(c)


def _complex(binder_res=45, target_res=55, gap=13.0, seed=0, spread=6.0):
    """A binder globule and a target globule ``gap`` apart along x."""
    binder = _globule(binder_res, (gap, 0.0, 0.0), seed, spread)
    target = _globule(target_res, (-gap, 0.0, 0.0), seed + 1, spread)
    return binder, target


def _call(io, binder, target, **kwargs):
    return io.interface_occupancy_deficit(*binder, *target, **kwargs)


# ---------------------------------------------------------------------------
# The occupancy count
# ---------------------------------------------------------------------------


def test_occupancy_excludes_the_residue_itself(io):
    """A single CB has no neighbours. Without the diagonal mask it would count
    itself as one, shifting the reference by exactly 1."""
    cb = jnp.zeros((1, 3), jnp.float32)
    assert float(io.soft_occupancy(cb)[0]) == pytest.approx(0.0, abs=1e-6)


def test_occupancy_is_a_half_count_at_the_radius(io):
    """Two CBs exactly ``OCCUPANCY_RADIUS`` apart contribute sigmoid(0) each."""
    cb = jnp.asarray([[0.0, 0.0, 0.0], [io.OCCUPANCY_RADIUS, 0.0, 0.0]], jnp.float32)
    occ = np.asarray(io.soft_occupancy(cb))
    assert occ == pytest.approx([0.5, 0.5], abs=1e-4)


def test_occupancy_reduces_to_a_hard_neighbour_count_at_low_temperature(io):
    """At ``temp`` -> 0 the soft count is the number of CBs within the radius.

    Bracketed rather than equated: a pair sitting within 0.05 A of the radius is
    still mid-sigmoid at this temperature, so the count is checked to lie
    between the hard counts at radius -/+ 0.05 A.
    """
    band = 0.05
    _n, ca, _c = _globule(60, (0, 0, 0), seed=7)
    occ = np.asarray(io.soft_occupancy(ca, temp=1e-3))
    d = np.linalg.norm(np.asarray(ca)[:, None] - np.asarray(ca)[None, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    lower = (d < io.OCCUPANCY_RADIUS - band).sum(-1).astype(float)
    upper = (d < io.OCCUPANCY_RADIUS + band).sum(-1).astype(float)

    assert (upper > lower).any(), "the fixture has no borderline pair to bracket"
    assert np.all(occ >= lower - 1e-3)
    assert np.all(occ <= upper + 1e-3)


def test_a_denser_structure_has_a_higher_occupancy(io):
    _n, ca, _c = _globule(70, (0, 0, 0), seed=11)
    loose = float(np.asarray(io.soft_occupancy(ca)).mean())
    tight = float(np.asarray(io.soft_occupancy(ca * 0.75)).mean())
    assert tight > loose


# ---------------------------------------------------------------------------
# The exact-zero distance diagonal, which is where a NaN gradient comes from
# ---------------------------------------------------------------------------


def test_linalg_norm_would_produce_a_nan_gradient_on_this_matrix(io):
    """The hazard the ``sqrt(d2 + EPS)`` form exists to avoid, demonstrated.

    ``jnp.linalg.norm`` of a coordinate difference matrix is exactly 0 on the
    diagonal, where ``d(sqrt)/dx`` is infinite. The resulting NaN survives
    multiplication by a zero loss weight, so a term written the obvious way
    would corrupt every control arm that registers it. If this test ever stops
    failing to be finite, JAX changed and the guard below can be relaxed.
    """
    _n, ca, _c = _globule(12, (0, 0, 0), seed=13)

    def naive(x):
        d = jnp.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
        p = jax.nn.sigmoid((io.OCCUPANCY_RADIUS - d) / io.OCCUPANCY_TEMP)
        return (p * (1.0 - jnp.eye(x.shape[0]))).sum()

    assert not np.isfinite(np.asarray(jax.grad(naive)(ca))).all()


def test_the_occupancy_gradient_is_finite(io):
    _n, ca, _c = _globule(40, (0, 0, 0), seed=17)
    g = np.asarray(jax.grad(lambda x: io.soft_occupancy(x).sum())(ca))
    assert np.isfinite(g).all()
    assert np.abs(g).max() > 0


def test_the_gradient_is_finite_when_two_residues_coincide(io):
    """Coincident CBs put an exact zero off the diagonal as well, which a
    diagonal mask alone would not cover."""
    binder, target = _complex(seed=19)
    n, ca, c = binder
    ca = ca.at[3].set(ca[2])
    n = n.at[3].set(n[2])
    c = c.at[3].set(c[2])

    def f(x):
        return _call(io, (n, x, c), target)[0]

    g = np.asarray(jax.grad(f)(ca))
    assert np.isfinite(g).all()


# ---------------------------------------------------------------------------
# The deficit and the aggregation
# ---------------------------------------------------------------------------


def test_the_deficit_is_one_sided(io):
    """An interface already above the reference must sit near zero, so the term
    cannot keep pulling the two chains into each other."""
    binder, target = _complex(gap=9.0, spread=4.5, seed=23)
    penalty, occupancy, _size = _call(io, binder, target, reference=3.0)
    assert float(occupancy) > 3.0
    assert 0.0 <= float(penalty) < 0.2


def test_the_penalty_rises_with_the_reference_occupancy(io):
    binder, target = _complex(seed=29)
    values = [float(_call(io, binder, target, reference=r)[0])
              for r in (4.0, 10.0, 16.0)]
    assert values == sorted(values)


def test_a_more_open_interface_is_penalised_more(io):
    """The direction the term exists to express: spreading the residues out
    lowers occupancy and must raise the penalty."""
    binder, target = _complex(seed=31, spread=5.0)
    tight = float(_call(io, binder, target)[0])
    loose = float(_call(io, tuple(x * 1.25 for x in binder),
                        tuple(x * 1.25 for x in target))[0])
    assert loose > tight


def test_only_interface_residues_are_scored(io, hyd):
    """The penalty must equal the interface-weighted mean of the deficit over
    the whole complex, and nothing else. Computed here from the parts, so an
    edit that quietly changed the weighting would fail."""
    binder, target = _complex(seed=37)
    penalty, occupancy, size = _call(io, binder, target)

    cb_b = hyd.virtual_cb(*binder)
    cb_t = hyd.virtual_cb(*target)
    w = np.asarray(io.complex_interface_weight(cb_b, cb_t))
    occ = np.asarray(io.soft_occupancy(io.concat_cb(cb_b, cb_t)))
    deficit = np.logaddexp(0.0, io.REFERENCE_OCCUPANCY - occ)

    assert float(size) == pytest.approx(w.sum(), rel=1e-5)
    assert float(penalty) == pytest.approx((w * deficit).sum() / w.sum(), rel=1e-4)
    assert float(occupancy) == pytest.approx((w * occ).sum() / w.sum(), rel=1e-4)


# ---------------------------------------------------------------------------
# Enlarging the interface, the gaming route the mean formulation closes
# ---------------------------------------------------------------------------


def _duplicate(binder, target, offset=400.0, scale=1.0):
    """A second, non-interacting copy of the complex ``offset`` away along x.

    ``scale`` expands the copy about its own centre, so the added interface can
    be made worse-packed than the original while the original is untouched.
    """
    shift = jnp.asarray([offset, 0.0, 0.0], jnp.float32)

    def copy(chain):
        centre = chain[1].mean(0)
        return tuple((x - centre) * scale + centre + shift for x in chain)

    b2, t2 = copy(binder), copy(target)
    return (tuple(jnp.concatenate([a, b]) for a, b in zip(binder, b2, strict=False)),
            tuple(jnp.concatenate([a, b]) for a, b in zip(target, t2, strict=False)))


def test_doubling_the_interface_leaves_the_penalty_unchanged(io):
    """Two copies of the same complex, far enough apart not to see each other,
    have exactly twice the interface at exactly the same packing. The penalty
    must not move.

    This is the property the interface-weighted **mean** buys. The same
    quantity aggregated as a sum doubles, which is asserted below so the test
    fails if the formulation is ever changed back.
    """
    binder, target = _complex(seed=41)
    one_penalty, _occ, one_size = _call(io, binder, target)
    two_penalty, _occ2, two_size = _call(io, *_duplicate(binder, target))

    assert float(two_size) == pytest.approx(2.0 * float(one_size), rel=1e-3)
    assert float(two_penalty) == pytest.approx(float(one_penalty), rel=1e-3)
    assert (float(two_penalty) * float(two_size)
            == pytest.approx(2.0 * float(one_penalty) * float(one_size), rel=1e-3))


def test_enlarging_the_interface_with_worse_packing_raises_the_penalty(io):
    """The gaming route stated in full: a design cannot lower the term by
    acquiring more interface. Added interface that is more open than what is
    already there must cost, not pay."""
    binder, target = _complex(seed=43)
    base = float(_call(io, binder, target)[0])
    grown_penalty, _occ, grown_size = _call(
        io, *_duplicate(binder, target, scale=1.3))
    assert float(grown_size) > 1.5 * float(_call(io, binder, target)[2])
    assert float(grown_penalty) > base


# ---------------------------------------------------------------------------
# Gradient
# ---------------------------------------------------------------------------


def test_interface_membership_carries_no_gradient(io):
    """Without ``stop_gradient`` the cheapest descent direction is to re-weight
    the interface away from the residues that score badly rather than to fill
    the void beside them."""
    binder, target = _complex(seed=47)
    n, ca, c = binder

    def with_stop(x):
        return _call(io, (n, x, c), target)[0]

    def without_stop(x):
        return _call(io, (n, x, c), target, stop_interface_gradient=False)[0]

    a = np.asarray(jax.grad(with_stop)(ca))
    b = np.asarray(jax.grad(without_stop)(ca))
    assert np.isfinite(a).all() and np.abs(a).max() > 0
    assert not np.allclose(a, b, atol=1e-8), "stop_gradient is not taking effect"
    assert float(with_stop(ca)) == pytest.approx(float(without_stop(ca)), rel=1e-6)


def test_the_gradient_acts_on_the_interface_and_not_elsewhere(io):
    """A binder lobe 80 A from the target must receive no force.

    Both lobes belong to the binder chain, so this separates "acts on the
    binder" from "acts on the interface".
    """
    contact = _globule(30, (13.0, 0.0, 0.0), seed=53, spread=5.0)
    distant = _globule(30, (95.0, 0.0, 0.0), seed=54, spread=5.0)
    binder = tuple(jnp.concatenate([a, b]) for a, b in zip(contact, distant, strict=False))
    target = _globule(50, (-13.0, 0.0, 0.0), seed=55, spread=5.5)

    n, ca, c = binder
    grad = np.asarray(jax.grad(lambda x: _call(io, (n, x, c), target)[0])(ca))
    force = np.linalg.norm(grad, axis=-1)

    near, far = force[:30], force[30:]
    assert np.isfinite(force).all()
    assert near.max() > 1e-4, "the term does not act on the interface at all"
    assert far.max() < 1e-8, f"a lobe 80 A away received force {far.max():.3g}"


def test_descent_raises_the_interface_occupancy(io):
    """At a large weight the term must move its own target in the intended
    direction: interface occupancy up, penalty down."""
    binder, target = _complex(seed=59, gap=15.0, spread=7.0)
    n, ca, c = binder
    x = ca

    grad_fn = jax.jit(jax.value_and_grad(
        lambda v: _call(io, (n, v, c), target)[0]))
    start_penalty, start_occupancy, _ = _call(io, (n, x, c), target)
    for _ in range(40):
        x = x - 2.0 * grad_fn(x)[1]
    end_penalty, end_occupancy, _ = _call(io, (n, x, c), target)

    assert float(end_occupancy) > float(start_occupancy)
    assert float(end_penalty) < float(start_penalty)


# ---------------------------------------------------------------------------
# Registration on a design model
# ---------------------------------------------------------------------------


def test_the_loss_registers_its_key_and_metrics(io):
    model = FakeAFModel()
    io.add_interface_occupancy_loss(model, weight=0.4)
    outputs, seq, _ = fake_complex()
    total, losses = model._model(outputs, seq)

    assert model.opt["weights"]["interface_occupancy_deficit"] == 0.4
    assert model.opt["weights"]["interface_occupancy"] == 0
    assert model.opt["weights"]["interface_size"] == 0
    assert float(losses["interface_occupancy_deficit"]) >= 0
    assert float(losses["interface_size"]) > 0
    assert float(total) == pytest.approx(
        0.4 * float(losses["interface_occupancy_deficit"]), rel=1e-5)


def test_the_metric_form_registers_no_weighted_loss(io):
    model = FakeAFModel()
    io.add_interface_occupancy_metric(model)
    outputs, seq, _ = fake_complex()
    _total, losses = model._model(outputs, seq)
    assert model.opt["weights"]["interface_occupancy_deficit"] == 0
    assert "interface_occupancy" in losses


def test_a_monomer_model_raises(io):
    """The term is an interface quantity. On a monomer every interface weight
    is zero and the loss is identically zero, which would make an arm a
    non-treatment without anything failing."""
    with pytest.raises(ValueError, match="target chain"):
        io.add_interface_occupancy_loss(FakeAFModel(target_len=0), weight=1.0)


def test_zero_weight_leaves_the_loss_and_gradient_bit_identical(io):
    """The property every shared control arm rests on, checked here as well as
    in ``tests/test_nudge_zero_weight_parity.py`` because this term is the one
    whose distance matrix has an exact-zero diagonal."""
    outputs, seq, _ = fake_complex(seed=61)

    def stock(inputs, outputs, seq):
        xyz = outputs["structure_module"]["final_atom_positions"]
        ca = xyz[-45:, 1]
        return {"rg": jnp.sqrt(jnp.square(ca - ca.mean(0)).sum(-1).mean() + 1e-8)}

    def build(weight=None):
        model = FakeAFModel()
        model._callbacks["model"]["loss"].append(stock)
        model.opt["weights"]["rg"] = 0.3
        if weight is not None:
            io.add_interface_occupancy_loss(model, weight=weight)
        return model

    def grad_of(model):
        xyz = outputs["structure_module"]["final_atom_positions"]

        def f(coords):
            o = {"structure_module": {"final_atom_positions": coords},
                 "distogram": outputs["distogram"]}
            return model._model(o, seq)[0]

        return np.asarray(jax.grad(jax.jit(f))(xyz))

    control, treated = build(), build(0.0)
    assert (float(treated._model(outputs, seq)[0])
            == float(control._model(outputs, seq)[0]))

    g_control, g_treated = grad_of(control), grad_of(treated)
    assert np.isfinite(g_treated).all(), "a NaN leaked through the zero weight"
    assert np.array_equal(g_treated, g_control)


def test_the_default_settings_switch_the_term_off():
    from src.config.settings import AdvancedSettings

    defaults = AdvancedSettings.__dataclass_fields__
    assert defaults["use_interface_occupancy_loss"].default is False
    assert defaults["use_interface_occupancy_metric"].default is False
    assert defaults["weights_interface_occupancy"].default == 0.0


def test_the_settings_defaults_match_the_module_constants(io):
    """A drift between the two would silently run the arm at a different
    reference occupancy from the one the agreement was measured at."""
    from src.config.settings import AdvancedSettings

    defaults = AdvancedSettings.__dataclass_fields__
    assert defaults["interface_occupancy_reference"].default == io.REFERENCE_OCCUPANCY
    assert defaults["interface_occupancy_radius"].default == io.OCCUPANCY_RADIUS
    assert defaults["interface_occupancy_temperature"].default == io.OCCUPANCY_TEMP
    assert (defaults["interface_occupancy_deficit_temperature"].default
            == io.DEFICIT_TEMP)
