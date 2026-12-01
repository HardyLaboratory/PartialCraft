"""The zero-weight parity battery, checked against terms that are known bad.

Each defect class the battery exists for is reproduced here as a toy loss term, and the
check for that class is asserted to reject it. A check weakened to the point of being
vacuous fails one of these.

**These toys are the only terms the battery is ever run against.** No engine term --
``add_clash_repulsion_loss``, ``add_anti_hotspot_penalty``, ``add_target_exclusion_loss``
or ``add_target_anchor_loss`` -- is registered through :class:`Term` anywhere in this
repository, so the battery currently validates only itself. Those four are checked by
hand-rolled parity assertions in ``tests/unit/test_clash_repulsion_loss.py``,
``tests/unit/test_anti_hotspot_penalty.py`` and
``tests/unit/test_target_crop_exclusion.py`` instead.

Registering them here would replace those hand-rolled assertions with one registry entry
each, which is what the battery was built for. It needs the AlphaFold2 output fixtures
those three suites already construct, so it is a real piece of work rather than a
one-liner -- hence this note rather than a silent gap.
"""

import numpy as np
import pytest
import zero_weight_parity as zwp
from zero_weight_parity import Term

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


def _register_nan_gradient(model, weight):
    """The NaN-through-a-zero-weight defect, as it has twice occurred.

    ``jnp.linalg.norm`` of a difference matrix has an exact-zero diagonal, and
    its gradient there is NaN. The ``1 - eye`` mask removes the diagonal from
    the value, so the loss is finite, but the reverse pass multiplies NaN by 0
    and stays NaN. The term's weight is 0, and NaN times 0 is NaN.
    """
    def loss(outputs):
        ca = outputs["structure_module"]["final_atom_positions"][:, 1]
        L = ca.shape[0]
        d = jnp.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
        return {"toy_nan": (d * (1.0 - jnp.eye(L))).sum()}

    model._callbacks["model"]["loss"].append(loss)
    model.opt["weights"]["toy_nan"] = weight


def _register_distogram_only(model, weight):
    """The vacuous-check defect: a perturbation visible only in the distogram.

    The value is exactly zero, so the total loss and the sequence and structure
    gradients are bit-identical. Only the gradient with respect to AlphaFold2's
    distogram moves, which a battery that does not differentiate the distogram
    cannot see.
    """
    def loss(outputs):
        probe = jnp.tanh(outputs["distogram"]["logits"]).sum()
        return {"toy_distogram": probe - jax.lax.stop_gradient(probe)}

    model._callbacks["model"]["loss"].append(loss)


def _register_key_clobber(model, weight):
    """A term that overwrites a pre-existing loss key instead of adding one."""
    def loss(outputs):
        return {"rg": jnp.float32(0.0)}

    model._callbacks["model"]["loss"].append(loss)


def _register_inert(model, weight):
    """A term that is identically zero, so no weight makes it a treatment."""
    def loss(outputs):
        return {"toy_inert": jnp.float32(0.0)}

    model._callbacks["model"]["loss"].append(loss)
    model.opt["weights"]["toy_inert"] = weight


NAN_TERM = Term("toy_nan", _register_nan_gradient, ("toy_nan",))
DISTOGRAM_TERM = Term("toy_distogram", _register_distogram_only,
                      ("toy_distogram",))
CLOBBER_TERM = Term("toy_clobber", _register_key_clobber, ("rg",))
INERT_TERM = Term("toy_inert", _register_inert, ("toy_inert",))


def test_a_nan_gradient_at_weight_zero_is_caught():
    with pytest.raises(AssertionError, match="non-finite"):
        zwp.check_gradients_are_finite(NAN_TERM)


def test_the_nan_term_keeps_the_total_loss_finite():
    """Why :func:`check_gradients_are_finite` is a separate check: the defect
    is invisible in the loss and only appears in the gradient."""
    zwp.check_total_loss_bit_identical(NAN_TERM)


def test_a_distogram_only_perturbation_is_caught():
    with pytest.raises(AssertionError, match="changed the distogram gradient"):
        zwp.check_gradients_bit_identical(DISTOGRAM_TERM)


def test_the_distogram_only_perturbation_is_invisible_in_the_total():
    """The earlier per-experiment check differentiated the sequence and the
    coordinates only, and this term passes both of those."""
    zwp.check_total_loss_bit_identical(DISTOGRAM_TERM)
    zwp.check_pre_existing_keys_unchanged(DISTOGRAM_TERM)


def test_overwriting_a_pre_existing_key_is_caught():
    with pytest.raises(AssertionError, match="changed 'rg'"):
        zwp.check_pre_existing_keys_unchanged(CLOBBER_TERM)


def test_an_inert_term_is_caught():
    with pytest.raises(AssertionError, match="inert"):
        zwp.check_non_zero_weight_moves_the_total(INERT_TERM)


def test_the_inert_term_passes_every_parity_check():
    """Which is what makes the non-zero-weight counterpart necessary."""
    for name in sorted(zwp.CHECKS):
        if name != "non_zero_weight_moves_the_total":
            zwp.CHECKS[name](INERT_TERM)


def test_the_battery_rejects_each_bad_term():
    for term in (NAN_TERM, DISTOGRAM_TERM, CLOBBER_TERM, INERT_TERM):
        with pytest.raises(AssertionError):
            zwp.run_battery(term)


def test_the_baseline_carries_a_gradient_in_every_differentiated_input():
    """Without this the bit-identity checks compare arrays of zeros."""
    outputs, seq, _ca = zwp.fake_complex(seed=3)
    grads = zwp.gradients(zwp.baseline_model(), outputs, seq)
    assert set(grads) == set(zwp.INPUT_NAMES)
    for name in zwp.INPUT_NAMES:
        assert np.isfinite(grads[name]).all()
        assert np.abs(grads[name]).max() > 0


def test_the_distogram_is_a_differentiated_input():
    assert "distogram" in zwp.INPUT_NAMES


def test_co_registration_catches_a_term_that_perturbs():
    """A real perturbation survives the reversed-order comparison, so it is not
    absorbed by the re-fusion allowance."""
    with pytest.raises(AssertionError):
        zwp.check_co_registration_parity([NAN_TERM, DISTOGRAM_TERM])
