"""Tests for the off-epitope contact-fraction term.

Two things are load-bearing and neither is the arithmetic. First, the epitope
definition has to be the *same* on both sides -- the loss and the reference
metric must agree about which target residues count -- because the fidelity
check compares two deliberately different contact statistics against each
other and any drift in the epitope would be attributed to that difference.
Second, the term must refuse to run without a hotspot set rather than become
identically zero, which would make a treatment arm a control arm.
"""

import json
import os

import numpy as np
import pytest
from conftest import FakeAFModel, fake_complex, load_module

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("colabdesign")


@pytest.fixture(scope="module")
def epi():
    return load_module("epitope_loss")


# ---------------------------------------------------------------------------
# The epitope definition, shared with the reference metric
# ---------------------------------------------------------------------------


def test_the_shell_radius_matches_the_reference_metrics_library(epi):
    """``EPITOPE_SHELL`` in ``tools/nudge_metrics_lib.py`` is 8.0 A. The two
    numbers are not allowed to differ: the loss and the endpoint would then be
    scored on different epitopes."""
    assert epi.EPITOPE_SHELL == 8.0


def test_the_shell_mask_matches_a_direct_numpy_computation(epi):
    rng = np.random.default_rng(0)
    ca = rng.normal(0, 12.0, (60, 3)).astype(np.float32)
    hotspots = np.array([3, 17, 41], np.int32)

    d = np.linalg.norm(ca[:, None, :] - ca[hotspots][None, :, :], axis=-1)
    expected = (d.min(axis=1) <= 8.0).astype(np.float32)

    got = np.asarray(epi.epitope_shell_mask(ca, hotspots))
    np.testing.assert_array_equal(got, expected)


def test_the_shell_mask_gives_the_same_answer_in_numpy_and_jax(epi):
    """The validation harness calls it with numpy and the loss with JAX."""
    rng = np.random.default_rng(1)
    ca = rng.normal(0, 12.0, (50, 3)).astype(np.float32)
    hotspots = np.array([5, 20], np.int32)
    np.testing.assert_array_equal(
        np.asarray(epi.epitope_shell_mask(ca, hotspots)),
        np.asarray(epi.epitope_shell_mask(jnp.asarray(ca), jnp.asarray(hotspots))))


def test_a_hotspot_is_always_on_its_own_epitope(epi):
    rng = np.random.default_rng(2)
    ca = rng.normal(0, 40.0, (30, 3)).astype(np.float32)
    hotspots = np.array([0, 11, 29], np.int32)
    mask = np.asarray(epi.epitope_shell_mask(ca, hotspots))
    assert mask[hotspots].min() == 1.0


def test_the_shell_grows_with_its_radius(epi):
    rng = np.random.default_rng(3)
    ca = rng.normal(0, 12.0, (80, 3)).astype(np.float32)
    hotspots = np.array([7], np.int32)
    sizes = [float(np.asarray(epi.epitope_shell_mask(ca, hotspots, r)).sum())
             for r in (4.0, 8.0, 16.0, 400.0)]
    assert sizes == sorted(sizes)
    assert sizes[0] >= 1.0 and sizes[-1] == len(ca)


# ---------------------------------------------------------------------------
# The fraction itself
# ---------------------------------------------------------------------------


def test_contact_entirely_on_the_epitope_gives_zero(epi):
    cmap = np.zeros((10, 10), np.float32)
    cmap[6, 1] = 0.9                                  # binder row 6, target 1
    epitope = np.zeros(4, np.float32)
    epitope[1] = 1.0
    v = float(epi.off_epitope_fraction(jnp.asarray(cmap), 6, 4, jnp.asarray(epitope)))
    assert v == pytest.approx(0.0, abs=1e-5)


def test_contact_entirely_off_the_epitope_gives_one(epi):
    cmap = np.zeros((10, 10), np.float32)
    cmap[6, 3] = 0.9
    epitope = np.zeros(4, np.float32)
    epitope[1] = 1.0
    v = float(epi.off_epitope_fraction(jnp.asarray(cmap), 6, 4, jnp.asarray(epitope)))
    assert v == pytest.approx(1.0, abs=1e-5)


def test_the_fraction_is_the_probability_weighted_share(epi):
    rng = np.random.default_rng(5)
    cmap = rng.uniform(0, 1, (25, 25)).astype(np.float32)
    epitope = (rng.uniform(0, 1, 10) > 0.5).astype(np.float32)
    cross = cmap[-15:, :10]
    expected = 1.0 - (cross * epitope[None, :]).sum() / cross.sum()
    got = float(epi.off_epitope_fraction(jnp.asarray(cmap), 15, 10,
                                         jnp.asarray(epitope)))
    assert got == pytest.approx(float(expected), abs=1e-5)


def test_the_target_block_is_read_from_the_front_and_the_binder_from_the_back(epi):
    """Getting the two blocks the wrong way round would score the target's
    internal contacts and go unnoticed, because the number stays in [0, 1]."""
    cmap = np.zeros((12, 12), np.float32)
    cmap[:5, :5] = 1.0                                # target-target only
    epitope = np.zeros(5, np.float32)
    v = float(epi.off_epitope_fraction(jnp.asarray(cmap), 7, 5, jnp.asarray(epitope)))
    assert not np.isfinite(v) or v == pytest.approx(1.0, abs=1e-3)
    cmap[-7:, :5] = 1.0
    epitope[:] = 1.0
    v = float(epi.off_epitope_fraction(jnp.asarray(cmap), 7, 5, jnp.asarray(epitope)))
    assert v == pytest.approx(0.0, abs=1e-5)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def test_registration_without_a_hotspot_set_raises(epi):
    """A silent fall-back to "the whole target is the epitope" would make the
    loss identically zero and the arm a non-treatment."""
    model = FakeAFModel()
    with pytest.raises(ValueError, match="hotspot"):
        epi.add_off_epitope_loss(model, weight=0.3)


def test_a_hotspot_outside_the_target_chain_raises(epi):
    model = FakeAFModel(target_len=40, binder_len=45)
    with pytest.raises(ValueError, match="outside the target"):
        epi.add_off_epitope_loss(model, weight=0.3, hotspot=[41])


def test_the_term_registers_its_key_and_metrics(epi):
    """The loss key carries the normalised value; ``off_epitope_raw`` the fraction."""
    model = FakeAFModel(hotspot=[2, 3, 4])
    epi.add_off_epitope_loss(model, weight=0.4)
    assert model.opt["weights"]["off_epitope"] == 0.4
    for key in ("off_epitope_raw", "strict_off_epitope", "soft_contacts"):
        assert model.opt["weights"][key] == 0

    outputs, seq, _ = fake_complex()
    total, losses = model._model(outputs, seq)
    assert 0.0 <= float(losses["off_epitope_raw"]) <= 1.0
    assert float(losses["off_epitope"]) == pytest.approx(
        float(losses["off_epitope_raw"]) / epi.TRAJECTORY_SD, rel=1e-5)
    assert float(losses["strict_off_epitope"]) >= float(losses["off_epitope_raw"])
    assert float(losses["soft_contacts"]) > 0
    assert float(total) == pytest.approx(0.4 * float(losses["off_epitope"]), rel=1e-5)


def test_the_hotspot_set_is_taken_from_the_model_when_not_passed(epi):
    outputs, seq, _ = fake_complex()
    from_opt = FakeAFModel(hotspot=[1, 9, 20])
    epi.add_off_epitope_loss(from_opt, weight=1.0)
    explicit = FakeAFModel()
    epi.add_off_epitope_loss(explicit, weight=1.0, hotspot=[1, 9, 20])
    assert (float(from_opt._model(outputs, seq)[1]["off_epitope"])
            == float(explicit._model(outputs, seq)[1]["off_epitope"]))


# ---------------------------------------------------------------------------
# Gradient behaviour
# ---------------------------------------------------------------------------


def test_the_epitope_mask_carries_no_gradient(epi):
    """The loss must move contacts onto the epitope, never the epitope onto
    the contacts. Without ``stop_gradient`` the cheapest descent direction is
    to slide the target's CA atoms so the shell swallows the stray contacts."""
    model = FakeAFModel(hotspot=[2, 3, 4])
    epi.add_off_epitope_loss(model, weight=1.0, add_metric=False)
    outputs, seq, _ = fake_complex()
    xyz = outputs["structure_module"]["final_atom_positions"]

    def f(x):
        return model._model(
            {"structure_module": {"final_atom_positions": x},
             "distogram": {"logits": jax.lax.stop_gradient(
                 outputs["distogram"]["logits"])}}, seq)[0]

    g = np.asarray(jax.grad(f)(xyz))
    assert np.isfinite(g).all()
    # the only path from coordinates to the loss is the epitope mask, and it
    # is cut, so the gradient through the structure module is exactly zero
    assert np.abs(g).max() == 0.0


def test_the_gradient_reaches_the_distogram(epi):
    model = FakeAFModel(hotspot=[2, 3, 4])
    epi.add_off_epitope_loss(model, weight=1.0, add_metric=False)
    outputs, seq, _ = fake_complex()

    def f(logits):
        return model._model(
            {"structure_module": outputs["structure_module"],
             "distogram": {"logits": logits}}, seq)[0]

    g = np.asarray(jax.grad(f)(outputs["distogram"]["logits"]))
    assert np.isfinite(g).all() and np.abs(g).max() > 0
    # and only through the binder-target block
    _binder, target = model._binder_len, model._target_len
    assert np.abs(g[:target, :target]).max() == 0.0


def test_descent_moves_contact_onto_the_epitope(epi):
    """The end-to-end claim: following the gradient lowers the fraction."""
    model = FakeAFModel(hotspot=[2, 3, 4])
    epi.add_off_epitope_loss(model, weight=1.0, add_metric=False)
    outputs, seq, _ = fake_complex()
    logits = outputs["distogram"]["logits"]

    def f(x):
        return model._model({"structure_module": outputs["structure_module"],
                             "distogram": {"logits": x}}, seq)[0]

    grad_fn = jax.jit(jax.value_and_grad(f))
    start = float(grad_fn(logits)[0])
    for _ in range(15):
        logits = logits - 20.0 * grad_fn(logits)[1]
    assert float(grad_fn(logits)[0]) < start - 0.01


# ---------------------------------------------------------------------------
# Agreement with the reference statistic on real designs
# ---------------------------------------------------------------------------


def test_agreement_with_the_reference_on_real_designs():
    """Regression guard on the measured contact-probability/atom-count
    agreement. Produced by ``tools/validate_nudge_terms.py``."""
    path = os.environ.get("NUDGE_VALIDATION_JSON")
    if not path:
        pytest.skip("set NUDGE_VALIDATION_JSON to the validation artefact to run this")
    if not os.path.exists(path):
        pytest.skip(f"validation artefact not present: {path}")
    with open(path) as handle:
        report = json.load(handle)["off_epitope_fraction"]
    assert report["n"] >= 50
    assert report["spearman"] >= report["recorded_spearman"] - 0.05
