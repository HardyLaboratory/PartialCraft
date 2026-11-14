"""The exposed-surface-mass term.

The term stands in for `largest_coexposed_patch`, and the substitutions it makes
are recorded in `src/design/patch_loss.py`. These tests cover what the
substitutions must still get right: exposure has to fall as burial rises, a
compact binder has to carry less exposed mass than an extended one of the same
length, and the term has to refuse to run on an unmeasured burial midpoint
rather than silently scoring everything as exposed.
"""

import numpy as np
import pytest
from conftest import load_module

jnp = pytest.importorskip("jax.numpy")


@pytest.fixture(scope="module")
def patchmod():
    return load_module("patch_loss")


def _globule(n_res, seed=0, spread=6.0):
    """Backbone N, CA, C of a random globule, as the SAP tests build one."""
    rng = np.random.default_rng(seed)
    p = rng.normal(0, spread, (n_res, 3)).astype(np.float32)
    return (jnp.asarray(p + rng.normal(0, 0.4, p.shape).astype(np.float32)),
            jnp.asarray(p),
            jnp.asarray(p + rng.normal(0, 0.4, p.shape).astype(np.float32)))


class _Model:
    """A design model reduced to what this term touches."""

    def __init__(self, binder_len):
        self._binder_len = binder_len
        self._target_len = 0
        self._len = binder_len
        self.opt = {"weights": {}}
        # ColabDesign's keys, and only those. An earlier stub also carried a
        # "metric" key, which the real model does not have, so a term appending to
        # it passed here and raised KeyError on the first real trajectory.
        self._callbacks = {"model": {"loss": [], "pre": [], "post": []}}


def test_exposure_falls_as_burial_rises(patchmod):
    burial = jnp.asarray([0.0, 1.0, 2.0, 4.0, 8.0])
    e = np.asarray(patchmod.exposure_from_burial(burial, midpoint=1.621,
                                                 scale=1.085))
    assert np.all(np.diff(e) < 0)
    assert e[0] > 0.5 > e[-1]


def test_exposure_is_a_half_at_the_midpoint(patchmod):
    e = float(patchmod.exposure_from_burial(jnp.asarray([1.621]),
                                            midpoint=1.621, scale=1.085)[0])
    assert e == pytest.approx(0.5, abs=1e-6)


def test_a_compact_globule_carries_less_exposed_mass_than_an_extended_one(
        patchmod):
    """The direction the term steers in, on the one comparison it must get right."""
    model_c, model_x = _Model(60), _Model(60)
    patchmod.add_patch_loss(model_c, weight=1.0, midpoint=1.621, scale=1.085)
    patchmod.add_patch_loss(model_x, weight=1.0, midpoint=1.621, scale=1.085)
    loss_fn = model_c._callbacks["model"]["loss"][0]

    def mass(spread):
        n, ca, c = _globule(60, seed=1, spread=spread)
        xyz = np.zeros((60, 37, 3), np.float32)
        xyz[:, 0], xyz[:, 1], xyz[:, 2] = np.asarray(n), np.asarray(ca), np.asarray(c)
        out = {"structure_module": {"final_atom_positions": jnp.asarray(xyz)}}
        return float(loss_fn({}, out, {})["patch"])

    assert mass(4.0) < mass(12.0)


def test_the_term_refuses_an_unmeasured_midpoint_or_scale(patchmod):
    model = _Model(60)
    with pytest.raises(ValueError, match="measured burial midpoint"):
        patchmod.add_patch_loss(model, weight=1.0, midpoint=None, scale=1.085)
    with pytest.raises(ValueError, match="measured burial midpoint"):
        patchmod.add_patch_loss(model, weight=1.0, midpoint=1.621, scale=None)
    with pytest.raises(ValueError, match="scale must be positive"):
        patchmod.add_patch_loss(model, weight=1.0, midpoint=1.621, scale=0.0)


def test_registration_sets_the_weight_and_logs_both_metrics(patchmod):
    model = _Model(60)
    patchmod.add_patch_loss(model, weight=0.3, midpoint=1.621, scale=1.085)
    assert model.opt["weights"]["patch"] == 0.3
    # The loss callback and the metric callback, the latter with its keys at 0.
    assert len(model._callbacks["model"]["loss"]) == 2
    assert model.opt["weights"]["patch_mass"] == 0
    assert model.opt["weights"]["patch_exposed"] == 0

    n, ca, c = _globule(60, seed=2, spread=6.0)
    xyz = np.zeros((60, 37, 3), np.float32)
    xyz[:, 0], xyz[:, 1], xyz[:, 2] = np.asarray(n), np.asarray(ca), np.asarray(c)
    out = {"structure_module": {"final_atom_positions": jnp.asarray(xyz)}}
    metrics = model._callbacks["model"]["loss"][1]({}, out, {})
    assert set(metrics) == {"patch_mass", "patch_exposed"}
    assert 0.0 <= float(metrics["patch_mass"]) <= 60.0
    assert 0 <= int(metrics["patch_exposed"]) <= 60


def test_the_trajectory_sd_divides_the_loss_and_not_the_metric(patchmod):
    """One weight means the same across terms only if the divisor is applied."""
    plain, scaled = _Model(60), _Model(60)
    patchmod.add_patch_loss(plain, weight=1.0, midpoint=1.621, scale=1.085,
                            trajectory_sd=1.0)
    patchmod.add_patch_loss(scaled, weight=1.0, midpoint=1.621, scale=1.085,
                            trajectory_sd=4.0)
    n, ca, c = _globule(60, seed=3, spread=6.0)
    xyz = np.zeros((60, 37, 3), np.float32)
    xyz[:, 0], xyz[:, 1], xyz[:, 2] = np.asarray(n), np.asarray(ca), np.asarray(c)
    out = {"structure_module": {"final_atom_positions": jnp.asarray(xyz)}}
    a = float(plain._callbacks["model"]["loss"][0]({}, out, {})["patch"])
    b = float(scaled._callbacks["model"]["loss"][0]({}, out, {})["patch"])
    assert b == pytest.approx(a / 4.0, rel=1e-5)
    m_a = float(plain._callbacks["model"]["loss"][1]({}, out, {})["patch_mass"])
    m_b = float(scaled._callbacks["model"]["loss"][1]({}, out, {})["patch_mass"])
    assert m_a == pytest.approx(m_b, rel=1e-6)
