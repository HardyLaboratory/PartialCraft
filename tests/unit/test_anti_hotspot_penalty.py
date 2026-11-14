"""Tests for the composable anti-hotspot contact-share penalty."""

import numpy as np
import pytest

jnp = pytest.importorskip("jax.numpy")

# `src.design.loss_functions` reaches PyRosetta through the `src` package __init__. PyRosetta
# is licensed and not on PyPI, so this suite runs in the container and skips on a plain
# interpreter.
pytest.importorskip("pyrosetta")

from src.design.loss_functions import add_anti_hotspot_penalty


class FakeModel:
    """Minimal stand-in for the ColabDesign model the loss attaches to."""

    def __init__(self, target_len):
        self._target_len = target_len
        self.opt = {"weights": {}}
        self._callbacks = {"model": {"loss": []}}


def _outputs(target_xyz, binder_xyz):
    """One atom per residue, all present, in the layout the loss expects."""
    xyz = np.concatenate([target_xyz, binder_xyz]).astype(np.float32)
    return {"structure_module": {
        "final_atom_positions": jnp.asarray(xyz[:, None, :]),
        "final_atom_mask": jnp.ones((xyz.shape[0], 1), dtype=jnp.float32)}}


def _value(target_len, avoid, target_xyz, binder_xyz, cutoff=8.0):
    m = FakeModel(target_len)
    add_anti_hotspot_penalty(m, avoid, weight=1.0, cutoff=cutoff)
    return float(m._callbacks["model"]["loss"][0](
        {}, _outputs(target_xyz, binder_xyz))["anti_hs_pen"])


def test_registers_weight_and_callback():
    m = FakeModel(4)
    add_anti_hotspot_penalty(m, [0, 1], weight=0.7)
    assert m.opt["weights"]["anti_hs_pen"] == 0.7
    assert len(m._callbacks["model"]["loss"]) == 1


def test_binder_on_avoided_residues_scores_near_one():
    target = np.array([[0., 0., 0.], [4., 0., 0.], [40., 0., 0.], [44., 0., 0.]])
    binder = np.array([[2., 3., 0.]])          # beside residues 0 and 1 only
    assert _value(4, [0, 1], target, binder) > 0.99


def test_binder_on_allowed_residues_scores_near_zero():
    target = np.array([[0., 0., 0.], [4., 0., 0.], [40., 0., 0.], [44., 0., 0.]])
    binder = np.array([[42., 3., 0.]])         # beside residues 2 and 3 only
    assert _value(4, [0, 1], target, binder) < 0.01


def test_straddling_binder_scores_between():
    target = np.array([[0., 0., 0.], [10., 0., 0.]])
    binder = np.array([[5., 2., 0.]])          # equidistant from both
    v = _value(2, [0], target, binder)
    assert 0.4 < v < 0.6


def test_detached_binder_scores_worst_not_best():
    """The 1 - inside/(...) polarity: not binding must not win.

    An outside/(inside+outside) form would score a detached binder 0, the best
    available, which rewards abandoning the interface.
    """
    target = np.array([[0., 0., 0.], [10., 0., 0.]])
    far = np.array([[0., 0., 500.]])
    assert _value(2, [0], target, far) == pytest.approx(1.0, abs=1e-3)


def test_scaling_every_contact_leaves_the_ratio_unchanged():
    """Shrinking the interface uniformly must not lower the loss.

    This is what an absolute penalty gets gamed by: the optimiser reduces contact
    everywhere rather than moving the binder.
    """
    target = np.array([[0., 0., 0.], [10., 0., 0.]])
    close = _value(2, [0], target, np.array([[5., 1., 0.]]))
    loose = _value(2, [0], target, np.array([[5., 3., 0.]]))
    assert close == pytest.approx(loose, abs=1e-3)


def test_contacts_beyond_the_cutoff_do_not_count():
    target = np.array([[0., 0., 0.], [10., 0., 0.]])
    binder = np.array([[9., 0., 0.]])          # 9 A from residue 0, 1 A from 1
    assert _value(2, [0], target, binder, cutoff=4.0) < 0.01
    assert _value(2, [0], target, binder, cutoff=20.0) > 0.05


def test_binder_residues_are_excluded_from_the_target_side():
    """Only the first _target_len residues are scored as target."""
    target = np.array([[0., 0., 0.], [10., 0., 0.]])
    binder = np.array([[10., 1., 0.], [10., 2., 0.]])
    v = _value(2, [0], target, binder)
    assert v < 0.05     # binder-binder proximity must not register as avoided mass
