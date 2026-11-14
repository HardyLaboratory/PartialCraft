"""The zero-weight parity battery, as engine test infrastructure.

A hallucination loss term -- a term added to the AlphaFold2 hallucination loss
that the binder design loop minimises -- must satisfy one invariant: registered
at weight 0 it changes nothing. Not statistically similar, identical. Every
experiment on these terms is a paired comparison against an unbiased control
arm, and several of them read a *shared* control block, so a term that perturbs
at weight 0 corrupts every experiment at once.

This module holds that battery once. A term is described by :class:`Term` and
gets the complete set of checks in :data:`CHECKS`; a new term is one registry
entry, and a new check extends every term.

The three defect classes the battery is built to catch:

* a NaN gradient. ``jnp.linalg.norm`` has a NaN gradient at an exact-zero
  distance-matrix diagonal, and a NaN survives multiplication by a zero loss
  weight, so it reaches the optimiser inside a control arm.
  :func:`check_gradients_are_finite` is the check for this class.
* a vacuous parity check. The off-epitope term reads AlphaFold2's distogram --
  the predicted residue-pair distance distribution -- and nothing else, so a
  gradient check that differentiates only the sequence and the coordinates
  asserts nothing about it. :data:`DIFFERENTIATED_INPUTS` is therefore defined
  in one place and includes the distogram, and every gradient check asserts the
  baseline carries a non-zero gradient in each input.
* co-registration. Terms that are each individually exact can move the sequence
  gradient by one float32 unit in the last place when registered together,
  because ``jax.jit`` re-fuses the whole graph when ops are added to it.
  :func:`check_co_registration_parity` bounds that residual and separates it
  from a real perturbation by re-registering the terms in reverse order.
"""

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("colabdesign")

from conftest import FakeAFModel, fake_complex

#: Largest relative move allowed in a gradient several terms are fused into.
#: One float32 unit in the last place is 1.2e-7 relative, so this admits a
#: small multiple of one ULP and nothing of the size of a real perturbation.
ONE_ULP = 1e-6


@dataclasses.dataclass(frozen=True)
class Term:
    """A hallucination loss term, as the battery needs to see it.

    * ``name`` -- the term's name in failure messages.
    * ``register`` -- ``register(model, weight)`` adds the term to a
      ColabDesign-style design model at that weight.
    * ``keys`` -- the loss-dictionary keys the term writes, both its loss and
      its logged metrics.
    """

    name: str
    register: Callable[[Any, float], Any]
    keys: tuple[str, ...]

    def __str__(self) -> str:
        return self.name


# ---------------------------------------------------------------------------
# The differentiated inputs, defined once
# ---------------------------------------------------------------------------


def _read_sequence(outputs, seq):
    return seq["input"]


def _write_sequence(outputs, seq, value):
    soft = jax.nn.softmax(value)
    return outputs, {**seq, "input": value, "logits": value, "soft": soft,
                     "pseudo": soft, "pssm": soft,
                     "hard": jax.nn.one_hot(soft.argmax(-1), 20)}


def _read_structure(outputs, seq):
    return outputs["structure_module"]["final_atom_positions"]


def _write_structure(outputs, seq, value):
    return ({**outputs,
             "structure_module": {**outputs["structure_module"],
                                  "final_atom_positions": value}}, seq)


def _read_distogram(outputs, seq):
    return outputs["distogram"]["logits"]


def _write_distogram(outputs, seq, value):
    return ({**outputs, "distogram": {**outputs["distogram"], "logits": value}},
            seq)


#: Every input the total loss is differentiated with respect to, as
#: ``(name, read(outputs, seq), write(outputs, seq, value) -> (outputs, seq))``.
#: Adding a row extends every gradient check below, for every term at once.
DIFFERENTIATED_INPUTS = (
    ("sequence", _read_sequence, _write_sequence),
    ("structure", _read_structure, _write_structure),
    ("distogram", _read_distogram, _write_distogram),
)

#: The names in :data:`DIFFERENTIATED_INPUTS`, in order.
INPUT_NAMES = tuple(name for name, _read, _write in DIFFERENTIATED_INPUTS)


# ---------------------------------------------------------------------------
# The model under test
# ---------------------------------------------------------------------------


def baseline_model():
    """A design model carrying three stock loss terms and nothing else.

    The battery compares this model against the same model with one further
    term registered at weight 0, so the stock terms are what parity has to
    preserve. ``i_con`` stands in for BindCraft's own contact objective: it
    reads the distogram, so the baseline carries a distogram gradient for a
    distogram-reading term to be measured against.
    """
    from colabdesign.af.loss import get_contact_map

    model = FakeAFModel()

    def stock(inputs, outputs, seq):
        xyz = outputs["structure_module"]["final_atom_positions"]
        ca = xyz[-model._binder_len:, 1]
        s = seq["soft"][0][-model._binder_len:]
        cmap = get_contact_map(outputs, dist=8.0)
        return {"rg": jnp.sqrt(jnp.square(ca - ca.mean(0)).sum(-1).mean() + 1e-8),
                "helix": (s ** 2).sum(),
                "i_con": -cmap[-model._binder_len:, :model._target_len].mean()}

    model._callbacks["model"]["loss"].append(stock)
    model.opt["weights"]["rg"] = 0.3
    model.opt["weights"]["helix"] = 0.7
    model.opt["weights"]["i_con"] = 1.0
    return model


def total_and_losses(model, outputs, seq):
    """``(total loss, {loss key: value})`` as Python floats."""
    total, losses = model._model(outputs, seq)
    return float(total), {k: float(v) for k, v in losses.items()}


def gradients(model, outputs, seq) -> dict[str, np.ndarray]:
    """Gradient of the total loss w.r.t. every :data:`DIFFERENTIATED_INPUTS`.

    The gradient, not the loss, is what the optimiser steps along, so
    bit-identical gradients at the same seed give a bit-identical trajectory.
    """
    values = [read(outputs, seq) for _name, read, _write in DIFFERENTIATED_INPUTS]

    def total(*args):
        o, s = outputs, seq
        for (_name, _read, write), value in zip(DIFFERENTIATED_INPUTS, args, strict=False):
            o, s = write(o, s, value)
        return model._model(o, s)[0]

    parts = jax.grad(jax.jit(total), argnums=tuple(range(len(values))))(*values)
    return {name: np.asarray(part) for name, part in zip(INPUT_NAMES, parts, strict=False)}


def _pair(term: Term, weight: float, seed: int):
    """A baseline model, the same model with ``term`` registered, and a fixture."""
    outputs, seq, _ca = fake_complex(seed=seed)
    control = baseline_model()
    treated = baseline_model()
    term.register(treated, weight)
    return control, treated, outputs, seq


def _assert_baseline_is_not_flat(grads: dict[str, np.ndarray]):
    """Without this every gradient check below can pass on an all-zero array."""
    for name in INPUT_NAMES:
        assert np.abs(grads[name]).max() > 0, (
            f"the baseline carries no {name} gradient, so a {name}-reading term "
            f"has nothing to be checked against")


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------


def check_total_loss_bit_identical(term: Term, seed: int = 0):
    """At weight 0 the term leaves the total loss exactly as it was."""
    control, treated, outputs, seq = _pair(term, 0.0, seed)
    control_total, _losses = total_and_losses(control, outputs, seq)
    treated_total, _losses = total_and_losses(treated, outputs, seq)
    assert treated_total == control_total, (
        f"{term} at weight 0 moved the total loss by "
        f"{treated_total - control_total:.6g}")


def check_pre_existing_keys_unchanged(term: Term, seed: int = 0):
    """At weight 0 the term overwrites no other term's loss key."""
    control, treated, outputs, seq = _pair(term, 0.0, seed)
    _total, control_losses = total_and_losses(control, outputs, seq)
    _total, treated_losses = total_and_losses(treated, outputs, seq)
    for key, value in control_losses.items():
        assert key in treated_losses, f"{term} removed {key!r}"
        assert treated_losses[key] == value, (
            f"{term} at weight 0 changed {key!r} from {value!r} to "
            f"{treated_losses[key]!r}")


def check_gradients_bit_identical(term: Term, seed: int = 3):
    """At weight 0 the term leaves every differentiated gradient exact.

    Every input in :data:`DIFFERENTIATED_INPUTS` is covered, and the baseline
    is asserted to carry a gradient in each, so a term that reads only one of
    them cannot pass on a gradient it never touches.
    """
    control, treated, outputs, seq = _pair(term, 0.0, seed)
    control_grads = gradients(control, outputs, seq)
    treated_grads = gradients(treated, outputs, seq)
    _assert_baseline_is_not_flat(control_grads)
    for name in INPUT_NAMES:
        got, want = treated_grads[name], control_grads[name]
        assert np.array_equal(got, want), (
            f"{term} at weight 0 changed the {name} gradient; "
            f"max |delta| = {np.abs(got - want).max():.6g}")


def check_gradients_are_finite(term: Term, seed: int = 3):
    """No NaN reaches the optimiser through a zero weight.

    A NaN survives multiplication by a zero loss weight, so a term whose
    gradient is NaN -- ``jnp.linalg.norm`` at an exact-zero distance-matrix
    diagonal is the case that has occurred twice -- poisons the gradient of a
    control arm even though its own contribution to the loss is 0. The total
    loss stays finite in that state, so this check is not implied by the
    bit-identity of the total.
    """
    control, treated, outputs, seq = _pair(term, 0.0, seed)
    for label, model in (("baseline", control), (str(term), treated)):
        for name, grad in gradients(model, outputs, seq).items():
            bad = int((~np.isfinite(grad)).sum())
            assert bad == 0, (
                f"{label} at weight 0 produced {bad} non-finite entries in the "
                f"{name} gradient; a NaN is not masked by a zero weight")


def check_metrics_logged_at_zero_weight(term: Term, seed: int = 0):
    """The term still reports its metrics, which is why it is registered at 0."""
    outputs, seq, _ca = fake_complex(seed=seed)
    model = baseline_model()
    term.register(model, 0.0)
    _total, losses = total_and_losses(model, outputs, seq)
    for key in term.keys:
        assert key in losses, f"{term} did not log {key!r}"
        assert np.isfinite(losses[key]), f"{term} logged a non-finite {key!r}"
        assert model.opt["weights"][key] == 0, (
            f"{term} registered {key!r} at weight {model.opt['weights'][key]!r}")


def check_non_zero_weight_moves_the_total(term: Term, weight: float = 1.5,
                                          seed: int = 0):
    """The counterpart of parity: a term that is silently inert passes every
    check above, so the battery also asserts the term can move the loss."""
    control, treated, outputs, seq = _pair(term, weight, seed)
    control_total, _losses = total_and_losses(control, outputs, seq)
    treated_total, _losses = total_and_losses(treated, outputs, seq)
    assert treated_total != control_total, (
        f"{term} at weight {weight} left the total loss at {control_total!r}; "
        f"the term is inert and its parity checks are vacuous")


#: The complete per-term battery. A term registered in a test module is
#: parametrised over this mapping, so it gets every check and cannot be given
#: a weaker subset.
CHECKS: dict[str, Callable[[Term], None]] = {
    "total_loss_bit_identical": check_total_loss_bit_identical,
    "pre_existing_keys_unchanged": check_pre_existing_keys_unchanged,
    "gradients_bit_identical": check_gradients_bit_identical,
    "gradients_are_finite": check_gradients_are_finite,
    "metrics_logged_at_zero_weight": check_metrics_logged_at_zero_weight,
    "non_zero_weight_moves_the_total": check_non_zero_weight_moves_the_total,
}


def run_battery(term: Term):
    """Every check in :data:`CHECKS`, in name order."""
    for name in sorted(CHECKS):
        CHECKS[name](term)


# ---------------------------------------------------------------------------
# Several terms at once
# ---------------------------------------------------------------------------


def check_co_registration_parity(terms: Sequence[Term], seed: int = 5,
                                 relaxed: Sequence[str] = ("sequence",),
                                 tolerance: float = ONE_ULP):
    """Registered side by side at weight 0, the terms stay inert.

    * the total loss is bit-identical to the baseline;
    * every gradient not named in ``relaxed`` is bit-identical;
    * every gradient named in ``relaxed`` moves by less than ``tolerance``
      relative to its own largest entry;
    * registering the same terms in reverse order gives a bit-identical answer
      for every input. That is what distinguishes an XLA re-fusion residual
      from a real perturbation: re-fusion is a property of the graph, so it
      does not depend on the order the terms were added in, whereas a term that
      actually perturbs the loss reassociates the sum when it moves.

    Each term on its own is exactly bit-identical, which
    :func:`check_gradients_bit_identical` asserts.
    """
    outputs, seq, _ca = fake_complex(seed=seed)
    control = baseline_model()
    treated = baseline_model()
    reordered = baseline_model()
    for term in terms:
        term.register(treated, 0.0)
    for term in reversed(list(terms)):
        term.register(reordered, 0.0)

    names = ", ".join(str(t) for t in terms)
    control_total, _losses = total_and_losses(control, outputs, seq)
    treated_total, _losses = total_and_losses(treated, outputs, seq)
    assert treated_total == control_total, (
        f"{names} registered together at weight 0 moved the total loss by "
        f"{treated_total - control_total:.6g}")

    control_grads = gradients(control, outputs, seq)
    treated_grads = gradients(treated, outputs, seq)
    reordered_grads = gradients(reordered, outputs, seq)
    _assert_baseline_is_not_flat(control_grads)

    for name in INPUT_NAMES:
        got, want = treated_grads[name], control_grads[name]
        assert np.isfinite(got).all(), (
            f"{names} registered together produced a non-finite {name} gradient")
        assert np.array_equal(reordered_grads[name], got), (
            f"registering {names} in reverse order changed the {name} gradient "
            f"by {np.abs(reordered_grads[name] - got).max():.6g}; the residual "
            f"is a perturbation by one of the terms, not XLA re-fusion")
        if name in relaxed:
            relative = np.abs(got - want).max() / np.abs(want).max()
            assert relative < tolerance, (
                f"{names} moved the {name} gradient by {relative:.3g} relative, "
                f"beyond the {tolerance:.0e} re-fusion allowance")
        else:
            assert np.array_equal(got, want), (
                f"{names} registered together changed the {name} gradient; "
                f"max |delta| = {np.abs(got - want).max():.6g}")
