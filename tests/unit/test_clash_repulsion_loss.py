"""Unit tests for the inter-chain steric-repulsion loss (``clash_rep``).

The clash-repulsion term is a soft van-der-Waals wall on cross-chain heavy-atom
pairs closer than ``d0`` Angstroms. It gives the optimiser a gradient that pushes
the binder out of the target's volume during partial hallucination, instead of
only rejecting clashing designs after the fact. See
``src/design/loss_functions.add_clash_repulsion_loss``.

These tests are CPU-only and need no GPU or pipeline run. They verify that the
term:
  * computes on a small two-chain example;
  * has a finite gradient that flows through the atom positions with no NaN/inf,
    including two atoms at distance -> 0;
  * is non-zero when chains overlap and exactly zero when well separated;
  * is registered ONLY on the partial-hallucination path (so de novo and
    redesign, and the shipped defaults, leave stock BindCraft unchanged).

The partial-craft container ships jax but not pytest, so this file runs both
ways:

    JAX_PLATFORMS=cpu python tests/unit/test_clash_repulsion_loss.py     # standalone
    JAX_PLATFORMS=cpu pytest tests/unit/test_clash_repulsion_loss.py     # if pytest present

The engine module is loaded directly by file path so that importing the package
(``src/__init__`` -> pyrosetta, which may be a different version in the test
container) is not required.
"""

import importlib.util
import os
import pathlib
import re

os.environ.setdefault("JAX_PLATFORMS", "cpu")

try:
    # colabdesign is a guard only: the modules _load pulls in reach the complete library
    # at import time, so a host without it fails here exactly as one without jax does.
    import colabdesign  # noqa: F401
    import jax
    import jax.numpy as jnp
except ModuleNotFoundError as exc:   # collected by pytest on a host missing either
    # Skip rather than let the ImportError out: at collection time an uncaught one
    # aborts the entire run, so every other suite reports nothing either.
    import pytest
    pytest.skip(f"{exc.name} is not installed", allow_module_level=True)
import numpy as np

# ---------------------------------------------------------------------------
# Load the engine modules directly by path (avoids the src package __init__).
# ---------------------------------------------------------------------------
REPO = pathlib.Path(__file__).resolve().parents[2]


def _load(relpath, name):
    path = REPO / relpath
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_lf = _load("src/design/loss_functions.py", "clashrep_loss_functions")
add_clash_repulsion_loss = _lf.add_clash_repulsion_loss

ATOM37 = 37
CA = 1  # index of the C-alpha atom in AF2's atom37 layout
D0 = 3.5  # default heavy-atom contact threshold (Angstrom)


# ---------------------------------------------------------------------------
# Minimal test doubles / builders
# ---------------------------------------------------------------------------
class _FakeAF:
    """Stand-in exposing exactly the attributes add_clash_repulsion_loss touches."""

    def __init__(self, binder_len, target_len):
        self._binder_len = binder_len
        # Read at registration, to slice the binder x target block. The term used to
        # build the whole atom-by-atom matrix and mask it with `asym_id`, which needed no
        # target length -- and cost about 3.5 GB per intermediate on a real target.
        self._target_len = target_len
        self._callbacks = {"model": {"loss": []}}
        self.opt = {"weights": {}}


def _register(binder_len=10, target_len=1, weight=1.0, d0=D0):
    """Register the loss on a fake model and return (model, loss_fn).

    ``target_len`` must match the number of chain-A residues the ``_two_chain`` call in
    the same test builds, because the loss slices on it.
    """
    af = _FakeAF(binder_len, target_len)
    add_clash_repulsion_loss(af, weight=weight, d0=d0)
    loss_fn = af._callbacks["model"]["loss"][-1]
    return af, loss_fn


def _two_chain(coordsA, coordsB):
    """Build (inputs, outputs, pos_array) for two chains.

    One heavy atom (CA) per residue at the given coordinates; chain A is
    ``asym_id`` 0, chain B is ``asym_id`` 1.
    """
    coords = list(coordsA) + list(coordsB)
    nA, nB = len(coordsA), len(coordsB)
    N = nA + nB
    pos = np.zeros((N, ATOM37, 3), dtype=np.float32)
    mask = np.zeros((N, ATOM37), dtype=np.float32)
    for i, c in enumerate(coords):
        pos[i, CA] = c
        mask[i, CA] = 1.0
    asym = np.array([0] * nA + [1] * nB, dtype=np.float32)
    inputs = {"asym_id": jnp.asarray(asym)}
    outputs = {
        "structure_module": {
            "final_atom_positions": jnp.asarray(pos),
            "final_atom_mask": jnp.asarray(mask),
        }
    }
    return inputs, outputs, pos


def _eval(loss_fn, inputs, outputs):
    return float(loss_fn(inputs, outputs)["clash_rep"])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_registration_sets_weight_and_callback():
    """Registering appends one loss callback and stores the weight in opt."""
    af, _ = _register(weight=1.5)
    assert len(af._callbacks["model"]["loss"]) == 1
    assert af.opt["weights"]["clash_rep"] == 1.5

    # weight=0 is the monitor-only mode: still registered, contributes nothing.
    af0, _ = _register(weight=0.0)
    assert af0.opt["weights"]["clash_rep"] == 0.0
    assert len(af0._callbacks["model"]["loss"]) == 1


def test_computes_on_two_chains():
    """The term evaluates to a finite scalar on a small two-chain input."""
    _, loss_fn = _register(binder_len=1)
    inputs, outputs, _ = _two_chain([(0.0, 0.0, 0.0)], [(1.0, 0.0, 0.0)])
    val = _eval(loss_fn, inputs, outputs)
    assert np.isfinite(val)


def test_nonzero_when_overlapping():
    """Overlapping cross-chain atoms (dist < d0) give a positive penalty.

    One binder residue, one target residue, CA-CA distance 1.0 A < d0 3.5 A.
    Hand value: the single binder-target pair contributes relu(d0-dist)^2, normalised
    per binder residue. The number is what the old form gave too -- it summed both
    ordered pairs and halved them -- so this pins the value across the rewrite.
    """
    binder_len = 1
    _, loss_fn = _register(binder_len=binder_len, target_len=1)
    inputs, outputs, _ = _two_chain([(0.0, 0.0, 0.0)], [(1.0, 0.0, 0.0)])
    val = _eval(loss_fn, inputs, outputs)
    assert val > 0.0

    dist = np.sqrt(1.0 + 1e-4)  # sqrt(d2 + eps)
    expected = (D0 - dist) ** 2 / binder_len
    assert np.isclose(val, expected, rtol=1e-3)


def test_zero_when_well_separated():
    """Cross-chain atoms beyond d0 contribute exactly zero (relu cutoff)."""
    _, loss_fn = _register(binder_len=1)
    inputs, outputs, _ = _two_chain([(0.0, 0.0, 0.0)], [(100.0, 0.0, 0.0)])
    val = _eval(loss_fn, inputs, outputs)
    assert val == 0.0


def test_no_penalty_within_same_chain():
    """Two clashing atoms on the SAME chain are ignored (cross-chain only).

    Structural now rather than masked: the term slices the binder against the target, so
    a same-chain pair cannot be formed at all. Both residues are target residues here,
    so `target_len` is 2 and the binder slice is empty.
    """
    # Both residues in chain A, overlapping; no chain B.
    _, loss_fn = _register(binder_len=2, target_len=2)
    inputs, outputs, _ = _two_chain([(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)], [])
    val = _eval(loss_fn, inputs, outputs)
    assert val == 0.0


def test_gradient_flows_and_is_finite():
    """Gradient wrt atom positions is finite (no NaN/inf) on an overlap."""
    _, loss_fn = _register(binder_len=1)
    inputs, outputs, pos = _two_chain([(0.0, 0.0, 0.0)], [(1.0, 0.0, 0.0)])
    mask = outputs["structure_module"]["final_atom_mask"]

    def scalar(pos_arr):
        out = {"structure_module": {"final_atom_positions": pos_arr,
                                    "final_atom_mask": mask}}
        return loss_fn(inputs, out)["clash_rep"]

    grad = jax.grad(scalar)(jnp.asarray(pos))
    assert bool(jnp.all(jnp.isfinite(grad)))
    # The overlapping pair must actually receive a non-zero push.
    assert float(jnp.max(jnp.abs(grad))) > 0.0


def test_gradient_finite_at_zero_distance():
    """Two atoms exactly superposed (dist -> 0): value and gradient stay finite.

    This is the case the ``sqrt(d2 + eps)`` softening exists for; without it the
    gradient would be NaN.
    """
    _, loss_fn = _register(binder_len=1)
    inputs, outputs, pos = _two_chain([(0.0, 0.0, 0.0)], [(0.0, 0.0, 0.0)])
    mask = outputs["structure_module"]["final_atom_mask"]

    val = _eval(loss_fn, inputs, outputs)
    assert np.isfinite(val)
    assert val > 0.0  # fully penetrated -> maximum penalty

    def scalar(pos_arr):
        out = {"structure_module": {"final_atom_positions": pos_arr,
                                    "final_atom_mask": mask}}
        return loss_fn(inputs, out)["clash_rep"]

    grad = jax.grad(scalar)(jnp.asarray(pos))
    assert bool(jnp.all(jnp.isfinite(grad)))


def test_monotonic_deeper_overlap_hurts_more():
    """Penalty increases as a cross-chain pair penetrates deeper."""
    _, loss_fn = _register(binder_len=1)
    near = _eval(loss_fn, *_two_chain([(0.0, 0.0, 0.0)], [(3.0, 0.0, 0.0)])[:2])
    deep = _eval(loss_fn, *_two_chain([(0.0, 0.0, 0.0)], [(0.5, 0.0, 0.0)])[:2])
    assert deep > near > 0.0


# --- gating: partial only; de novo / redesign and defaults are inert ---------
def test_default_advanced_settings_are_inert():
    """Shipped AdvancedSettings defaults leave the term OFF (stock BindCraft)."""
    settings = _load("src/config/settings.py", "clashrep_settings")
    adv = settings.AdvancedSettings()
    assert adv.use_clash_repulsion_loss is False
    assert adv.weights_clash_repulsion == 0.0
    assert adv.clash_repulsion_d0 == 3.5


def test_registered_only_on_partial_path():
    """add_clash_repulsion_loss is called only in the partial trajectory method.

    Guards the partial-only gating: de novo (generate_trajectory) and redesign
    (generate_binder_redesign_trajectory) must never register the term, so their
    optimisation is byte-for-byte unchanged.
    """
    src = (REPO / "src/design/trajectory_generator.py").read_text()

    # Map each generate_* method to its line span.
    starts = {}
    lines = src.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"\s*def (generate_\w+)\(", line)
        if m:
            starts[m.group(1)] = i
    assert "generate_partial_hallucination_trajectory" in starts
    assert "generate_trajectory" in starts

    ordered = sorted(starts.items(), key=lambda kv: kv[1])
    spans = {}
    for idx, (name, ln) in enumerate(ordered):
        end = ordered[idx + 1][1] if idx + 1 < len(ordered) else len(lines)
        spans[name] = (ln, end)

    call_lines = [i for i, line in enumerate(lines)
                  if "add_clash_repulsion_loss(" in line]
    assert call_lines, "expected the loss to be registered somewhere"

    p_lo, p_hi = spans["generate_partial_hallucination_trajectory"]
    for ln in call_lines:
        assert p_lo <= ln < p_hi, (
            f"add_clash_repulsion_loss called outside the partial method at line {ln}")


# ---------------------------------------------------------------------------
# Standalone runner (so it works in the container without pytest)
# ---------------------------------------------------------------------------
def _main():
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failures = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as exc:
            failures += 1
            print(f"FAIL  {t.__name__}: {exc!r}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
