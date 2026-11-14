"""The three steering terms are on one scale, so one weight means one thing.

``planning/nudge_experiment_plans.md`` §4 fixes the pilot weights on a term
"normalised to zero mean and unit standard deviation". Nothing implemented that
normalisation, so ``weights_off_epitope: 0.3`` and ``weights_sap: 0.3`` were
weights on quantities whose across-trajectory standard deviations differ by a
factor of 60, and two of the three pilot arms never reached the pre-registered
5% gradient-share floor. They were reported as non-treatments.

Four checks, and the defect fails all four:

* the constant each term divides by is the ``AdvancedSettings`` default, so a
  run configured through settings gets the same number the module documents;
* the loss is exactly the raw term divided by that constant, and so is its
  gradient, so the constant scales the term's contribution and nothing else;
* the constant is the across-trajectory standard deviation actually measured --
  the pilot's per-trajectory values divided by it have unit spread;
* at the pre-registered w = 0.3 every term then clears the 5% gradient-share
  floor, which is the failure this whole file exists to prevent recurring.

The last two read the pilot's own measurements from ``tests/data``: the term
values and the gradient probe are properties of real hallucination
trajectories, and no synthetic fixture reproduces their scale. The probe data
was recorded at engine commit ``83f823c``, before the terms were normalised, so
the shares in it are on the raw scale and this file rescales them.
"""

import csv
import os
import statistics

import numpy as np
import pytest
from conftest import FakeAFModel, fake_complex, load_module

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("colabdesign")

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

HOTSPOT = [2, 3, 4, 17]

#: Pre-registered floor: below this share of the total loss gradient norm at
#: w = 0.3 an arm is a non-treatment and no null is claimed from it.
GRADIENT_FLOOR = 0.05


def _terms():
    sap = load_module("sap_loss")
    epi = load_module("epitope_loss")
    bur = load_module("burial_losses")
    return {
        "sap": (
            lambda m, w, sd: sap.add_sap_loss(m, weight=w, trajectory_sd=sd),
            sap.TRAJECTORY_SD, "sap_trajectory_sd"),
        "off_epitope": (
            lambda m, w, sd: epi.add_off_epitope_loss(
                m, weight=w, hotspot=HOTSPOT, trajectory_sd=sd),
            epi.TRAJECTORY_SD, "off_epitope_trajectory_sd"),
        "buried_unsat": (
            lambda m, w, sd: bur.add_buried_unsat_loss(
                m, weight=w, trajectory_sd=sd),
            bur.BURIED_UNSAT_TRAJECTORY_SD, "buried_unsat_trajectory_sd"),
    }


TERMS = _terms()
NAMES = sorted(TERMS)


def _read(name):
    with open(os.path.join(DATA, name)) as handle:
        return list(csv.DictReader(handle))


def _loss_value(term, trajectory_sd, seed=0):
    register, _sd, _key = TERMS[term]
    outputs, seq, _ca = fake_complex(seed=seed)
    model = FakeAFModel()
    register(model, 0.0, trajectory_sd)
    return float(model._model(outputs, seq)[1][term])


def _term_gradient(term, weight, trajectory_sd, seed=0):
    """Gradient of ``weight * term`` w.r.t. sequence, coordinates and distogram."""
    register, _sd, _key = TERMS[term]
    outputs, seq, _ca = fake_complex(seed=seed)
    model = FakeAFModel()
    register(model, weight, trajectory_sd)

    xyz = outputs["structure_module"]["final_atom_positions"]
    dgram = outputs["distogram"]["logits"]
    logits = seq["input"]

    def total(x, coords, dg):
        soft = jax.nn.softmax(x)
        s = {**seq, "input": x, "logits": x, "soft": soft, "pseudo": soft,
             "pssm": soft, "hard": jax.nn.one_hot(soft.argmax(-1), 20)}
        o = {"structure_module": {"final_atom_positions": coords},
             "distogram": {**outputs["distogram"], "logits": dg}}
        return model._model(o, s)[0]

    parts = jax.grad(total, argnums=(0, 1, 2))(logits, xyz, dgram)
    return np.concatenate([np.asarray(p).ravel() for p in parts])


@pytest.mark.parametrize("term", NAMES)
def test_the_module_constant_is_the_settings_default(term):
    from src.config.settings import AdvancedSettings

    _register, constant, key = TERMS[term]
    default = AdvancedSettings.__dataclass_fields__[key].default
    assert default == constant, (
        f"{key} defaults to {default} but {term} divides by {constant}")


@pytest.mark.parametrize("term", NAMES)
def test_the_loss_is_the_raw_term_divided_by_the_constant(term):
    """The check that fails outright on an engine with no normalisation."""
    _register, constant, _key = TERMS[term]
    raw = _loss_value(term, 1.0)
    scaled = _loss_value(term, constant)
    assert raw != 0.0, f"{term} is identically zero on the fixture"
    assert scaled == pytest.approx(raw / constant, rel=1e-6), (
        f"{term} does not divide by its constant: {scaled} != {raw / constant}")


@pytest.mark.parametrize("term", NAMES)
def test_the_constant_scales_the_gradient_by_exactly_itself(term):
    """What makes the rescaling of the recorded probe below sound.

    A gradient-share measurement taken on the raw term can be carried onto the
    normalised term only if dividing the loss by a constant divides its
    gradient by the same constant and changes nothing else about it.
    """
    _register, constant, _key = TERMS[term]
    raw = _term_gradient(term, 0.3, 1.0)
    scaled = _term_gradient(term, 0.3, constant)
    reference = np.linalg.norm(raw)
    assert reference > 0, f"{term} has no gradient on the fixture"
    # A relative comparison of the whole vector: these are float32 gradients
    # whose individual entries run down to 1e-9, so an element-wise absolute
    # tolerance would be testing float32 rounding rather than the scaling.
    relative = np.linalg.norm(scaled * constant - raw) / reference
    assert relative < 1e-5, (
        f"{term}'s gradient is not its raw gradient over {constant}; "
        f"relative difference {relative:.3g}")


@pytest.mark.parametrize("term", NAMES)
def test_the_constant_gives_the_pilot_trajectories_unit_spread(term):
    """§4's "unit standard deviation", on the population it was measured on."""
    _register, constant, _key = TERMS[term]
    values = [float(r["final_value"]) for r in
              _read("nudge_pilot_term_values.csv") if r["term"] == term]
    assert len(values) >= 12, f"{term}: {len(values)} recorded trajectories"
    spread = statistics.stdev(v / constant for v in values)
    assert spread == pytest.approx(1.0, abs=0.01), (
        f"{term} divided by {constant} has across-trajectory sd {spread:.4f}, "
        f"not 1; the constant is no longer the measured standard deviation")


def test_equal_weights_give_comparable_gradient_share():
    """The test that would have caught the defect.

    The gradient probe in the nudge harness records
    ``||grad(total) - grad(total with the term's weight set to 0)|| /
    ||grad(total)||`` every 20 iterations. ``tests/data`` holds its median per
    term at each pilot weight, measured on the raw terms. Dividing a term by a
    constant divides its gradient by that constant, which the test above
    asserts, so the normalised share at the same weight is the recorded share
    times ``1 / trajectory_sd``.

    Two things are asserted at the pre-registered w = 0.3: every term clears
    the 5% floor, and the terms sit within one order of magnitude of each
    other. On the raw terms neither held -- off-epitope reached 1.8% and buried
    unpaired polars 1.2%, and the three spanned a factor of 10.4.

    The rescaling is first-order in the weight. The recorded statistic
    saturates at 1, so a rescaled value above 1 says the term would dominate
    the loss rather than giving its exact share; the re-pilot's own probe
    measures that directly.
    """
    probe = {r["term"]: float(r["median_grad_share"]) for r in
             _read("nudge_pilot_gradient_probe.csv")
             if float(r["weight"]) == 0.3}
    assert set(probe) == set(NAMES), f"probe data covers {sorted(probe)}"

    shares = {}
    for term in NAMES:
        _register, constant, _key = TERMS[term]
        shares[term] = probe[term] / constant

    below = {t: s for t, s in shares.items() if s < GRADIENT_FLOOR}
    assert not below, (
        f"at w = 0.3 these terms are below the {GRADIENT_FLOOR:.0%} gradient "
        f"floor and would run as non-treatments: "
        f"{ {t: round(s, 4) for t, s in below.items()} }")

    spread = max(shares.values()) / min(shares.values())
    assert spread < 10.0, (
        f"the same weight buys gradient shares a factor of {spread:.1f} apart: "
        f"{ {t: round(s, 3) for t, s in shares.items()} }")
