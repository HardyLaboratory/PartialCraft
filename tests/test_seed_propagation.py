"""Everything a trajectory draws must come from the trajectory's seed.

Three generators feed a design, and two of them were not seeded:

* ``mk_mpnn_model`` defaults ``seed`` to None, which draws the sampler's key from
  Python's unseeded ``random`` **and** calls ``np.random.seed(None)``, reseeding
  numpy's global generator from OS entropy once per MPNN call. So ProteinMPNN
  sequences were not reproducible from any setting, and the reseed moved every
  later global-RNG draw in the process.
* ``load_helicity`` drew ``random_helicity`` from numpy's global generator rather
  than the run's private one, so two ``run_seed``-matched A/B arms got matched
  seeds and lengths but unmatched helicity -- and helicity is a live loss weight.

``BinderDesigner`` and ``MPNNOptimizer`` import the BindCraft stack, so the
threading of the seed through them is asserted against the source tree the way
``test_stage_weights.py`` does. ``load_helicity`` imports cleanly, so it is
exercised for real.
"""

import ast
import os

import numpy as np
import pytest

from src.utils.validators import SystemValidator


@pytest.fixture(autouse=True)
def _keep_the_global_generator():
    """Leave numpy's global state as it was found.

    Several tests below seed it to compare against a known stream. Leaking that
    into whatever pytest collects next is the kind of thing that turns an
    unrelated "two draws differ" assertion into an order-dependent flake.
    """
    state = np.random.get_state()
    yield
    np.random.set_state(state)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESIGNER = os.path.join(REPO_ROOT, "src", "design", "binder_designer.py")
OPTIMIZER = os.path.join(REPO_ROOT, "src", "design", "mpnn_optimizer.py")


def _tree(path):
    with open(path) as handle:
        return ast.parse(handle.read())


def _function(path, name):
    found = [n for n in ast.walk(_tree(path))
             if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(found) == 1, f"expected exactly one {name} in {path}, found {len(found)}"
    return found[0]


def _call(fn, attr):
    for node in ast.walk(fn):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == attr):
            return node
    raise AssertionError(f"{fn.name} no longer calls {attr}")


# --------------------------------------------------------------------------- MPNN

def test_the_mpnn_sampler_is_seeded():
    """Without this the sampler's gumbel key comes from an unseeded generator."""
    call = _call(_function(OPTIMIZER, "generate_sequences"), "make_mpnn_model")
    kwargs = {k.arg: k.value for k in call.keywords}
    assert "seed" in kwargs, (
        "make_mpnn_model must receive seed; mk_mpnn_model defaults it to None, which "
        "draws the key from Python's unseeded random and reseeds numpy globally")
    assert isinstance(kwargs["seed"], ast.Name) and kwargs["seed"].id == "seed"


def test_generate_sequences_accepts_a_seed():
    fn = _function(OPTIMIZER, "generate_sequences")
    names = [a.arg for a in fn.args.args] + [a.arg for a in fn.args.kwonlyargs]
    assert "seed" in names, "generate_sequences must take the trajectory's seed"


def test_the_trajectory_seed_reaches_the_mpnn_stage():
    """The seed the design is named for is the seed its sequences come from."""
    fn = _function(DESIGNER, "_process_trajectory")
    assert "seed" in [a.arg for a in fn.args.args], (
        "_process_trajectory must still receive the seed")

    # Passed by keyword on purpose: _run_mpnn_optimization takes seven positional
    # parameters before `seed`, so a positional hand-off is one inserted argument
    # away from silently feeding the seed to something else.
    call = _call(fn, "_run_mpnn_optimization")
    assert any(k.arg == "seed" and isinstance(k.value, ast.Name)
               and k.value.id == "seed" for k in call.keywords), (
        "_run_mpnn_optimization must be given seed=seed by keyword")

    optimisation = _function(DESIGNER, "_run_mpnn_optimization")
    names = [a.arg for a in optimisation.args.args]
    assert "seed" in names, "_run_mpnn_optimization must accept the seed"

    inner = _call(optimisation, "generate_sequences")
    assert any(k.arg == "seed" and isinstance(k.value, ast.Name)
               and k.value.id == "seed" for k in inner.keywords), (
        "generate_sequences must be given seed=seed by keyword")


# ---------------------------------------------------------------------- helicity

class _Settings:
    def __init__(self, random_helicity=True, weights_helicity=0.0):
        self.random_helicity = random_helicity
        self.weights_helicity = weights_helicity


def test_random_helicity_is_reproducible_from_the_run_generator():
    """Two arms given the same run_seed must draw the same helicity."""
    settings = _Settings()
    first = SystemValidator.load_helicity(settings, np.random.RandomState(1234))
    second = SystemValidator.load_helicity(settings, np.random.RandomState(1234))
    assert first == second


def test_different_run_seeds_still_give_different_helicity():
    settings = _Settings()
    draws = {SystemValidator.load_helicity(settings, np.random.RandomState(s))
             for s in range(25)}
    assert len(draws) > 1, "the draw must still vary between runs, only reproducibly"


def test_an_injected_generator_does_not_disturb_the_global_one():
    """The whole point of the private generator: the global stream is untouched."""
    np.random.seed(7)
    expected = np.random.uniform(-3, 1)

    np.random.seed(7)
    SystemValidator.load_helicity(_Settings(), np.random.RandomState(99))
    assert np.random.uniform(-3, 1) == expected


def test_no_generator_keeps_the_previous_behaviour():
    """Default stays on the global generator, so an unseeded campaign is unchanged."""
    np.random.seed(11)
    expected = round(np.random.uniform(-3, 1), 2)
    np.random.seed(11)
    assert SystemValidator.load_helicity(_Settings()) == expected


def test_a_fixed_helicity_is_not_a_draw():
    settings = _Settings(random_helicity=False, weights_helicity=-0.3)
    assert SystemValidator.load_helicity(settings, np.random.RandomState(1)) == -0.3
    assert SystemValidator.load_helicity(_Settings(random_helicity=False)) == 0.0
