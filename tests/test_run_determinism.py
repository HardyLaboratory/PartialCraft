"""Two runs of the same settings and the same seed must agree.

Each test here pins one generator that was previously left to the clock, the OS or
an unstable sort. They are separate tests rather than one end-to-end check because
the leaks were independent: fixing the loudest one still left a run that did not
reproduce.

``BinderDesigner`` and ``PredictionEngine`` import the BindCraft stack, so the parts
that are only plumbing are asserted against the source tree the way
``test_stage_weights.py`` does; everything that can be executed, is.
"""

import ast
import os

import numpy as np
import pandas as pd
import pytest

from src.config.settings import TrajectorySettings

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESIGNER = os.path.join(REPO_ROOT, "src", "design", "binder_designer.py")
PREDICTION = os.path.join(REPO_ROOT, "src", "design", "prediction.py")
GENERATOR = os.path.join(REPO_ROOT, "src", "design", "trajectory_generator.py")
VALIDATORS = os.path.join(REPO_ROOT, "src", "utils", "validators.py")


def _source(path):
    with open(path) as handle:
        return handle.read()


def _tree(path):
    return ast.parse(_source(path))


def _function(path, name):
    found = [n for n in ast.walk(_tree(path))
             if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(found) == 1, f"expected one {name} in {path}, found {len(found)}"
    return found[0]


@pytest.fixture(autouse=True)
def _keep_the_global_generator():
    state = np.random.get_state()
    yield
    np.random.set_state(state)


# ------------------------------------------------- the binder's shape (settings.py)

def test_length_adjustments_come_from_the_generator_they_are_given():
    """The defect: same run_seed, same design name, different binder."""
    values = ["1-4", "1-4", "5-12"]
    first = TrajectorySettings.resolve_adjustments(values, np.random.RandomState(42))
    second = TrajectorySettings.resolve_adjustments(values, np.random.RandomState(42))
    assert first == second
    assert all(isinstance(v, int) for v in first)


def test_terminal_extensions_resolve_the_same_way():
    values = ["5-10", "8-12"]
    assert (TrajectorySettings.resolve_adjustments(values, np.random.RandomState(7))
            == TrajectorySettings.resolve_adjustments(values, np.random.RandomState(7)))


def test_resolved_adjustments_still_vary_between_run_seeds():
    values = ["1-4", "1-4", "5-12"]
    drawn = {tuple(TrajectorySettings.resolve_adjustments(values, np.random.RandomState(s)))
             for s in range(40)}
    assert len(drawn) > 1, "must still vary between runs, only reproducibly"


def test_resolving_does_not_disturb_the_global_generator():
    np.random.seed(3)
    expected = np.random.randint(0, 10_000)
    np.random.seed(3)
    TrajectorySettings.resolve_adjustments(["1-4", "5-12"], np.random.RandomState(1))
    assert np.random.randint(0, 10_000) == expected


def test_plain_integers_pass_through_untouched():
    assert TrajectorySettings.resolve_adjustments([0, -2, 7], np.random.RandomState(1)) \
        == [0, -2, 7]


def test_no_adjustments_stays_none():
    assert TrajectorySettings.resolve_adjustments(None, np.random.RandomState(1)) is None


def test_the_design_loop_resolves_them_against_the_run_generator():
    """Resolved in the loop, not in __post_init__, which cannot see the run RNG."""
    fn = _function(DESIGNER, "_run_trajectory_iteration")
    calls = [n for n in ast.walk(fn)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "resolve_adjustments"]
    assert len(calls) == 3, (
        "region_lengths, length_adjustments and terminal_extensions must all be "
        "resolved in the design loop, where the run generator is in scope")
    for call in calls:
        assert any(isinstance(a, ast.Name) and a.id == "rng" for a in call.args), (
            "resolve_adjustments must be given the run generator")


# ------------------------------------------------------- PyRosetta (binder_designer)

def test_rosetta_is_seeded_when_the_run_is():
    """Relax and packstat are stochastic, and feed MPNN's fixed positions."""
    source = _tree(DESIGNER)
    fn = [n for n in ast.walk(source)
          if isinstance(n, ast.FunctionDef) and n.name == "_rosetta_seed_flags"]
    assert fn, "binder_designer must derive Rosetta's seed flags from the run seed"
    body = ast.get_source_segment(_source(DESIGNER), fn[0])
    assert "-run:constant_seed" in body and "-run:jran" in body
    assert "run_seed" in body, "the flags must follow the run seed, not a constant"


def test_an_unseeded_run_leaves_rosetta_on_its_clock_seed():
    """Wanting different designs from the same settings is the default.

    The guard has to distinguish an absent seed from the seed zero. It was
    ``if not run_seed``, under which ``"run_seed": 0`` took this branch and left both
    Rosetta and the trajectory generator unseeded -- an explicit request for a
    reproducible run that quietly produced the opposite. See
    ``tests/test_run_seed_resolution.py``.
    """
    fn = _function(DESIGNER, "_rosetta_seed_flags")
    returns = [n for n in ast.walk(fn) if isinstance(n, ast.Return)]
    empty = [n for n in returns
             if isinstance(n.value, ast.Constant) and n.value.value == ""]
    assert empty, "an unseeded run must add no Rosetta seed flags"

    guards = [n for n in ast.walk(fn)
              if isinstance(n, ast.Compare) and isinstance(n.ops[0], ast.Is)
              and isinstance(n.comparators[0], ast.Constant)
              and n.comparators[0].value is None]
    assert guards, (
        "the unseeded branch must be taken on `is None`, not on falsiness, or the "
        "seed zero is treated as no seed at all"
    )


# -------------------------------------------------------- prediction model compiling

def test_compiling_the_validation_models_does_not_reseed_numpy():
    """prep_inputs reaches set_seed; unseeded it reseeds numpy from OS entropy."""
    fn = _function(PREDICTION, "compile_models")
    assert "seed" in [a.arg for a in fn.args.args]
    preps = [n for n in ast.walk(fn)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "prep_inputs"]
    assert len(preps) == 3, f"expected 3 prep_inputs calls, found {len(preps)}"
    for call in preps:
        assert any(k.arg == "seed" for k in call.keywords), (
            "every prep_inputs in compile_models must be seeded, or it throws away "
            "numpy's global stream once per call")


# ------------------------------------------------------------------- optimise_beta

def test_optimise_beta_does_not_raise_the_budget_for_later_trajectories():
    """advanced_settings outlives the trajectory; the extra iterations must not."""
    source = _source(GENERATOR)
    fn = _function(GENERATOR, "_run_4stage_algorithm")
    body = ast.get_source_segment(source, fn)
    for attr in ("soft_iterations", "temporary_iterations"):
        assert f"self.advanced_settings.{attr} +=" not in body, (
            f"{attr} must be a local, not an increment on the shared settings")


def test_optimise_beta_does_not_raise_validation_recycles_for_later_trajectories():
    source = _source(DESIGNER)
    fn = _function(DESIGNER, "_run_mpnn_optimization")
    body = ast.get_source_segment(source, fn)
    assert "self.settings.advanced.num_recycles_validation =" not in body, (
        "num_recycles_validation must be passed to compile_models, not written back "
        "onto the settings every later trajectory also reads")


# -------------------------------------------------------------- deterministic ranking

def test_the_ranking_sort_is_stable():
    """Average_i_pTM is rounded to 2 dp, so ties are common."""
    source = _source(VALIDATORS)
    assert "kind='mergesort'" in source, (
        "pandas' default quicksort is unstable, so tied designs would rank in a "
        "different order between runs over identical data")


def test_a_stable_sort_actually_preserves_tied_order():
    """The property the fix buys, rather than the spelling of the fix."""
    df = pd.DataFrame({"Average_i_pTM": [0.82, 0.82, 0.82, 0.90],
                       "Design": ["a", "b", "c", "d"]})
    ranked = df.sort_values("Average_i_pTM", ascending=False, kind="mergesort")
    assert list(ranked["Design"]) == ["d", "a", "b", "c"]
    shuffled = df.iloc[[2, 0, 1, 3]].sort_values(
        "Average_i_pTM", ascending=False, kind="mergesort")
    assert list(shuffled["Design"]) == ["d", "c", "a", "b"]


def test_the_accepted_listing_is_sorted():
    """Directory order decided which model file was delivered for a design."""
    source = _source(VALIDATORS)
    fn = _function(VALIDATORS, "rank_designs")
    body = ast.get_source_segment(source, fn)
    assert "sorted(" in body, (
        "os.listdir order must not decide which {design}_model{N}.pdb is ranked")
