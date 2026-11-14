"""The two-tier pLDDT gate, and the column that says which tier a trajectory cleared.

``plddt_gate_fallback_margin`` offers a trajectory the gate rejects a second bar that
much lower and lets it continue if it clears it. All eight shipped
``settings_advanced/partial/`` configs set the margin to 0.35, so on those runs the
survivors are two populations rather than one: trajectories that cleared the real gate,
and trajectories whose pLDDT deficit is *asserted* to be an artifact of folding a
fragment without its template context. Telling them apart afterwards is the entire
reason for the second tier, and it needs a column -- the tier was previously carried in
a ``print`` only.

``_plddt_gate`` is extracted from the source file and run against a stub, which keeps
the test runnable without pyrosetta or JAX while still exercising the shipped code. The
plumbing from the gate to the CSV spans three functions that each need the whole
BindCraft stack, so it is checked statically, in the style of
``test_dataframe_columns.py``.
"""

import ast
import os
import re
import types

import pytest
from conftest import REPO_ROOT

SOURCE = os.path.join(REPO_ROOT, "src", "design", "trajectory_generator.py")

#: The gate BindCraft has always applied between design stages.
PRIMARY = 0.65


def _extract(name):
    """Pull one method out of the ``TrajectoryGenerator`` class body."""
    with open(SOURCE) as handle:
        tree = ast.parse(handle.read())
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "TrajectoryGenerator")
    func = next(node for node in cls.body
                if isinstance(node, ast.FunctionDef) and node.name == name)
    recorded = []

    class _DataFrameManager:
        @staticmethod
        def update_failures(failure_csv, column):
            recorded.append((failure_csv, column))

    namespace = {"DataFrameManager": _DataFrameManager}
    exec(compile(ast.Module(body=[func], type_ignores=[]), "<extracted>", "exec"), namespace)
    return namespace[name], recorded


@pytest.fixture
def gate():
    """``(call, failures)``: the gate bound to a stub, and the failures it recorded."""
    method, recorded = _extract("_plddt_gate")

    def call(plddt, margin):
        generator = types.SimpleNamespace(
            advanced_settings=types.SimpleNamespace(plddt_gate_fallback_margin=margin),
        )
        passed = method(generator, plddt, PRIMARY, "Softmax", "failures.csv",
                        "Trajectory_softmax_pLDDT")
        return passed, getattr(generator, "_plddt_tier", "standard")

    return call, recorded


def test_a_trajectory_above_the_gate_passes_as_standard(gate):
    call, failures = gate
    passed, tier = call(0.80, margin=0.0)
    assert passed is True
    assert tier == "standard"
    assert failures == []


def test_a_zero_margin_keeps_the_stock_gate(gate):
    """The default must reproduce BindCraft exactly, or every banked run is incomparable."""
    call, failures = gate
    passed, tier = call(0.64, margin=0.0)
    assert passed is False
    assert tier == "standard"
    assert failures == [("failures.csv", "Trajectory_softmax_pLDDT")]


def test_the_fallback_rescues_a_trajectory_within_the_margin(gate):
    call, failures = gate
    passed, tier = call(0.50, margin=0.35)
    assert passed is True
    assert tier == "relaxed", "a rescued trajectory has to be distinguishable"
    assert failures == [], "a rescued trajectory is not a failure"


def test_the_fallback_does_not_rescue_below_the_second_bar(gate):
    call, failures = gate
    passed, tier = call(0.29, margin=0.35)
    assert passed is False
    assert tier == "standard"
    assert failures == [("failures.csv", "Trajectory_softmax_pLDDT")]


def test_a_trajectory_above_the_gate_is_standard_even_with_a_margin_set(gate):
    """The margin must not relabel a trajectory that never needed it."""
    call, _ = gate
    passed, tier = call(0.80, margin=0.35)
    assert passed is True
    assert tier == "standard"


def test_a_negative_margin_cannot_raise_the_bar(gate):
    """Only ``margin > 0`` opens the second tier, so a negative value is inert."""
    call, failures = gate
    passed, tier = call(0.80, margin=-0.35)
    assert passed is True
    assert tier == "standard"
    assert failures == []


# --------------------------------------------------------------------------- #
# The tier's route from the gate to trajectory_stats.csv.
# --------------------------------------------------------------------------- #

def _source(path):
    with open(os.path.join(REPO_ROOT, *path)) as handle:
        return handle.read()


def test_the_tier_is_a_trajectory_column():
    labels = _source(("src", "utils", "dataframe_manager.py"))
    match = re.search(r"trajectory_labels = \[(.*?)\n        \]", labels, re.S)
    assert match, "could not find the trajectory_labels literal"
    assert "'pLDDT_tier'" in match.group(1), (
        "without a column the two populations a relaxed gate produces are "
        "indistinguishable in the output"
    )


def test_the_tier_is_published_onto_the_trajectory_log():
    """``_validate_trajectory`` has to hand the tier to the object it returns.

    ``_plddt_tier`` lives on the generator, which outlives the trajectory, so the
    designer cannot read it from there without reaching across an object boundary and
    picking up a stale value if the reset ever moves.
    """
    source = _source(("src", "design", "trajectory_generator.py"))
    assert 'self.af_model.aux["log"]["plddt_tier"] = tier' in source


def test_the_tier_is_read_off_the_live_log_not_the_best_snapshot():
    """``af2_metrics`` is a deepcopy of ``_tmp["best"]["aux"]["log"]``.

    That snapshot is taken at the best iteration, before any gate runs, so reading the
    tier from it would silently yield the default for every trajectory.
    """
    source = _source(("src", "design", "binder_designer.py"))
    assert 'trajectory.aux["log"].get("plddt_tier", "standard")' in source
    assert "af2.get('plddt_tier')" not in source


def test_every_shipped_partial_config_that_relaxes_the_gate_is_covered():
    """Pins the premise: the margin is set in configs people are told to start from."""
    import glob
    import json

    relaxed = []
    for path in sorted(glob.glob(os.path.join(REPO_ROOT, "settings_advanced", "partial",
                                              "*.json"))):
        with open(path) as handle:
            if json.load(handle).get("plddt_gate_fallback_margin"):
                relaxed.append(os.path.basename(path))
    assert relaxed, (
        "no shipped config relaxes the gate any more; if that is deliberate, this "
        "test and the pLDDT_tier column's justification both need revisiting"
    )
