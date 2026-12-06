"""The startup guard against a design loop that can never stop.

A trajectory is named ``{binder_name}_l{length}_s{seed}``, and the loop returns at once
when that name is already on disk. ``BINDCRAFT_FIXED_SEED`` pins the seed for the whole
run, so only the binder length is left to tell two trajectories apart -- and a run has
finitely many possible lengths. Once one trajectory exists per length, every iteration
draws a name it already has and returns. Nothing then ends the run:
``check_n_trajectories`` counts PDB files, which stop growing, and the accepted count
stops growing too. The loop spins on a held GPU until walltime and still exits 0.

So a pinned seed needs a trajectory limit, and the number of possible lengths does not
come into it. The guard used to count the lengths and return whenever more than one was
possible, which left the spin reachable with any range at all: ``lengths: [70, 72]``
gives three names, and the fourth trajectory onwards spins.

A pinned seed *with* ``max_trajectories`` is a supported workflow --
``experiments/gen_equiv`` compares two engines on one trajectory with ``lengths: [70]``,
``BINDCRAFT_FIXED_SEED`` and ``max_trajectories: 1`` -- and refusing that would break a
reproducibility run that has always worked.

The method is extracted from the source file and run against a stub, in the style of
``test_plddt_gate_tiers.py``, so this needs neither pyrosetta nor JAX.
"""

import ast
import os
import types

import pytest
from conftest import REPO_ROOT

from src.utils.validators import SystemValidator

SOURCE = os.path.join(REPO_ROOT, "src", "design", "binder_designer.py")


def _extract(name):
    """Pull one method out of the ``BinderDesigner`` class body."""
    with open(SOURCE) as handle:
        tree = ast.parse(handle.read())
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "BinderDesigner")
    func = next(node for node in cls.body
                if isinstance(node, ast.FunctionDef) and node.name == name)
    # The real predicate, not a stand-in: the sentinel semantics are the thing most
    # likely to drift, and 0 == False is how they drifted last time.
    namespace = {"os": os, "SystemValidator": SystemValidator}
    exec(compile(ast.Module(body=[func], type_ignores=[]), "<extracted>", "exec"), namespace)
    return namespace[name]


def _designer(lengths=(70,), max_trajectories=None):
    """The least of a BinderDesigner the guard reads.

    ``lengths`` is accepted and deliberately unused by the guard. It is here so the tests
    below can show that no range of lengths excuses a missing limit.
    """
    return types.SimpleNamespace(
        settings=types.SimpleNamespace(
            target=types.SimpleNamespace(lengths=list(lengths)),
            advanced=types.SimpleNamespace(max_trajectories=max_trajectories),
        ),
    )


@pytest.fixture
def check():
    return _extract("_check_trajectory_names_can_vary")


@pytest.fixture
def fixed_seed(monkeypatch):
    monkeypatch.setenv("BINDCRAFT_FIXED_SEED", "12345")


@pytest.mark.parametrize("no_limit", [None, False])
def test_a_pinned_seed_without_a_limit_is_refused(check, fixed_seed, no_limit):
    """``check_n_trajectories`` reads None and False alike as "no limit"."""
    with pytest.raises(ValueError, match="max_trajectories"):
        check(_designer(max_trajectories=no_limit))


def test_the_gen_equiv_workflow_is_left_alone(check, fixed_seed):
    """A pinned seed bounded by ``max_trajectories: 1``. This must run."""
    assert check(_designer(max_trajectories=1)) is None


def test_an_unpinned_run_is_left_alone(check):
    """Without the environment variable each trajectory draws its own seed."""
    assert check(_designer()) is None


@pytest.mark.parametrize("lengths", [(70, 72), (65, 150), ()])
def test_no_range_of_lengths_excuses_a_missing_limit(check, fixed_seed, lengths):
    """The spin is reachable whatever ``lengths`` holds, so the guard must not read it.

    This is the regression: the old guard returned as soon as two lengths were possible,
    and ``tests`` asserted that case "makes progress". With ``lengths: [70, 72]`` only
    three names exist, so the fourth trajectory onwards returns instantly.
    """
    with pytest.raises(ValueError, match="finitely many"):
        check(_designer(lengths=lengths))


def test_a_zero_limit_is_a_limit(check, fixed_seed):
    """``0 == False`` in Python, so a zero must not read as the no-limit sentinel."""
    assert check(_designer(max_trajectories=0)) is None


def test_the_refusal_names_both_remedies(check, fixed_seed):
    """Whoever hits this needs to know the two ways out."""
    with pytest.raises(ValueError) as caught:
        check(_designer())
    message = str(caught.value)
    assert "max_trajectories" in message
    assert "run_seed" in message
