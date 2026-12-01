"""The startup guard against a design loop that can never stop.

A trajectory is named ``{binder_name}_l{length}_s{seed}``, and the loop returns at once
when that name is already on disk. ``BINDCRAFT_FIXED_SEED`` pins the seed for the whole
run, so with one possible binder length every iteration after the first draws the same
name and returns. Nothing then ends the run: ``check_n_trajectories`` counts PDB files,
which stop growing, and the accepted count stops growing too. The loop spins on a held
GPU until walltime and still exits 0.

The guard has to be narrow. A pinned seed with ``max_trajectories`` set is a supported
workflow -- ``experiments/gen_equiv`` compares two engines on one trajectory with
``lengths: [70]``, ``BINDCRAFT_FIXED_SEED`` and ``max_trajectories: 1`` -- and refusing
that would break a reproducibility run that has always worked.

The method is extracted from the source file and run against a stub, in the style of
``test_plddt_gate_tiers.py``, so this needs neither pyrosetta nor JAX.
"""

import ast
import os
import types

import pytest
from conftest import REPO_ROOT

SOURCE = os.path.join(REPO_ROOT, "src", "design", "binder_designer.py")


def _extract(name):
    """Pull one method out of the ``BinderDesigner`` class body."""
    with open(SOURCE) as handle:
        tree = ast.parse(handle.read())
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "BinderDesigner")
    func = next(node for node in cls.body
                if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = {"os": os}
    exec(compile(ast.Module(body=[func], type_ignores=[]), "<extracted>", "exec"), namespace)
    return namespace[name]


def _designer(lengths, max_trajectories=None, seed_pool=None):
    """The least of a BinderDesigner the guard reads."""
    return types.SimpleNamespace(
        seed_pool=seed_pool,
        settings=types.SimpleNamespace(
            target=types.SimpleNamespace(lengths=lengths),
            advanced=types.SimpleNamespace(max_trajectories=max_trajectories),
        ),
    )


@pytest.fixture
def check():
    return _extract("_check_trajectory_names_can_vary")


@pytest.fixture
def fixed_seed(monkeypatch):
    monkeypatch.setenv("BINDCRAFT_FIXED_SEED", "12345")


def test_one_length_and_no_limit_is_refused(check, fixed_seed):
    with pytest.raises(ValueError, match="same name"):
        check(_designer([70]))


@pytest.mark.parametrize("no_limit", [None, False])
def test_both_spellings_of_no_limit_are_refused(check, fixed_seed, no_limit):
    """``check_n_trajectories`` reads None and False alike as "no limit"."""
    with pytest.raises(ValueError, match="same name"):
        check(_designer([70], max_trajectories=no_limit))


def test_the_gen_equiv_workflow_is_left_alone(check, fixed_seed):
    """A pinned seed and one length, bounded by max_trajectories: 1. This must run."""
    assert check(_designer([70], max_trajectories=1)) is None


def test_a_range_of_lengths_is_left_alone(check, fixed_seed):
    """Two possible lengths give two possible names, so the loop makes progress."""
    assert check(_designer([65, 150])) is None


def test_an_unpinned_run_is_left_alone(check):
    """Without the environment variable each trajectory draws its own seed."""
    assert check(_designer([70])) is None


def test_a_single_sequence_seed_pool_is_refused(check, fixed_seed):
    """A seeded trajectory takes its length from the seed, so the pool decides."""
    pool = types.SimpleNamespace(seqs=["A" * 70])
    with pytest.raises(ValueError, match="same name"):
        check(_designer([65, 150], seed_pool=pool))


def test_a_seed_pool_of_differing_lengths_is_left_alone(check, fixed_seed):
    pool = types.SimpleNamespace(seqs=["A" * 70, "A" * 71])
    assert check(_designer([65, 150], seed_pool=pool)) is None
