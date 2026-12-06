"""A systematic scoring fault has to end the run instead of spinning on it.

``_process_trajectory`` wraps metrics, scoring, filtering and MPNN in one
``except Exception`` that printed a traceback and carried on. That is right for one
awkward trajectory and wrong for a fault that hits every one of them: with
``max_trajectories`` unset and ``enable_rejection_check`` off -- both defaults -- neither
termination check in ``_check_termination_conditions`` can ever be satisfied, so the
design loop kept drawing trajectories, failing them identically, and holding a GPU, and
the process still exited 0. ``check_n_trajectories`` already guards the same shape of
failure reached through a quality gate rather than an exception.

A trajectory that merely fails a filter is not a failure here, and must not count
towards the limit -- most trajectories fail a filter.

``_process_trajectory`` is extracted from the source file and run against a stub holding
only what it touches, which keeps the test runnable without pyrosetta or JAX.
"""

import ast
import contextlib
import os
import types
from typing import Any

import pytest
from conftest import REPO_ROOT

SOURCE = os.path.join(REPO_ROOT, "src", "design", "binder_designer.py")


class _PhaseTimer:
    @staticmethod
    @contextlib.contextmanager
    def phase(*args, **kwargs):
        yield


def _extract():
    with open(SOURCE) as handle:
        tree = ast.parse(handle.read())
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "BinderDesigner")
    func = next(node for node in cls.body
                if isinstance(node, ast.FunctionDef) and node.name == "_process_trajectory")
    limit = next(
        node.value.value for node in cls.body
        if isinstance(node, ast.AnnAssign | ast.Assign)
        and "MAX_CONSECUTIVE_PROCESSING_FAILURES" in ast.dump(node)
        and isinstance(getattr(node, "value", None), ast.Constant)
    )
    # ``Any`` and ``phase_timer`` are resolved at def time by the signature's
    # annotations and at call time by the body; both come from the real module.
    namespace = {"os": os, "phase_timer": _PhaseTimer, "Any": Any}
    exec(compile(ast.Module(body=[func], type_ignores=[]), "<extracted>", "exec"), namespace)
    return namespace["_process_trajectory"], limit


PROCESS, LIMIT = _extract()


class Designer:
    """Only what the extracted method reaches."""

    MAX_CONSECUTIVE_PROCESSING_FAILURES = LIMIT
    #: The binder's chain in a trajectory PDB, which is what the method reads rather
    #: than the input's `chains` setting. See test_mpnn_chain_namespace.py.
    TRAJECTORY_BINDER_CHAIN = "B"

    def __init__(self, outcome, tmp_path):
        #: "ok", "raise" or "no_interface". The last is the only early return
        #: `_process_trajectory` still has -- the filter check that used to sit beside
        #: it was removed, having never been able to reject anything.
        self.outcome = outcome
        self._processing_failures = 0
        self.accepted_designs = 0
        self.trajectory_n = 1
        self.mpnn_runs = 0
        self.paths = {"Trajectory": str(tmp_path), "Trajectory/Relaxed": str(tmp_path)}
        self.scorer = types.SimpleNamespace(relax_structure=lambda *a, **k: None)
        self.trajectory_labels = []
        self.settings = types.SimpleNamespace(
            advanced=types.SimpleNamespace(
                enable_mpnn=True,
                # Left off so the test does not depend on a PDB existing on disk.
                remove_unrelaxed_trajectory=False,
            ),
        )
        self.filter_engine = types.SimpleNamespace(
            check_filters=lambda *a, **k: True,
            update_failure_statistics=lambda *a, **k: None,
        )

    def _calculate_trajectory_metrics(self, *args, **kwargs):
        if self.outcome == "raise":
            raise RuntimeError("DockingPartners takes a vector, not a string")
        return {"interface_residues": [] if self.outcome == "no_interface" else ["A1"]}

    def _save_trajectory_statistics(self, *args, **kwargs):
        return []

    def _motif_positions(self, *args, **kwargs):
        return None

    def _run_mpnn_optimization(self, *args, **kwargs):
        self.mpnn_runs += 1

    def process(self):
        PROCESS(self, "batch_0_l88_s403353", object(), 88, 403353, 0.0, "1m 0s")


def _run(designer, times):
    for _ in range(times):
        designer.process()


def test_an_isolated_failure_does_not_end_the_run(tmp_path):
    designer = Designer("raise", tmp_path)
    designer.process()
    assert designer._processing_failures == 1


def test_a_failure_followed_by_a_success_clears_the_counter(tmp_path):
    designer = Designer("raise", tmp_path)
    _run(designer, LIMIT - 1)
    assert designer._processing_failures == LIMIT - 1
    designer.outcome = "ok"
    designer.process()
    assert designer._processing_failures == 0, (
        "only consecutive failures may accumulate, or a long campaign with an "
        "occasional bad structure would be ended by it"
    )


def test_a_run_of_failures_ends_the_run(tmp_path):
    designer = Designer("raise", tmp_path)
    _run(designer, LIMIT - 1)
    with pytest.raises(RuntimeError) as excinfo:
        designer.process()
    message = str(excinfo.value)
    assert "in a row" in message
    assert "batch_0_l88_s403353" in message, "the error has to name the last trajectory"
    assert excinfo.value.__cause__ is not None, "the original failure has to be chained"


def test_the_limit_is_not_reached_early(tmp_path):
    """The run must survive exactly ``LIMIT - 1`` failures."""
    designer = Designer("raise", tmp_path)
    _run(designer, LIMIT - 1)      # must not raise


def test_a_trajectory_without_an_interface_is_not_a_failure(tmp_path):
    """An early return is the pipeline working, not a fault."""
    designer = Designer("no_interface", tmp_path)
    _run(designer, LIMIT + 5)
    assert designer._processing_failures == 0
    assert designer.mpnn_runs == 0


def test_an_early_return_clears_an_earlier_failure(tmp_path):
    """An early return has to clear the counter, which `else` alone would not do."""
    designer = Designer("raise", tmp_path)
    designer.process()
    assert designer._processing_failures == 1
    designer.outcome = "no_interface"
    designer.process()
    assert designer._processing_failures == 0


def test_the_unrelaxed_pdb_is_removed_on_an_early_return(tmp_path):
    """The cleanup used to be skipped by the early return.

    `remove_unrelaxed_trajectory` is the default, so a trajectory with no interface
    residues left its unrelaxed PDB on disk. The cleanup now sits in a `finally`, so
    no exit path can skip it.
    """
    designer = Designer("no_interface", tmp_path)
    designer.settings.advanced.remove_unrelaxed_trajectory = True
    pdb = tmp_path / "batch_0_l88_s403353.pdb"
    pdb.write_text("ATOM\n")
    designer.process()
    assert not pdb.exists(), "an early return must not leak its unrelaxed PDB"


def test_the_unrelaxed_pdb_is_removed_after_a_complete_pass(tmp_path):
    designer = Designer("ok", tmp_path)
    designer.settings.advanced.remove_unrelaxed_trajectory = True
    pdb = tmp_path / "batch_0_l88_s403353.pdb"
    pdb.write_text("ATOM\n")
    designer.process()
    assert not pdb.exists()
    assert designer.mpnn_runs == 1


def test_a_missing_pdb_does_not_mask_the_real_error(tmp_path):
    """The cleanup runs in a `finally`, so it must not raise over the failure in flight."""
    designer = Designer("raise", tmp_path)
    designer.settings.advanced.remove_unrelaxed_trajectory = True
    designer.process()            # no PDB on disk; must not raise FileNotFoundError
    assert designer._processing_failures == 1
