"""Concurrent jobs must not crash on, or lose counts from, the shared stats CSVs.

A batch of PBS jobs is normally pointed at one ``design_path``, so every job in
the batch increments the counters in the same ``failure_csv.csv``.
``update_failures`` reads that file, adds to it and writes it back, and
``DataFrame.to_csv`` truncates before it writes. Without a lock two things go
wrong: a reader landing in the truncation window dies with ``EmptyDataError``
(which killed 4 of the 103 jobs in the p53/MDM2 batch), and overlapping
increments read the same starting value so one of them is silently lost.

``src/utils/dataframe_manager.py`` is loaded by file path because its package
``__init__`` pulls in the full BindCraft stack, PyRosetta included.
"""

import importlib.util
import multiprocessing
import stat
import sys
from pathlib import Path

import pandas as pd
import pytest

MODULE_PATH = Path(__file__).resolve().parents[2] / "src" / "utils" / "dataframe_manager.py"

#: Enough contention to hit the truncation window reliably, but still ~2s.
WORKERS = 4
INCREMENTS = 40
COLUMN = "pLDDT"


def _load_module(name="_dataframe_manager_under_test"):
    spec = importlib.util.spec_from_file_location(name, MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _hammer(csv_path, iterations):
    """Increment one counter repeatedly; run in a child process."""
    manager = _load_module(f"_dfm_child_{iterations}").DataFrameManager
    for _ in range(iterations):
        manager.update_failures(csv_path, COLUMN)


def _seed(tmp_path):
    """A failure CSV shaped like the one the pipeline creates: one row of zeros."""
    csv_path = tmp_path / "failure_csv.csv"
    frame = pd.DataFrame(columns=[COLUMN, "i_pTM"])
    frame.loc[0] = [0, 0]
    frame.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture(name="fork")
def _fork():
    try:
        return multiprocessing.get_context("fork")
    except ValueError:  # pragma: no cover - fork is available on Linux and macOS
        pytest.skip("no fork start method on this platform")


def _run(fork, csv_path):
    workers = [
        fork.Process(target=_hammer, args=(str(csv_path), INCREMENTS))
        for _ in range(WORKERS)
    ]
    for worker in workers:
        worker.start()
    return workers


def test_no_increments_are_lost(fork, tmp_path):
    csv_path = _seed(tmp_path)

    workers = _run(fork, csv_path)
    for worker in workers:
        worker.join()

    assert [worker.exitcode for worker in workers] == [0] * WORKERS
    assert pd.read_csv(csv_path)[COLUMN].iloc[0] == WORKERS * INCREMENTS


def test_a_concurrent_reader_never_sees_a_truncated_file(fork, tmp_path):
    csv_path = _seed(tmp_path)

    workers = _run(fork, csv_path)
    errors = []
    try:
        while any(worker.is_alive() for worker in workers):
            try:
                pd.read_csv(csv_path)
            except Exception as exc:  # any read failure at all is the bug
                errors.append(repr(exc))
    finally:
        for worker in workers:
            worker.join()

    assert not errors, f"reader saw a partially written file: {errors[:3]}"


def test_rewriting_keeps_the_file_group_readable(tmp_path):
    """The atomic replace must not narrow permissions.

    These outputs are shared with the project group, and the temp file the
    replacement is built in is created 0600.
    """
    module = _load_module()
    csv_path = _seed(tmp_path)
    csv_path.chmod(0o644)

    module.DataFrameManager.update_failures(str(csv_path), COLUMN)

    assert stat.S_IMODE(csv_path.stat().st_mode) == 0o644
