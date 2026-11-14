"""The filter engine's failure-count write must take the same lock as the other one.

``tests/unit/test_dataframe_concurrency.py`` covers
``DataFrameManager.update_failures``, which 98c6358 put behind a lock. It does
not cover ``FilterEngine.update_failure_statistics``, which counts the same
columns in the same ``failure_csv.csv`` and is the copy the design loop calls --
from three places in ``binder_designer.py``, on every design that fails a
filter, which is most of them.

While that method did its own ``pd.read_csv`` / ``to_csv`` the lock protected
nothing: increments raced, and because ``to_csv`` truncates before it writes, a
reader landing in that window died with ``EmptyDataError``. This suite runs one
child on each API at once, which is the interleaving that was unprotected.

``filters.py`` is loaded by file path under a synthetic package so its relative
import of ``dataframe_manager`` resolves without executing
``src/scoring/__init__.py``, which imports PyRosetta.
"""

import importlib.util
import multiprocessing
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]

#: Enough contention to hit the truncation window reliably, but still a few seconds.
PER_WRITER = 40
COLUMN = "pLDDT"


def _load_filter_engine(name):
    """Import ``src/scoring/filters.py`` with its ``..utils`` import satisfied."""
    pkg = types.ModuleType(name)
    pkg.__path__ = []
    sys.modules[name] = pkg

    for sub in ("utils", "scoring"):
        module = types.ModuleType(f"{name}.{sub}")
        module.__path__ = []
        sys.modules[f"{name}.{sub}"] = module
        setattr(pkg, sub, module)

    for sub, filename in (("utils", "dataframe_manager"), ("scoring", "filters")):
        spec = importlib.util.spec_from_file_location(
            f"{name}.{sub}.{filename}", ROOT / "src" / sub / f"{filename}.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        setattr(sys.modules[f"{name}.{sub}"], filename, module)

    return sys.modules[f"{name}.scoring.filters"].FilterEngine


def _load_manager(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "src" / "utils" / "dataframe_manager.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.DataFrameManager


class _Settings:
    """``FilterEngine`` only reads ``filter_settings`` in the methods we do not call."""


def _hammer_filter_engine(csv_path):
    engine = _load_filter_engine("_filters_child")(_Settings(), csv_path)
    for _ in range(PER_WRITER):
        engine.update_failure_statistics([COLUMN])


def _hammer_manager(csv_path):
    manager = _load_manager("_dfm_child")
    for _ in range(PER_WRITER):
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
        fork.Process(target=_hammer_filter_engine, args=(str(csv_path),)),
        fork.Process(target=_hammer_manager, args=(str(csv_path),)),
    ]
    for worker in workers:
        worker.start()
    return workers


def test_the_two_failure_writers_do_not_lose_each_others_increments(fork, tmp_path):
    csv_path = _seed(tmp_path)

    workers = _run(fork, csv_path)
    for worker in workers:
        worker.join()

    assert [worker.exitcode for worker in workers] == [0, 0]
    assert pd.read_csv(csv_path)[COLUMN].iloc[0] == 2 * PER_WRITER


def test_a_reader_never_sees_the_file_mid_write(fork, tmp_path):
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


def test_each_base_column_is_counted_once_per_design(tmp_path):
    """Per-model prefixes collapse to one increment, as they did before."""
    csv_path = _seed(tmp_path)
    engine = _load_filter_engine("_filters_single")(_Settings(), str(csv_path))

    engine.update_failure_statistics(["1_pLDDT", "2_pLDDT", "Average_pLDDT"])

    assert pd.read_csv(csv_path)[COLUMN].iloc[0] == 1


def test_a_column_absent_from_the_file_is_created(tmp_path):
    csv_path = _seed(tmp_path)
    engine = _load_filter_engine("_filters_newcol")(_Settings(), str(csv_path))

    engine.update_failure_statistics(["Average_ShapeComplementarity"])

    assert pd.read_csv(csv_path)["ShapeComplementarity"].iloc[0] == 1


def test_all_filters_passing_writes_nothing(tmp_path):
    csv_path = _seed(tmp_path)
    before = csv_path.read_bytes()
    engine = _load_filter_engine("_filters_pass")(_Settings(), str(csv_path))

    engine.update_failure_statistics(True)

    assert csv_path.read_bytes() == before
