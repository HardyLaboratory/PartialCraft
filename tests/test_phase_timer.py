"""Phase timer: writes one row per span, and nothing at all when unconfigured."""

import csv
import os

import pytest

from src.utils import phase_timer


@pytest.fixture
def csv_path(tmp_path, monkeypatch):
    path = tmp_path / "nested" / "phases.csv"
    monkeypatch.setenv("BINDCRAFT_PHASE_CSV", str(path))
    monkeypatch.setenv("BINDCRAFT_RUN_ID", "testrun")
    return path


def rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def test_disabled_when_env_unset(tmp_path, monkeypatch):
    monkeypatch.delenv("BINDCRAFT_PHASE_CSV", raising=False)
    assert not phase_timer.enabled()
    phase_timer.record("trajectory", 1.0)
    with phase_timer.phase("relax_trajectory"):
        pass
    assert list(tmp_path.iterdir()) == []


def test_record_writes_header_once(csv_path):
    phase_timer.record("process_startup", 1.25, detail="startup")
    phase_timer.record("engine_init", 2.5)
    written = rows(csv_path)
    assert [r["phase"] for r in written] == ["process_startup", "engine_init"]
    assert written[0]["seconds"] == "1.250"
    assert written[0]["run_id"] == "testrun"
    assert written[0]["detail"] == "startup"
    with open(csv_path) as fh:
        assert fh.read().count("run_id,pid") == 1


def test_phase_records_context(csv_path):
    with phase_timer.phase("trajectory", trajectory_n=3, design_name="batch_0_l88_s1"):
        pass
    (row,) = rows(csv_path)
    assert row["phase"] == "trajectory"
    assert row["trajectory_n"] == "3"
    assert row["design_name"] == "batch_0_l88_s1"
    assert float(row["seconds"]) >= 0.0


def test_phase_records_a_failed_block(csv_path):
    with pytest.raises(ValueError), phase_timer.phase(
        "relax_trajectory", design_name="d1"
    ):
        raise ValueError("relax failed")
    (row,) = rows(csv_path)
    assert row["phase"] == "relax_trajectory"


def test_unwritable_path_does_not_raise(tmp_path, monkeypatch):
    monkeypatch.setenv("BINDCRAFT_PHASE_CSV", str(tmp_path / "phases.csv"))
    blocker = tmp_path / "phases.csv"
    blocker.mkdir()
    phase_timer.record("trajectory", 1.0)
    assert blocker.is_dir()


def test_run_id_falls_back_to_pid(tmp_path, monkeypatch):
    monkeypatch.setenv("BINDCRAFT_PHASE_CSV", str(tmp_path / "phases.csv"))
    monkeypatch.delenv("BINDCRAFT_RUN_ID", raising=False)
    phase_timer.record("trajectory", 1.0)
    (row,) = rows(tmp_path / "phases.csv")
    assert row["run_id"] == f"pid{os.getpid()}"


def test_configure_overrides_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("BINDCRAFT_PHASE_CSV", str(tmp_path / "from_env.csv"))
    chosen = tmp_path / "from_settings.csv"
    phase_timer.configure(str(chosen))
    try:
        phase_timer.record("trajectory", 1.0)
        assert chosen.exists()
        assert not (tmp_path / "from_env.csv").exists()
    finally:
        phase_timer.configure(None)


def test_configure_none_falls_back_to_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("BINDCRAFT_PHASE_CSV", str(tmp_path / "from_env.csv"))
    phase_timer.configure(None)
    phase_timer.record("trajectory", 1.0)
    assert (tmp_path / "from_env.csv").exists()


def _write_with_a_stale_handle(path, opened, proceed):
    """Open the file while it is empty, wait for another writer, then write.

    This is the interleaving the header race needs, forced rather than hoped
    for. `record` computes its emptiness probe, opens the file, and is paused
    here between the open and the write; the test then has a second writer put
    the header in. When `record` resumes, a pre-lock probe still says "empty"
    and `fh.tell()` is still 0, because in append mode that is the offset from
    open time and another process appending does not move it. The fixed code
    asks the locked inode for its size instead and writes no second header.
    """
    import builtins

    os.environ["BINDCRAFT_PHASE_CSV"] = path
    os.environ["BINDCRAFT_RUN_ID"] = "testrun"

    real_open = builtins.open
    paused = {"already": False}

    def hooked(file, *args, **kwargs):
        handle = real_open(file, *args, **kwargs)
        if not paused["already"] and str(file) == path:
            paused["already"] = True
            opened.set()            # we now hold a handle on the empty file
            proceed.wait(timeout=30)  # ...while the other writer writes
        return handle

    builtins.open = hooked
    try:
        phase_timer.record("trajectory", 1.0, trajectory_n=1)
    finally:
        builtins.open = real_open


def test_a_worker_that_opened_while_empty_does_not_add_a_second_header(tmp_path, monkeypatch):
    """The emptiness decision has to come from the locked file, not a pre-lock probe."""
    import multiprocessing

    try:
        fork = multiprocessing.get_context("fork")
    except ValueError:  # pragma: no cover - fork is available on Linux and macOS
        pytest.skip("no fork start method on this platform")

    path = tmp_path / "phases.csv"
    path.write_text("")  # exists and is empty, as at the start of a batch
    # This process is the second writer, so it needs the timer enabled too.
    monkeypatch.setenv("BINDCRAFT_PHASE_CSV", str(path))
    monkeypatch.setenv("BINDCRAFT_RUN_ID", "testrun")

    opened, proceed = fork.Event(), fork.Event()
    slow = fork.Process(target=_write_with_a_stale_handle, args=(str(path), opened, proceed))
    slow.start()
    try:
        assert opened.wait(timeout=30), "child never opened the file"

        # A second worker writes the header and a row while the first is paused.
        phase_timer.record("engine_init", 2.0)
    finally:
        proceed.set()
        slow.join(timeout=30)

    assert slow.exitcode == 0

    lines = path.read_text().splitlines()
    header = ",".join(phase_timer.FIELDS)
    assert lines.count(header) == 1, f"{lines.count(header)} headers written: {lines}"
    assert lines[0] == header

    parsed = rows(path)
    assert len(parsed) == 2
    for row in parsed:
        float(row["seconds"])
