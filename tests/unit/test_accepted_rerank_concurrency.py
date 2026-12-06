"""The final re-rank must survive every job in the batch running it at once.

``check_accepted_designs`` is called from ``_check_termination_conditions`` on
every loop iteration, and ``_run_design_loop`` catches nothing from it. Once the
shared ``Accepted/`` folder crosses ``number_of_final_designs`` every job in the
batch enters the re-rank together.

Unserialised it failed three ways: two jobs both listed ``Accepted/Ranked`` and
the second's ``os.remove`` raised ``FileNotFoundError``, which killed a job that
had run correctly for hours; two jobs copied to the same ``{rank}_{name}.pdb``;
and ``final_df.to_csv`` replaced the whole of ``final_design_stats.csv`` with no
lock, discarding rows appended since the read.

``src.utils`` imports no PyRosetta, so this runs on a plain interpreter.
"""

import multiprocessing
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils import DataFrameManager, SystemValidator

WORKERS = 4
DESIGNS = 6
LATE_DESIGNS = 3
DESIGN_LABELS = ["Design", "Average_i_pTM"]
FINAL_LABELS = ["Rank", *DESIGN_LABELS]


class _Advanced:
    zip_animations = False
    zip_plots = False


class _Target:
    number_of_final_designs = DESIGNS


def _layout(tmp_path):
    """An output tree shaped like the one a batch shares, already over the threshold."""
    paths = {
        "Accepted": tmp_path / "Accepted",
        "Accepted/Ranked": tmp_path / "Accepted" / "Ranked",
    }
    for directory in paths.values():
        directory.mkdir(parents=True, exist_ok=True)

    rows = []
    for n in range(DESIGNS):
        name = f"binder_l60_s{n}"
        (paths["Accepted"] / f"{name}_model1.pdb").write_text(
            f"ATOM      1  N   MET A   1       {n}.000   0.000   0.000\nEND\n"
        )
        rows.append({"Design": name, "Average_i_pTM": 0.9 - n * 0.01})

    mpnn_csv = tmp_path / "mpnn_design_stats.csv"
    pd.DataFrame(rows).to_csv(mpnn_csv, index=False)

    final_csv = tmp_path / "final_design_stats.csv"
    pd.DataFrame(columns=FINAL_LABELS).to_csv(final_csv, index=False)

    return {k: str(v) for k, v in paths.items()}, str(mpnn_csv), str(final_csv)


def _rerank(design_paths, mpnn_csv, final_csv, repeats):
    for _ in range(repeats):
        SystemValidator.check_accepted_designs(
            design_paths, mpnn_csv, FINAL_LABELS, final_csv,
            _Advanced(), _Target(), DESIGN_LABELS,
        )


def _accept_more(design_paths, mpnn_csv, final_csv):
    """Accept further designs while the re-rankers run, as _accept_design does.

    Files first, then the stats row, then the final row -- the order the design loop
    uses, so a re-ranker that lists Accepted/ always finds the PDB behind a row.
    """
    for n in range(DESIGNS, DESIGNS + LATE_DESIGNS):
        name = f"binder_l60_s{n}"
        (Path(design_paths["Accepted"]) / f"{name}_model1.pdb").write_text(
            f"ATOM      1  N   MET A   1       {n}.000   0.000   0.000\nEND\n"
        )
        DataFrameManager.insert_row(
            mpnn_csv, {"Design": name, "Average_i_pTM": 0.9 - n * 0.01})
        DataFrameManager.insert_data(final_csv, ["", name, 0.9 - n * 0.01])


@pytest.fixture(name="fork")
def _fork():
    try:
        return multiprocessing.get_context("fork")
    except ValueError:  # pragma: no cover - fork is available on Linux and macOS
        pytest.skip("no fork start method on this platform")


def test_concurrent_reranks_all_succeed(fork, tmp_path):
    design_paths, mpnn_csv, final_csv = _layout(tmp_path)

    workers = [
        fork.Process(target=_rerank, args=(design_paths, mpnn_csv, final_csv, 8))
        for _ in range(WORKERS)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    # Before the lock, a loser's os.remove raised FileNotFoundError and the
    # process exited non-zero.
    assert [w.exitcode for w in workers] == [0] * WORKERS


def test_the_final_csv_is_never_left_truncated(fork, tmp_path):
    design_paths, mpnn_csv, final_csv = _layout(tmp_path)

    workers = [
        fork.Process(target=_rerank, args=(design_paths, mpnn_csv, final_csv, 8))
        for _ in range(WORKERS)
    ]
    for worker in workers:
        worker.start()

    errors = []
    try:
        while any(w.is_alive() for w in workers):
            try:
                pd.read_csv(final_csv)
            except Exception as exc:  # any read failure at all is the bug
                errors.append(repr(exc))
    finally:
        for worker in workers:
            worker.join()

    assert not errors, f"reader saw a partially written file: {errors[:3]}"


def test_no_accepted_design_is_lost_to_a_concurrent_rerank(fork, tmp_path):
    """A design accepted while others re-rank must still reach the final table.

    This is the third failure the docstring above names, and nothing tested it: every
    worker only re-ranked, so no row was ever appended during a ``_write_atomic`` and the
    suite would have passed with the write moved back outside the lock.

    The invariant is not "an appended row survives" -- ``final_design_stats.csv`` is
    derived, and the re-rank deliberately rebuilds the whole of it from
    ``mpnn_design_stats.csv`` and ``Accepted/``. It is that no *accepted design* goes
    missing: every PDB in ``Accepted/`` ends up with exactly one ranked row. A re-rank
    that read a half-written stats file, or lost an append to it, breaks that.
    """
    design_paths, mpnn_csv, final_csv = _layout(tmp_path)

    workers = [
        fork.Process(target=_rerank, args=(design_paths, mpnn_csv, final_csv, 8))
        for _ in range(WORKERS - 1)
    ]
    workers.append(
        fork.Process(target=_accept_more, args=(design_paths, mpnn_csv, final_csv)))
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    assert [w.exitcode for w in workers] == [0] * len(workers)

    # One last serial re-rank, so the assertion does not race the final append.
    SystemValidator.check_accepted_designs(
        design_paths, mpnn_csv, FINAL_LABELS, final_csv,
        _Advanced(), _Target(), DESIGN_LABELS,
    )

    accepted = {
        name.rsplit("_model", 1)[0]
        for name in os.listdir(design_paths["Accepted"])
        if name.endswith(".pdb")
    }
    assert len(accepted) == DESIGNS + LATE_DESIGNS

    final = pd.read_csv(final_csv)
    assert sorted(final["Design"]) == sorted(accepted), (
        "every accepted design must appear exactly once in the final table")
    assert list(final["Rank"]) == list(range(1, len(accepted) + 1))


def test_the_rerank_still_produces_the_right_ranking(tmp_path):
    """Behaviour that must not change: one row per design, best i_pTM first."""
    design_paths, mpnn_csv, final_csv = _layout(tmp_path)

    reached = SystemValidator.check_accepted_designs(
        design_paths, mpnn_csv, FINAL_LABELS, final_csv,
        _Advanced(), _Target(), DESIGN_LABELS,
    )

    assert reached is True
    final = pd.read_csv(final_csv)
    assert list(final["Rank"]) == list(range(1, DESIGNS + 1))
    assert list(final["Average_i_pTM"]) == sorted(final["Average_i_pTM"], reverse=True)
    ranked = sorted(os.listdir(design_paths["Accepted/Ranked"]))
    assert len(ranked) == DESIGNS
    assert ranked[0].startswith("1_")


def test_below_the_threshold_nothing_is_written(tmp_path):
    design_paths, mpnn_csv, final_csv = _layout(tmp_path)
    for name in os.listdir(design_paths["Accepted"]):
        if name.endswith(".pdb"):
            os.remove(os.path.join(design_paths["Accepted"], name))

    before = Path(final_csv).read_bytes()
    reached = SystemValidator.check_accepted_designs(
        design_paths, mpnn_csv, FINAL_LABELS, final_csv,
        _Advanced(), _Target(), DESIGN_LABELS,
    )

    assert reached is False
    assert Path(final_csv).read_bytes() == before


def test_the_run_ranks_on_every_exit_from_the_design_loop():
    """Ranking is the run's deliverable, so it cannot hang off one exit path.

    It used to live entirely inside ``check_accepted_designs``, which ranks only when the
    accepted count reaches ``number_of_final_designs``. A run stopped by
    ``max_trajectories`` or by the acceptance-rate monitor therefore ended with an empty
    ``Accepted/Ranked`` and a blank ``Rank`` column -- while the closing banner still told
    the user to read both. Parsed from the source so this needs no GPU and no pyrosetta.
    """
    import re

    designer = Path(__file__).resolve().parents[2] / "src" / "design" / "binder_designer.py"
    source = designer.read_text()
    body = re.search(r"def _finalize_pipeline\(self\).*?\n    def ", source, re.S)
    assert body, "could not find _finalize_pipeline in binder_designer.py"
    assert "rank_designs" in body.group(0), (
        "_finalize_pipeline must rank the accepted designs; without it a run that stops "
        "for any reason other than hitting number_of_final_designs produces no ranking")
