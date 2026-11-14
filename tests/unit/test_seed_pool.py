"""SeedPool: the FASTA of binder sequences a warm-started trajectory draws from."""
import importlib.util
import os

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Loaded directly rather than as src.design.seed_pool: src/__init__.py pulls in pandas and
# pyrosetta, which this module does not need and which are not always importable.
_spec = importlib.util.spec_from_file_location(
    "seed_pool", os.path.join(REPO, "src", "design", "seed_pool.py"))
seed_pool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(seed_pool)
SeedPool = seed_pool.SeedPool


def write(tmp_path, text):
    p = tmp_path / "seeds.fasta"
    p.write_text(text)
    return str(p)


def test_reads_sequences_and_ids(tmp_path):
    pool = SeedPool(write(tmp_path, ">design_a\nACDEF\n>design_b\nGHIKL\n"))
    assert len(pool) == 2
    assert pool.ids == ["design_a", "design_b"]
    assert pool.seqs == ["ACDEF", "GHIKL"]


def test_joins_wrapped_lines(tmp_path):
    pool = SeedPool(write(tmp_path, ">a\nACDEF\nGHIKL\nMNPQR\n"))
    assert pool.seqs == ["ACDEFGHIKLMNPQR"]


def test_id_stops_at_first_whitespace(tmp_path):
    """A FASTA header carries a description after the id; only the id names the seed."""
    pool = SeedPool(write(tmp_path, ">design_a len=68 score=0.9\nACDEF\n"))
    assert pool.ids == ["design_a"]


def test_lowercase_is_upcased(tmp_path):
    pool = SeedPool(write(tmp_path, ">a\nacdef\n"))
    assert pool.seqs == ["ACDEF"]


def test_blank_lines_ignored(tmp_path):
    pool = SeedPool(write(tmp_path, "\n>a\nACDEF\n\n>b\nGHIKL\n\n"))
    assert len(pool) == 2


def test_round_robin_is_one_based_and_wraps(tmp_path):
    """Trajectory numbering starts at 1, so trajectory 1 must get the first seed."""
    pool = SeedPool(write(tmp_path, ">a\nAAAA\n>b\nCCCC\n>c\nDDDD\n"))
    assert [pool.for_trajectory(n)[0] for n in range(1, 8)] == \
        ["a", "b", "c", "a", "b", "c", "a"]


def test_returns_id_and_sequence(tmp_path):
    pool = SeedPool(write(tmp_path, ">only\nACDEF\n"))
    assert pool.for_trajectory(1) == ("only", "ACDEF")


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        SeedPool(str(tmp_path / "absent.fasta"))


def test_empty_file_raises(tmp_path):
    """An empty pool would otherwise fall back to the unseeded control without saying so."""
    with pytest.raises(ValueError):
        SeedPool(write(tmp_path, ""))


def test_header_without_sequence_is_dropped(tmp_path):
    pool = SeedPool(write(tmp_path, ">a\nACDEF\n>b\n>c\nGHIKL\n"))
    assert pool.ids == ["a", "c"]


def test_describe_reports_count_and_length_range(tmp_path):
    pool = SeedPool(write(tmp_path, ">a\nACDEF\n>b\nGHIKLMNPQR\n"))
    d = pool.describe()
    assert "2 seed sequences" in d and "5-10" in d


# --- partitioning the pool between parallel tasks --------------------------------
#
# A parallel run is one process per task, each counting trajectories from 1. Without a
# partition every task walks the pool from the first entry and they draw the same seeds,
# so the arm's effective pool is the number of trajectories one task runs rather than the
# size of the FASTA. Nothing repeats inside a task, so this is invisible in any single
# task's log.

def pool_of(tmp_path, n, **kw):
    text = "".join(f">s{i}\n{'ACDEFGHIKL'[i % 10] * 8}\n" for i in range(n))
    return SeedPool(write(tmp_path, text), **kw)


def test_default_is_the_whole_pool(tmp_path):
    """0 of 1 must be exactly the old behaviour, so existing runs are unaffected."""
    pool = pool_of(tmp_path, 6)
    assert pool.ids == [f"s{i}" for i in range(6)]
    assert [pool.for_trajectory(n)[0] for n in range(1, 7)] == \
        [f"s{i}" for i in range(6)]


def test_slices_partition_the_pool_exactly(tmp_path):
    """Every seed belongs to exactly one task: no gap, no overlap."""
    seen = []
    for i in range(4):
        seen += pool_of(tmp_path, 12, slice_index=i, slice_count=4).ids
    assert sorted(seen) == sorted(f"s{i}" for i in range(12))
    assert len(seen) == len(set(seen))


def test_uneven_partition_covers_everything(tmp_path):
    """13 seeds over 4 tasks still leaves nothing out and nothing shared."""
    seen = []
    for i in range(4):
        seen += pool_of(tmp_path, 13, slice_index=i, slice_count=4).ids
    assert sorted(seen) == sorted(f"s{i}" for i in range(13))
    assert len(seen) == len(set(seen))


def test_parallel_tasks_no_longer_draw_the_same_seeds(tmp_path):
    """The regression this partition exists for.

    Three tasks, four trajectories each, twelve seeds. Unpartitioned they all draw the
    first four; partitioned they cover the pool.
    """
    unpartitioned = set()
    for _task in range(3):
        p = pool_of(tmp_path, 12)
        unpartitioned |= {p.for_trajectory(n)[0] for n in range(1, 5)}
    assert unpartitioned == {"s0", "s1", "s2", "s3"}

    partitioned = set()
    for task in range(3):
        p = pool_of(tmp_path, 12, slice_index=task, slice_count=3)
        partitioned |= {p.for_trajectory(n)[0] for n in range(1, 5)}
    assert partitioned == {f"s{i}" for i in range(12)}


def test_task_wraps_inside_its_own_slice(tmp_path):
    """Running past the slice repeats that task's seeds, never another task's."""
    p = pool_of(tmp_path, 12, slice_index=1, slice_count=3)
    assert [p.for_trajectory(n)[0] for n in range(1, 7)] == \
        ["s4", "s5", "s6", "s7", "s4", "s5"]


def test_more_tasks_than_seeds_still_seeds_every_task(tmp_path):
    """A contiguous partition would leave some tasks empty; they get one seed each."""
    got = [pool_of(tmp_path, 3, slice_index=i, slice_count=5).ids for i in range(5)]
    assert all(len(g) == 1 for g in got)
    assert {g[0] for g in got} == {"s0", "s1", "s2"}


def test_invalid_slice_raises(tmp_path):
    for index, count in ((1, 1), (-1, 4), (4, 4), (0, 0)):
        with pytest.raises(ValueError):
            pool_of(tmp_path, 8, slice_index=index, slice_count=count)


def test_describe_names_the_slice(tmp_path):
    d = pool_of(tmp_path, 12, slice_index=1, slice_count=3).describe()
    assert "4 seed sequences" in d and ", slice 2 of 3" in d and "12-sequence pool" in d
    # the unpartitioned form says nothing about slices; match the rendered phrase rather
    # than the bare word, which pytest's tmp_path can put in the file path itself
    assert ", slice " not in pool_of(tmp_path, 12).describe()
