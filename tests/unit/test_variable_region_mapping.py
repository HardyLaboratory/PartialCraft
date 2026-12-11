"""The index arithmetic that decides which residues a partial design keeps.

``calculate_variable_region_mapping`` maps the fixed positions of an input binder onto
the binder actually built when ``region_lengths`` changes its size. Nothing exercised
it before: ``tests/test_run_determinism.py`` is the only other suite that mentions
those settings, and it asserts that one seed reproduces itself, which a consistently
wrong mapping satisfies.

It is pure arithmetic -- no GPU, no PyRosetta, no PDB -- so it is cheap to pin.
"""

import pytest

# jax.numpy, not jax: test_refactor_parity installs a bare ModuleType("jax") in
# sys.modules, which satisfies a guard on the name alone and then fails on the
# submodule with "'jax' is not a package".
pytest.importorskip("jax.numpy")
pytest.importorskip("numpy")
# src.custom_design.colabdesign is the repository's partial copy; the prep module imported
# below reaches the complete library, which is a separate install.
pytest.importorskip("colabdesign")

import numpy as np
from colabdesign.shared.prep import prep_pos

from src.custom_design.colabdesign.af.prep import (
    binder_region_slots,
    calculate_variable_region_mapping,
    fixed_segments,
)

BINDER_LEN = 60
MOTIF = list(range(20, 30))          # an interior motif, positions 20-29


def _map(binder_len, fixed, region_lengths=None):
    return calculate_variable_region_mapping(
        binder_len, {"pos": np.array(fixed)}, region_lengths=region_lengths)


def test_no_adjustment_is_the_identity():
    result = _map(BINDER_LEN, MOTIF)
    assert result["new_binder_len"] == BINDER_LEN
    assert list(result["fixed_positions_new"]) == MOTIF
    assert list(result["fixed_positions_old"]) == MOTIF


def test_restating_every_region_at_its_input_length_leaves_the_length_alone():
    result = _map(BINDER_LEN, MOTIF, region_lengths=[20, 30])
    assert result["new_binder_len"] == BINDER_LEN
    assert list(result["fixed_positions_new"]) == MOTIF


def test_growing_a_middle_loop_shifts_only_the_motif_after_it():
    """Two motifs at 10-19 and 40-49; the gap between them grows from 20 to 23."""
    fixed = list(range(10, 20)) + list(range(40, 50))
    result = _map(BINDER_LEN, fixed, region_lengths=[10, 23, 10])

    assert result["new_binder_len"] == BINDER_LEN + 3
    new = list(result["fixed_positions_new"])
    assert new[:10] == list(range(10, 20)), "the motif before the gap must not move"
    assert new[10:] == list(range(43, 53)), "the motif after it moves by exactly 3"


def test_a_peptide_whose_motif_is_the_whole_chain_grows_at_both_ends():
    """The motivating case: grow a peptide into a folded binder."""
    result = _map(10, list(range(10)), region_lengths=[5, 8])

    assert result["new_binder_len"] == 10 + 5 + 8
    # The peptide keeps its own order, sitting after the 5 new N-terminal residues.
    assert list(result["fixed_positions_new"]) == list(range(5, 15))
    assert list(result["fixed_positions_old"]) == list(range(10))


# Two interior motifs leave three variable regions: before the first, between them, and
# after the last. `region_lengths` carries one entry per region, and the function rejects
# a mismatched count with a message naming the regions it expected.
@pytest.mark.parametrize(
    "region_lengths",
    [[10, 20, 10], [10, 23, 10], [12, 23, 14], [0, 0, 0], None],
)
def test_fixed_positions_always_land_inside_the_binder_that_is_built(region_lengths):
    fixed = list(range(10, 20)) + list(range(40, 50))
    result = _map(BINDER_LEN, fixed, region_lengths)

    new = np.asarray(result["fixed_positions_new"])
    assert len(new) == len(fixed), "every fixed position must survive the remap"
    assert new.min() >= 0
    assert new.max() < result["new_binder_len"]


# ----------------------------------------------------------------- region_lengths
#
# One entry per variable region, N to C, each the length that region should have in
# the binder that gets built. `positions` alone fixes how many there are: one between
# each pair of fixed segments, plus one at each end, so a design keeping N segments
# always has N+1. A flank the input chain lacks is a region of length 0, which is why
# growing a new terminus needs no separate key.


def test_slots_are_one_more_than_the_segments_kept():
    segments, slots = binder_region_slots(BINDER_LEN, np.array(MOTIF))
    assert segments == [(20, 29)]
    assert slots == [20, 30], "the flanks either side of a single interior motif"

    two = list(range(10, 20)) + list(range(40, 50))
    segments, slots = binder_region_slots(BINDER_LEN, np.array(two))
    assert segments == [(10, 19), (40, 49)]
    assert slots == [10, 20, 10], "N flank, the gap, C flank"


def test_keeping_one_helix_and_growing_both_ends():
    """The motivating case: keep helix 1 of a 64-mer, build new tails either side.

    The flank after the motif is 44 residues in the input and 40 in the design, which
    the superseded keys could only say as a negative delta.
    """
    result = _map(64, list(range(20)), region_lengths=[15, 40])

    assert result["new_binder_len"] == 15 + 20 + 40
    assert list(result["fixed_positions_new"]) == list(range(15, 35))
    assert list(result["fixed_positions_old"]) == list(range(20))


def test_a_region_length_of_none_leaves_that_region_alone():
    result = _map(BINDER_LEN, MOTIF, region_lengths=[None, 12])
    assert result["new_binder_len"] == 20 + 10 + 12
    assert list(result["fixed_positions_new"]) == MOTIF, "the N flank did not move"


def test_an_interior_motif_may_shrink_both_flanks():
    """A flank that holds residues is resized, not discarded."""
    result = _map(BINDER_LEN, MOTIF, region_lengths=[5, 8])
    assert result["new_binder_len"] == 5 + 10 + 8
    assert list(result["fixed_positions_new"]) == list(range(5, 15))


def test_a_region_may_be_closed_entirely():
    fixed = list(range(10, 20)) + list(range(40, 50))
    result = _map(BINDER_LEN, fixed, region_lengths=[0, 0, 0])
    assert result["new_binder_len"] == 20, "only the two motifs, fused"
    assert list(result["fixed_positions_new"]) == list(range(20))


def test_the_wrong_number_of_regions_names_the_ones_expected():
    with pytest.raises(ValueError) as excinfo:
        _map(BINDER_LEN, MOTIF, region_lengths=[15])

    message = str(excinfo.value)
    assert "2 variable region" in message
    assert "N-terminal flank" in message and "C-terminal flank" in message
    assert "null" in message, "the error has to say how to leave one unchanged"


def test_a_negative_region_length_is_refused():
    with pytest.raises(ValueError, match="shorter than nothing"):
        _map(BINDER_LEN, MOTIF, region_lengths=[15, -1])




# ------------------------------------------------- ranges that touch in the input
#
# Two ranges of `positions` that start where the previous one ends, such as "21-30,31-40",
# are two segments with a gap of length 0 between them. `region_lengths` can fill that
# gap, which is how a loop is inserted into a stretch the input holds unbroken. The
# per-range lengths prep_pos returns are what say where one range ends and the next
# begins; a bare array of positions cannot, so it reads touching residues as one run.

TOUCHING = list(range(20, 30)) + list(range(30, 40))      # "21-30,31-40" on a 60-mer


def _touching(region_lengths=None, order=(0, 1)):
    ranges = [list(range(20, 30)), list(range(30, 40))]
    fixed = [i for k in order for i in ranges[k]]
    return calculate_variable_region_mapping(
        BINDER_LEN, {"pos": np.array(fixed), "length": np.array([10, 10])},
        region_lengths=region_lengths)


def test_touching_ranges_are_two_segments_with_an_empty_gap_between_them():
    segments, slots = binder_region_slots(
        BINDER_LEN, np.array(TOUCHING), token_lengths=[10, 10])
    assert segments == [(20, 29), (30, 39)]
    assert slots == [20, 0, 20]


def test_a_bare_array_of_positions_still_reads_touching_residues_as_one_segment():
    segments, slots = binder_region_slots(BINDER_LEN, np.array(TOUCHING))
    assert segments == [(20, 39)]
    assert slots == [20, 20]


def test_a_loop_can_be_inserted_between_ranges_that_touch_in_the_input():
    result = _touching(region_lengths=[20, 5, 20])

    assert result["new_binder_len"] == BINDER_LEN + 5
    assert list(result["fixed_positions_old"]) == TOUCHING
    assert list(result["fixed_positions_new"]) == list(range(20, 30)) + list(range(35, 45))
    assert result["variable_regions"] == [(0, 20), (30, 35), (45, 65)]


def test_a_gap_left_at_null_or_zero_keeps_touching_ranges_touching():
    for gap in (None, 0):
        result = _touching(region_lengths=[20, gap, 20])
        assert result["new_binder_len"] == BINDER_LEN
        assert list(result["fixed_positions_new"]) == TOUCHING


def test_regions_are_counted_per_range_so_a_merged_count_is_refused():
    with pytest.raises(ValueError) as excinfo:
        _touching(region_lengths=[20, 20])

    message = str(excinfo.value)
    assert "3 variable region" in message and "gap 1 (0 residues)" in message


def test_ranges_written_out_of_order_are_laid_out_n_to_c():
    result = _touching(region_lengths=[20, 5, 20], order=(1, 0))
    assert list(result["fixed_positions_old"]) == TOUCHING
    assert list(result["fixed_positions_new"]) == list(range(20, 30)) + list(range(35, 45))


def test_overlapping_ranges_are_still_one_segment():
    """"1-45,45-100": residue 45 is named twice and must be placed once."""
    fixed = list(range(0, 45)) + list(range(44, 60))
    assert fixed_segments(np.array(fixed), token_lengths=[45, 16]) == [(0, 59)]


def test_a_reversed_range_adds_no_segment():
    """prep_pos reports "45-20" as a negative length and no positions."""
    fixed = list(range(20, 30)) + list(range(40, 50))
    assert fixed_segments(np.array(fixed), token_lengths=[10, -24, 10]) == [(20, 29), (40, 49)]


def test_prep_pos_ranges_that_touch_stay_separate_end_to_end():
    idx = {"residue": np.arange(1, 61), "chain": np.array(["A"] * 60)}
    parsed = prep_pos("A21-30,A31-40", **idx)
    assert fixed_segments(parsed["pos"], parsed["length"]) == [(20, 29), (30, 39)]
