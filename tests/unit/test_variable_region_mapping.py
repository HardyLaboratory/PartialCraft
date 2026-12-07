"""The index arithmetic that decides which residues a partial design keeps.

``calculate_variable_region_mapping`` maps the fixed positions of an input binder onto
the binder actually built when ``region_lengths`` changes its size. Nothing exercised it before: ``tests/test_run_determinism.py`` is the only other
suite that mentions those settings, and it asserts that one seed reproduces itself, which
a consistently wrong mapping satisfies.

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

from src.custom_design.colabdesign.af.prep import (
    binder_region_slots,
    calculate_variable_region_mapping,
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


