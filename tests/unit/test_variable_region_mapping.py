"""The index arithmetic that decides which residues a partial design keeps.

``calculate_variable_region_mapping`` maps the fixed positions of an input binder onto
the binder actually built when ``length_adjustments`` or ``terminal_extensions`` change
its size. Nothing exercised it before: ``tests/test_run_determinism.py`` is the only other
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

import numpy as np

from src.custom_design.colabdesign.af.prep import (
    binder_fixed_pos_spec,
    calculate_variable_region_mapping,
)

BINDER_LEN = 60
MOTIF = list(range(20, 30))          # an interior motif, positions 20-29


def _map(binder_len, fixed, adjustments=None, extensions=None):
    return calculate_variable_region_mapping(
        binder_len, {"pos": np.array(fixed)}, adjustments, extensions)


def test_no_adjustment_is_the_identity():
    result = _map(BINDER_LEN, MOTIF)
    assert result["new_binder_len"] == BINDER_LEN
    assert list(result["fixed_positions_new"]) == MOTIF
    assert list(result["fixed_positions_old"]) == MOTIF


def test_asking_for_zero_change_also_leaves_the_length_alone():
    result = _map(BINDER_LEN, MOTIF, [0, 0], [0, 0])
    assert result["new_binder_len"] == BINDER_LEN
    assert list(result["fixed_positions_new"]) == MOTIF


def test_growing_a_middle_loop_shifts_only_the_motif_after_it():
    """Two motifs at 10-19 and 40-49; the gap between them grows by 3."""
    fixed = list(range(10, 20)) + list(range(40, 50))
    result = _map(BINDER_LEN, fixed, [0, 3, 0], [0, 0])

    assert result["new_binder_len"] == BINDER_LEN + 3
    new = list(result["fixed_positions_new"])
    assert new[:10] == list(range(10, 20)), "the motif before the gap must not move"
    assert new[10:] == list(range(43, 53)), "the motif after it moves by exactly 3"


def test_a_peptide_whose_motif_is_the_whole_chain_grows_at_both_ends():
    """The documented use of terminal_extensions: grow a peptide into a folded binder."""
    result = _map(10, list(range(10)), None, [5, 8])

    assert result["new_binder_len"] == 10 + 5 + 8
    # The peptide keeps its own order, sitting after the 5 new N-terminal residues.
    assert list(result["fixed_positions_new"]) == list(range(5, 15))
    assert list(result["fixed_positions_old"]) == list(range(10))


# Two interior motifs leave three variable regions: before the first, between them, and
# after the last. `length_adjustments` carries one entry per region, and the function
# already rejects a mismatched count with a message naming the regions it expected.
@pytest.mark.parametrize(
    ("adjustments", "extensions"),
    [([0, 0, 0], [0, 0]), ([0, 3, 0], [0, 0]), ([2, 3, 4], [0, 0]), (None, None)],
)
def test_fixed_positions_always_land_inside_the_binder_that_is_built(
    adjustments, extensions
):
    fixed = list(range(10, 20)) + list(range(40, 50))
    result = _map(BINDER_LEN, fixed, adjustments, extensions)

    new = np.asarray(result["fixed_positions_new"])
    assert len(new) == len(fixed), "every fixed position must survive the remap"
    assert new.min() >= 0
    assert new.max() < result["new_binder_len"]


def test_an_extension_that_would_discard_a_flank_is_refused():
    """An extension replaces the flank outside the outermost fixed segment.

    With an interior motif that silently returned a binder SHORTER than the input (23
    residues from a 60-mer asked to grow by 13), while the documentation promises the
    built binder is longer than the input chain.
    """
    with pytest.raises(ValueError) as excinfo:
        _map(BINDER_LEN, MOTIF, None, [5, 8])

    message = str(excinfo.value)
    assert "would discard" in message
    assert "positions" in message, "the error has to say what to change"


@pytest.mark.parametrize("extensions", ([5, 0], [0, 8]))
def test_one_sided_extensions_are_refused_for_the_side_that_would_be_discarded(extensions):
    with pytest.raises(ValueError):
        _map(BINDER_LEN, MOTIF, None, extensions)


def test_an_extension_on_a_terminus_the_motif_already_reaches_is_allowed():
    """Motif runs to the C terminus, so only the N-terminal flank exists; extend C only."""
    fixed = list(range(20, BINDER_LEN))
    result = _map(BINDER_LEN, fixed, None, [0, 8])
    assert result["new_binder_len"] == BINDER_LEN + 8


class TestBinderFixedPosSpec:
    """``positions`` as ``prep_pos`` wants it.

    Two callers now need this string: prep, which holds the named residues, and the design
    loop, which derives the trajectory's length from the same layout before any model
    exists. It was spelled inline in the generator while only one of them needed it.
    """

    @pytest.mark.parametrize("positions", [None, ""])
    def test_nothing_named_stays_nothing(self, positions):
        assert binder_fixed_pos_spec(positions, "A") is None

    def test_every_range_gets_the_chain(self):
        assert binder_fixed_pos_spec("1-9,11-20", "A") == "A1-9,A11-20"

    def test_a_range_that_already_names_its_chain_is_left_alone(self):
        assert binder_fixed_pos_spec("B1-9,B11-20", "B") == "B1-9,B11-20"

    def test_whitespace_and_empty_entries_are_dropped(self):
        assert binder_fixed_pos_spec(" 1-9 , 11-20 ,", "A") == "A1-9,A11-20"

    def test_a_single_residue_works(self):
        assert binder_fixed_pos_spec("27", "A") == "A27"
