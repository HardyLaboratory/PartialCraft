"""Unit tests for the structural anti-hotspot measurement.

``StructureAnalyzer.anti_hotspot_occupancy`` reports how much of a finished
complex's interface sits on residues the design was meant to avoid, from
heavy-atom distances. It is the readout for any attempt to keep a binder off a
named patch, and it is what showed that a repulsion loss term does not.

CPU-only, no GPU or pipeline run. Runs both ways:

    python tests/unit/test_anti_hotspot_occupancy.py     # standalone
    pytest tests/unit/test_anti_hotspot_occupancy.py     # if pytest present
"""

import importlib.util
import pathlib
import tempfile

REPO = pathlib.Path(__file__).resolve().parents[2]


def _load(relpath, name):
    path = REPO / relpath
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


StructureAnalyzer = _load(
    "src/analysis/structure_analyzer.py", "antihotspot_structure_analyzer"
).StructureAnalyzer


def _pdb(residues):
    """Write a CA-only PDB. ``residues`` is [(chain, resnum, x, y, z), ...]."""
    lines = []
    for serial, (chain, resnum, x, y, z) in enumerate(residues, start=1):
        lines.append(
            f"ATOM  {serial:>5d}  CA  ALA {chain}{resnum:>4d}    "
            f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00  0.00           C"
        )
    lines.append("END")
    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as handle:
        handle.write("\n".join(lines) + "\n")
    return handle.name


#: Target residues A1-A4 on a line; binder residues B1-B2 placed 3 A from A1/A2
#: (inside the 4 A contact cutoff) and far from A3/A4.
CONTACT_PDB = _pdb([
    ("A", 1, 0.0, 0.0, 0.0),
    ("A", 2, 6.0, 0.0, 0.0),
    ("A", 3, 30.0, 0.0, 0.0),
    ("A", 4, 36.0, 0.0, 0.0),
    ("B", 1, 0.0, 3.0, 0.0),
    ("B", 2, 6.0, 3.0, 0.0),
])


#: The same four target residues and two binder residues, with the target renumbered
#: from 1 as BindCraft writes it. CONTACT_PDB stands in for a design input numbered
#: from 17; this stands in for the design that comes out of it.
RENUMBERED_PDB = _pdb([
    ("A", 1, 0.0, 0.0, 0.0),
    ("A", 2, 6.0, 0.0, 0.0),
    ("A", 3, 30.0, 0.0, 0.0),
    ("A", 4, 36.0, 0.0, 0.0),
    ("B", 1, 0.0, 3.0, 0.0),
    ("B", 2, 6.0, 3.0, 0.0),
])

#: CONTACT_PDB's chain A renumbered to start at 17, standing in for a design input.
INPUT_NUMBERING_PDB = _pdb([
    ("A", 17, 0.0, 0.0, 0.0),
    ("A", 18, 6.0, 0.0, 0.0),
    ("A", 19, 30.0, 0.0, 0.0),
    ("A", 20, 36.0, 0.0, 0.0),
    ("B", 1, 0.0, 3.0, 0.0),
    ("B", 2, 6.0, 3.0, 0.0),
])


def test_chain_residue_numbers_reads_them_in_file_order():
    assert StructureAnalyzer.chain_residue_numbers(INPUT_NUMBERING_PDB, "A") == \
        [17, 18, 19, 20]
    assert StructureAnalyzer.chain_residue_numbers(INPUT_NUMBERING_PDB, "Z") == []


def test_map_residues_by_position_carries_numbers_across_a_renumbering():
    mapped = StructureAnalyzer.map_residues_by_position(
        {17, 18}, INPUT_NUMBERING_PDB, RENUMBERED_PDB, "A")
    assert mapped == {1, 2}


def test_occupancy_without_a_reference_scores_the_wrong_residues_after_renumbering():
    """The defect this reference exists to close.

    A spec written against a design input numbered from 17 picks different
    residues when read straight off a design numbered from 1.
    """
    n_hit, _ = StructureAnalyzer.anti_hotspot_occupancy(
        RENUMBERED_PDB, "A17-18", target_chains="A", binder_chain="B")
    assert n_hit == 0


def test_occupancy_with_a_reference_survives_the_renumbering():
    n_hit, fraction = StructureAnalyzer.anti_hotspot_occupancy(
        RENUMBERED_PDB, "A17-18", target_chains="A", binder_chain="B",
        reference_pdb=INPUT_NUMBERING_PDB)
    assert (n_hit, fraction) == (2, 1.0)

    n_hit, fraction = StructureAnalyzer.anti_hotspot_occupancy(
        RENUMBERED_PDB, "A19,A20", target_chains="A", binder_chain="B",
        reference_pdb=INPUT_NUMBERING_PDB)
    assert (n_hit, fraction) == (0, 0.0)


def test_whole_chain_spec_needs_no_reference():
    """A bare chain letter names every residue, so no numbering is involved."""
    assert StructureAnalyzer.anti_hotspot_occupancy(
        RENUMBERED_PDB, "A", target_chains="A", binder_chain="B",
        reference_pdb=INPUT_NUMBERING_PDB) == (2, 1.0)


def test_target_interface_residues_are_the_target_side():
    interface = StructureAnalyzer.get_target_interface_residues(
        CONTACT_PDB, target_chain="A", binder_chain="B"
    )
    assert set(interface) == {1, 2}, interface
    assert set(interface.values()) == {"A"}


def test_parse_residue_spec_handles_ranges_and_chains():
    parsed = StructureAnalyzer.parse_residue_spec("A20-22,A55,B7")
    assert parsed == {"A": {20, 21, 22, 55}, "B": {7}}


def test_parse_residue_spec_accepts_a_chain_letter_on_the_range_end():
    """prep_pos accepts "A20-A22" as well as "A20-22"; so must this."""
    assert StructureAnalyzer.parse_residue_spec("A20-A22") == {"A": {20, 21, 22}}


def test_parse_residue_spec_applies_the_default_chain():
    assert StructureAnalyzer.parse_residue_spec("3-5,9", default_chain="C") == \
        {"C": {3, 4, 5, 9}}


def test_parse_residue_spec_expands_a_bare_chain_letter_to_the_whole_chain():
    assert StructureAnalyzer.parse_residue_spec("B,A3") == {"B": None, "A": {3}}


def test_whole_chain_spec_counts_every_interface_residue():
    n_hit, fraction = StructureAnalyzer.anti_hotspot_occupancy(
        CONTACT_PDB, "A", target_chains="A", binder_chain="B"
    )
    assert (n_hit, fraction) == (2, 1.0)


def test_occupancy_counts_only_anti_hotspots_in_the_interface():
    n_hit, fraction = StructureAnalyzer.anti_hotspot_occupancy(
        CONTACT_PDB, "A1", target_chains="A", binder_chain="B"
    )
    assert (n_hit, fraction) == (1, 0.5)

    n_hit, fraction = StructureAnalyzer.anti_hotspot_occupancy(
        CONTACT_PDB, "A1-A2", target_chains="A", binder_chain="B"
    )
    assert (n_hit, fraction) == (2, 1.0)


def test_occupancy_is_zero_for_anti_hotspots_away_from_the_interface():
    n_hit, fraction = StructureAnalyzer.anti_hotspot_occupancy(
        CONTACT_PDB, "A3,A4", target_chains="A", binder_chain="B"
    )
    assert (n_hit, fraction) == (0, 0.0)


def test_empty_spec_is_inert():
    assert StructureAnalyzer.anti_hotspot_occupancy(CONTACT_PDB, "") == (0, 0.0)
    assert StructureAnalyzer.anti_hotspot_occupancy(CONTACT_PDB, "   ") == (0, 0.0)


def _run_standalone():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"\n{len(tests)} passed")


if __name__ == "__main__":
    _run_standalone()
