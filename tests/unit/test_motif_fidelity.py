"""Unit tests for motif fidelity measurement and motif position plumbing."""

import importlib.util
import types

import numpy as np
import pytest

#: The four classes at the end of this file import `src.design`, which pulls in the
#: ColabDesign package. The motif-fidelity tests themselves need neither that nor
#: PyRosetta, so the guard belongs on those classes and not on the module.
needs_colabdesign = pytest.mark.skipif(
    importlib.util.find_spec("colabdesign") is None,
    reason="colabdesign is not installed",
)

# No PyRosetta guard. This suite used to skip on `importorskip("pyrosetta")`, on the
# grounds that `src.scoring.motif_fidelity` reached PyRosetta through the `src` package
# __init__. `src.scoring` resolves its scorers lazily now, so the module imports on a
# plain interpreter and the skip only hid this coverage from CI -- which is how a motif
# spec with a gap went on reporting a fabricated RMSD.
from src.scoring.motif_fidelity import (
    motif_backbone_rmsd,
    parse_motif_spec,
)

BACKBONE_OFFSETS = {
    "N": np.array([-1.20, 0.00, 0.00]),
    "CA": np.array([0.00, 0.00, 0.00]),
    "C": np.array([1.20, 0.40, 0.00]),
}


def _write_pdb(path, chains):
    """Write a PDB from {chain_id: [(resnum, ca_xyz), ...]}.

    Each residue gets N, CA and C placed at fixed offsets from its CA, which is enough
    for a backbone RMSD test and keeps the fixture readable.
    """
    lines, serial = [], 1
    for chain_id, residues in chains.items():
        for resnum, ca in residues:
            for atom in ("N", "CA", "C"):
                x, y, z = np.asarray(ca, dtype=float) + BACKBONE_OFFSETS[atom]
                lines.append(
                    f"ATOM  {serial:>5d}  {atom:<3s} ALA {chain_id}{resnum:>4d}    "
                    f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00  0.00           {atom[0]}"
                )
                serial += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _target_residues(n=20, shift=None):
    shift = np.zeros(3) if shift is None else shift
    return [(i + 1, np.array([i * 3.8, 0.0, 0.0]) + shift) for i in range(n)]


def _binder_residues(n=12, start=1, shift=None):
    shift = np.zeros(3) if shift is None else shift
    return [(start + i, np.array([i * 3.8, 10.0, 0.0]) + shift) for i in range(n)]


@pytest.fixture
def reference(tmp_path):
    return _write_pdb(
        tmp_path / "reference.pdb",
        {"A": _target_residues(), "B": _binder_residues(start=17)},
    )


class TestMotifBackboneRmsd:
    def test_identical_structure_scores_zero(self, tmp_path, reference):
        design = _write_pdb(
            tmp_path / "design.pdb",
            {"A": _target_residues(), "B": _binder_residues(start=17)},
        )
        result = motif_backbone_rmsd(design, reference, [19, 20, 21, 22])
        assert result["target_align_rmsd"] == pytest.approx(0.0, abs=1e-3)
        assert result["motif_rmsd"] == pytest.approx(0.0, abs=1e-3)
        assert result["motif_shape_rmsd"] == pytest.approx(0.0, abs=1e-3)
        assert result["n_atoms"] == 12

    def test_displaced_motif_reports_the_displacement(self, tmp_path, reference):
        """Target unchanged, binder moved 5 A: placement moves, shape does not."""
        design = _write_pdb(
            tmp_path / "design.pdb",
            {
                "A": _target_residues(),
                "B": _binder_residues(start=17, shift=np.array([0.0, 0.0, 5.0])),
            },
        )
        result = motif_backbone_rmsd(design, reference, [19, 20, 21, 22],
                                     design_motif_start=19)
        assert result["motif_rmsd"] == pytest.approx(5.0, abs=1e-3)
        assert result["motif_shape_rmsd"] == pytest.approx(0.0, abs=1e-3)

    def test_window_search_finds_the_motif_elsewhere_in_the_chain(self, tmp_path, reference):
        """A design carrying the motif at a different position is still located."""
        binder = [(i + 1, np.array([(i - 5) * 3.8, 10.0, 0.0])) for i in range(20)]
        design = _write_pdb(tmp_path / "design.pdb", {"A": _target_residues(), "B": binder})
        result = motif_backbone_rmsd(design, reference, [19, 20, 21, 22])
        assert result["motif_rmsd"] == pytest.approx(0.0, abs=1e-3)
        assert result["motif_start"] == 8

    def test_numbering_offset_does_not_break_the_target_frame(self, tmp_path, reference):
        """The design's target is numbered differently; superposition matches by order."""
        target = [(i + 101, xyz) for i, (_, xyz) in enumerate(_target_residues())]
        design = _write_pdb(
            tmp_path / "design.pdb",
            {"A": target, "B": _binder_residues(start=17)},
        )
        result = motif_backbone_rmsd(design, reference, [19, 20, 21, 22])
        assert result["target_align_rmsd"] == pytest.approx(0.0, abs=1e-3)
        assert result["motif_rmsd"] == pytest.approx(0.0, abs=1e-3)

    def test_missing_chain_raises(self, tmp_path, reference):
        design = _write_pdb(tmp_path / "design.pdb", {"A": _target_residues()})
        with pytest.raises(ValueError, match="design binder"):
            motif_backbone_rmsd(design, reference, [19, 20])

    def test_motif_residue_absent_from_reference_raises(self, tmp_path, reference):
        design = _write_pdb(
            tmp_path / "design.pdb",
            {"A": _target_residues(), "B": _binder_residues(start=17)},
        )
        with pytest.raises(ValueError, match="motif residue 99"):
            motif_backbone_rmsd(design, reference, [99])

    def test_binder_shorter_than_motif_raises(self, tmp_path, reference):
        design = _write_pdb(
            tmp_path / "design.pdb",
            {"A": _target_residues(), "B": _binder_residues(n=2, start=1)},
        )
        with pytest.raises(ValueError, match="motif needs"):
            motif_backbone_rmsd(design, reference, [19, 20, 21, 22])

    @pytest.mark.parametrize("motif", [[19, 20, 21, 26, 27], [19, 21], [19, 20, 22]])
    def test_a_gapped_motif_is_refused(self, tmp_path, reference, motif):
        """The design side compares one contiguous window, so a gap makes it meaningless.

        ``parse_motif_spec`` accepts and documents gapped specs, and nothing refused one
        here: the scattered reference residues were matched against consecutive design
        residues, and a design byte-identical to its reference reported an RMSD near
        7.6 A instead of 0.
        """
        design = _write_pdb(
            tmp_path / "design.pdb",
            {"A": _target_residues(), "B": _binder_residues(start=17)},
        )
        with pytest.raises(ValueError, match="consecutive"):
            motif_backbone_rmsd(design, reference, motif)

    def test_an_empty_motif_is_refused(self, tmp_path, reference):
        design = _write_pdb(
            tmp_path / "design.pdb",
            {"A": _target_residues(), "B": _binder_residues(start=17)},
        )
        with pytest.raises(ValueError, match="empty"):
            motif_backbone_rmsd(design, reference, [])

    def test_a_consecutive_motif_still_measures(self, tmp_path, reference):
        """The guard must not refuse the specs that have always worked."""
        design = _write_pdb(
            tmp_path / "design.pdb",
            {"A": _target_residues(), "B": _binder_residues(start=17)},
        )
        result = motif_backbone_rmsd(design, reference, [19, 20, 21, 22])
        assert result["motif_rmsd"] == pytest.approx(0.0, abs=1e-3)


class TestParseMotifSpec:
    @pytest.mark.parametrize("spec,expected", [
        ("19-27", [19, 20, 21, 22, 23, 24, 25, 26, 27]),
        ("19,23,26", [19, 23, 26]),
        ("19-21,26", [19, 20, 21, 26]),
        ("19", [19]),
        (" 19 - 21 ", [19, 20, 21]),
    ])
    def test_expands(self, spec, expected):
        assert parse_motif_spec(spec) == expected


@needs_colabdesign
class TestFixedPositions:
    """The fix_pos string handed to ProteinMPNN."""

    @staticmethod
    def _opt(fix_interface=True, target_chains="A"):
        from src.design.mpnn_optimizer import MPNNOptimizer
        return MPNNOptimizer(
            types.SimpleNamespace(mpnn_fix_interface=fix_interface),
            design_paths=None,
            target_chains=target_chains,
        )

    def test_de_novo_matches_the_previous_behaviour(self):
        """No motif: the string is what the old 'A,' + interface produced."""
        interface = "B12,B15,B19"
        assert self._opt()._fixed_positions(interface, "") == "A," + interface

    def test_de_novo_without_interface_fixing_is_target_only(self):
        assert self._opt(fix_interface=False)._fixed_positions("B12,B15", "") == "A"

    def test_motif_is_appended(self):
        assert self._opt()._fixed_positions("B12", "B20,B21") == "A,B12,B20,B21"

    def test_motif_is_withheld_even_when_the_interface_is_not(self):
        assert self._opt(fix_interface=False)._fixed_positions("B12", "B20") == "A,B20"

    def test_motif_residue_at_the_interface_is_not_duplicated(self):
        assert self._opt()._fixed_positions("B12,B20", "B20,B21") == "A,B12,B20,B21"

    def test_empty_interface_string_leaves_no_trailing_comma(self):
        assert self._opt()._fixed_positions("", "B20") == "A,B20"
        assert self._opt()._fixed_positions("", "") == "A"

    def test_a_target_chain_that_is_not_A_is_the_one_withheld(self):
        opt = self._opt(target_chains="C")
        assert opt._fixed_positions("D12,D15", "") == "C,D12,D15"
        assert opt._fixed_positions("", "") == "C"

    def test_every_chain_of_a_multi_chain_target_is_withheld(self):
        opt = self._opt(target_chains="A,B")
        assert opt._fixed_positions("C12", "") == "A,B,C12"
        assert opt._fixed_positions("", "") == "A,B"


@needs_colabdesign
class TestDesignChains:
    """The colabdesign `chain` string. The binder must come last."""

    @staticmethod
    def _opt(target_chains="A"):
        from src.design.mpnn_optimizer import MPNNOptimizer
        return MPNNOptimizer(
            types.SimpleNamespace(mpnn_fix_interface=True),
            design_paths=None,
            target_chains=target_chains,
        )

    def test_de_novo_matches_the_previous_behaviour(self):
        assert self._opt()._design_chains("B") == "A,B"

    def test_a_target_that_is_not_chain_A_is_named_first(self):
        assert self._opt(target_chains="C")._design_chains("D") == "C,D"

    def test_a_multi_chain_target_keeps_the_binder_last(self):
        assert self._opt(target_chains="A,B")._design_chains("C") == "A,B,C"

    def test_a_binder_chain_that_is_also_a_target_chain_is_refused(self):
        """colabdesign would load that chain twice and fix every position, so
        ProteinMPNN would hand back the input sequence unchanged."""
        with pytest.raises(ValueError, match="also a target chain"):
            self._opt(target_chains="A")._design_chains("A")
        with pytest.raises(ValueError, match="also a target chain"):
            self._opt(target_chains="A,B")._design_chains("B")


@needs_colabdesign
class TestMotifPositions:
    """_motif_positions converts held binder indices into trajectory-PDB numbering."""

    @staticmethod
    def _call(binding_mode, trajectory):
        from src.design.binder_designer import BinderDesigner
        return BinderDesigner._motif_positions(
            types.SimpleNamespace(binding_mode=binding_mode), trajectory, "B"
        )

    def test_uses_remapped_indices_when_lengths_changed(self):
        trajectory = types.SimpleNamespace(
            _region_mapping={"fixed_positions_new": np.array([15, 16, 17])},
            opt={},
        )
        assert self._call("partial", trajectory) == "B16,B17,B18"

    def test_falls_back_to_fix_pos_without_a_region_mapping(self):
        trajectory = types.SimpleNamespace(
            _region_mapping=None, opt={"fix_pos": np.array([2, 6, 9])}
        )
        assert self._call("partial", trajectory) == "B3,B7,B10"

    def test_de_novo_holds_nothing(self):
        trajectory = types.SimpleNamespace(
            _region_mapping=None, opt={"fix_pos": np.array([2, 6, 9])}
        )
        assert self._call("binder", trajectory) == ""

    def test_no_fixed_positions_yields_empty_string(self):
        trajectory = types.SimpleNamespace(_region_mapping=None, opt={})
        assert self._call("partial", trajectory) == ""

    def test_indices_are_sorted(self):
        trajectory = types.SimpleNamespace(
            _region_mapping=None, opt={"fix_pos": np.array([9, 2, 6])}
        )
        assert self._call("partial", trajectory) == "B3,B7,B10"


@needs_colabdesign
class TestDesignedBinderLength:
    """The length handed downstream must be the one that was built.

    Partial hallucination grows the binder by terminal extensions drawn per trajectory,
    so the length sampled beforehand describes the input chain. Passing it on built the
    validation model for the wrong binder, which then received the designed sequence and
    raised "Incompatible shapes" after the optimisation had already succeeded.
    """

    @staticmethod
    def _call(trajectory, sampled):
        from src.design.binder_designer import BinderDesigner
        return BinderDesigner._designed_binder_length(trajectory, sampled)

    def test_grown_binder_overrides_the_sampled_length(self):
        traj = types.SimpleNamespace(_binder_len=89)
        assert self._call(traj, 26) == 89

    def test_unchanged_length_is_returned_as_is(self):
        traj = types.SimpleNamespace(_binder_len=60)
        assert self._call(traj, 60) == 60

    def test_falls_back_to_sampled_when_the_model_does_not_report_one(self):
        traj = types.SimpleNamespace()
        assert self._call(traj, 60) == 60

    def test_result_is_an_int(self):
        traj = types.SimpleNamespace(_binder_len=71.0)
        got = self._call(traj, 26)
        assert got == 71 and isinstance(got, int)
