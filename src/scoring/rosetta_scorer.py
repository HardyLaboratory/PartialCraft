"""PyRosetta-based scoring and structure analysis"""

import contextlib
import os

import pyrosetta as pr
from pyrosetta.rosetta.core.kinematics import MoveMap
from pyrosetta.rosetta.core.select.residue_selector import ChainSelector
from pyrosetta.rosetta.protocols.simple_moves import AlignChainMover

try:
    from pyrosetta.rosetta.core.pose import DockingPartners
except ImportError:
    # PyRosetta < 2026.x has no DockingPartners type; InterfaceAnalyzerMover
    # still takes the plain interface string there. Keep both paths working so
    # the module imports on either release -- a hard import breaks *every*
    # `import src.*` on the older PyRosetta shipped in the current containers.
    DockingPartners = None

from pyrosetta.rosetta.core.io import pose_from_pose
from pyrosetta.rosetta.core.select import get_residues_from_subset
from pyrosetta.rosetta.core.simple_metrics.metrics import RMSDMetric
from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover
from pyrosetta.rosetta.protocols.relax import FastRelax
from pyrosetta.rosetta.protocols.rosetta_scripts import XmlObjects

from ..analysis.structure_analyzer import StructureAnalyzer
from ..utils.file_manager import FileManager


class RosettaScorer:
    """Handles PyRosetta-based scoring and structure operations"""

    def __init__(self, advanced_settings=None):
        """
        Initialize Rosetta scorer

        Args:
            advanced_settings: Optional AdvancedSettings object
        """
        self.settings = advanced_settings

    def score_interface(
        self,
        pdb_file: str,
        binder_chain: str = "B",
        target_chain: str = "A"
    ) -> tuple[dict[str, float], dict[str, int], str]:
        """
        Score protein-protein interface using Rosetta

        Args:
            pdb_file: Path to PDB file
            binder_chain: Chain ID of binder
            target_chain: Chain ID of target

        Returns:
            Tuple of (interface_scores, interface_AA_counts, interface_residues_string)
        """
        pose = pr.pose_from_pdb(pdb_file)

        # Setup interface analyzer. PyRosetta 2026.x retyped set_interface(str) -> set_interface(
        # DockingPartners), and also removed the plain-string constructor overload for
        # InterfaceAnalyzerMover. Build a DockingPartners from the interface string via the
        # provided static parser and pass that to the constructor instead.
        interface_string = f"{target_chain}_{binder_chain}"
        if DockingPartners is not None:
            iam = InterfaceAnalyzerMover(
                DockingPartners.docking_partners_from_string(interface_string)
            )
        else:
            iam = InterfaceAnalyzerMover(interface_string)
        scorefxn = pr.get_fa_scorefxn()
        iam.set_scorefunction(scorefxn)
        iam.set_compute_packstat(True)
        iam.set_compute_interface_energy(True)
        iam.set_calc_dSASA(True)
        iam.set_calc_hbond_sasaE(True)
        iam.set_compute_interface_sc(True)
        iam.set_pack_separated(True)
        iam.apply(pose)

        # Initialize amino acid counts
        interface_AA = dict.fromkeys('ACDEFGHIKLMNPQRSTVWY', 0)

        # Get interface residues using StructureAnalyzer
        interface_residues_set = StructureAnalyzer.get_hotspot_residues(
            pdb_file,
            target_chain=target_chain,
            binder_chain=binder_chain
        )
        interface_residues_pdb_ids = []

        for pdb_res_num, aa_type in interface_residues_set.items():
            interface_AA[aa_type] += 1
            interface_residues_pdb_ids.append(f"{binder_chain}{pdb_res_num}")

        interface_nres = len(interface_residues_pdb_ids)
        interface_residues_pdb_ids_str = ','.join(interface_residues_pdb_ids)

        # Calculate interface hydrophobicity
        hydrophobic_aa = set('ACFILMPVWY')
        hydrophobic_count = sum(interface_AA[aa] for aa in hydrophobic_aa)
        # None, not 0: no interface residue means the fraction was not measured, and 0
        # is the best possible value for a lower-is-better metric. check_filters fails a
        # threshold whose value is None rather than skipping it.
        interface_hydrophobicity = (
            (hydrophobic_count / interface_nres * 100) if interface_nres != 0 else None
        )

        # Get interface statistics
        interfacescore = iam.get_all_data()
        interface_sc = interfacescore.sc_value
        interface_interface_hbonds = interfacescore.interface_hbonds
        interface_dG = iam.get_interface_dG()
        interface_dSASA = iam.get_interface_delta_sasa()
        interface_packstat = iam.get_interface_packstat()
        interface_dG_SASA_ratio = interfacescore.dG_dSASA_ratio * 100

        # Calculate buried unsaturated H-bonds
        buns_filter = XmlObjects.static_get_filter(
            '<BuriedUnsatHbonds report_all_heavy_atom_unsats="true" scorefxn="scorefxn" '
            'ignore_surface_res="false" use_ddG_style="true" dalphaball_sasa="1" '
            'probe_radius="1.1" burial_cutoff_apo="0.2" confidence="0" />'
        )
        interface_delta_unsat_hbonds = buns_filter.report_sm(pose)

        # Calculate percentages
        if interface_nres != 0:
            interface_hbond_percentage = (interface_interface_hbonds / interface_nres) * 100
            interface_bunsch_percentage = (interface_delta_unsat_hbonds / interface_nres) * 100
        else:
            interface_hbond_percentage = None
            interface_bunsch_percentage = None

        # Calculate binder energy score
        chain_design = ChainSelector(binder_chain)
        tem = pr.rosetta.core.simple_metrics.metrics.TotalEnergyMetric()
        tem.set_scorefunction(scorefxn)
        tem.set_residue_selector(chain_design)
        binder_score = tem.calculate(pose)

        # Calculate binder SASA fraction
        bsasa = pr.rosetta.core.simple_metrics.metrics.SasaMetric()
        bsasa.set_residue_selector(chain_design)
        binder_sasa = bsasa.calculate(pose)

        # None rather than 0, for the reason given at interface_hydrophobicity above.
        interface_binder_fraction = (
            (interface_dSASA / binder_sasa * 100) if binder_sasa > 0 else None
        )

        # Calculate surface hydrophobicity
        binder_pose = {
            pose.pdb_info().chain(pose.conformation().chain_begin(i)): p
            for i, p in zip(range(1, pose.num_chains() + 1), pose.split_by_chain(), strict=False)
        }[binder_chain]

        layer_sel = pr.rosetta.core.select.residue_selector.LayerSelector()
        layer_sel.set_layers(pick_core=False, pick_boundary=False, pick_surface=True)
        surface_res = layer_sel.apply(binder_pose)

        exp_apol_count = 0
        total_count = 0

        for i in range(1, len(surface_res) + 1):
            if surface_res[i]:
                res = binder_pose.residue(i)
                if res.is_apolar() or res.name() in ['PHE', 'TRP', 'TYR']:
                    exp_apol_count += 1
                total_count += 1

        # None rather than 0: when the layer selector classifies no surface residue the
        # ratio is undefined, and 0 is the best achievable score. Two of the filter sets
        # fitted on wet-lab outcomes gate Average_Surface_Hydrophobicity lower-is-better
        # (0.238 in precision_first, 0.292 in polar_interface), so a 0 here would have
        # passed both on a pose that was never measured.
        surface_hydrophobicity = exp_apol_count / total_count if total_count > 0 else None

        # Compile interface scores
        interface_scores = {
            'binder_score': binder_score,
            'surface_hydrophobicity': surface_hydrophobicity,
            'interface_sc': interface_sc,
            'interface_packstat': interface_packstat,
            'interface_dG': interface_dG,
            'interface_dSASA': interface_dSASA,
            'interface_dG_SASA_ratio': interface_dG_SASA_ratio,
            'interface_fraction': interface_binder_fraction,
            'interface_hydrophobicity': interface_hydrophobicity,
            'interface_nres': interface_nres,
            'interface_interface_hbonds': interface_interface_hbonds,
            'interface_hbond_percentage': interface_hbond_percentage,
            'interface_delta_unsat_hbonds': interface_delta_unsat_hbonds,
            'interface_delta_unsat_hbonds_percentage': interface_bunsch_percentage
        }

        # Round to two decimal places
        interface_scores = {
            k: round(v, 2) if isinstance(v, float) else v
            for k, v in interface_scores.items()
        }

        return interface_scores, interface_AA, interface_residues_pdb_ids_str

    @staticmethod
    def _holds_a_structure(path: str) -> bool:
        """Whether ``path`` is a PDB with at least one atom in it.

        Existence is not enough. A job killed at walltime part-way through
        writing this file used to leave it zero bytes, and a plain existence
        check then skipped the relax for good, so the truncated file was scored
        as though it were finished. Reading the first atom costs nothing next to
        a FastRelax.
        """
        try:
            if os.path.getsize(path) == 0:
                return False
            with open(path) as handle:
                return any(line.startswith(('ATOM', 'HETATM')) for line in handle)
        except OSError:
            return False

    def relax_structure(self, pdb_file: str, relaxed_pdb_path: str) -> None:
        """
        Relax structure using PyRosetta FastRelax

        Args:
            pdb_file: Input PDB file
            relaxed_pdb_path: Output relaxed PDB file
        """
        if self._holds_a_structure(relaxed_pdb_path):
            return

        pose = pr.pose_from_pdb(pdb_file)
        start_pose = pose.clone()

        # Setup movemap
        mmf = MoveMap()
        mmf.set_chi(True)  # Enable sidechain movement
        mmf.set_bb(True)   # Enable backbone movement
        mmf.set_jump(False)  # Disable whole chain movement

        # Run FastRelax
        fastrelax = FastRelax()
        scorefxn = pr.get_fa_scorefxn()
        fastrelax.set_scorefxn(scorefxn)
        fastrelax.set_movemap(mmf)
        fastrelax.max_iter(200)
        fastrelax.min_type("lbfgs_armijo_nonmonotone")
        fastrelax.constrain_relax_to_start_coords(True)
        fastrelax.apply(pose)

        # Align relaxed structure to original
        align = AlignChainMover()
        align.source_chain(0)
        align.target_chain(0)
        align.pose(start_pose)
        align.apply(pose)

        # Copy B factors from original pose
        for resid in range(1, pose.total_residue() + 1):
            if pose.residue(resid).is_protein():
                bfactor = start_pose.pdb_info().bfactor(resid, 1)
                for atom_id in range(1, pose.residue(resid).natoms() + 1):
                    pose.pdb_info().bfactor(resid, atom_id, bfactor)

        # Written to a neighbour and renamed over the target, so the file at
        # relaxed_pdb_path is either absent or complete. Dumping straight onto the target
        # left a third state: a walltime kill part-way through the write produced a PDB
        # holding only some of its atoms, which _holds_a_structure accepts -- so the relax
        # was skipped for good on the retry and score_interface then reported confident
        # interface numbers for a truncated complex. clean_pdb renames too, but only after
        # dump_pdb has already overwritten the real path. The pid keeps two jobs sharing a
        # design_path off each other's staging file.
        staging = f"{relaxed_pdb_path}.{os.getpid()}.tmp"
        try:
            pose.dump_pdb(staging)
            FileManager.clean_pdb(staging)
            os.replace(staging, relaxed_pdb_path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.remove(staging)
            raise

    def align_structures(
        self,
        reference_pdb: str,
        align_pdb: str,
        reference_chain_id: str,
        align_chain_id: str
    ) -> None:
        """
        Align two PDB structures

        Args:
            reference_pdb: Reference PDB file
            align_pdb: PDB file to align (will be overwritten)
            reference_chain_id: Chain ID in reference
            align_chain_id: Chain ID to align
        """
        reference_pose = pr.pose_from_pdb(reference_pdb)
        align_pose = pr.pose_from_pdb(align_pdb)

        align = AlignChainMover()
        align.pose(reference_pose)

        # Handle comma-separated chain IDs
        reference_chain_id = reference_chain_id.split(',')[0]
        align_chain_id = align_chain_id.split(',')[0]

        # Get chain numbers
        reference_chain = pr.rosetta.core.pose.get_chain_id_from_chain(
            reference_chain_id, reference_pose
        )
        align_chain = pr.rosetta.core.pose.get_chain_id_from_chain(align_chain_id, align_pose)

        align.source_chain(align_chain)
        align.target_chain(reference_chain)
        align.apply(align_pose)

        # Save aligned structure
        align_pose.dump_pdb(align_pdb)
        FileManager.clean_pdb(align_pdb)

    def calculate_unaligned_rmsd(
        self,
        reference_pdb: str,
        align_pdb: str,
        reference_chain_id: str,
        align_chain_id: str
    ) -> float:
        """
        Calculate RMSD without alignment

        Args:
            reference_pdb: Reference PDB file
            align_pdb: PDB file to compare
            reference_chain_id: Chain ID in reference
            align_chain_id: Chain ID to compare

        Returns:
            RMSD value
        """
        reference_pose = pr.pose_from_pdb(reference_pdb)
        align_pose = pr.pose_from_pdb(align_pdb)

        # Define chain selectors
        reference_chain_selector = ChainSelector(reference_chain_id)
        align_chain_selector = ChainSelector(align_chain_id)

        # Apply selectors
        reference_chain_subset = reference_chain_selector.apply(reference_pose)
        align_chain_subset = align_chain_selector.apply(align_pose)

        # Convert to residue indices
        reference_residue_indices = get_residues_from_subset(reference_chain_subset)
        align_residue_indices = get_residues_from_subset(align_chain_subset)

        # Create subposes
        reference_chain_pose = pr.Pose()
        align_chain_pose = pr.Pose()

        pose_from_pose(reference_chain_pose, reference_pose, reference_residue_indices)
        pose_from_pose(align_chain_pose, align_pose, align_residue_indices)

        # Calculate RMSD
        rmsd_metric = RMSDMetric()
        rmsd_metric.set_comparison_pose(reference_chain_pose)
        rmsd = rmsd_metric.calculate(align_chain_pose)

        return round(rmsd, 2)
