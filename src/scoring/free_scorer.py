"""PyRosetta-free scoring and structure analysis.

Substitutable for RosettaScorer. The work is done by
``functions/pr_alternative_utils.py`` (OpenMM + PDBFixer + FreeSASA + sc-rs +
FASPR) and ``functions/biopython_utils.py``, both vendored from FreeBindCraft.

Eight of the fourteen score_interface quantities cannot be computed without
PyRosetta and come back as FreeBindCraft's placeholder constants, so the CSV
schema is preserved but those columns are not measurements. See
containers/free/REPORT.md section 4.
"""

import os


def _functions_module(name: str):
    """Import one module from the top-level ``functions`` package.

    ``src/`` otherwise never depends on ``functions/``; this is the one place
    that does, so that pr_alternative_utils is not duplicated. Called inside
    methods because the module needs openmm and pdbfixer, which the PyRosetta
    image does not carry.
    """
    import sys
    from importlib import import_module
    from pathlib import Path

    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    return import_module(f"functions.{name}")


class FreeScorer:
    """PyRosetta-free interface scoring and structure operations"""

    def __init__(self, advanced_settings=None):
        """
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
        Score protein-protein interface without PyRosetta

        Args:
            pdb_file: Path to PDB file
            binder_chain: Chain ID of binder
            target_chain: Chain ID of target

        Returns:
            Tuple of (interface_scores, interface_AA_counts, interface_residues_string)
        """
        alt = _functions_module("pr_alternative_utils")
        return alt.pr_alternative_score_interface(
            pdb_file, binder_chain=binder_chain, target_chain=target_chain
        )

    @staticmethod
    def _holds_a_structure(path: str) -> bool:
        """Whether ``path`` is a PDB with at least one atom in it.

        Existence is not enough. A job killed at walltime part-way through
        writing this file used to leave it zero bytes, and a plain existence
        check then skipped the relax for good, so the truncated file was scored
        as though it were finished. Reading the first atom costs nothing next to
        a relax.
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
        Relax structure with OpenMM, optionally repacking side chains with FASPR

        Args:
            pdb_file: Input PDB file
            relaxed_pdb_path: Output relaxed PDB file
        """
        if self._holds_a_structure(relaxed_pdb_path):
            return

        alt = _functions_module("pr_alternative_utils")
        # Fresh subprocess per design, to reset the GPU context.
        alt.openmm_relax_subprocess(pdb_file, relaxed_pdb_path, use_gpu_relax=True)

    def align_structures(
        self,
        reference_pdb: str,
        align_pdb: str,
        reference_chain_id: str,
        align_chain_id: str
    ) -> None:
        """
        Align two PDB structures on CA atoms of one chain

        Args:
            reference_pdb: Reference PDB file
            align_pdb: PDB file to align (will be overwritten)
            reference_chain_id: Chain ID in reference
            align_chain_id: Chain ID to align
        """
        bpu = _functions_module("biopython_utils")
        bpu.biopython_align_pdbs(
            reference_pdb, align_pdb, reference_chain_id, align_chain_id
        )

    def calculate_unaligned_rmsd(
        self,
        reference_pdb: str,
        align_pdb: str,
        reference_chain_id: str,
        align_chain_id: str
    ) -> float:
        """
        Calculate CA RMSD without alignment

        Args:
            reference_pdb: Reference PDB file
            align_pdb: PDB file to compare
            reference_chain_id: Chain ID in reference
            align_chain_id: Chain ID to compare

        Returns:
            RMSD value
        """
        bpu = _functions_module("biopython_utils")
        return bpu.biopython_unaligned_rmsd(
            reference_pdb, align_pdb, reference_chain_id, align_chain_id
        )
