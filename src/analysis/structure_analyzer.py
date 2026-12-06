"""Structure analysis using BioPython"""

from collections import defaultdict
from typing import ClassVar

import numpy as np
from Bio.PDB import DSSP, PDBParser, Selection, Superimposer
from Bio.PDB.Polypeptide import is_aa
from scipy.spatial import cKDTree


class StructureAnalyzer:
    """Analyzes protein structures for various metrics"""

    # Amino acid conversion map
    THREE_TO_ONE: ClassVar[dict] = {
        'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
        'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
        'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
        'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'
    }

    @staticmethod
    def calculate_clash_score(
        pdb_file: str,
        threshold: float = 2.4,
        only_ca: bool = False
    ) -> int:
        """
        Calculate number of atomic clashes in structure

        Args:
            pdb_file: Path to PDB file
            threshold: Distance threshold for clashes (Angstroms)
            only_ca: If True, only check CA atoms

        Returns:
            Number of clashing atom pairs
        """
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure('protein', pdb_file)

        atoms = []
        atom_info = []

        for model in structure:
            for chain in model:
                for residue in chain:
                    for atom in residue:
                        if atom.element == 'H':
                            continue
                        if only_ca and atom.get_name() != 'CA':
                            continue
                        atoms.append(atom.coord)
                        atom_info.append((chain.id, residue.id[1], atom.get_name(), atom.coord))

        tree = cKDTree(atoms)
        pairs = tree.query_pairs(threshold)

        valid_pairs = set()
        for (i, j) in pairs:
            chain_i, res_i, _name_i, _coord_i = atom_info[i]
            chain_j, res_j, _name_j, _coord_j = atom_info[j]

            # Exclude same residue
            if chain_i == chain_j and res_i == res_j:
                continue

            # Exclude sequential residues
            if chain_i == chain_j and abs(res_i - res_j) == 1:
                continue

            # If sidechain, only between different chains
            if not only_ca and chain_i == chain_j:
                continue

            valid_pairs.add((i, j))

        return len(valid_pairs)

    @staticmethod
    def get_hotspot_residues(
        trajectory_pdb: str,
        target_chain: str = "A",
        binder_chain: str = "B",
        atom_distance_cutoff: float = 4.0
    ) -> dict[int, str]:
        """
        Identify interfacing residues at binder interface

        Args:
            trajectory_pdb: Path to PDB file
            binder_chain: Chain ID of binder
            atom_distance_cutoff: Distance cutoff for contacts

        Returns:
            Dictionary mapping residue numbers to amino acid types
        """
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure("complex", trajectory_pdb)

        binder_atoms = Selection.unfold_entities(structure[0][binder_chain], 'A') # A = atoms
        binder_coords = np.array([atom.coord for atom in binder_atoms])

        target_atoms = Selection.unfold_entities(structure[0][target_chain], 'A')
        target_coords = np.array([atom.coord for atom in target_atoms])

        binder_tree = cKDTree(binder_coords)
        target_tree = cKDTree(target_coords)

        interacting_residues = {}
        pairs = binder_tree.query_ball_tree(target_tree, atom_distance_cutoff)

        for binder_idx, close_indices in enumerate(pairs):
            binder_residue = binder_atoms[binder_idx].get_parent()
            binder_resname = binder_residue.get_resname()

            if binder_resname in StructureAnalyzer.THREE_TO_ONE:
                aa_single_letter = StructureAnalyzer.THREE_TO_ONE[binder_resname]
                for _close_idx in close_indices:
                    interacting_residues[binder_residue.id[1]] = aa_single_letter

        return interacting_residues

    @staticmethod
    def get_target_interface_residues(
        pdb_file: str,
        target_chain: str = "A",
        binder_chain: str = "B",
        atom_distance_cutoff: float = 4.0
    ) -> dict[int, str]:
        """
        Identify the target-side residues of the binder interface.

        ``get_hotspot_residues`` returns the binder side of the same interface;
        this returns the target side, so a design can be checked against the
        residues it was told to bind or to avoid.

        Args:
            pdb_file: Path to the complex PDB.
            target_chain: Chain ID of the target.
            binder_chain: Chain ID of the binder.
            atom_distance_cutoff: Heavy-atom contact distance in Angstroms.

        Returns:
            Dictionary mapping target residue number to amino acid type.
        """
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure("complex", pdb_file)

        binder_atoms = Selection.unfold_entities(structure[0][binder_chain], 'A')
        binder_coords = np.array([atom.coord for atom in binder_atoms])

        target_atoms = Selection.unfold_entities(structure[0][target_chain], 'A')
        target_coords = np.array([atom.coord for atom in target_atoms])

        binder_tree = cKDTree(binder_coords)
        target_tree = cKDTree(target_coords)

        interacting_residues = {}
        pairs = target_tree.query_ball_tree(binder_tree, atom_distance_cutoff)

        for target_idx, close_indices in enumerate(pairs):
            if not close_indices:
                continue
            target_residue = target_atoms[target_idx].get_parent()
            resname = target_residue.get_resname()
            if resname in StructureAnalyzer.THREE_TO_ONE:
                interacting_residues[target_residue.id[1]] = \
                    StructureAnalyzer.THREE_TO_ONE[resname]

        return interacting_residues

    @staticmethod
    def chain_residue_numbers(pdb_file: str, chain: str) -> list[int]:
        """
        Residue numbers of one chain, in file order.

        Args:
            pdb_file: Path to the PDB.
            chain: Chain ID.

        Returns:
            List of residue numbers; empty if the chain is absent.
        """
        parser = PDBParser(QUIET=True)
        model = parser.get_structure("complex", pdb_file)[0]
        if chain not in model:
            return []
        return [residue.id[1] for residue in model[chain]
                if residue.id[0] == " "
                and residue.get_resname() in StructureAnalyzer.THREE_TO_ONE]

    @staticmethod
    def parse_residue_spec(spec: str, default_chain: str = "A") -> dict[str, set | None]:
        """
        Expand a hotspot/anti-hotspot residue spec into residue numbers per chain.

        Mirrors ``colabdesign.shared.prep.prep_pos``, which resolves the same spec
        for ``target_hotspot_residues`` and ``anti_hotspot_residues``: a
        comma-separated list of single residues (``"A55"``) and inclusive ranges
        (``"A20-30"``, ``"A20-A30"``), each optionally prefixed by a chain letter.
        Entries with no chain letter belong to ``default_chain``, and a bare chain
        letter (``"B"``) selects that whole chain.

        Args:
            spec: The residue spec.
            default_chain: Chain applied to entries carrying no chain letter.

        Returns:
            Dictionary mapping chain ID to the set of residue numbers, or to
            ``None`` where the whole chain was selected.
        """
        by_chain: dict[str, set | None] = {}
        for entry in (spec or "").split(","):
            entry = entry.strip()
            if not entry:
                continue

            if entry.isalpha():
                by_chain[entry] = None
                continue

            start, _, end = entry.partition("-")
            chain = default_chain
            if start[0].isalpha():
                chain, start = start[0], start[1:]
            if end and end[0].isalpha():
                end = end[1:]

            first, last = int(start), int(end) if end else int(start)
            if by_chain.get(chain, set()) is not None:
                by_chain.setdefault(chain, set()).update(range(first, last + 1))
        return by_chain

    @staticmethod
    def map_residues_by_position(
        residues: set,
        reference_pdb: str,
        target_pdb: str,
        chain: str
    ) -> set:
        """
        Carry residue numbers from one structure to another by chain position.

        The nth residue of ``chain`` in ``reference_pdb`` becomes the nth residue
        of the same chain in ``target_pdb``. Residues with no counterpart, which
        is what a shorter chain in ``target_pdb`` produces, are dropped.

        Args:
            residues: Residue numbers in ``reference_pdb``'s numbering.
            reference_pdb: Structure the numbers refer to.
            target_pdb: Structure to carry them over to.
            chain: Chain the residues belong to.

        Returns:
            The corresponding residue numbers in ``target_pdb``'s numbering.
        """
        reference_ids = StructureAnalyzer.chain_residue_numbers(reference_pdb, chain)
        target_ids = StructureAnalyzer.chain_residue_numbers(target_pdb, chain)
        return {
            target_ids[position]
            for position, number in enumerate(reference_ids)
            if number in residues and position < len(target_ids)
        }

    @staticmethod
    def surface_residues(
        pdb_file: str,
        chain: str,
        neighbour_cutoff: float = 10.0,
        max_neighbours: int = 16
    ) -> list[int]:
        """
        Residue numbers of ``chain`` whose C-beta has few neighbours, i.e. surface.

        Burial is counted as the number of other C-beta atoms within
        ``neighbour_cutoff``; glycine uses C-alpha. A buried residue makes a
        meaningless hotspot, since no binder can reach it.

        Args:
            pdb_file: Path to the PDB.
            chain: Chain ID.
            neighbour_cutoff: Radius in Angstroms for counting neighbours.
            max_neighbours: A residue with more neighbours than this is buried.

        Returns:
            Residue numbers judged to be on the surface, in file order.
        """
        model = PDBParser(QUIET=True).get_structure("c", pdb_file)[0]
        if chain not in model:
            return []
        numbers, coords = [], []
        for residue in model[chain]:
            if residue.id[0] != " ":
                continue
            # Not residue.get(): a Bio.PDB Residue supports `in` and `[]` but has no
            # dict.get, so SIM401's rewrite raises AttributeError here.
            atom = residue["CB"] if "CB" in residue else (
                residue["CA"] if "CA" in residue else None  # noqa: SIM401
            )
            if atom is None:
                continue
            numbers.append(residue.id[1])
            coords.append(atom.coord)
        if not coords:
            return []
        coords = np.array(coords)
        counts = (cKDTree(coords).query_ball_point(coords, neighbour_cutoff))
        return [n for n, c in zip(numbers, counts, strict=False) if len(c) - 1 <= max_neighbours]

    @staticmethod
    def hotspots_avoiding(
        pdb_file: str,
        anti_hotspot_residues: str,
        target_chains: str = "A",
        n: int = 3,
        seed: int = 0,
        patch_radius: float = 12.0,
        min_distance_from_avoided: float = 12.0
    ) -> str:
        """
        Pick a contiguous surface patch to target, away from the anti-hotspots.

        BindCraft steers a binder by naming hotspots, an attractive contact term.
        A repulsive term does not relocate a binder, because contact terms carry a
        cutoff and exert no force toward surface the binder is not already
        touching. Naming somewhere else to bind turns the constraint back into
        ``i_con``.

        The residues must describe ONE site. Drawing them independently from the
        whole surface produces a set spanning tens of Angstroms, which no single
        binder can contact: measured on PD-L1, independent draws of three
        residues spanned a median of 28 A and up to 38 A across a 55 A target,
        against a 60-100 residue binder spanning roughly 25-40 A. So a seed
        residue is drawn first and the rest are its nearest allowed neighbours
        within ``patch_radius``.

        ``min_distance_from_avoided`` keeps the seed clear of the anti-hotspots,
        so the patch is genuinely elsewhere rather than on the rim of the region
        being avoided.

        Args:
            pdb_file: Path to the target PDB.
            anti_hotspot_residues: Residue spec the patch must avoid.
            target_chains: Target chain IDs, comma-separated.
            n: How many residues the patch contains.
            seed: Seed for the draw, so a trajectory is reproducible.
            patch_radius: Neighbours within this distance of the seed residue.
            min_distance_from_avoided: Keep the seed at least this far from any
                anti-hotspot residue.

        Returns:
            A hotspot spec such as "A31,A34,A38", or "" if no patch is available.
        """
        chains = [c.strip() for c in target_chains.split(",") if c.strip()]
        avoid = StructureAnalyzer.parse_residue_spec(
            anti_hotspot_residues, default_chain=chains[0] if chains else "A")
        model = PDBParser(QUIET=True).get_structure("c", pdb_file)[0]

        def anchor(chain, number):
            residue = model[chain][number]
            return (residue["CB"] if "CB" in residue else residue["CA"]).coord

        allowed, avoided_xyz = [], []
        for chain in chains:
            forbidden = avoid.get(chain, set())
            if chain in avoid and forbidden is None:
                continue                       # the whole chain is off limits
            forbidden = forbidden or set()
            for number in StructureAnalyzer.chain_residue_numbers(pdb_file, chain):
                if number in forbidden:
                    avoided_xyz.append(anchor(chain, number))
            for number in StructureAnalyzer.surface_residues(pdb_file, chain):
                if number not in forbidden:
                    allowed.append((chain, number))
        if not allowed:
            return ""

        avoided_xyz = np.array(avoided_xyz) if avoided_xyz else None
        far_enough = []
        for chain, number in allowed:
            if avoided_xyz is None:
                far_enough.append((chain, number))
                continue
            gap = np.linalg.norm(avoided_xyz - anchor(chain, number), axis=1).min()
            if gap >= min_distance_from_avoided:
                far_enough.append((chain, number))
        # Fall back to any allowed residue when nothing is that far away, rather
        # than returning no patch at all.
        seeds = far_enough or allowed

        rng = np.random.default_rng(seed)
        chain, number = seeds[int(rng.integers(len(seeds)))]
        centre = anchor(chain, number)

        neighbours = []
        for c2, n2 in allowed:
            if (c2, n2) == (chain, number):
                continue
            distance = float(np.linalg.norm(anchor(c2, n2) - centre))
            if distance <= patch_radius:
                neighbours.append((distance, c2, n2))
        neighbours.sort()
        patch = [(chain, number)] + [(c2, n2) for _, c2, n2 in neighbours[:max(0, n - 1)]]
        return ",".join(f"{c}{r}" for c, r in patch)

    @staticmethod
    def anti_hotspot_occupancy(
        pdb_file: str,
        anti_hotspot_residues: str,
        target_chains: str = "A",
        binder_chain: str = "B",
        atom_distance_cutoff: float = 4.0,
        reference_pdb: str | None = None
    ) -> tuple[int, float]:
        """
        Measure how much of the interface sits on residues the binder must avoid.

        Computed from heavy-atom distances in a finished structure, so it is
        independent of the AF2 distogram the ``anti_hotspot`` loss term acts on.

        ``reference_pdb`` is the structure the spec's residue numbers refer to,
        normally the design's input PDB. A design does not carry the input's
        numbering: BindCraft writes the target renumbered from 1, so a spec such
        as ``"A54-58"`` written against an input numbered from 17 selects
        different residues in the design. Given a reference, the spec is resolved
        there and carried over by position within the chain, which is the index
        space the loss term's ``prep_pos`` positions live in. Without one, the
        numbers are read directly off ``pdb_file``, which is correct only when the
        two files share a numbering.

        Args:
            pdb_file: Path to the complex PDB.
            anti_hotspot_residues: Residue spec of the residues to avoid.
            target_chains: Target chain IDs, comma-separated. Spec entries with
                no chain letter are assigned to the first of them.
            binder_chain: Chain ID of the binder.
            atom_distance_cutoff: Heavy-atom contact distance in Angstroms.
            reference_pdb: Structure the spec's residue numbers refer to.

        Returns:
            Tuple of (number of anti-hotspot residues in the interface, their
            fraction of all target interface residues; 0.0 with no interface).
        """
        if not (anti_hotspot_residues or "").strip():
            return 0, 0.0

        # The binder is never part of its own denominator. `target_chains` is the input
        # PDB's chain spec, so on a two-chain target it names the same id the design PDB
        # gives the binder: the loop below then scored chain B against chain B, every
        # binder residue sat within the cutoff of itself, and all of them entered
        # `n_interface`. The fraction came out diluted by roughly binder length over
        # interface size, so a design that bound the avoided epitope screened clean.
        chains = [
            c.strip() for c in target_chains.split(",")
            if c.strip() and c.strip() != binder_chain
        ]
        if not chains:
            raise ValueError(
                f"anti_hotspot_residues is set, but target_chains {target_chains!r} names "
                f"no chain other than the binder chain {binder_chain!r}, so there is no "
                f"target interface to measure against"
            )

        wanted = StructureAnalyzer.parse_residue_spec(
            anti_hotspot_residues, default_chain=chains[0]
        )

        n_hit = 0
        n_interface = 0
        for chain in chains:
            interface = set(StructureAnalyzer.get_target_interface_residues(
                pdb_file, target_chain=chain, binder_chain=binder_chain,
                atom_distance_cutoff=atom_distance_cutoff
            ))
            n_interface += len(interface)
            if chain not in wanted:
                continue
            # None means the whole chain was named.
            avoid = wanted[chain]
            if avoid is not None and reference_pdb:
                avoid = StructureAnalyzer.map_residues_by_position(
                    avoid, reference_pdb, pdb_file, chain)
            n_hit += len(interface) if avoid is None else len(interface & avoid)

        fraction = n_hit / n_interface if n_interface else 0.0
        return n_hit, round(fraction, 4)

    @staticmethod
    def calc_ss_percentage(
        pdb_file: str,
        advanced_settings,
        chain_id: str = "B",
        atom_distance_cutoff: float = 4.0,
        target_chain: str = "A"
    ) -> tuple[float, float, float, float, float, float, float, float]:
        """
        Calculate secondary structure percentages

        Args:
            pdb_file: Path to PDB file
            advanced_settings: Settings object with dssp_path
            chain_id: Chain to analyze (binder chain)
            atom_distance_cutoff: Distance cutoff for interface
            target_chain: Target chain ID

        Returns:
            Tuple of (helix%, sheet%, loop%, interface_helix%, interface_sheet%,
                     interface_loop%, i_plddt, ss_plddt)
        """
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure('protein', pdb_file)
        model = structure[0]

        dssp = DSSP(model, pdb_file, dssp=advanced_settings.dssp_path)

        ss_counts = defaultdict(int)
        ss_interface_counts = defaultdict(int)
        plddts_interface = []
        plddts_ss = []

        chain = model[chain_id]
        interacting_residues = set(
            StructureAnalyzer.get_hotspot_residues(
                pdb_file,
                target_chain=target_chain,
                binder_chain=chain_id,
                atom_distance_cutoff=atom_distance_cutoff
            ).keys()
        )

        for residue in chain:
            residue_id = residue.id[1]
            if (chain_id, residue_id) not in dssp:
                continue

            ss = dssp[(chain_id, residue_id)][2]
            ss_type = 'loop'
            if ss in ['H', 'G', 'I']:
                ss_type = 'helix'
            elif ss == 'E':
                ss_type = 'sheet'

            ss_counts[ss_type] += 1

            if ss_type != 'loop':
                avg_plddt_ss = sum(atom.bfactor for atom in residue) / len(residue)
                plddts_ss.append(avg_plddt_ss)

            if residue_id in interacting_residues:
                ss_interface_counts[ss_type] += 1
                avg_plddt_residue = sum(atom.bfactor for atom in residue) / len(residue)
                plddts_interface.append(avg_plddt_residue)

        total_residues = sum(ss_counts.values())
        total_interface_residues = sum(ss_interface_counts.values())

        percentages = StructureAnalyzer._calculate_percentages(
            total_residues, ss_counts['helix'], ss_counts['sheet']
        )
        interface_percentages = StructureAnalyzer._calculate_percentages(
            total_interface_residues, ss_interface_counts['helix'], ss_interface_counts['sheet']
        )

        i_plddt = (
            round(sum(plddts_interface) / len(plddts_interface) / 100, 2) if plddts_interface else 0
        )
        ss_plddt = round(sum(plddts_ss) / len(plddts_ss) / 100, 2) if plddts_ss else 0

        return (*percentages, *interface_percentages, i_plddt, ss_plddt)

    @staticmethod
    def _calculate_percentages(total: int, helix: int, sheet: int) -> tuple[float, float, float]:
        """Calculate helix, sheet, and loop percentages"""
        helix_percentage = round((helix / total) * 100, 2) if total > 0 else 0
        sheet_percentage = round((sheet / total) * 100, 2) if total > 0 else 0
        loop_percentage = round(((total - helix - sheet) / total) * 100, 2) if total > 0 else 0
        return helix_percentage, sheet_percentage, loop_percentage

    @staticmethod
    def target_pdb_rmsd(
        trajectory_pdb: str,
        starting_pdb: str,
        chain_ids_string: str,
        target_chain: str = "A"
    ) -> float:
        """
        Calculate RMSD between trajectory target and starting PDB

        Args:
            trajectory_pdb: Path to trajectory PDB
            starting_pdb: Path to starting PDB
            chain_ids_string: Comma-separated chain IDs

        Returns:
            RMSD value
        """
        parser = PDBParser(QUIET=True)
        structure_trajectory = parser.get_structure('trajectory', trajectory_pdb)
        structure_starting = parser.get_structure('starting', starting_pdb)

        chain_trajectory = structure_trajectory[0][target_chain]

        chain_ids = chain_ids_string.split(',')
        residues_starting = []
        for chain_id in chain_ids:
            chain_id = chain_id.strip()
            chain = structure_starting[0][chain_id]
            for residue in chain:
                if is_aa(residue, standard=True):
                    residues_starting.append(residue)

        residues_trajectory = [
            residue for residue in chain_trajectory
            if is_aa(residue, standard=True)
        ]

        min_length = min(len(residues_starting), len(residues_trajectory))
        residues_starting = residues_starting[:min_length]
        residues_trajectory = residues_trajectory[:min_length]

        # Paired together, not filtered apart. Filtering each list for 'CA' on its own
        # and then truncating to the shorter shifted every pair after the first residue
        # missing a CA -- common in a crystal structure -- and Superimposer then returned
        # a confident RMSD computed over the wrong correspondence.
        pairs = [
            (start['CA'], traj['CA'])
            for start, traj in zip(residues_starting, residues_trajectory, strict=True)
            if 'CA' in start and 'CA' in traj
        ]
        if not pairs:
            return None

        atoms_starting = [start for start, _ in pairs]
        atoms_trajectory = [traj for _, traj in pairs]

        sup = Superimposer()
        sup.set_atoms(atoms_starting, atoms_trajectory)

        return round(sup.rms, 2)
