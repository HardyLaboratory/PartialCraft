"""MPNN-based sequence optimization"""

from colabdesign import clear_mem

from . import mpnn_bias


class MPNNOptimizer:
    """Optimizes binder sequences using ProteinMPNN"""

    def __init__(self, advanced_settings, design_paths):
        """
        Initialize MPNN optimizer

        Args:
            advanced_settings: AdvancedSettings object
            design_paths: DesignPaths object
        """
        self.advanced_settings = advanced_settings
        self.design_paths = design_paths
        self.mpnn_model = None

    def _fixed_positions(self, trajectory_interface_residues: str, motif_positions: str) -> str:
        """Positions withheld from ProteinMPNN redesign, as a colabdesign fix_pos string.

        The target chain is always withheld. The interface is withheld when
        mpnn_fix_interface is set. Motif positions are withheld whenever they exist,
        independently of that setting: they are the input the design was built around,
        not a choice the sequence design gets to make.
        """
        fixed = ['A']
        if self.advanced_settings.mpnn_fix_interface and trajectory_interface_residues:
            fixed.append(trajectory_interface_residues)
            print(f"Fixing interface residues: {trajectory_interface_residues}")
        if motif_positions:
            fixed.append(motif_positions)
            print(f"Fixing motif residues: {motif_positions}")

        # A motif residue sitting at the interface would otherwise be listed twice.
        seen, parts = set(), []
        for token in ','.join(fixed).split(','):
            token = token.strip()
            if token and token not in seen:
                seen.add(token)
                parts.append(token)
        return ','.join(parts)

    def generate_sequences(
        self,
        trajectory_pdb: str,
        binder_chain: str,
        trajectory_interface_residues: str,
        length: int,
        motif_positions: str = "",
        seed: int | None = None
    ) -> dict[str, list]:
        """
        Generate sequences using MPNN

        Args:
            trajectory_pdb: Path to trajectory PDB
            binder_chain: Chain ID of binder
            trajectory_interface_residues: Interface residues to optionally fix
            length: Binder length
            motif_positions: Binder positions held fixed by partial hallucination or
                binder redesign, comma-separated and chain-prefixed (e.g. "B15,B16").
                Always withheld from redesign, independently of mpnn_fix_interface,
                because these positions define the design rather than being chosen
                by it.
            seed: The trajectory's seed. ``mk_mpnn_model`` defaults it to None, which
                draws the sampler's key from Python's unseeded ``random`` and reseeds
                numpy's global generator from OS entropy -- so the sequences were not
                reproducible from any setting, and the reseed also moved every later
                global-RNG draw in the process.

        Returns:
            Dictionary with 'seq', 'score', and 'seqid' lists
        """
        # Clear GPU memory
        clear_mem()

        # Composition steering, off unless a weight is set
        get = mpnn_bias.settings_getter(self.advanced_settings)
        axes = mpnn_bias.axes_from_settings(get)
        motif_arrays = mpnn_bias.build_motif_arrays_from_settings(get)

        # Initialize MPNN model
        self.mpnn_model = mpnn_bias.make_mpnn_model(
            motif_arrays=motif_arrays,
            axes=axes,
            backbone_noise=self.advanced_settings.backbone_noise,
            model_name=self.advanced_settings.model_path,
            weights=self.advanced_settings.mpnn_weights,
            seed=seed
        )

        # Determine which chains to design
        design_chains = 'A,' + binder_chain

        fixed_positions = self._fixed_positions(trajectory_interface_residues, motif_positions)

        # Prepare MPNN inputs
        self.mpnn_model.prep_inputs(
            pdb_filename=trajectory_pdb,
            chain=design_chains,
            fix_pos=fixed_positions,
            rm_aa=self.advanced_settings.omit_AAs
        )

        # ESM-2 naturalness: a per-position profile rather than a residue-space
        # direction, so it needs the sequence the backbone arrives with and is
        # built after prep_inputs. Off unless mpnn_bias_weight_esm is set.
        if float(get("mpnn_bias_weight_esm", 0.0)):
            from .esm_mpnn_bias import esm_axis_from_settings

            axes = [
                *list(axes),
                esm_axis_from_settings(get, mpnn_bias.binder_sequence(self.mpnn_model, length)),
            ]

        # Add the composition bias on top of the omit_AAs and fixed-position biases
        bias_kwargs = {
            'binder_len': length,
            'temperature': get("mpnn_bias_temperature", 0.25),
            'surface_cutoff': get("mpnn_bias_surface_cutoff", 2.0),
            'interface_cutoff': get("mpnn_bias_interface_cutoff", 8.0)
        }
        delta = mpnn_bias.apply_composition_bias(self.mpnn_model, axes, **bias_kwargs)
        bands = mpnn_bias.apply_band_bias(self.mpnn_model, axes, **bias_kwargs)
        if delta is not None or bands is not None or motif_arrays is not None:
            print("MPNN composition bias: " + mpnn_bias.describe(
                axes, mpnn_bias.motif_weights_from_settings(get)))

        # Sample sequences
        return self.mpnn_model.sample(
            temperature=self.advanced_settings.sampling_temp,
            num=1,
            batch=self.advanced_settings.num_seqs
        )


    def filter_sequences(
        self,
        mpnn_trajectories: dict[str, list],
        length: int,
        existing_sequences: set[str]
    ) -> list[dict[str, any]]:
        """
        Filter MPNN sequences by composition and uniqueness

        Args:
            mpnn_trajectories: Raw MPNN output
            length: Binder length
            existing_sequences: Set of sequences to exclude

        Returns:
            List of filtered sequence dictionaries
        """
        # Get restricted amino acids
        restricted_AAs = set()
        if self.advanced_settings.force_reject_AA and self.advanced_settings.omit_AAs:
            restricted_AAs = {
                aa.strip().upper()
                for aa in self.advanced_settings.omit_AAs.split(',')
            }

        # Filter and deduplicate sequences
        all_seqids = [mpnn_trajectories['seqid'][n] for n in range(self.advanced_settings.num_seqs)]
        print(
            f"MPNN seqid to input structure - min: {min(all_seqids):.2f}, "
            f"mean: {sum(all_seqids) / len(all_seqids):.2f}, max: {max(all_seqids):.2f}"
        )

        seqid_threshold = self.advanced_settings.mpnn_seqid_threshold
        if seqid_threshold > 0.0:
            print(f"Filtering MPNN sequences with seqid < {seqid_threshold:.2f}")

        mpnn_sequences = sorted(
            {
                mpnn_trajectories['seq'][n][-length:]: {
                    'seq': mpnn_trajectories['seq'][n][-length:],
                    'score': mpnn_trajectories['score'][n],
                    'seqid': mpnn_trajectories['seqid'][n]
                }
                for n in range(self.advanced_settings.num_seqs)
                if (
                    # Check for restricted amino acids
                    (not restricted_AAs or not any(
                        aa in mpnn_trajectories['seq'][n][-length:].upper()
                        for aa in restricted_AAs
                    ))
                    # Check for uniqueness
                    and mpnn_trajectories['seq'][n][-length:] not in existing_sequences
                    # Check seqid threshold
                    and mpnn_trajectories['seqid'][n] >= seqid_threshold
                )
            }.values(),
            key=lambda x: x['score']
        )

        if seqid_threshold > 0.0:
            print(f"  {len(mpnn_sequences)} sequences passed seqid threshold")

        return mpnn_sequences

    def save_sequence_fasta(
        self,
        design_name: str,
        sequence: str
    ) -> None:
        """
        Save sequence as FASTA file

        Args:
            design_name: Name of design
            sequence: Protein sequence
        """
        from ..utils.file_manager import FileManager

        if self.advanced_settings.save_mpnn_fasta:
            FileManager.save_fasta(
                design_name,
                sequence,
                self.design_paths["MPNN/Sequences"]
            )

    def create_mpnn_design_dict(
        self,
        design_name: str,
        mpnn_sequences: list[dict[str, any]]
    ) -> dict[str, dict[str, any]]:
        """
        Create dictionary of MPNN designs

        Args:
            design_name: Base design name
            mpnn_sequences: List of MPNN sequences

        Returns:
            Dictionary mapping design names to sequence data
        """
        mpnn_dict = {}

        for idx, mpnn_sequence in enumerate(mpnn_sequences, start=1):
            mpnn_design_name = f"{design_name}_mpnn{idx}"
            mpnn_dict[mpnn_design_name] = {
                'seq': mpnn_sequence['seq'],
                'score': round(mpnn_sequence['score'], 2),
                'seqid': round(mpnn_sequence['seqid'], 2)
            }

        return mpnn_dict
