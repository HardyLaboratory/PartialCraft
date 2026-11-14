"""Sequence analysis utilities"""


from Bio.SeqUtils.ProtParam import ProteinAnalysis


class SequenceAnalyzer:
    """Analyzes protein sequences for various properties"""

    @staticmethod
    def validate_design_sequence(
        sequence: str,
        num_clashes: int,
        advanced_settings
    ) -> str:
        """
        Validate and analyze design sequence

        Args:
            sequence: Protein sequence
            num_clashes: Number of clashes after relaxation
            advanced_settings: Settings object

        Returns:
            Notes string with any warnings or issues
        """
        note_array = []

        # Check clashes
        if num_clashes > 0:
            note_array.append('Relaxed structure contains clashes.')

        # Check disallowed amino acids
        if advanced_settings.omit_AAs:
            restricted_AAs = advanced_settings.omit_AAs.split(',')
            for restricted_AA in restricted_AAs:
                if restricted_AA in sequence:
                    note_array.append(f'Contains: {restricted_AA}!')

        # Analyze absorption
        analysis = ProteinAnalysis(sequence)
        extinction_coefficient_reduced = analysis.molar_extinction_coefficient()[0]
        molecular_weight = round(analysis.molecular_weight() / 1000, 2)
        extinction_coefficient_reduced_1 = round(
            extinction_coefficient_reduced / molecular_weight * 0.01, 2
        )

        if extinction_coefficient_reduced_1 <= 2:
            note_array.append(
                f'Absorption value is {extinction_coefficient_reduced_1}, '
                'consider adding tryptophane to design.'
            )

        return ' '.join(note_array)

    @staticmethod
    def check_sequence_composition(sequence: str) -> dict:
        """
        Analyze sequence composition

        Args:
            sequence: Protein sequence

        Returns:
            Dictionary with composition statistics
        """
        analysis = ProteinAnalysis(sequence)

        return {
            'length': len(sequence),
            'molecular_weight': analysis.molecular_weight(),
            'aromaticity': analysis.aromaticity(),
            'instability_index': analysis.instability_index(),
            'isoelectric_point': analysis.isoelectric_point(),
            'secondary_structure_fraction': analysis.secondary_structure_fraction(),
            'amino_acid_percent': analysis.get_amino_acids_percent()
        }
