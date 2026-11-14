"""Unit tests for original functions module

These tests validate the behavior of the original functions/ module
to ensure the refactored code maintains compatibility.
"""

from pathlib import Path

import pandas as pd
import pytest

# `functions/__init__.py` imports PyRosetta. PyRosetta is licensed and not on PyPI, so
# this suite runs in the container and skips on a plain interpreter.
pytest.importorskip("pyrosetta")

# Import original functions
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from functions.generic_utils import (
    calculate_averages,
    check_filters,
    create_dataframe,
    generate_dataframe_labels,
    insert_data,
)


class TestGenericUtils:
    """Tests for functions/generic_utils.py"""

    def test_generate_dataframe_labels(self):
        """Test that dataframe labels are generated correctly"""
        trajectory_labels, design_labels, final_labels = generate_dataframe_labels()

        # Check trajectory labels
        assert 'Design' in trajectory_labels
        assert 'pLDDT' in trajectory_labels
        assert 'Sequence' in trajectory_labels

        # Check design labels
        assert 'Design' in design_labels
        assert 'Average_pLDDT' in design_labels
        assert '1_pLDDT' in design_labels
        assert '5_pLDDT' in design_labels

        # Check final labels
        assert 'Rank' in final_labels
        assert final_labels[0] == 'Rank'

    def test_create_dataframe(self, tmp_path):
        """Test CSV creation"""
        csv_file = tmp_path / "test.csv"
        columns = ['col1', 'col2', 'col3']

        create_dataframe(str(csv_file), columns)

        assert csv_file.exists()
        df = pd.read_csv(csv_file)
        assert list(df.columns) == columns
        assert len(df) == 0

    def test_create_dataframe_exists(self, tmp_path):
        """Test that existing CSV is not overwritten"""
        csv_file = tmp_path / "test.csv"
        columns = ['col1', 'col2']

        # Create initial file
        df = pd.DataFrame({'col1': [1, 2], 'col2': [3, 4]})
        df.to_csv(csv_file, index=False)

        # Try to create again
        create_dataframe(str(csv_file), columns)

        # Should not be overwritten
        df = pd.read_csv(csv_file)
        assert len(df) == 2

    def test_insert_data(self, tmp_path):
        """Test data insertion"""
        csv_file = tmp_path / "test.csv"
        columns = ['col1', 'col2', 'col3']

        create_dataframe(str(csv_file), columns)
        insert_data(str(csv_file), [1, 2, 3])
        insert_data(str(csv_file), [4, 5, 6])

        df = pd.read_csv(csv_file)
        assert len(df) == 2
        assert df.iloc[0]['col1'] == 1
        assert df.iloc[1]['col1'] == 4

    def test_calculate_averages_basic(self):
        """Test average calculation without AA handling"""
        statistics = {
            1: {'pLDDT': 0.8, 'pTM': 0.7, 'i_pTM': 0.6},
            2: {'pLDDT': 0.9, 'pTM': 0.8, 'i_pTM': 0.7},
            3: {'pLDDT': 0.85, 'pTM': 0.75, 'i_pTM': 0.65}
        }

        averages = calculate_averages(statistics, handle_aa=False)

        assert averages['pLDDT'] == pytest.approx(0.85, rel=0.01)
        assert averages['pTM'] == pytest.approx(0.75, rel=0.01)
        assert averages['i_pTM'] == pytest.approx(0.65, rel=0.01)

    def test_calculate_averages_with_none(self):
        """Test average calculation with None values"""
        statistics = {
            1: {'pLDDT': 0.8, 'pTM': None},
            2: {'pLDDT': 0.9, 'pTM': 0.8}
        }

        averages = calculate_averages(statistics, handle_aa=False)

        # None should be treated as 0
        assert averages['pLDDT'] == pytest.approx(0.85, rel=0.01)
        assert averages['pTM'] == pytest.approx(0.4, rel=0.01)

    def test_calculate_averages_with_interface_aa(self):
        """Test average calculation with amino acid handling"""
        statistics = {
            1: {
                'pLDDT': 0.8,
                'InterfaceAAs': {'A': 2, 'C': 1, 'D': 3}
            },
            2: {
                'pLDDT': 0.9,
                'InterfaceAAs': {'A': 3, 'C': 2, 'D': 2}
            }
        }

        averages = calculate_averages(statistics, handle_aa=True)

        assert averages['pLDDT'] == pytest.approx(0.85, rel=0.01)
        assert 'InterfaceAAs' in averages
        assert averages['InterfaceAAs']['A'] == pytest.approx(2.5, rel=0.01)
        assert averages['InterfaceAAs']['C'] == pytest.approx(1.5, rel=0.01)

    def test_check_filters_all_pass(self):
        """Test filter checking when all filters pass"""
        mpnn_data = ['design1', 'protocol', 50, 123, 0.0, '', 'ACDEF', '', 0.85, 95.0]
        design_labels = ['Design', 'Protocol', 'Length', 'Seed', 'Helicity',
                        'Target_Hotspot', 'Sequence', 'InterfaceResidues',
                        'MPNN_score', 'MPNN_seq_recovery']

        filters = {
            'MPNN_score': {'threshold': 0.5, 'higher': True},
            'MPNN_seq_recovery': {'threshold': 90.0, 'higher': True}
        }

        result = check_filters(mpnn_data, design_labels, filters)

        assert result

    def test_check_filters_some_fail(self):
        """Test filter checking when some filters fail"""
        mpnn_data = ['design1', 'protocol', 50, 123, 0.0, '', 'ACDEF', '', 0.3, 85.0]
        design_labels = ['Design', 'Protocol', 'Length', 'Seed', 'Helicity',
                        'Target_Hotspot', 'Sequence', 'InterfaceResidues',
                        'MPNN_score', 'MPNN_seq_recovery']

        filters = {
            'MPNN_score': {'threshold': 0.5, 'higher': True},
            'MPNN_seq_recovery': {'threshold': 90.0, 'higher': True}
        }

        result = check_filters(mpnn_data, design_labels, filters)

        assert isinstance(result, list)
        assert 'MPNN_score' in result
        assert 'MPNN_seq_recovery' in result

    def test_check_filters_with_none_threshold(self):
        """Test filter checking with None threshold (should be skipped)"""
        mpnn_data = ['design1', 'protocol', 50, 123, 0.0, '', 'ACDEF', '', 0.3, 85.0]
        design_labels = ['Design', 'Protocol', 'Length', 'Seed', 'Helicity',
                        'Target_Hotspot', 'Sequence', 'InterfaceResidues',
                        'MPNN_score', 'MPNN_seq_recovery']

        filters = {
            'MPNN_score': {'threshold': None, 'higher': True},
            'MPNN_seq_recovery': {'threshold': 90.0, 'higher': True}
        }

        result = check_filters(mpnn_data, design_labels, filters)

        # Only MPNN_seq_recovery should fail
        assert isinstance(result, list)
        assert 'MPNN_score' not in result
        assert 'MPNN_seq_recovery' in result

    def test_check_filters_lower_threshold(self):
        """Test filter checking with lower threshold"""
        mpnn_data = ['design1', 'protocol', 50, 123, 0.0, '', 'ACDEF', '', 0.85, 5.0]
        design_labels = ['Design', 'Protocol', 'Length', 'Seed', 'Helicity',
                        'Target_Hotspot', 'Sequence', 'InterfaceResidues',
                        'MPNN_score', 'MPNN_seq_recovery']

        filters = {
            'MPNN_seq_recovery': {'threshold': 10.0, 'higher': False}  # Should be less than 10
        }

        result = check_filters(mpnn_data, design_labels, filters)

        assert result


class TestBioPythonUtils:
    """Tests for functions/biopython_utils.py"""

    @pytest.mark.skip(reason="Requires test PDB files")
    def test_calculate_clash_score(self):
        """Test clash score calculation"""
        # TODO: Create minimal test PDB
        pass

    @pytest.mark.skip(reason="Requires test PDB files")
    def test_hotspot_residues(self):
        """Test hotspot residue identification"""
        # TODO: Create minimal test PDB
        pass


class TestColabDesignUtils:
    """Tests for functions/colabdesign_utils.py"""

    @pytest.mark.skip(reason="Requires GPU and ColabDesign")
    def test_binder_hallucination(self):
        """Test binder hallucination"""
        # TODO: Mock ColabDesign
        pass


class TestPyRosettaUtils:
    """Tests for functions/pyrosetta_utils.py"""

    @pytest.mark.skip(reason="Requires PyRosetta")
    def test_score_interface(self):
        """Test interface scoring"""
        # TODO: Mock PyRosetta
        pass


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
