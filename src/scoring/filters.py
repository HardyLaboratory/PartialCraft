"""Design filtering and ranking system"""

import os
from typing import Any

import pandas as pd

from ..utils.dataframe_manager import DataFrameManager, _exclusive


class FilterEngine:
    """Applies filters to designs and manages acceptance/rejection"""

    def __init__(self, filter_settings, failure_csv: str):
        """
        Initialize filter engine

        Args:
            filter_settings: FilterSettings object
            failure_csv: Path to failure tracking CSV
        """
        self.filter_settings = filter_settings
        self.failure_csv = failure_csv

    def validate_filter_labels(self, design_labels: list[str]) -> None:
        """Reject filter keys that name no column of the design table.

        ``check_filters`` reads each value with ``mpnn_dict.get(label)`` and skips on
        ``None``, which is correct for a column a given design has no value for. It also
        means a key that matches no column at all never fires, so a typo in a filters
        file, or a column renamed in the code, silently accepts every design against that
        threshold. This is called once, before the design loop starts.

        Args:
            design_labels: Column names of the MPNN design table.

        Raises:
            ValueError: if any filter key is neither a design column nor one of the
                ``InterfaceAAs`` filters, which are keyed by amino acid rather than by
                column.
        """
        known = set(design_labels)
        unknown = [
            label for label in self.filter_settings.filters
            if label not in known and not self._is_interface_aa_filter(label)
        ]
        if unknown:
            raise ValueError(
                f"{len(unknown)} filter(s) name no column of the design table and would "
                f"never be applied: {', '.join(sorted(unknown))}"
            )

    def check_filters(
        self,
        mpnn_data: list[Any],
        design_labels: list[str]
    ) -> bool | list[str]:
        """
        Check design data against filter thresholds

        Args:
            mpnn_data: List of design data values
            design_labels: List of corresponding labels

        Returns:
            True if all filters pass, list of failed filter names otherwise
        """
        # Create dictionary mapping labels to values
        mpnn_dict = dict(zip(design_labels, mpnn_data, strict=False))

        unmet_conditions = []

        # Check each filter
        for label, conditions in self.filter_settings.filters.items():
            # Special handling for InterfaceAAs filters
            if self._is_interface_aa_filter(label):
                unmet = self._check_interface_aa_filter(label, conditions, mpnn_dict)
                unmet_conditions.extend(unmet)
            else:
                # Standard numeric filter
                value = mpnn_dict.get(label)
                if value is None or conditions.get("threshold") is None:
                    continue

                threshold = conditions["threshold"]
                is_higher = conditions.get("higher", True)

                if is_higher:
                    if value < threshold:
                        unmet_conditions.append(label)
                else:
                    if value > threshold:
                        unmet_conditions.append(label)

        # Return True if all passed, otherwise list of failures
        return True if len(unmet_conditions) == 0 else unmet_conditions

    def _is_interface_aa_filter(self, label: str) -> bool:
        """Check if filter is for InterfaceAAs"""
        aa_filter_labels = [
            'Average_InterfaceAAs',
            '1_InterfaceAAs',
            '2_InterfaceAAs',
            '3_InterfaceAAs',
            '4_InterfaceAAs',
            '5_InterfaceAAs'
        ]
        return label in aa_filter_labels

    def _check_interface_aa_filter(
        self,
        label: str,
        conditions: dict[str, Any],
        mpnn_dict: dict[str, Any]
    ) -> list[str]:
        """Check InterfaceAAs filter conditions"""
        unmet = []

        for aa, aa_conditions in conditions.items():
            if mpnn_dict.get(label) is None:
                continue

            value = mpnn_dict.get(label).get(aa)
            if value is None or aa_conditions.get("threshold") is None:
                continue

            threshold = aa_conditions["threshold"]
            is_higher = aa_conditions.get("higher", True)

            if is_higher:
                if value < threshold:
                    unmet.append(f"{label}_{aa}")
            else:
                if value > threshold:
                    unmet.append(f"{label}_{aa}")

        return unmet

    def update_failure_statistics(
        self,
        filter_conditions: bool | list[str]
    ) -> None:
        """
        Update failure statistics CSV

        Args:
            filter_conditions: Result from check_filters
        """
        if filter_conditions is True:
            return  # All passed, nothing to update

        # Resolve each failing column to its base name and count it at most once,
        # then hand the whole increment to DataFrameManager.update_failures, which
        # holds the batch-wide lock and replaces the file atomically.
        #
        # This method used to do its own pd.read_csv / to_csv here. That is the
        # same read-modify-write 98c6358 put behind a lock in DataFrameManager,
        # and it is the copy the design loop actually calls -- on every design
        # that fails a filter, which is most of them. Unlocked it loses
        # increments, and because to_csv truncates before it writes, a
        # concurrent reader raises pandas.errors.EmptyDataError. A lock only one
        # of two writers takes protects nothing.
        special_prefixes = ('Average_', '1_', '2_', '3_', '4_', '5_')
        increments: dict[str, int] = {}

        for column in filter_conditions:
            base_column = column

            # Strip model-specific prefix to get base column name
            for prefix in special_prefixes:
                if column.startswith(prefix):
                    base_column = column.split('_', 1)[1]
                    break

            # Only count each base column once per design
            increments.setdefault(base_column, 1)

        if increments:
            DataFrameManager.update_failures(self.failure_csv, increments)

    def rank_designs(
        self,
        mpnn_csv: str,
        accepted_binders: list[str],
        design_paths,
        final_labels: list[str],
        final_csv: str,
        design_labels: list[str],
        target_settings
    ) -> None:
        """
        Rank accepted designs by i_pTM

        Args:
            mpnn_csv: Path to MPNN designs CSV
            accepted_binders: List of accepted binder filenames
            design_paths: DesignPaths object
            final_labels: Labels for final CSV
            final_csv: Path to final ranked CSV
            design_labels: Labels for design data
            target_settings: TargetSettings object
        """
        import shutil

        # Clear ranked folder
        ranked_dir = design_paths["Accepted/Ranked"]
        for f in sorted(os.listdir(ranked_dir)):
            os.remove(os.path.join(ranked_dir, f))

        # Load and sort designs. mergesort because pandas' default quicksort is
        # unstable and Average_i_pTM is rounded to 2 dp, so ties are common and their
        # rank order would otherwise vary between runs over identical data.
        design_df = pd.read_csv(mpnn_csv)
        design_df = design_df.sort_values(
            'Average_i_pTM', ascending=False, kind='mergesort')

        # Create final dataframe
        final_df = pd.DataFrame(columns=final_labels)

        # Rank designs
        rank = 1
        for _, row in design_df.iterrows():
            for binder in accepted_binders:
                binder_name, model = binder.rsplit('_model', 1)
                if binder_name == row['Design']:
                    # Add to final dataframe
                    row_data = {
                        'Rank': rank,
                        **{label: row[label] for label in design_labels}
                    }
                    final_df = pd.concat([final_df, pd.DataFrame([row_data])], ignore_index=True)

                    # Copy and rename file
                    old_path = os.path.join(design_paths["Accepted"], binder)
                    new_path = os.path.join(
                        ranked_dir,
                        f"{rank}_{binder_name}_model{model.rsplit('.', 1)[0]}.pdb"
                    )
                    shutil.copyfile(old_path, new_path)

                    rank += 1
                    break

        # Save final CSV
        final_df.to_csv(final_csv, index=False)

    def get_acceptance_statistics(self) -> dict[str, int]:
        """
        Get failure statistics from CSV

        Returns:
            Dictionary of failure counts per filter
        """
        if not os.path.exists(self.failure_csv):
            return {}

        # Read under the same lock the writers take. _finalize_pipeline reaches
        # this outside every try, so an EmptyDataError from landing in a writer's
        # truncation window would exit a finished run with status 1.
        with _exclusive(self.failure_csv):
            failure_df = pd.read_csv(self.failure_csv)
        return failure_df.iloc[0].to_dict()

    def print_filter_summary(self) -> None:
        """Print summary of filter statistics"""
        stats = self.get_acceptance_statistics()

        print("\n" + "="*50)
        print("Filter Failure Summary")
        print("="*50)

        if not stats:
            print("No failure data available")
            return

        # Sort by failure count
        sorted_stats = sorted(stats.items(), key=lambda x: x[1], reverse=True)

        for filter_name, count in sorted_stats[:10]:  # Top 10
            if count > 0:
                print(f"{filter_name:40s}: {count:5d}")

        print("="*50 + "\n")
