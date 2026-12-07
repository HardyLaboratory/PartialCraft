"""Design filtering and ranking system"""

import os
from typing import Any

import pandas as pd

from ..utils.dataframe_manager import DataFrameManager, _exclusive


class FilterEngine:
    """Applies filters to designs and manages acceptance/rejection"""

    #: The only keys a filter entry may carry. Both reads below are forgiving by
    #: necessity -- a null threshold is how a shipped set switches a filter off, and
    #: ``higher`` defaults to True -- so a misspelt key is indistinguishable from an
    #: absent one at read time. ``treshold`` skips the filter entirely; ``hihger``
    #: leaves a lower-is-better gate reading higher-is-better. Neither shows up in the
    #: output tables, so the spelling has to be checked before the run starts.
    _FILTER_KEYS = frozenset({"threshold", "higher"})

    #: A model-specific filter key is its column behind one of these.
    _MODEL_PREFIXES = ('Average_', '1_', '2_', '3_', '4_', '5_')

    #: Columns the PyRosetta-free scorer does not compute. It substitutes fixed values --
    #: see the block at ``functions/pr_alternative_utils.py:577``, whose own comment says
    #: they are "chosen to pass active filters" -- and writes them to the design table
    #: looking measured. A threshold on one of these decides nothing.
    _FREE_PLACEHOLDER_COLUMNS = frozenset({
        "Binder_Energy_Score",
        "dG",
        "dG/dSASA",
        "n_InterfaceHbonds",
        "n_InterfaceUnsatHbonds",
        "InterfaceHbondsPercentage",
        "InterfaceUnsatHbondsPercentage",
    })

    #: Computed by both engines, but from different quantities. PyRosetta counts greasy
    #: surface residues over surface residues; the free path sums greasy *area* over the
    #: binder's whole surface area, buried residues included. The shipped thresholds were
    #: calibrated on the first, so the same structure lands either side of 0.35.
    _FREE_DIVERGENT_COLUMNS = frozenset({"Surface_Hydrophobicity"})

    def __init__(self, filter_settings, failure_csv: str,
                 n_prediction_models: int | None = None):
        """
        Initialize filter engine

        Args:
            filter_settings: FilterSettings object
            failure_csv: Path to failure tracking CSV
            n_prediction_models: How many AlphaFold2 models the run validates with.
                Filters naming a higher model index are inapplicable rather than
                unmet, because that model never ran. None checks every filter.
        """
        self.filter_settings = filter_settings
        self.failure_csv = failure_csv
        self.n_prediction_models = n_prediction_models

    def validate_filter_labels(
        self,
        design_labels: list[str],
        use_pyrosetta: bool = True
    ) -> None:
        """Reject filter keys that name no column of the design table.

        ``check_filters`` reads each value with ``mpnn_dict.get(label)``, so a key that
        matches no column at all never fires: a typo in a filters file, or a column
        renamed in the code, would silently accept every design against that threshold.
        This is called once, before the design loop starts. (A key that names a real
        column whose value is missing is a different case, and ``check_filters`` fails
        it rather than skipping it.)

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

        self._validate_filter_keys()

        if not use_pyrosetta:
            self._validate_filters_the_free_scorer_can_answer()

    @classmethod
    def _base_column(cls, label: str) -> str:
        """``label`` without its per-model prefix."""
        for prefix in cls._MODEL_PREFIXES:
            if label.startswith(prefix):
                return label.split('_', 1)[1]
        return label

    def _validate_filters_the_free_scorer_can_answer(self) -> None:
        """Reject a threshold the PyRosetta-free scorer cannot honestly answer.

        Called only when ``use_pyrosetta`` is false. Raises rather than warns: a warning
        on a campaign that runs for days is read by nobody, and the failure it describes
        is silent in every output file.

        Raises:
            ValueError: naming each gated column and why the free path cannot answer it.
        """
        reasons: dict[str, str] = {}

        for label, conditions in self.filter_settings.filters.items():
            if self._is_interface_aa_filter(label) or not isinstance(conditions, dict):
                continue
            if conditions.get("threshold") is None:
                continue

            column = self._base_column(label)
            if column in self._FREE_PLACEHOLDER_COLUMNS:
                reasons[column] = ("not measured without PyRosetta; a fixed value chosen "
                                   "to pass it is recorded instead")
            elif column in self._FREE_DIVERGENT_COLUMNS:
                reasons[column] = ("measured from a different quantity than this "
                                   "threshold was calibrated on")

        if reasons:
            listed = '; '.join(f"{col} ({why})" for col, why in sorted(reasons.items()))
            raise ValueError(
                f"{len(reasons)} filter column(s) cannot be applied without PyRosetta: "
                f"{listed}. Set those thresholds to null, or choose a filter set fitted "
                f"for the free scorer, or drop --no-pyrosetta."
            )

    def _validate_filter_keys(self) -> None:
        """Reject a filter entry whose inner keys are not ``threshold`` and ``higher``.

        Raises:
            ValueError: naming every offending entry and the keys it carries.
        """
        bad: list[str] = []

        for label, conditions in self.filter_settings.filters.items():
            # An InterfaceAAs filter is keyed by amino acid, and each of those holds a
            # threshold entry of its own; every other filter is one entry.
            if self._is_interface_aa_filter(label):
                entries = [(f"{label}.{aa}", entry) for aa, entry in conditions.items()]
            else:
                entries = [(label, conditions)]

            for where, entry in entries:
                if not isinstance(entry, dict):
                    bad.append(f"{where} is {type(entry).__name__}, not an object")
                    continue
                misspelt = set(entry) - self._FILTER_KEYS
                if misspelt:
                    bad.append(f"{where} has unknown key(s): {', '.join(sorted(misspelt))}")
                # A string "false" is truthy, so a quoted bool inverts the comparison
                # just as a misspelt key does.
                if "higher" in entry and not isinstance(entry["higher"], bool):
                    bad.append(
                        f"{where} has higher={entry['higher']!r}, which is not true or false"
                    )

        if bad:
            raise ValueError(
                f"{len(bad)} filter entry/entries would not be applied as written. A "
                f"filter takes only 'threshold' and 'higher': "
                f"{'; '.join(sorted(bad))}"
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
            if self._model_was_never_predicted(label):
                continue
            # Special handling for InterfaceAAs filters
            if self._is_interface_aa_filter(label):
                unmet = self._check_interface_aa_filter(label, conditions, mpnn_dict)
                unmet_conditions.extend(unmet)
            else:
                # Standard numeric filter
                value = mpnn_dict.get(label)
                if conditions.get("threshold") is None:
                    continue

                threshold = conditions["threshold"]
                is_higher = conditions.get("higher", True)

                # A threshold exists but the metric does not: it failed to compute for
                # every model. That is not "no opinion" -- the design has not been shown
                # to meet the condition, so it must not pass by default. NaN has to be
                # caught here too, because both `nan < t` and `nan > t` are False, so a
                # NaN would otherwise satisfy a threshold in either direction.
                if value is None or value != value:
                    unmet_conditions.append(label)
                elif is_higher:
                    if value < threshold:
                        unmet_conditions.append(label)
                elif value > threshold:
                    unmet_conditions.append(label)

        # Return True if all passed, otherwise list of failures
        return True if len(unmet_conditions) == 0 else unmet_conditions

    def _model_was_never_predicted(self, label: str) -> bool:
        """Is this a per-model filter for a model the run does not validate with?

        ``generate_dataframe_labels`` emits ``1_`` to ``5_`` for every metric whatever
        the run predicts with, and the row carries None at the positions no model
        filled. The check below reads a missing value as unmet, which is right for a
        metric that was attempted and failed and wrong for one that was never
        attempted: ``use_multimer_design`` validates with two models, so the shipped
        filter sets' thresholds on ``3_Binder_pLDDT`` and its neighbours rejected every
        design ever scored, and nothing could be accepted at all.

        A model inside the run's range whose metric is still missing keeps failing.
        """
        if self.n_prediction_models is None:
            return False
        head = label.split("_", 1)[0]
        return head.isdigit() and int(head) > self.n_prediction_models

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
        increments: dict[str, int] = {}

        for column in filter_conditions:
            # Only count each base column once per design
            increments.setdefault(self._base_column(column), 1)

        if increments:
            DataFrameManager.update_failures(self.failure_csv, increments)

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
