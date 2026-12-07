"""A filter entry has to mean what it says, and the free scorer has to be able to answer it.

Two silent failures, both of which let a design through a gate that never examined it.

The first is spelling. ``check_filters`` reads a threshold as
``conditions.get("threshold")`` and skips the filter when that is None, and reads the
direction as ``conditions.get("higher", True)``. Both reads are forgiving by necessity --
a null threshold is how a shipped set switches a filter off -- so a misspelt key is
indistinguishable from an absent one at read time. ``treshold`` drops the filter
entirely; ``hihger`` leaves a lower-is-better gate reading higher-is-better, so a design
with the worst possible value passes. Neither shows up in any output table.

The second is the PyRosetta-free scorer. Four of the metrics it reports are not measured
at all but substituted as fixed values, and the block that does it
(``functions/pr_alternative_utils.py``) says in its own comment that they are "chosen to
pass active filters". ``Surface_Hydrophobicity`` is measured, but from a different
quantity than the shipped thresholds were calibrated on. A threshold on any of them
decides nothing, so ``--no-pyrosetta`` now refuses the combination.

``src/scoring/filters.py`` is loaded by file path, as in test_filter_label_validation.py:
its package __init__ would otherwise reach PyRosetta.
"""

import glob
import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]

pytest.importorskip("pandas")

_stubbed = []
for _pkg in ("src", "src.utils", "src.scoring"):
    if _pkg not in sys.modules:
        _m = types.ModuleType(_pkg)
        _m.__path__ = [str(ROOT / _pkg.replace(".", "/"))]
        sys.modules[_pkg] = _m
        _stubbed.append(_pkg)

_spec = importlib.util.spec_from_file_location(
    "src.scoring.filters", str(ROOT / "src/scoring/filters.py"))
_mod = importlib.util.module_from_spec(_spec)
_mod.__package__ = "src.scoring"
sys.modules["src.scoring.filters"] = _mod
_spec.loader.exec_module(_mod)
FilterEngine = _mod.FilterEngine

# Drop the stubs again; see the same block in test_filter_label_validation.py. Left in
# sys.modules they shadow the real packages and break any later suite that imports
# src.design.
for _pkg in _stubbed:
    sys.modules.pop(_pkg, None)

LABELS = [
    "Average_i_pAE",
    "Average_dG",
    "Average_Binder_Energy_Score",
    "Average_Surface_Hydrophobicity",
    "Average_ShapeComplementarity",
    "Average_InterfaceAAs",
]


def _engine(filters):
    return FilterEngine(SimpleNamespace(filters=filters), "unused.csv")


class TestEntryKeys:
    def test_a_correct_entry_passes(self):
        _engine({
            "Average_i_pAE": {"threshold": 10.0, "higher": False},
            "Average_dG": {"threshold": None, "higher": False},
        }).validate_filter_labels(LABELS)

    def test_a_misspelt_threshold_is_refused(self):
        """One transposition, and the filter is skipped for the whole campaign."""
        with pytest.raises(ValueError, match="treshold"):
            _engine({
                "Average_i_pAE": {"treshold": 10.0, "higher": False},
            }).validate_filter_labels(LABELS)

    def test_a_misspelt_higher_is_refused(self):
        """``higher`` defaults to True, so this inverts a lower-is-better gate."""
        with pytest.raises(ValueError, match="hihger"):
            _engine({
                "Average_dG": {"threshold": -10.0, "hihger": False},
            }).validate_filter_labels(LABELS)

    def test_a_quoted_boolean_is_refused(self):
        """A non-empty string is truthy, so "false" reads as higher-is-better."""
        with pytest.raises(ValueError, match="not true or false"):
            _engine({
                "Average_dG": {"threshold": -10.0, "higher": "false"},
            }).validate_filter_labels(LABELS)

    def test_an_interface_aa_entry_is_checked_too(self):
        """These are keyed by amino acid, each holding a threshold entry of its own."""
        with pytest.raises(ValueError, match="treshold"):
            _engine({
                "Average_InterfaceAAs": {"W": {"treshold": 3, "higher": False}},
            }).validate_filter_labels(LABELS)

    def test_a_non_object_entry_is_refused(self):
        with pytest.raises(ValueError, match="not an object"):
            _engine({"Average_i_pAE": 10.0}).validate_filter_labels(LABELS)

    @pytest.mark.parametrize(
        "path",
        sorted(glob.glob(str(ROOT / "settings_filters" / "*.json"))),
        ids=lambda p: os.path.basename(p),
    )
    def test_every_shipped_filter_set_is_well_formed(self, path):
        """The check has to accept the sets that ship, or it is useless."""
        with open(path) as handle:
            filters = json.load(handle)
        labels = sorted(filters)
        _engine(filters).validate_filter_labels(labels)


class TestTheFreeScorerCanAnswer:
    """`use_pyrosetta` false, so the placeholder columns must not be gated."""

    def test_a_placeholder_column_with_a_threshold_is_refused(self):
        with pytest.raises(ValueError, match="dG"):
            _engine({
                "Average_dG": {"threshold": 0, "higher": False},
            }).validate_filter_labels(LABELS, use_pyrosetta=False)

    def test_the_divergent_column_with_a_threshold_is_refused(self):
        with pytest.raises(ValueError, match="Surface_Hydrophobicity"):
            _engine({
                "Average_Surface_Hydrophobicity": {"threshold": 0.35, "higher": False},
            }).validate_filter_labels(LABELS, use_pyrosetta=False)

    def test_a_null_threshold_on_a_placeholder_column_is_fine(self):
        """A null threshold is already switched off, so nothing is decided by fiction."""
        _engine({
            "Average_dG": {"threshold": None, "higher": False},
            "Average_Binder_Energy_Score": {"threshold": None, "higher": False},
            "Average_i_pAE": {"threshold": 10.0, "higher": False},
        }).validate_filter_labels(LABELS, use_pyrosetta=False)

    def test_a_measured_column_is_still_gated_in_free_mode(self):
        """Only the placeholder and divergent columns are refused, not every filter."""
        _engine({
            "Average_i_pAE": {"threshold": 10.0, "higher": False},
            "Average_ShapeComplementarity": {"threshold": 0.6, "higher": True},
        }).validate_filter_labels(LABELS, use_pyrosetta=False)

    def test_pyrosetta_mode_accepts_what_free_mode_refuses(self):
        """These thresholds are honest when PyRosetta measures them."""
        _engine({
            "Average_dG": {"threshold": 0, "higher": False},
            "Average_Surface_Hydrophobicity": {"threshold": 0.35, "higher": False},
        }).validate_filter_labels(LABELS, use_pyrosetta=True)

    def test_the_refusal_names_every_offending_column_at_once(self):
        with pytest.raises(ValueError) as caught:
            _engine({
                "Average_dG": {"threshold": 0, "higher": False},
                "Average_Binder_Energy_Score": {"threshold": 0, "higher": False},
                "1_dG": {"threshold": 0, "higher": False},
            }).validate_filter_labels([*LABELS, "1_dG"], use_pyrosetta=False)
        message = str(caught.value)
        assert "dG" in message and "Binder_Energy_Score" in message
        # Counted per column, not per key: 1_dG and Average_dG are one problem.
        assert message.startswith("2 filter column(s)")


class TestPerModelFiltersAndTheModelsActuallyRun:
    """A threshold on a model the run never validates with cannot be met.

    ``generate_dataframe_labels`` emits ``1_`` to ``5_`` for every metric whatever the
    run predicts with, and the design row carries None wherever no model filled it.
    ``check_filters`` reads a missing value as unmet, which is right for a metric that
    was attempted and came back empty. But ``use_multimer_design`` validates with two
    models and every shipped advanced config sets it, so the shipped thresholds on
    ``3_Binder_pLDDT`` and its two neighbours rejected every design ever scored. Three
    systems produced 405 designs between them and not one could be accepted, whatever
    its quality.
    """

    FILTERS = {
        "1_Binder_pLDDT": {"threshold": 0.8, "higher": True},
        "2_Binder_pLDDT": {"threshold": 0.8, "higher": True},
        "3_Binder_pLDDT": {"threshold": 0.8, "higher": True},
    }
    LABELS = ["1_Binder_pLDDT", "2_Binder_pLDDT", "3_Binder_pLDDT"]
    ROW = [0.9, 0.9, None]          # models 1 and 2 measured and good; 3 never ran

    def _check(self, n, row=None):
        return FilterEngine(
            SimpleNamespace(filters=self.FILTERS), "unused.csv",
            n_prediction_models=n).check_filters(self.ROW if row is None else row,
                                                 self.LABELS)

    def test_a_two_model_run_accepts_it(self):
        assert self._check(2) is True

    def test_a_five_model_run_still_refuses_it(self):
        """There the metric should exist, so its absence is a real failure."""
        assert self._check(5) == ["3_Binder_pLDDT"]

    def test_an_engine_told_nothing_keeps_the_old_behaviour(self):
        assert self._check(None) == ["3_Binder_pLDDT"]

    def test_a_model_inside_the_range_still_has_to_report(self):
        """Only the models beyond the run's range are excused."""
        assert self._check(2, row=[0.9, None, None]) == ["2_Binder_pLDDT"]

    def test_an_averaged_filter_is_never_excused(self):
        got = FilterEngine(
            SimpleNamespace(filters={"Average_Binder_pLDDT": {"threshold": 0.8,
                                                              "higher": True}}),
            "unused.csv", n_prediction_models=2).check_filters(
                [None], ["Average_Binder_pLDDT"])
        assert got == ["Average_Binder_pLDDT"], "Average_ carries no model index"
