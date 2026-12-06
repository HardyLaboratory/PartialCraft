"""A filter must name a column the design table actually has.

``FilterEngine.check_filters`` reads each value with ``mpnn_dict.get(label)``, so a key
matching no column at all never fires: a typo in a filters file, or a column renamed in
the code, would silently accept every design against that threshold.
``validate_filter_labels`` is called once before the design loop and rejects those keys.

A key that names a real column whose value is missing is the other half of the same
problem, and the tests at the end of this file pin it: an unmeasured metric fails its
threshold instead of skipping it.

``src/scoring/filters.py`` is loaded by file path. Its package __init__ imports PyRosetta,
which the hosted test runner does not have.
"""

import importlib.util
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

# Drop the stubs again. They exist only so the path-load above can resolve
# `src.scoring` as a package. Left in sys.modules they shadow the real packages for the
# rest of the session, and a later `from ..scoring import FilterEngine` in
# src/design/binder_designer.py fails with "cannot import name ... (unknown location)".
# That made this file's import order decide whether other suites passed. FilterEngine is
# already bound above, so removing them costs nothing.
for _pkg in _stubbed:
    sys.modules.pop(_pkg, None)

DESIGN_LABELS = ["Average_i_pAE", "1_i_pAE", "Average_pLDDT", "Average_InterfaceAAs"]


def _engine(filters):
    return FilterEngine(SimpleNamespace(filters=filters), "unused.csv")


def test_known_labels_pass():
    _engine({
        "Average_i_pAE": {"threshold": 10.0, "higher": False},
        "Average_pLDDT": {"threshold": None, "higher": True},
    }).validate_filter_labels(DESIGN_LABELS)


def test_interface_aa_filters_pass():
    """These are keyed by amino acid, not by column, so they are not design labels."""
    _engine({
        "Average_InterfaceAAs": {"W": {"threshold": 3, "higher": False}},
        "3_InterfaceAAs": {"W": {"threshold": 3, "higher": False}},
    }).validate_filter_labels(DESIGN_LABELS)


def test_unknown_label_raises_and_names_itself():
    with pytest.raises(ValueError) as excinfo:
        _engine({
            "Average_i_pAE": {"threshold": 10.0, "higher": False},
            "Average_i_pAe": {"threshold": 10.0, "higher": False},
        }).validate_filter_labels(DESIGN_LABELS)
    assert "Average_i_pAe" in str(excinfo.value)
    assert "Average_i_pAE" not in str(excinfo.value).replace("Average_i_pAe", "")


def test_every_shipped_filter_file_validates():
    """Every shipped filter set names only real columns."""
    import json

    dfm_spec = importlib.util.spec_from_file_location(
        "src.utils.dataframe_manager", str(ROOT / "src/utils/dataframe_manager.py"))
    dfm = importlib.util.module_from_spec(dfm_spec)
    dfm.__package__ = "src.utils"
    sys.modules["src.utils.dataframe_manager"] = dfm
    dfm_spec.loader.exec_module(dfm)
    _, design_labels, _ = dfm.DataFrameManager.generate_dataframe_labels()

    files = sorted((ROOT / "settings_filters").glob("*.json"))
    assert files, "no filter files found"
    for path in files:
        _engine(json.loads(path.read_text())).validate_filter_labels(design_labels)


# A threshold with no value behind it: the metric failed to compute for every model, so
# `calculate_averages` returns None (tests/test_silent_failure_guards.py pins that), and
# the per-model entries are None too. Skipping the comparison would deliver a design on a
# check that never ran, which is the one outcome a filter must never produce.
UNMEASURED = [None, float("nan")]


@pytest.mark.parametrize("value", UNMEASURED)
def test_an_unmeasured_metric_fails_its_threshold(value):
    engine = _engine({"Average_i_pAE": {"threshold": 10.0, "higher": False}})
    assert engine.check_filters([value], ["Average_i_pAE"]) == ["Average_i_pAE"]


@pytest.mark.parametrize("value", UNMEASURED)
def test_an_unmeasured_metric_fails_a_higher_is_better_threshold(value):
    """NaN satisfies `<` and `>` alike, so the direction must not decide the outcome."""
    engine = _engine({"Average_pLDDT": {"threshold": 80.0, "higher": True}})
    assert engine.check_filters([value], ["Average_pLDDT"]) == ["Average_pLDDT"]


def test_a_design_with_no_measured_metrics_at_all_is_rejected():
    engine = _engine({
        "Average_i_pAE": {"threshold": 10.0, "higher": False},
        "Average_pLDDT": {"threshold": 80.0, "higher": True},
    })
    result = engine.check_filters([None, None], ["Average_i_pAE", "Average_pLDDT"])
    assert sorted(result) == ["Average_i_pAE", "Average_pLDDT"]


def test_a_threshold_of_none_still_means_no_opinion():
    """A filter file may carry a key with no threshold; that one is genuinely skipped."""
    engine = _engine({"Average_pLDDT": {"threshold": None, "higher": True}})
    assert engine.check_filters([None], ["Average_pLDDT"]) is True


def test_measured_values_are_unaffected():
    engine = _engine({"Average_i_pAE": {"threshold": 10.0, "higher": False}})
    assert engine.check_filters([9.0], ["Average_i_pAE"]) is True
    assert engine.check_filters([11.0], ["Average_i_pAE"]) == ["Average_i_pAE"]
