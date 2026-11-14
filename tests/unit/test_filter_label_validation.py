"""A filter must name a column the design table actually has.

``FilterEngine.check_filters`` reads each value with ``mpnn_dict.get(label)`` and skips on
``None``. That is right for a column a given design has no value for, and it also means a
key matching no column at all never fires: a typo in a filters file, or a column renamed
in the code, silently accepts every design against that threshold.
``validate_filter_labels`` is called once before the design loop and rejects those keys.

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

for _pkg in ("src", "src.utils", "src.scoring"):
    if _pkg not in sys.modules:
        _m = types.ModuleType(_pkg)
        _m.__path__ = [str(ROOT / _pkg.replace(".", "/"))]
        sys.modules[_pkg] = _m

_spec = importlib.util.spec_from_file_location(
    "src.scoring.filters", str(ROOT / "src/scoring/filters.py"))
_mod = importlib.util.module_from_spec(_spec)
_mod.__package__ = "src.scoring"
sys.modules["src.scoring.filters"] = _mod
_spec.loader.exec_module(_mod)
FilterEngine = _mod.FilterEngine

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
    """The five shipped filter sets name only real columns."""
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
