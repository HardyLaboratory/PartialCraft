"""Tests that trajectory CSV rows cannot drift out of step with their columns.

The trajectory/design/final CSVs were originally written by zipping a
hand-built list of values against a separately maintained list of column
labels. Adding a column in one place and not the other did not fail -- it
silently shifted every value after the insertion point, so a run would happily
produce a CSV where, say, ``dG`` contained ``dSASA``'s number. That is a
genuinely bad failure mode: nothing errors, the file looks fine, and the
corruption is only visible if you already know what the numbers should be.

``DataFrameManager.insert_row`` matches values to columns **by name** and
raises on any mismatch. These tests pin that behaviour, and pin that the
keyed trajectory row in ``BinderDesigner`` covers exactly the declared
trajectory labels -- no more, no less.
"""

import os
import re

import pytest
from conftest import REPO_ROOT

pytest.importorskip("pandas")


def _load_dataframe_manager():
    """Import ``src/utils/dataframe_manager.py`` without ``src/__init__.py``.

    The package __init__ drags in pyrosetta, which is not available outside the
    container.
    """
    import importlib.util
    import sys
    import types

    pkg = "_bc_utils_under_test"
    if pkg not in sys.modules:
        mod = types.ModuleType(pkg)
        mod.__path__ = [os.path.join(REPO_ROOT, "src", "utils")]
        sys.modules[pkg] = mod
    full = f"{pkg}.dataframe_manager"
    if full in sys.modules:
        return sys.modules[full]
    spec = importlib.util.spec_from_file_location(
        full, os.path.join(REPO_ROOT, "src", "utils", "dataframe_manager.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def dfm():
    return _load_dataframe_manager()


@pytest.fixture
def csv_with_header(tmp_path, dfm):
    path = tmp_path / "trajectory_stats.csv"
    labels = dfm.DataFrameManager.generate_dataframe_labels()[0]
    path.write_text(",".join(labels) + "\n")
    return str(path), labels


# ---------------------------------------------------------------------------
# The keyed writer
# ---------------------------------------------------------------------------


def test_insert_row_writes_values_under_the_right_columns(csv_with_header, dfm):
    import pandas as pd

    path, labels = csv_with_header
    row = {c: f"v_{c}" for c in labels}
    dfm.DataFrameManager.insert_row(path, row)

    df = pd.read_csv(path)
    assert list(df.columns) == labels
    for c in labels:
        assert df.iloc[0][c] == f"v_{c}", f"column {c} holds the wrong value"


def test_insert_row_rejects_a_missing_column(csv_with_header, dfm):
    path, labels = csv_with_header
    row = dict.fromkeys(labels, 1)
    del row["iptm_score"]
    with pytest.raises(ValueError, match="iptm_score"):
        dfm.DataFrameManager.insert_row(path, row)


def test_insert_row_rejects_an_unknown_column(csv_with_header, dfm):
    path, labels = csv_with_header
    row = dict.fromkeys(labels, 1)
    row["not_a_real_column"] = 1
    with pytest.raises(ValueError, match="not_a_real_column"):
        dfm.DataFrameManager.insert_row(path, row)


def test_insert_row_is_order_independent(csv_with_header, dfm):
    """The caller's dict order must not matter -- only the header's order does."""
    import pandas as pd

    path, labels = csv_with_header
    row = {c: f"v_{c}" for c in reversed(labels)}
    dfm.DataFrameManager.insert_row(path, row)
    df = pd.read_csv(path)
    for c in labels:
        assert df.iloc[0][c] == f"v_{c}"


# ---------------------------------------------------------------------------
# The positional writer still used by the MPNN / final-design paths
# ---------------------------------------------------------------------------


def test_insert_data_rejects_a_length_mismatch(csv_with_header, dfm):
    """A short or long positional row must fail loudly, not shift columns."""
    path, labels = csv_with_header
    with pytest.raises(ValueError, match="matched by position"):
        dfm.DataFrameManager.insert_data(path, list(range(len(labels) - 1)))
    with pytest.raises(ValueError, match="matched by position"):
        dfm.DataFrameManager.insert_data(path, list(range(len(labels) + 1)))


def test_insert_data_accepts_a_correct_length_row(csv_with_header, dfm):
    path, labels = csv_with_header
    dfm.DataFrameManager.insert_data(path, list(range(len(labels))))


# ---------------------------------------------------------------------------
# The trajectory row in BinderDesigner
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("row_name", ["trajectory_row", "starting_row"])
def test_each_row_covers_exactly_the_declared_labels(dfm, row_name):
    """Parsed statically so this runs without pyrosetta.

    Guards the one coupling that remains: both dicts written to a CSV carrying the
    trajectory header must name every trajectory column and nothing else.

    ``starting_row`` is here because it was the case that got away. It was a
    positional list, it fell seven columns behind the header, and insert_data's
    length check then refused it -- so ``save_starting_stats: true`` raised
    ValueError and killed the run after paying for an AF2 prediction and a relax.
    """
    labels = dfm.DataFrameManager.generate_dataframe_labels()[0]

    with open(os.path.join(REPO_ROOT, "src", "design", "binder_designer.py")) as handle:
        source = handle.read()
    match = re.search(row_name + r" = \{(.*?)\n        \}", source, re.S)
    assert match, f"could not find the {row_name} literal in binder_designer.py"
    keys = re.findall(r"^\s*'([^']+)':", match.group(1), re.M)

    assert [c for c in labels if c not in keys] == [], f"{row_name} is missing columns"
    assert [k for k in keys if k not in labels] == [], f"{row_name} has unknown columns"
    assert len(keys) == len(set(keys)), f"{row_name} has duplicate keys"


def test_the_weight_zero_monitoring_columns_reach_the_csv(dfm):
    """A metric that does not reach the CSV makes the weight-0 on-ramp useless.

    ``esm_pll`` and the three ``*_hydroph`` columns were checked here. They came
    from the structural developability terms and went with them; the bias that
    replaced those acts at the ProteinMPNN stage, which has no trajectory log.
    """
    labels = dfm.DataFrameManager.generate_dataframe_labels()[0]
    for column in ("iptm_score", "ipsae_score", "actifptm_score",
                   "clash_rep", "tgt_excl", "tgt_anch"):
        assert column in labels
