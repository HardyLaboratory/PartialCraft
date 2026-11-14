"""Every ``check_filters`` call must be given the design labels.

``check_filters`` builds ``dict(zip(labels, values))`` from whatever label list it is
handed and skips a filter key absent from that dict. ``validate_filter_labels`` has
already required every filter key to name a column of the DESIGN table, so handing it
any other label list silently accepts everything: each key misses, each miss is
skipped, and the function returns True.

That happened. A third call site in ``_process_trajectory`` passed the TRAJECTORY
labels, as a cheap gate "before running expensive MPNN". The label sets are disjoint
-- ``Average_pLDDT``, ``1_pLDDT``, ``MPNN_score`` against bare ``pLDDT``, ``dG``,
``PackStat`` -- so it rejected nothing for as long as it existed, and every scored
trajectory paid for ProteinMPNN anyway. Upstream ``bindcraft.py`` has no such gate; it
filters only ``mpnn_data`` against ``design_labels``, which is what the two surviving
call sites do.

It was removed rather than repaired, because the thresholds are calibrated on the
relaxed AF2 re-prediction of an MPNN sequence and a trajectory is a hallucinated
backbone carrying its hallucinated sequence. Replayed against the three trajectories
of the 2026-10-30 Gadi smoke run it rejected 3 of 3, including one that
``plddt_gate_fallback_margin`` had just rescued.

Checked by parsing the source: the call sites need a GPU and PyRosetta to reach.
"""

import ast
import os

from conftest import REPO_ROOT

DESIGNER = os.path.join(REPO_ROOT, "src", "design", "binder_designer.py")


def _check_filters_calls(path):
    with open(path) as handle:
        tree = ast.parse(handle.read())
    return [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", "") == "check_filters"
    ]


def _second_argument(call):
    """The label list, positional or keyword."""
    if len(call.args) >= 2:
        return call.args[1]
    for keyword in call.keywords:
        if keyword.arg in ("design_labels", "labels"):
            return keyword.value
    return None


def test_every_call_site_passes_the_design_labels():
    calls = _check_filters_calls(DESIGNER)
    assert calls, "binder_designer must filter designs somewhere"
    for call in calls:
        arg = _second_argument(call)
        assert isinstance(arg, ast.Attribute), (
            f"line {call.lineno}: expected self.<labels>, got {ast.dump(arg)[:60]}"
        )
        assert arg.attr == "design_labels", (
            f"line {call.lineno}: check_filters is passed self.{arg.attr}, not "
            f"self.design_labels. Every filter key names a design column, so any "
            f"other label list makes every key miss and every design pass."
        )


def test_there_are_exactly_two_call_sites():
    """The MPNN path and the no-MPNN path, matching upstream's single gate.

    A third would be the trajectory-stage gate coming back. If one is added
    deliberately, it needs its own thresholds rather than the design filters, and this
    test and the module docstring both need revisiting.
    """
    calls = _check_filters_calls(DESIGNER)
    assert len(calls) == 2, (
        f"expected 2 check_filters call sites, found {len(calls)} at lines "
        f"{[c.lineno for c in calls]}"
    )


def test_no_filter_key_names_a_trajectory_column():
    """The premise, measured on the shipped filters.

    If a future filters file or label rename made these sets overlap, a
    trajectory-stage gate would become possible and the reasoning above would need
    rechecking.
    """
    import json

    from src.utils.dataframe_manager import DataFrameManager

    trajectory_labels, design_labels, _ = DataFrameManager.generate_dataframe_labels()
    with open(os.path.join(REPO_ROOT, "settings_filters",
                           "default_filters.json")) as handle:
        filters = json.load(handle)

    assert set(filters) <= set(design_labels), (
        "a shipped filter names no design column; validate_filter_labels would raise"
    )
    assert not (set(filters) & set(trajectory_labels)), (
        "a shipped filter now names a trajectory column: "
        f"{sorted(set(filters) & set(trajectory_labels))}"
    )
