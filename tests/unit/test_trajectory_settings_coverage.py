"""The per-trajectory settings dict must carry every field both dataclasses declare.

``BinderDesigner._run_single_trajectory`` builds ``trajectory_settings_dict`` as an
explicit list of keys, not as a copy of the target settings. A field added to both
``TargetSettings`` and ``TrajectorySettings`` and then read off ``trajectory_settings``
arrives as that field's default unless the key is named there, so the run proceeds with
the feature off and reports nothing wrong. ``target_crop_pos`` and ``target_crop_radius``
were added that way and the code carries a comment about it; this test is the enforcement.

Both files are read with ``ast`` rather than imported: ``src/config/settings.py`` and
``src/design/binder_designer.py`` reach PyRosetta through the ``src`` package __init__,
which the hosted test runner does not have.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Fields the two dataclasses share by name but which a trajectory is given from
#: somewhere other than the target settings, so their absence from the dict is correct.
#: Empty today. An entry here needs the reason beside it.
SUPPLIED_PER_TRAJECTORY: set = set()


def _dataclass_fields(path, class_name):
    """Annotated attribute names declared directly on one class."""
    tree = ast.parse(Path(path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {
                stmt.target.id for stmt in node.body
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
            }
    raise AssertionError(f"{class_name} not found in {path}")


def _trajectory_dict_keys():
    """Every key assigned into ``trajectory_settings_dict``.

    Covers the initial literal and each ``.update({...})`` that extends it for a design
    mode, so a key named on only one mode's branch still counts as carried.
    """
    tree = ast.parse((ROOT / "src/design/binder_designer.py").read_text())
    keys = set()
    for node in ast.walk(tree):
        # trajectory_settings_dict = { ... }
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if "trajectory_settings_dict" in targets:
                keys |= {k.value for k in node.value.keys if isinstance(k, ast.Constant)}
        # trajectory_settings_dict.update({ ... })
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "update"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "trajectory_settings_dict"
                and node.args and isinstance(node.args[0], ast.Dict)):
            keys |= {k.value for k in node.args[0].keys if isinstance(k, ast.Constant)}
    return keys


def test_every_shared_settings_field_reaches_the_trajectory():
    settings_py = ROOT / "src/config/settings.py"
    target = _dataclass_fields(settings_py, "TargetSettings")
    trajectory = _dataclass_fields(settings_py, "TrajectorySettings")

    shared = (target & trajectory) - SUPPLIED_PER_TRAJECTORY
    assert shared, "expected TargetSettings and TrajectorySettings to share fields"

    missing = sorted(shared - _trajectory_dict_keys())
    assert missing == [], (
        "these fields are declared on both TargetSettings and TrajectorySettings but are "
        "never put into trajectory_settings_dict, so a trajectory would see the default "
        f"instead of the configured value: {', '.join(missing)}"
    )


def test_supplied_per_trajectory_names_are_still_shared():
    """A stale entry in the exemption set would hide a real gap."""
    settings_py = ROOT / "src/config/settings.py"
    shared = (_dataclass_fields(settings_py, "TargetSettings")
              & _dataclass_fields(settings_py, "TrajectorySettings"))
    stale = sorted(SUPPLIED_PER_TRAJECTORY - shared)
    assert stale == [], f"SUPPLIED_PER_TRAJECTORY names fields the two no longer share: {stale}"
