"""Naming anti-hotspot residues is enough on its own to act on them.

Two settings have to agree before the residues do anything. anti_hotspot_strategy has to
select a mechanism, and inter_contact_distance has to be small enough for the i_con term
that mechanism steers through to carry positional information. BindCraft ships the radius
at 20.0, where a hotspot instruction was measured not to move the binder, so a run with
the residues named and both settings untouched looks configured and steers nothing.
"""

import pytest

# `src.design.trajectory_generator` reaches PyRosetta through the package __init__.
# PyRosetta is licensed and not on PyPI, so this suite runs in the container and skips
# on a plain interpreter.
pytest.importorskip("pyrosetta")

from src.config.settings import DEFAULT_CONTACT_RADIUS, STEERING_RADIUS_CEILING, AdvancedSettings
from src.design.trajectory_generator import TrajectoryGenerator

FACE = "B23,B25,B28-29"


class Trajectory:
    def __init__(self, spec=FACE):
        self.anti_hotspot_residues = spec


def resolve(spec=FACE, **overrides):
    g = TrajectoryGenerator.__new__(TrajectoryGenerator)
    g.advanced_settings = AdvancedSettings(**overrides)
    g._resolve_anti_hotspot_settings(Trajectory(spec))
    return g.advanced_settings


def test_naming_residues_is_enough_to_steer():
    s = resolve()
    assert s.anti_hotspot_strategy == "hotspots"
    assert s.inter_contact_distance == AdvancedSettings.anti_hotspot_distance


def test_naming_nothing_leaves_everything_alone():
    s = resolve(spec="")
    assert s.anti_hotspot_strategy == "off"
    assert s.inter_contact_distance == DEFAULT_CONTACT_RADIUS


def test_off_is_still_an_explicit_opt_out():
    s = resolve(anti_hotspot_strategy="off")
    assert s.anti_hotspot_strategy == "off"
    assert s.inter_contact_distance == DEFAULT_CONTACT_RADIUS


def test_off_with_a_penalty_weight_still_lowers_the_radius():
    """The penalty steers too, so the radius has to follow it."""
    s = resolve(anti_hotspot_strategy="off", weights_anti_hotspot_penalty=2.0)
    assert s.inter_contact_distance == AdvancedSettings.anti_hotspot_distance


def test_an_explicit_strategy_is_not_overridden():
    s = resolve(anti_hotspot_strategy="centroid")
    assert s.anti_hotspot_strategy == "centroid"
    assert s.inter_contact_distance == AdvancedSettings.anti_hotspot_distance


def test_a_radius_the_caller_chose_is_kept():
    s = resolve(inter_contact_distance=10.0)
    assert s.inter_contact_distance == 10.0


def test_a_large_chosen_radius_warns_rather_than_being_overridden(capsys):
    s = resolve(inter_contact_distance=STEERING_RADIUS_CEILING + 1)
    assert s.inter_contact_distance == STEERING_RADIUS_CEILING + 1
    assert "WARNING" in capsys.readouterr().out


def test_anti_hotspot_distance_drives_the_new_radius():
    s = resolve(anti_hotspot_distance=6.0)
    assert s.inter_contact_distance == 6.0


def test_both_decisions_are_announced(capsys):
    resolve()
    printed = capsys.readouterr().out
    assert "resolves to 'hotspots'" in printed
    assert "inter_contact_distance is lowered" in printed


def test_resolution_is_idempotent():
    g = TrajectoryGenerator.__new__(TrajectoryGenerator)
    g.advanced_settings = AdvancedSettings()
    g._resolve_anti_hotspot_settings(Trajectory())
    first = (g.advanced_settings.anti_hotspot_strategy, g.advanced_settings.inter_contact_distance)
    g._resolve_anti_hotspot_settings(Trajectory())
    assert (
        g.advanced_settings.anti_hotspot_strategy,
        g.advanced_settings.inter_contact_distance,
    ) == first
