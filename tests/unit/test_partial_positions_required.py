"""Partial hallucination requires fixed binder positions."""

import pytest

# `src.design.trajectory_generator` reaches PyRosetta through the package __init__.
# PyRosetta is licensed and not on PyPI, so this suite runs in the container and skips
# on a plain interpreter.
pytest.importorskip("pyrosetta")

from src.config.settings import TrajectorySettings
from src.design.trajectory_generator import TrajectoryGenerator


def _run(positions):
    generator = TrajectoryGenerator(advanced_settings=None, design_paths={})
    settings = TrajectorySettings(binder_chain="A", positions=positions)
    return generator.generate_partial_hallucination_trajectory(
        settings,
        design_name="design_0",
        starting_pdb="complex.pdb",
        chain="A",
        target_hotspot_residues=None,
        length=60,
        seed=0,
        helicity_value=0.0,
        design_models=[0],
        failure_csv="failures.csv",
    )


@pytest.mark.parametrize("positions", [None, ""])
def test_missing_positions_raises(positions):
    """Without them there is nothing to rebuild around, so the run stops here."""
    with pytest.raises(ValueError, match="fixed binder positions"):
        _run(positions)


def test_positions_given_gets_past_the_check():
    """With positions the check passes; the call then fails further in, on the
    AF2 model this test does not provide."""
    with pytest.raises(Exception) as excinfo:
        _run("1-45,50-100")
    assert "fixed binder positions" not in str(excinfo.value)
