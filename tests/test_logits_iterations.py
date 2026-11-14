"""Tests for the configurable first logits stage, and the schedule it realises.

The first stage of the 4-stage algorithm ("Test Logits") was hardcoded at 50
iterations in both design paths. That made the realised schedule

    logits + max(0, soft - logits) + temporary + hard + greedy

rather than the sum of the four parameters, so passing a small
``soft_iterations`` skipped the *second* logits stage instead of shortening the
first: the schedule everyone called "60 iterations" realised 95, and no schedule
below 70 was reachable by configuration at all. Making the first stage a setting
is what lets a run go below that, which is what
partialbindcraft-experiments/schedule-length-sweep needs.

Two things are tested, and the second matters as much as the first:

1. The arithmetic, including the sub-70 schedules that were previously
   unreachable, and the default-parity case that must still realise 140 and 95.
2. That neither design path still hardcodes 50. There are two implementations of
   this schedule -- ``src/design/trajectory_generator.py`` for partial/redesign
   and ``functions/colabdesign_utils.py`` for de novo -- and a patch applied to
   one of them would silently leave de novo on the old behaviour.

``TrajectoryGenerator`` imports the whole BindCraft stack, so where source has
to be exercised it is read rather than imported, as ``test_stage_weights.py``
does.
"""

import os
import re
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

SRC_PATH = os.path.join(REPO_ROOT, "src", "design", "trajectory_generator.py")
LEGACY_PATH = os.path.join(REPO_ROOT, "functions", "colabdesign_utils.py")

from src.config.settings import realised_iterations

HARDCODED_FIRST_STAGE = 50

#: (logits, soft, temporary, hard, greedy) -> realised, named as the sweep names them.
#  Arms A-D are reachable without this patch; E, F and G are what it unlocks.
SCHEDULES = {
    "A_default":  ((50, 75, 45, 5, 15), 140),
    "B_short95":  ((50, 15, 25, 5, 15),  95),
    "C_80":       ((50, 15, 10, 5, 15),  80),
    "D_70":       ((50, 15,  0, 5, 15),  70),
    "E_55":       ((35, 15,  0, 5, 15),  55),
    "F_40":       ((20, 15,  0, 5, 15),  40),
    # Below ~20 the second stage reappears unless soft_iterations drops too;
    # see test_shortening_the_first_stage_can_resurrect_the_second.
    "G_30":       ((10, 10,  0, 5, 15),  30),
}
BELOW_CONFIG_FLOOR = ("E_55", "F_40", "G_30")


@pytest.mark.parametrize("name", sorted(SCHEDULES))
def test_realised_iterations(name):
    args, expected = SCHEDULES[name]
    assert realised_iterations(*args) == expected


def test_the_floor_this_patch_removes():
    """Below 70 is unreachable while the first stage is fixed at 50."""
    lowest_at_fixed_50 = min(
        realised_iterations(HARDCODED_FIRST_STAGE, soft, 0, 5, 15)
        for soft in range(0, 200)
    )
    assert lowest_at_fixed_50 == 70
    for name in BELOW_CONFIG_FLOOR:
        assert SCHEDULES[name][1] < lowest_at_fixed_50


def test_small_soft_skips_the_second_stage_rather_than_shortening_the_first():
    """The behaviour that made a "60-iteration" schedule realise 95."""
    assert realised_iterations(50, 15, 25, 5, 15) == 95
    # every soft_iterations at or below the first stage gives the same answer,
    # because the second stage is skipped rather than run for a negative count
    answers = {realised_iterations(50, soft, 25, 5, 15) for soft in range(0, 51)}
    assert answers == {95}


def test_default_is_the_historical_constant():
    """A settings object that names nothing must reproduce stock behaviour."""
    from src.config.settings import AdvancedSettings
    assert AdvancedSettings().logits_iterations == HARDCODED_FIRST_STAGE


def test_second_stage_count_follows_the_setting():
    """The remainder is measured from the configured first stage, not from 50.

    Getting this wrong is the subtle failure: the first stage shortens, the
    second silently lengthens by the same amount, and the realised schedule does
    not move at all.
    """
    for logits in (50, 35, 20, 10):
        soft = 75
        second = max(0, soft - logits)
        assert realised_iterations(logits, soft, 45, 5, 15) == logits + second + 65
    # a shortened first stage with soft held at stock does NOT shorten the run
    assert realised_iterations(20, 75, 45, 5, 15) == realised_iterations(50, 75, 45, 5, 15)


def test_shortening_the_first_stage_can_resurrect_the_second():
    """The trap when configuring an arm below the old floor.

    ``soft_iterations`` is the TOTAL logits budget, not the second stage's own
    count, so once the first stage drops below it the second stage comes back
    and the schedule is longer than intended. The sweep's arms all hold
    soft_iterations=15, which is safe down to a first stage of 15 and not below.
    """
    # safe: soft (15) is already below the first stage
    assert realised_iterations(20, 15, 0, 5, 15) == 40
    # not safe: the second stage silently returns, five iterations of it
    assert realised_iterations(10, 15, 0, 5, 15) == 35
    # dropping soft with it gives the intended schedule
    assert realised_iterations(10, 10, 0, 5, 15) == 30


@pytest.mark.parametrize("path", [SRC_PATH, LEGACY_PATH])
def test_no_design_path_still_hardcodes_the_first_stage(path):
    """Both implementations must read the setting; patching one is not enough."""
    with open(path) as handle:
        source = handle.read()
    assert "logits_iterations" in source, f"{os.path.basename(path)} does not read the setting"
    assert not re.search(r"design_logits\(\s*iters\s*=\s*50\b", source), \
        f"{os.path.basename(path)} still hardcodes iters=50"
    assert not re.search(r"soft_iterations\"?\]?\s*-\s*50\b", source), \
        f"{os.path.basename(path)} still measures the second stage from a hardcoded 50"
