"""Tests for per-stage loss weights in the 4-stage algorithm.

``TrajectoryGenerator`` imports the whole BindCraft stack, so the two methods
under test are extracted from the source file and run against a stub holding
only what they touch: ``advanced_settings.stage_weight_multipliers`` and
``af_model.opt["weights"]``. That keeps the test runnable without pyrosetta or
JAX while still exercising the shipped code rather than a copy of it.

The property that matters most is the first one: an absent or empty schedule
must leave every weight at the value its term registered, because that is what
makes a scheduled run comparable to every banked trajectory.
"""

import ast
import os
import types

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(REPO_ROOT, "src", "design", "trajectory_generator.py")

METHODS = ("_capture_registered_weights", "_apply_stage_weights")

#: Three registered weights: two standard, one nudge term.
BASE_WEIGHTS = {"plddt": 0.1, "i_con": 1.0, "sap": 0.3}


def _extract():
    """Pull the two methods and ``STAGE_NAMES`` out of the class body."""
    with open(SOURCE) as handle:
        tree = ast.parse(handle.read())
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "TrajectoryGenerator")
    wanted = [node for node in cls.body
              if (isinstance(node, ast.FunctionDef) and node.name in METHODS)
              or (isinstance(node, ast.Assign)
                  and getattr(node.targets[0], "id", "") == "STAGE_NAMES")]
    assert len(wanted) == len(METHODS) + 1, "the class no longer defines what the test extracts"
    namespace = {}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), "<extracted>", "exec"), namespace)
    return namespace


@pytest.fixture(scope="module")
def generator_class():
    namespace = _extract()

    class Generator:
        STAGE_NAMES = namespace["STAGE_NAMES"]
        _capture_registered_weights = namespace["_capture_registered_weights"]
        _apply_stage_weights = namespace["_apply_stage_weights"]

        def __init__(self, schedule, weights=None):
            weights = BASE_WEIGHTS if weights is None else weights
            self.af_model = types.SimpleNamespace(opt={"weights": dict(weights)})
            self.advanced_settings = types.SimpleNamespace(
                stage_weight_multipliers=schedule)
            self._capture_registered_weights()

        def weights(self):
            return self.af_model.opt["weights"]

    return Generator


def test_an_empty_schedule_leaves_every_weight_at_its_registered_value(generator_class):
    generator = generator_class({})
    for stage in generator.STAGE_NAMES:
        generator._apply_stage_weights(stage)
    assert generator.weights() == BASE_WEIGHTS


def test_a_missing_setting_leaves_every_weight_at_its_registered_value(generator_class):
    generator = generator_class(None)
    for stage in generator.STAGE_NAMES:
        generator._apply_stage_weights(stage)
    assert generator.weights() == BASE_WEIGHTS


def test_a_term_can_be_live_in_the_logits_stages_and_silent_afterwards(generator_class):
    schedule = {"logits": {"sap": 1.0}, "logits_extra": {"sap": 1.0},
                "soft": {"sap": 0.0}, "hard": {"sap": 0.0}, "greedy": {"sap": 0.0}}
    generator = generator_class(schedule)
    seen = {}
    for stage in generator.STAGE_NAMES:
        generator._apply_stage_weights(stage)
        seen[stage] = generator.weights()["sap"]
    assert seen == {"logits": 0.3, "logits_extra": 0.3,
                    "soft": 0.0, "hard": 0.0, "greedy": 0.0}


def test_a_multiplier_does_not_compound_into_the_next_stage(generator_class):
    """A stage with no entry restores the registered weight rather than inheriting."""
    generator = generator_class({"soft": {"sap": 0.0}})
    generator._apply_stage_weights("soft")
    assert generator.weights()["sap"] == 0.0
    generator._apply_stage_weights("hard")
    assert generator.weights()["sap"] == 0.3


def test_repeating_a_stage_is_idempotent(generator_class):
    generator = generator_class({"hard": {"sap": 2.0}})
    generator._apply_stage_weights("hard")
    generator._apply_stage_weights("hard")
    assert generator.weights()["sap"] == 0.6


def test_terms_the_schedule_does_not_name_are_untouched(generator_class):
    generator = generator_class({"hard": {"sap": 2.0}})
    generator._apply_stage_weights("hard")
    assert generator.weights() == {"plddt": 0.1, "i_con": 1.0, "sap": 0.6}


def test_an_unknown_stage_raises(generator_class):
    generator = generator_class({"warmup": {"sap": 0.0}})
    with pytest.raises(ValueError, match="unknown stages"):
        generator._apply_stage_weights("logits")


def test_a_loss_key_no_term_registered_raises(generator_class):
    """Silently ignoring an unregistered key is how a term comes to run unweighted."""
    generator = generator_class({"hard": {"buried_unsat": 0.0}})
    with pytest.raises(ValueError, match="no term"):
        generator._apply_stage_weights("hard")


class TestCheckpointInteraction:
    """Two call-site invariants inside ``_run_4stage_algorithm``.

    Neither can be reached with a stub: the method builds a real AF2 model. They
    are asserted against the parsed source instead, which is what the suite
    already does for the two methods above.
    """

    @staticmethod
    def _four_stage():
        with open(SOURCE) as handle:
            tree = ast.parse(handle.read())
        cls = next(node for node in tree.body
                   if isinstance(node, ast.ClassDef) and node.name == "TrajectoryGenerator")
        return next(node for node in cls.body
                    if isinstance(node, ast.FunctionDef)
                    and node.name == "_run_4stage_algorithm")

    def test_the_weights_are_captured_before_the_checkpoint_is_restored(self):
        """``opt`` is in the checkpoint, so restoring first poisons the baseline.

        ``_STATE_ATTRS`` includes ``opt``, which carries ``opt["weights"]``, so a
        restore replaces the weights with whatever the last completed stage left
        behind -- the stage-multiplied values. Capturing after that made those the
        "registered" baseline every later stage multiplies against: a
        ``{"logits": {"patch": 0.0}}`` schedule plus a kill after stage 1 brought
        the baseline back as 0.0 and the term was silently dead for the rest of
        the trajectory.
        """
        order = []
        for node in ast.walk(self._four_stage()):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "restore":
                order.append(("restore", node.lineno))
            elif (isinstance(func, ast.Attribute)
                  and func.attr == "_capture_registered_weights"):
                order.append(("capture", node.lineno))

        assert {name for name, _ in order} == {"restore", "capture"}, order
        first = min(order, key=lambda item: item[1])
        assert first[0] == "capture", (
            "_capture_registered_weights must run before ckpt.restore, or the "
            f"snapshot comes from the checkpoint; got {order}"
        )

    def test_every_early_exit_clears_the_checkpoint(self):
        """A rejected trajectory's checkpoint is not a resume point.

        Most trajectories end at one of the three pLDDT gates, and with random
        seeds the design name never recurs, so a checkpoint left behind is
        orphaned -- nothing reads or deletes it. One file and one inode each, on
        a /scratch that has already hit inode exhaustion once.
        """
        body = self._four_stage().body
        returns = [node for node in ast.walk(self._four_stage())
                   if isinstance(node, ast.Return)]
        assert len(returns) >= 3, "the pLDDT gates no longer return early"

        with open(SOURCE) as handle:
            source_lines = handle.read().splitlines()

        def clears_before(return_node):
            """A ckpt.clear() in the same block, on one of the lines just above."""
            window = source_lines[max(0, return_node.lineno - 6):return_node.lineno]
            return any("ckpt.clear()" in line for line in window)

        missing = [node.lineno for node in returns if not clears_before(node)]
        assert not missing, (
            f"early return(s) at line(s) {missing} leave the checkpoint behind"
        )
        assert body  # the method still has a body; guards a bad extraction
