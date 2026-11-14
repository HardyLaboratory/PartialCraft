"""``stage_weight_multipliers`` must not be accepted by an algorithm that ignores it.

``_apply_stage_weights`` is reached from ``_run_4stage_algorithm`` and nowhere else,
because the stages it names -- logits, logits_extra, soft, hard, greedy -- are that
algorithm's. On ``greedy``, ``mcmc``, ``2stage``, ``3stage`` or ``pssm_semigreedy`` a
configured schedule was therefore read by nothing: the run completed with every weight
at its registered value, and the validation inside ``_apply_stage_weights`` never ran
either, so a misspelt stage or loss key went unreported as well. Thirteen of the
shipped advanced-settings files select one of those algorithms.

``_run_design_algorithm`` is extracted from the source file and run against a stub
holding only what the guard and the two dispatch branches below touch, which keeps the
test runnable without pyrosetta or JAX while still exercising the shipped code.
"""

import ast
import os
import types

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(REPO_ROOT, "src", "design", "trajectory_generator.py")

#: A schedule that silences one term for the first stage. Any non-empty dict will do;
#: the guard fires on emptiness, not on content.
SCHEDULE = {"logits": {"i_con": 0.0}}

#: Every algorithm that does not apply the schedule, as ``_run_design_algorithm``
#: spells them.
IGNORING_ALGORITHMS = ("2stage", "3stage", "pssm_semigreedy", "greedy", "mcmc")


def _extract():
    """Pull ``_run_design_algorithm`` and ``STAGE_NAMES`` out of the class body."""
    with open(SOURCE) as handle:
        tree = ast.parse(handle.read())
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "TrajectoryGenerator")
    wanted = [node for node in cls.body
              if (isinstance(node, ast.FunctionDef) and node.name == "_run_design_algorithm")
              or (isinstance(node, ast.Assign)
                  and getattr(node.targets[0], "id", "") == "STAGE_NAMES")]
    assert len(wanted) == 2, "the class no longer defines what the test extracts"
    namespace = {}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), "<extracted>", "exec"), namespace)
    return namespace


@pytest.fixture(scope="module")
def generator_class():
    namespace = _extract()

    class Generator:
        STAGE_NAMES = namespace["STAGE_NAMES"]
        _run_design_algorithm = namespace["_run_design_algorithm"]

        def __init__(self, algorithm, schedule):
            self.calls = []
            self.advanced_settings = types.SimpleNamespace(
                design_algorithm=algorithm,
                stage_weight_multipliers=schedule,
                greedy_iterations=50,
                sample_models=True,
            )
            self.af_model = types.SimpleNamespace(
                design_semigreedy=lambda *a, **k: self.calls.append("semigreedy"),
            )

        # The branches the passing cases below reach, stubbed so the dispatch can be
        # observed without running a design.
        def _run_4stage_algorithm(self, *args, **kwargs):
            self.calls.append("4stage")

        def run(self):
            self._run_design_algorithm(
                design_models=[0], greedy_tries=3, length=60,
                model_pdb_path="/tmp/unused.pdb", failure_csv="/tmp/unused.csv",
            )

    return Generator


@pytest.mark.parametrize("algorithm", IGNORING_ALGORITHMS)
def test_a_schedule_is_refused_by_an_algorithm_that_ignores_it(generator_class, algorithm):
    generator = generator_class(algorithm, SCHEDULE)
    with pytest.raises(ValueError) as excinfo:
        generator.run()
    message = str(excinfo.value)
    assert "stage_weight_multipliers" in message
    assert algorithm in message, "the error has to name the algorithm that was selected"
    assert generator.calls == [], "the guard must fire before any design runs"


def test_the_schedule_is_accepted_by_the_algorithm_that_applies_it(generator_class):
    generator = generator_class("4stage", SCHEDULE)
    generator.run()
    assert generator.calls == ["4stage"]


@pytest.mark.parametrize("schedule", [None, {}])
def test_no_schedule_leaves_every_algorithm_runnable(generator_class, schedule):
    """The guard must fire on a configured schedule only.

    An empty dict is the field's default, so treating it as configured would reject
    every greedy, mcmc, 2stage, 3stage and pssm_semigreedy run in the repository.
    """
    generator = generator_class("greedy", schedule)
    generator.run()
    assert generator.calls == ["semigreedy"]


@pytest.mark.parametrize("algorithm", IGNORING_ALGORITHMS)
def test_the_combination_is_refused_at_load_too(algorithm):
    """Before a GPU is held, not once a trajectory is under way.

    ``_run_design_algorithm`` is reached after ``prep_inputs`` and after the AF2 model
    is built, so the runtime guard alone costs minutes of a GPU to report a typo. Both
    keys are in the advanced-settings dict, so the mistake is catchable at load.
    """
    from src.config.settings import AdvancedSettings

    with pytest.raises(ValueError) as excinfo:
        AdvancedSettings.from_dict({
            "design_algorithm": algorithm,
            "stage_weight_multipliers": SCHEDULE,
        })
    assert "stage_weight_multipliers" in str(excinfo.value)
    assert algorithm in str(excinfo.value)


def test_the_schedule_loads_with_the_algorithm_that_applies_it():
    from src.config.settings import AdvancedSettings

    settings = AdvancedSettings.from_dict({
        "design_algorithm": "4stage",
        "stage_weight_multipliers": SCHEDULE,
    })
    assert settings.stage_weight_multipliers == SCHEDULE


def test_the_default_algorithm_accepts_a_schedule():
    """``design_algorithm`` defaults to 4stage, so a config may omit it."""
    from src.config.settings import AdvancedSettings

    settings = AdvancedSettings.from_dict({"stage_weight_multipliers": SCHEDULE})
    assert settings.stage_weight_multipliers == SCHEDULE


def test_an_empty_schedule_loads_with_any_algorithm():
    from src.config.settings import AdvancedSettings

    for algorithm in IGNORING_ALGORITHMS:
        settings = AdvancedSettings.from_dict({
            "design_algorithm": algorithm, "stage_weight_multipliers": {},
        })
        assert settings.stage_weight_multipliers == {}


def test_the_guard_covers_every_algorithm_the_dispatch_accepts(generator_class):
    """No algorithm may be added that silently ignores a schedule again.

    The names are read back out of the shipped dispatch rather than restated, so an
    algorithm added to ``_run_design_algorithm`` without a decision about the schedule
    fails here.
    """
    with open(SOURCE) as handle:
        tree = ast.parse(handle.read())
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "TrajectoryGenerator")
    func = next(node for node in cls.body
                if isinstance(node, ast.FunctionDef)
                and node.name == "_run_design_algorithm")
    dispatched = {
        node.comparators[0].value
        for node in ast.walk(func)
        if isinstance(node, ast.Compare)
        and getattr(node.left, "id", "") == "algorithm"
        and isinstance(node.ops[0], ast.Eq)
        and isinstance(node.comparators[0], ast.Constant)
    }
    assert dispatched == {"4stage", *IGNORING_ALGORITHMS}, (
        "the set of design algorithms changed; decide whether the new one applies "
        "stage_weight_multipliers and update IGNORING_ALGORITHMS"
    )
