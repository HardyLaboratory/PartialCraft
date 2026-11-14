"""``run_seed: 0`` has to mean the seed zero, not an unseeded run.

``_seed_run_rng`` and ``_rosetta_seed_flags`` both read the run seed, and both used to
read it as ``advanced.run_seed or os.environ.get("BINDCRAFT_RUN_SEED")``. ``0`` is
falsy, so an explicit ``"run_seed": 0`` fell through to the environment and then to no
seeding at all: the trajectory generator stayed unseeded, Rosetta kept its clock
seeding, and the two confirmation lines that would have said so were never printed. A
reproducibility setting that silently does nothing is worse than one that is absent,
because an A/B run with it set looks matched.

``_resolve_run_seed`` is extracted from the source file and run against a stub, which
keeps the test runnable without pyrosetta.

``tests/test_run_seed.py`` covers what the seed then reaches, and skips without
pyrosetta.
"""

import ast
import os
import types

import pytest
from conftest import REPO_ROOT

SOURCE = os.path.join(REPO_ROOT, "src", "design", "binder_designer.py")
ENV = "BINDCRAFT_RUN_SEED"


@pytest.fixture(scope="module")
def resolve():
    with open(SOURCE) as handle:
        tree = ast.parse(handle.read())
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "BinderDesigner")
    func = next(node for node in cls.body
                if isinstance(node, ast.FunctionDef) and node.name == "_resolve_run_seed")
    namespace = {"os": os}
    exec(compile(ast.Module(body=[func], type_ignores=[]), "<extracted>", "exec"), namespace)
    method = namespace["_resolve_run_seed"]

    def call(setting):
        designer = types.SimpleNamespace(
            settings=types.SimpleNamespace(
                advanced=types.SimpleNamespace(run_seed=setting)))
        return method(designer)

    return call


@pytest.fixture(autouse=True)
def _no_inherited_env(monkeypatch):
    """The variable may be exported in the shell that runs the tests."""
    monkeypatch.delenv(ENV, raising=False)


def test_zero_is_a_seed(resolve):
    assert resolve(0) == 0


def test_an_ordinary_seed_is_returned(resolve):
    assert resolve(1234) == 1234


def test_no_setting_and_no_variable_is_unseeded(resolve):
    assert resolve(None) is None


def test_the_variable_is_used_when_the_setting_is_absent(resolve, monkeypatch):
    monkeypatch.setenv(ENV, "77")
    assert resolve(None) == 77


def test_the_variable_may_also_be_zero(resolve, monkeypatch):
    monkeypatch.setenv(ENV, "0")
    assert resolve(None) == 0


def test_an_empty_variable_is_unseeded(resolve, monkeypatch):
    """An exported-but-empty variable is how a scheduler passes "not set"."""
    monkeypatch.setenv(ENV, "")
    assert resolve(None) is None


def test_the_setting_wins_over_the_variable(resolve, monkeypatch):
    """An exported variable does not survive SLURM, Nextflow and apptainer."""
    monkeypatch.setenv(ENV, "77")
    assert resolve(5) == 5


def test_the_setting_wins_even_when_it_is_zero(resolve, monkeypatch):
    """The precedence must not depend on the value, which is the original bug."""
    monkeypatch.setenv(ENV, "77")
    assert resolve(0) == 0


def test_both_seed_sites_go_through_the_resolver():
    """Neither site may resolve the seed for itself again.

    Checked over the parsed bodies rather than the file's text, so the description of
    the old expression in ``_resolve_run_seed``'s own docstring does not match.
    """
    with open(SOURCE) as handle:
        tree = ast.parse(handle.read())
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "BinderDesigner")
    bodies = {node.name: node for node in cls.body
              if isinstance(node, ast.FunctionDef)}

    for name in ("_seed_run_rng", "_rosetta_seed_flags"):
        assert name in bodies, f"{name} has been renamed; update this test"
        calls = [
            node for node in ast.walk(bodies[name])
            if isinstance(node, ast.Call)
            and getattr(node.func, "attr", "") == "_resolve_run_seed"
        ]
        assert len(calls) == 1, f"{name} does not resolve the seed through the resolver"
        assert not [
            node for node in ast.walk(bodies[name])
            if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or)
            and any(getattr(v, "attr", "") == "run_seed" for v in node.values)
        ], f"{name} reads the seed with `or`, which treats 0 as unseeded"
