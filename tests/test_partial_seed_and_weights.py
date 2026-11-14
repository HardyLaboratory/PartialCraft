"""Partial hallucination must pass its seed to the model.

`seed` was accepted by generate_partial_hallucination_trajectory and never used, so the
seed recorded in a design name was not the seed the model ran with: restart() fell through
to set_seed(None), which reseeds numpy from OS entropy and draws the JAX key from Python's
unseeded `random`. Two runs of the same settings and the same seed diverged.

The loss-configuration half of this file moved to test_loss_config_per_design_mode.py,
which covers it for all three design modes rather than the partial path alone.
"""
import ast
import os

TG = os.path.join(os.path.dirname(__file__), "..", "src", "design", "trajectory_generator.py")


def _source():
    with open(TG) as handle:
        return handle.read()


def _func(name):
    tree = ast.parse(_source())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found")


def _restart_call(fn):
    for node in ast.walk(fn):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "restart"):
            return node
    raise AssertionError("no restart() call")


def test_partial_passes_seed_to_restart():
    """restart -> set_seed is the only route the seed has into the model."""
    call = _restart_call(_func("generate_partial_hallucination_trajectory"))
    kwargs = {k.arg: k.value for k in call.keywords}
    assert "seed" in kwargs, (
        "restart() must receive seed; without it set_seed(None) draws its own and the "
        "seed in the design name is fiction")
    assert isinstance(kwargs["seed"], ast.Name) and kwargs["seed"].id == "seed", (
        "restart(seed=...) must forward the function's seed argument")


def test_partial_seed_argument_is_actually_used():
    """Guards against the signature keeping a parameter the body ignores."""
    fn = _func("generate_partial_hallucination_trajectory")
    assert any(isinstance(n, ast.Name) and n.id == "seed" for n in ast.walk(fn)), \
        "seed is accepted but never referenced in the body"
