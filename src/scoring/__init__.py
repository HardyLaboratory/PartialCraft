"""Scoring modules for interface analysis and filtering

`RosettaScorer` and `FreeScorer` are resolved on first attribute access rather
than at import time: importing the former pulls in PyRosetta, so an eager import
here would make `from src.scoring import make_scorer` fail in a PyRosetta-free
image, and importing the latter needs openmm, which the PyRosetta image lacks.

`InterfaceScorer` is a compatibility alias for `RosettaScorer`, which older code
imported under that name.
"""

from .filters import FilterEngine

_LAZY = {
    "RosettaScorer": (".rosetta_scorer", "RosettaScorer"),
    "InterfaceScorer": (".rosetta_scorer", "RosettaScorer"),
    "FreeScorer": (".free_scorer", "FreeScorer"),
}

__all__ = ["FilterEngine", "FreeScorer", "InterfaceScorer", "RosettaScorer", "make_scorer"]


def make_scorer(advanced_settings=None):
    """The scorer `advanced_settings` asks for.

    `use_pyrosetta` false selects FreeScorer; anything else, including settings
    objects predating the flag, keeps RosettaScorer.
    """
    if getattr(advanced_settings, "use_pyrosetta", True):
        from .rosetta_scorer import RosettaScorer
        return RosettaScorer(advanced_settings)
    from .free_scorer import FreeScorer
    return FreeScorer(advanced_settings)


def __getattr__(name):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    return getattr(import_module(target[0], __name__), target[1])


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
