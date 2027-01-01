"""
BindCraft - Protein Binder Design Pipeline
Refactored class-based architecture for maintainability
"""

__version__ = "2.0.0"

# Declare explicit ownership of ColabDesign patching for ariax-formers' optional
# .pth autoloader so PartialCraft's --no-ariax-formers / AFM_DISABLE lifecycle
# cannot be bypassed or double-patched when ariax-formers is installed.
__ariax_formers_explicit_api__ = 1
__ariax_formers_explicit_api_targets__ = ("colabdesign",)

# Names are resolved on first attribute access rather than at import time. Importing
# `src.design`, or `RosettaScorer` from `src.scoring`, pulls in PyRosetta, which is
# licensed and not on PyPI, so importing them here made `from src.config import
# TargetSettings` fail on any machine without it -- including the hosted test runner,
# where it kept the whole configuration suite out of CI.
_EXPORTS = {
    "SettingsManager": ".config",
    "DesignPaths": ".config",
    "TargetSettings": ".config",
    "AdvancedSettings": ".config",
    "FilterSettings": ".config",
    "TrajectorySettings": ".config",
    "BinderDesigner": ".design",
    "TrajectoryGenerator": ".design",
    "SequenceAnalyzer": ".analysis",
    "StructureAnalyzer": ".analysis",
    "RosettaScorer": ".scoring",
    "FreeScorer": ".scoring",
    "make_scorer": ".scoring",
    "DataFrameManager": ".utils",
    "FileManager": ".utils",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    return getattr(import_module(module, __name__), name)


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
