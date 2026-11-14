"""Scoring modules for interface analysis and filtering

This module provides a small compatibility shim: older code expected an
`InterfaceScorer` symbol. The implementation was renamed to `RosettaScorer`.
Export both names so imports like `from src.scoring import InterfaceScorer`
continue to work.
"""

from .filters import FilterEngine
from .rosetta_scorer import RosettaScorer

# Backwards-compatibility: some modules import InterfaceScorer. Alias it to
# the current RosettaScorer implementation so those imports don't fail.
InterfaceScorer = RosettaScorer

__all__ = ["FilterEngine", "InterfaceScorer", "RosettaScorer"]
