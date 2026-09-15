"""Variants of algo12.

Each variant reuses the shipped algo12 model and changes exactly one thing
after it, so a difference in the score is attributable to that one change. None
of them retrains: a retrain was measured to be not worth it for the levers
found so far (the RHR definition differs from Whoop's by a near-constant
7.0 bpm, standard deviation 1.5 bpm across nights, which a tree ensemble
absorbs during training anyway).
"""
from .ensemble import Algo12Ensemble  # noqa: F401
from .edges import Algo12Edges  # noqa: F401
from .tuned import Algo12Tuned  # noqa: F401
from .context import Algo12Context  # noqa: F401

__all__ = ["Algo12Ensemble", "Algo12Edges", "Algo12Tuned", "Algo12Context"]
