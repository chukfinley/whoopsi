"""algokit — wearable scoring algorithms, one package per algorithm.

Import `algokit.algos` to populate the registry, then use
`algokit.core.registry` to look algorithms up by name.
"""
from .core import registry, types  # noqa: F401

__all__ = ["registry", "types"]
