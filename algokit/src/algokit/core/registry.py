"""Name -> algorithm registry. Each algorithm package registers itself on
import; `algokit.algos` imports every package so the registry is complete."""
from __future__ import annotations

from typing import Callable, Iterator, TypeVar

from .base import Algorithm, DailyScoreAlgorithm, SleepStageAlgorithm

_REGISTRY: dict[str, type[Algorithm]] = {}

T = TypeVar("T", bound=Algorithm)


def register(cls: type[T]) -> type[T]:
    """Class decorator. Registers under `cls.name`."""
    name = getattr(cls, "name", None)
    if not name or name == "unnamed":
        raise ValueError(f"{cls.__qualname__} must set a class-level `name`")
    if name in _REGISTRY and _REGISTRY[name] is not cls:
        raise ValueError(f"duplicate algorithm name: {name!r}")
    _REGISTRY[name] = cls
    return cls


def get(name: str, **kwargs) -> Algorithm:
    if name not in _REGISTRY:
        raise KeyError(f"unknown algorithm {name!r}; have: {', '.join(sorted(_REGISTRY))}")
    return _REGISTRY[name](**kwargs)


def names() -> list[str]:
    return sorted(_REGISTRY)


def all_classes() -> Iterator[type[Algorithm]]:
    yield from (_REGISTRY[n] for n in names())


def daily() -> list[str]:
    return [n for n in names() if issubclass(_REGISTRY[n], DailyScoreAlgorithm)]


def staging() -> list[str]:
    return [n for n in names() if issubclass(_REGISTRY[n], SleepStageAlgorithm)]
