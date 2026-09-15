"""Exponentially-weighted rolling baseline + z-score.

Shared because nearly every readiness model works on "how far is today from
your normal", not on absolute values. Update rule (West's incremental EWMA
variance), matching GenieMax docs/HOW-IT-WORKS.md section 4:

    delta = x - mu
    mu    <- mu + alpha*delta
    var   <- (1-alpha) * (var + alpha*delta^2)
    z     = (x - mu_before) / sqrt(var_before)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class EwmaBaseline:
    alpha: float = 1.0 / 14.0
    min_observations: int = 7

    mu: float = field(default=0.0)
    var: float = field(default=0.0)
    n: int = field(default=0)

    @property
    def ready(self) -> bool:
        return self.n >= self.min_observations

    @property
    def sigma(self) -> float:
        return math.sqrt(max(self.var, 0.0))

    def z(self, x: float) -> float | None:
        """z-score of x against the baseline *before* folding x in.

        Returns None until `min_observations` values have been seen, so
        callers can grey out a score instead of trusting noise.
        """
        if not self.ready or self.sigma <= 1e-9:
            return None
        return (x - self.mu) / self.sigma

    def update(self, x: float) -> None:
        if x is None or not math.isfinite(x):
            return
        if self.n == 0:
            self.mu = x
            self.var = 0.0
            self.n = 1
            return
        delta = x - self.mu
        self.mu += self.alpha * delta
        self.var = (1.0 - self.alpha) * (self.var + self.alpha * delta * delta)
        self.n += 1

    def observe(self, x: float) -> float | None:
        """z-score first, then fold in. The usual call for streaming days."""
        z = self.z(x)
        self.update(x)
        return z


@dataclass
class BaselineSet:
    """A named bundle of baselines, so an algorithm can keep one per metric."""

    alpha: float = 1.0 / 14.0
    min_observations: int = 7
    _b: dict[str, EwmaBaseline] = field(default_factory=dict)

    def get(self, key: str) -> EwmaBaseline:
        if key not in self._b:
            self._b[key] = EwmaBaseline(self.alpha, self.min_observations)
        return self._b[key]

    def observe(self, key: str, x: float | None) -> float | None:
        if x is None:
            return None
        return self.get(key).observe(float(x))
