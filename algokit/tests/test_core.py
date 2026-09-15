"""Core contract tests: types, baselines, metrics, registry."""
import numpy as np
import pytest

from algokit.core.baseline import EwmaBaseline
from algokit.core.metrics import compare_sleep_wake, compare_stages
from algokit.core.types import Hypnogram


def test_baseline_is_quiet_until_it_has_seen_enough():
    b = EwmaBaseline(alpha=0.2, min_observations=5)
    for x in [10.0, 11.0, 9.0]:
        assert b.observe(x) is None
    for x in [10.5, 9.5, 10.2, 10.1]:
        b.observe(x)
    assert b.ready
    assert b.z(10.0) is not None


def test_baseline_z_reacts_to_an_outlier():
    b = EwmaBaseline(alpha=0.2, min_observations=3)
    for x in [50.0, 51.0, 49.0, 50.5, 49.5]:
        b.observe(x)
    high = b.z(70.0)
    low = b.z(30.0)
    assert high > 0 and low < 0


def test_hypnogram_durations_and_efficiency():
    h = Hypnogram(0, 60, ["wake"] * 10 + ["light"] * 60 + ["deep"] * 20 + ["rem"] * 10)
    d = h.durations_min()
    assert d == {"wake": 10.0, "light": 60.0, "deep": 20.0, "rem": 10.0}
    assert h.total_sleep_min() == 90.0
    assert h.efficiency() == pytest.approx(90.0)


def test_hypnogram_resample_preserves_span():
    h = Hypnogram(0, 30, ["light"] * 120)
    r = h.resample(60)
    assert len(r) == 60
    assert r.epoch_s == 60


def test_compare_stages_perfect_match():
    stages = ["wake", "light", "deep", "rem"] * 20
    h = Hypnogram(0, 60, stages)
    a = compare_stages(h, h)
    assert a.accuracy == pytest.approx(1.0)
    assert a.kappa == pytest.approx(1.0)


def test_compare_sleep_wake_collapses_stages():
    truth = Hypnogram(0, 60, ["deep"] * 50 + ["wake"] * 50)
    pred = Hypnogram(0, 60, ["light"] * 50 + ["wake"] * 50)
    a = compare_sleep_wake(pred, truth)
    assert a.accuracy == pytest.approx(1.0)
    assert a.sensitivity == pytest.approx(1.0)
    assert a.specificity == pytest.approx(1.0)


def test_registry_lists_both_kinds():
    import algokit.algos  # noqa: F401
    from algokit.core import registry
    assert "geniemax" in registry.daily()
    assert "cole_kripke" in registry.staging()
