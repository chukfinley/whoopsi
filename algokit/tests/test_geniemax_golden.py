"""Golden vectors for the GenieMax formulas.

Upstream pins its math with golden-vector tests; these mirror that idea. The
numbers here are computed from the published formulas by hand, so a refactor
that changes a constant fails loudly.
"""
import math

import numpy as np
import pytest

from algokit.algos.geniemax import energy, fitness, hrv, recovery, strain, zones


def test_rmssd_sdnn_known_series():
    rr = np.array([800.0, 820.0, 810.0, 840.0, 830.0])
    # diffs: 20, -10, 30, -10 -> sum sq = 400+100+900+100 = 1500, /(5-1) = 375
    assert hrv.rmssd(rr) == pytest.approx(math.sqrt(375.0))
    mean = rr.mean()
    expect = math.sqrt(float(np.sum((rr - mean) ** 2)) / len(rr))
    assert hrv.sdnn(rr) == pytest.approx(expect)


def test_poincare_identity():
    rr = np.array([800.0, 820.0, 810.0, 840.0, 830.0, 815.0, 805.0])
    res = hrv.analyse(rr)
    assert res.sd1 == pytest.approx(res.rmssd / math.sqrt(2.0))
    assert res.sd2 == pytest.approx(math.sqrt(2 * res.sdnn ** 2 - res.sd1 ** 2))


def test_rr_artefact_filter_drops_impossible_beats():
    rr = np.array([800.0, 60.0, 810.0, 5000.0, 820.0])
    assert hrv.clean_rr(rr).max() <= hrv.RR_MAX_MS
    assert hrv.clean_rr(rr).min() >= hrv.RR_MIN_MS


def test_tanaka_karvonen_uth():
    assert zones.hr_max(30) == pytest.approx(208 - 0.7 * 30)
    hrmax = zones.hr_max(30)
    assert float(zones.hr_reserve(hrmax, 50, hrmax)) == pytest.approx(1.0)
    assert float(zones.hr_reserve(50, 50, hrmax)) == pytest.approx(0.0)
    assert zones.vo2max(hrmax, 50) == pytest.approx(15.3 * hrmax / 50)


def test_banister_trimp_male_female_differ():
    m = float(strain.trimp_increment(0.5, 1.0, "male"))
    f = float(strain.trimp_increment(0.5, 1.0, "female"))
    assert m == pytest.approx(1.0 * 0.5 * 0.64 * math.exp(1.92 * 0.5))
    assert f == pytest.approx(1.0 * 0.5 * 0.86 * math.exp(1.67 * 0.5))
    assert m != f


def test_day_strain_is_bounded_and_monotonic():
    assert strain.day_strain(0.0) == 0.0
    assert 0.0 < strain.day_strain(50.0) < strain.day_strain(500.0) <= 21.0
    assert strain.day_strain(1e9) == pytest.approx(21.0, abs=1e-6)


def test_load_decay_constants():
    assert strain.K_FITNESS == pytest.approx(math.exp(-1 / 42))
    assert strain.K_FATIGUE == pytest.approx(math.exp(-1 / 7))


def test_recovery_sign_convention():
    """High HRV lifts recovery; high resting HR and respiration drop it."""
    base = recovery.recovery(0.0, 0.0, 0.0, 0.0)
    assert base == pytest.approx(50.0)
    assert recovery.recovery(2.0, 0.0, 0.0, 0.0) > base
    assert recovery.recovery(0.0, 2.0, 0.0, 0.0) < base
    assert recovery.recovery(0.0, 0.0, 2.0, 0.0) < base
    assert recovery.recovery(0.0, 0.0, 0.0, 2.0) > base


def test_recovery_needs_at_least_one_known_input():
    assert recovery.recovery(None, None, None, None) is None


def test_keytel_and_bmr():
    hr, w, a = 120.0, 75.0, 30.0
    expect = (-55.0969 + 0.6309 * hr + 0.1988 * w + 0.2017 * a) / 4.184
    assert float(energy.keytel_kcal_per_min(hr, w, a, "male")) == pytest.approx(expect)
    assert energy.bmr_mifflin(75, 178, 30, "male") == pytest.approx(10 * 75 + 6.25 * 178 - 5 * 30 + 5)
    assert energy.bmr_mifflin(75, 178, 30, "female") == pytest.approx(10 * 75 + 6.25 * 178 - 5 * 30 - 161)
    assert energy.bmr_katch(60) == pytest.approx(370 + 21.6 * 60)


def test_hr_trust_weight_clamps():
    assert float(energy.hr_trust_weight(0.1)) == 0.0
    assert float(energy.hr_trust_weight(0.9)) == 1.0
    assert float(energy.hr_trust_weight(0.40)) == pytest.approx(0.5)


def test_fitness_age_moves_the_right_way():
    young = fitness.vo2_age(55, "male")
    old = fitness.vo2_age(35, "male")
    assert young < old
