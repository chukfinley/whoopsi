"""Actigraphy scorers: published weights and rescoring behaviour."""
import numpy as np

from algokit.algos.actigraphy.scoring import (COLE_KRIPKE_WEIGHTS, cole_kripke,
                                              sadeh, webster_rescore)


def test_cole_kripke_weights_are_the_published_ones():
    assert list(COLE_KRIPKE_WEIGHTS) == [404, 598, 326, 441, 1408, 508, 350]


def test_cole_kripke_calls_stillness_sleep_and_motion_wake():
    assert cole_kripke(np.zeros(60)).all()
    assert not cole_kripke(np.full(60, 5000.0)).any()


def test_sadeh_calls_stillness_sleep():
    assert sadeh(np.zeros(60)).all()


def test_webster_flips_sleep_that_follows_a_long_wake_bout():
    s = np.array([False] * 20 + [True] * 20)
    out = webster_rescore(s)
    # after >=15 min of wake the first 4 minutes of sleep are rescored wake
    assert not out[20] and not out[21] and not out[22] and not out[23]


def test_webster_removes_a_short_sleep_island():
    s = np.array([False] * 25 + [True] * 5 + [False] * 25)
    out = webster_rescore(s)
    assert not out.any()


def test_webster_keeps_a_long_sleep_bout():
    s = np.array([False] * 5 + [True] * 300 + [False] * 5)
    out = webster_rescore(s)
    assert out.sum() > 250
