"""The UI is fed by precompute, so its payloads must be valid JSON and its
stage encoding must round-trip."""
import json
import math

import pytest

from algokit.core.precompute import CHAR_STAGE, STAGE_CHAR, encode, jsonable
from algokit.core.types import Hypnogram, STAGES


def test_stage_encoding_round_trips():
    stages = list(STAGES) * 5
    h = Hypnogram(0, 60, stages)
    enc = encode(h)
    back = [CHAR_STAGE[c] for c in enc["stages"]]
    assert back == stages


def test_encode_reports_durations_and_efficiency():
    h = Hypnogram(0, 60, ["wake"] * 10 + ["light"] * 90)
    e = encode(h)
    assert e["tst_min"] == pytest.approx(90.0)
    assert e["efficiency"] == pytest.approx(90.0)
    assert e["durations"]["wake"] == pytest.approx(10.0)


def test_jsonable_strips_nan_and_infinity():
    """json.dumps writes bare NaN, which browsers reject as invalid JSON —
    the page then fails to parse rather than showing a gap."""
    payload = {"a": float("nan"), "b": [1.0, float("inf")], "c": {"d": float("-inf")}}
    clean = jsonable(payload)
    assert clean["a"] is None
    assert clean["b"][1] is None
    assert clean["c"]["d"] is None
    text = json.dumps(clean, allow_nan=False)
    assert "NaN" not in text and "Infinity" not in text


def test_jsonable_leaves_real_numbers_alone():
    assert jsonable({"x": 1.5, "y": [2, 3]}) == {"x": 1.5, "y": [2, 3]}


def test_stage_char_map_covers_every_stage():
    assert set(STAGE_CHAR) == set(STAGES)
    assert len(set(STAGE_CHAR.values())) == len(STAGES)
