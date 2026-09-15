"""The ground-truth extractor is the measuring stick, so it gets its own tests.

It is validated for real against Whoop's own stage totals (0.9-1.9 min MAE per
stage over 278 nights); these cover the parsing helpers around that.
"""
from datetime import date

from algokit.core.whoop_truth import (PLOT_STAGE, _clock_to_min, _stage_minutes,
                                      load_hypnogram)


def test_clock_parsing_handles_am_pm():
    assert _clock_to_min("12:47 AM") == 47
    assert _clock_to_min("11:00 PM") == 23 * 60
    assert _clock_to_min("6:33 AM") == 6 * 60 + 33
    assert _clock_to_min("nonsense") is None


def test_plot_ids_map_to_our_stage_names():
    assert PLOT_STAGE["SWS_SLEEP"] == "deep"
    assert PLOT_STAGE["REM_SLEEP"] == "rem"
    assert PLOT_STAGE["LIGHT_SLEEP"] == "light"
    assert PLOT_STAGE["AWAKE"] == "wake"


def test_missing_plots_yield_no_hypnogram():
    assert load_hypnogram({}, date(2026, 5, 1)) is None


def test_stage_minutes_of_empty_document_is_empty():
    assert _stage_minutes({}) == {}


def test_stage_minutes_parses_the_zone_tile():
    doc = {"last_night": {"sections": [{"items": [{"content": {"card_content": [
        {}, {}, {"content": {"heart_rate_zones": [
            {"id": "AWAKE", "bar_graph_tile_time_display": "0:33"},
            {"id": "LIGHT_SLEEP", "bar_graph_tile_time_display": "3:24"},
            {"id": "SWS_SLEEP", "bar_graph_tile_time_display": "1:25"},
            {"id": "REM_SLEEP", "bar_graph_tile_time_display": "1:03"},
        ]}}]}}]}]}}
    assert _stage_minutes(doc) == {"wake": 33.0, "light": 204.0, "deep": 85.0, "rem": 63.0}
