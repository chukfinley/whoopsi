"""Whoop's own numbers, straight out of the deep-dive payloads.

The deep-dive JSON is the app's UI response, so the data is buried in plot
structures rather than offered as a clean series. Two things come out of it:

  * the daily scores (recovery, strain, sleep score, HRV, RHR, respiration)
  * an **epoch-level hypnogram**, reconstructed from the sleep plot

The hypnogram is the valuable part. Each sleep stage is its own plot whose
segments are contiguous runs of that stage. Every point carries a normalised
`position_x` and a clock time in `data_scrubber_details`, so a linear fit over
all points converts x -> wall clock (residual well under a minute in practice).
Rasterising the segments then reproduces Whoop's own stage minutes to within a
few minutes, which is how this extractor is validated.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from datetime import date as date_cls
from pathlib import Path

import json
import numpy as np

from .types import GroundTruth, Hypnogram, Stage

# Same canonical clock as core.io: local wall clock counted as if UTC, so the
# reconstructed hypnogram lines up with the sensor table without a DST fudge.
LOCAL_TZ = timezone.utc

PLOT_STAGE: dict[str, Stage] = {
    "REM_SLEEP": "rem",
    "SWS_SLEEP": "deep",
    "LIGHT_SLEEP": "light",
    "AWAKE": "wake",
}
# The stage tile lists its bars in this order.
ZONE_ORDER: tuple[Stage, ...] = ("wake", "light", "deep", "rem")

MAX_GAP_FILL_MIN = 5


def _clock_to_min(s: str) -> int | None:
    try:
        t = datetime.strptime(s.strip().upper().replace(" ", " "), "%I:%M %p")
    except ValueError:
        return None
    return t.hour * 60 + t.minute


def _sleep_plots(doc: dict) -> list[dict]:
    try:
        return (doc["last_night"]["sections"][0]["items"][0]["content"]
                   ["card_content"][0]["content"]["plots"])
    except (KeyError, IndexError, TypeError):
        return []


def _time_axis(plots: list[dict]):
    """Fit minutes-since-midnight-of-the-first-point against position_x."""
    pts: list[tuple[float, int]] = []
    for p in plots:
        for seg in p.get("plot", {}).get("segments", []):
            for pt in seg.get("points", []):
                ds = pt.get("data_scrubber_details") or {}
                clk = ds.get("secondary_contextual_display")
                x = pt.get("position_x")
                if clk is None or x is None:
                    continue
                m = _clock_to_min(clk)
                if m is not None:
                    pts.append((float(x), m))
    if len(pts) < 10:
        return None
    pts.sort()
    xs = [p[0] for p in pts]
    mins = [p[1] for p in pts]
    # unwrap midnight: the clock only ever goes forward across the night
    off, absolute = 0, []
    for i, m in enumerate(mins):
        if i and m < mins[i - 1] - 60:
            off += 1
        absolute.append(m + off * 1440)
    slope, intercept = np.polyfit(np.array(xs), np.array(absolute, dtype=float), 1)
    return float(intercept), float(slope), mins[0]


def load_hypnogram(doc: dict, day: date_cls, epoch_s: int = 60) -> Hypnogram | None:
    plots = _sleep_plots(doc)
    axis = _time_axis(plots)
    if axis is None:
        return None
    intercept, slope, first_min = axis

    def minute_at(x: float) -> float:
        return intercept + slope * x

    intervals: list[tuple[float, float, Stage]] = []
    for p in plots:
        pl = p.get("plot", {})
        stage = PLOT_STAGE.get(pl.get("id"))
        if stage is None:
            continue
        for seg in pl.get("segments", []):
            xs = [pt["position_x"] for pt in seg.get("points", [])
                  if pt.get("position_x") is not None]
            if not xs:
                continue
            a, b = minute_at(min(xs)), minute_at(max(xs))
            if b <= a:            # single-point segment = one minute of that stage
                b = a + 1.0
            intervals.append((a, b, stage))
    if not intervals:
        return None

    intervals.sort()
    start_min = int(round(min(i[0] for i in intervals)))
    end_min = int(round(max(i[1] for i in intervals)))
    n = max(0, end_min - start_min)
    if n == 0:
        return None
    grid: list[Stage | None] = [None] * n
    for a, b, stage in intervals:
        for i in range(max(0, int(round(a)) - start_min), min(n, int(round(b)) - start_min)):
            grid[i] = stage

    # close short holes between two segments of the same stage
    i = 0
    while i < n:
        if grid[i] is not None:
            i += 1
            continue
        j = i
        while j < n and grid[j] is None:
            j += 1
        prev_s = grid[i - 1] if i > 0 else None
        next_s = grid[j] if j < n else None
        if prev_s is not None and (j - i) <= MAX_GAP_FILL_MIN:
            fill = prev_s if prev_s == next_s or next_s is None else prev_s
            for k in range(i, j):
                grid[k] = fill
        i = j

    stages: list[Stage] = [g if g is not None else "wake" for g in grid]

    # absolute start: `first_min` belongs to the evening before when the night
    # starts before midnight.
    night_start_min = start_min
    base_day = day - timedelta(days=1) if night_start_min >= 1440 or first_min >= 12 * 60 else day
    anchor = datetime(base_day.year, base_day.month, base_day.day, tzinfo=LOCAL_TZ)
    start_ts = int(anchor.timestamp()) + night_start_min * 60
    if base_day == day - timedelta(days=1) and night_start_min < 12 * 60:
        start_ts += 0  # already on the previous day's clock

    hyp = Hypnogram(start_ts, 60, stages)
    return hyp if epoch_s == 60 else hyp.resample(epoch_s)


def _score_gauges(doc: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    keys = {"SLEEP_SCORE_GAUGE": "sleep_score",
            "RECOVERY_SCORE_GAUGE": "recovery",
            "STRAIN_SCORE_GAUGE": "strain"}
    for block in ("sleep", "recovery", "strain"):
        for section in doc.get(block, {}).get("sections", []) or []:
            for item in section.get("items", []) or []:
                c = item.get("content") or {}
                if item.get("type") == "SCORE_GAUGE" and c.get("id") in keys:
                    try:
                        out[keys[c["id"]]] = float(c["score_display"])
                    except (ValueError, TypeError, KeyError):
                        pass
                if item.get("type") == "CONTRIBUTORS_TILE":
                    for metric in c.get("metrics", []) or []:
                        mid = metric.get("id", "") or ""
                        try:
                            val = float(metric.get("status"))
                        except (ValueError, TypeError):
                            continue
                        if "HRV" in mid:
                            out["hrv_ms"] = val
                        elif "RHR" in mid:
                            out["rhr_bpm"] = val
                        elif "RESPIRATORY" in mid:
                            out["resp_rate"] = val
    return out


def _stage_minutes(doc: dict) -> dict[str, float]:
    try:
        zones = (doc["last_night"]["sections"][0]["items"][0]["content"]
                    ["card_content"][2]["content"]["heart_rate_zones"])
    except (KeyError, IndexError, TypeError):
        return {}
    out: dict[str, float] = {}
    for z in zones:
        stage = PLOT_STAGE.get(z.get("id"))
        disp = z.get("bar_graph_tile_time_display")
        if not stage or not disp or ":" not in str(disp):
            continue
        h, m = str(disp).split(":", 1)
        try:
            out[stage] = float(h) * 60 + float(m)
        except ValueError:
            pass
    return out


def load_file(path: Path, with_hypnogram: bool = True) -> GroundTruth | None:
    p = Path(path)
    try:
        day = datetime.strptime(p.stem, "%Y-%m-%d").date()
    except ValueError:
        return None
    try:
        doc = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    s = _score_gauges(doc)
    gt = GroundTruth(
        day=day,
        recovery=s.get("recovery"),
        strain=s.get("strain"),
        sleep_score=s.get("sleep_score"),
        hrv_ms=s.get("hrv_ms"),
        rhr_bpm=s.get("rhr_bpm"),
        resp_rate=s.get("resp_rate"),
        stage_min=_stage_minutes(doc),
    )
    if with_hypnogram:
        try:
            gt.hypnogram = load_hypnogram(doc, day)
        except Exception:
            gt.hypnogram = None
    if gt.hypnogram is not None:
        total = gt.hypnogram.durations_min()
        in_bed = sum(total.values())
        gt.efficiency = 100.0 * gt.hypnogram.total_sleep_min() / in_bed if in_bed else None
    return gt


def load_dir(directory: Path, with_hypnogram: bool = True) -> dict[date_cls, GroundTruth]:
    out: dict[date_cls, GroundTruth] = {}
    for f in sorted(Path(directory).glob("*.json")):
        gt = load_file(f, with_hypnogram)
        if gt is not None:
            out[gt.day] = gt
    return out
