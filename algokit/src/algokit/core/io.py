"""The thin bridge from what is already on disk to `Samples` / `GroundTruth`.

Deliberately minimal: this toolkit is about algorithms, not about reading
devices. Nothing here decodes a packet or talks to a band — it reads the
sensor table this repo already maintains and Whoop's own published numbers,
and hands back the canonical types.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from collections import OrderedDict

from .cache import disk_cached, source_fingerprint
from .types import GroundTruth, Samples

# In-process memo for sample windows. Bounded on purpose: one night is roughly
# 28k rows, so an unbounded dict grows with the dataset and eventually gets the
# process killed on a machine that is doing other work. The disk cache behind
# it makes a miss cheap, so a small window is enough.
_SAMPLE_MEMO_MAX = 6
_SAMPLE_MEMO: "OrderedDict[tuple, Samples]" = OrderedDict()
_GT_MEMO: dict = {}


def _memo_get(key):
    if key in _SAMPLE_MEMO:
        _SAMPLE_MEMO.move_to_end(key)
        return _SAMPLE_MEMO[key]
    return None


def _memo_put(key, value) -> None:
    _SAMPLE_MEMO[key] = value
    _SAMPLE_MEMO.move_to_end(key)
    while len(_SAMPLE_MEMO) > _SAMPLE_MEMO_MAX:
        _SAMPLE_MEMO.popitem(last=False)

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_DB = REPO_ROOT / "algorithms" / "data" / "raw" / "whoop_unified.db"
DEFAULT_GT = REPO_ROOT / "algorithms" / "data" / "whoop_ground_truth" / "all_days.json"

# Deep-dive payloads are the richer source: they carry an epoch-level
# hypnogram, not just stage totals. Newest directory wins; all_days.json is the
# fallback for when the payloads are not around.
DEEP_DIVE_DIRS = (
    REPO_ROOT / "whoop_backup" / "deep_dive",
    REPO_ROOT / "algorithms" / "whoop_backup" / "deep_dive",
)

# CANONICAL CLOCK
# ---------------
# The sensor table stores *local wall-clock* seconds, not true UTC epochs: a
# row written at 23:10 Berlin carries the epoch of 23:10 UTC. Whoop's payloads
# quote local wall clock too. So the whole toolkit works in one axis — "local
# wall clock, counted as if it were UTC" — and only formats for display at the
# very edge. Mixing a real timezone in here is what silently shifts a night by
# one or two hours depending on daylight saving.
LOCAL_TZ = timezone.utc


def load_samples(start_ts: int, end_ts: int, db_path: Path | None = None,
                 use_cache: bool = True) -> Samples:
    """Sensor rows in [start_ts, end_ts) as canonical Samples.

    Windows repeat constantly (same nights, many algorithms, many processes),
    and each one is a scan of a multi-gigabyte sqlite file, so the decoded
    result is cached on disk keyed by the window plus the database identity.
    """
    db = Path(db_path or DEFAULT_DB)
    if not db.exists():
        raise FileNotFoundError(f"sensor db not found: {db}")
    if use_cache:
        key = (int(start_ts), int(end_ts), source_fingerprint(db))
        hit = _memo_get(key)
        if hit is not None:
            return hit
        out = disk_cached("samples", *key,
                          compute=lambda: _load_samples_uncached(start_ts, end_ts, db))
        _memo_put(key, out)
        return out
    return _load_samples_uncached(start_ts, end_ts, db)


def _load_samples_uncached(start_ts: int, end_ts: int, db: Path) -> Samples:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        df = pd.read_sql_query(
            "SELECT timestamp, heartRate, rrCount, rr1Ms, rr2Ms, rr3Ms, "
            "accelX, accelY, accelZ, gyro, spo2Percent, skin_temp "
            "FROM sensor_records WHERE timestamp >= ? AND timestamp < ? "
            "ORDER BY timestamp",
            con, params=(int(start_ts), int(end_ts)))
    finally:
        con.close()
    if df.empty:
        return Samples(pd.DataFrame(columns=list(Samples.COLUMNS)))

    # Malformed packets leak garbage floats (values around 1e38). Anything
    # outside a plausible g-range is not a reading, it is a decode artefact.
    ax, ay, az = (df[c].astype(float).where(df[c].abs() <= 16.0, np.nan)
                  for c in ("accelX", "accelY", "accelZ"))
    mag = np.sqrt(ax ** 2 + ay ** 2 + az ** 2)
    gyro = df.gyro.astype(float)
    gyro = gyro.where(gyro.abs() <= 4000.0, np.nan)
    out = pd.DataFrame({
        "ts": df.timestamp.astype(np.int64),
        "hr": df.heartRate.astype(float).where(df.heartRate > 25, np.nan),
        "movement": (mag - 1.0).where(np.isfinite(mag), np.nan).astype(float),
        "gyro": gyro,
        "spo2": df.spo2Percent.astype(float).where(df.spo2Percent > 0, np.nan),
        "skin_temp": df.skin_temp.astype(float).where(df.skin_temp > 0, np.nan),
    })

    rows = []
    for col in ("rr1Ms", "rr2Ms", "rr3Ms"):
        m = (df[col] > 200) & (df[col] < 2500)
        if m.any():
            rows.append(pd.DataFrame({"ts": df.timestamp[m].astype(np.int64),
                                      "rr_ms": df[col][m].astype(float)}))
    rr = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["ts", "rr_ms"])
    return Samples(out, rr)


def day_bounds(day: date, tz=LOCAL_TZ) -> tuple[int, int]:
    start = datetime(day.year, day.month, day.day, tzinfo=tz)
    return int(start.timestamp()), int((start + timedelta(days=1)).timestamp())


def night_bounds(day: date, tz=LOCAL_TZ,
                 from_hour: int = 20, to_hour: int = 12) -> tuple[int, int]:
    """Search window for the sleep that *ended* on `day`: 20:00 the evening
    before through 12:00 on the day itself."""
    prev = day - timedelta(days=1)
    start = datetime(prev.year, prev.month, prev.day, from_hour, tzinfo=tz)
    end = datetime(day.year, day.month, day.day, to_hour, tzinfo=tz)
    return int(start.timestamp()), int(end.timestamp())


def _num(v) -> float | None:
    if v is None or v == "--" or v == "":
        return None
    s = str(v).strip().replace("%", "")
    try:
        return float(s)
    except ValueError:
        return None


def _hhmm_to_min(v) -> float | None:
    if not v or v == "--":
        return None
    s = str(v).strip()
    if ":" not in s:
        return None
    h, m = s.split(":", 1)
    try:
        return float(h) * 60.0 + float(m)
    except ValueError:
        return None


def load_ground_truth(path: Path | None = None,
                      prefer_deep_dive: bool = True) -> dict[date, GroundTruth]:
    """Whoop's own numbers, keyed by date. This is the reference, not an input:
    no algorithm in this toolkit is allowed to read it."""
    if path is None and prefer_deep_dive:
        # Parsing 289 deep-dive payloads takes seconds; callers do it per
        # request, so memoise in-process and persist across processes.
        dirs = [d for d in DEEP_DIVE_DIRS if d.exists()]
        fp = source_fingerprint(*[f for d in dirs for f in sorted(d.glob("*.json"))])
        if fp in _GT_MEMO:
            return _GT_MEMO[fp]

        def _build() -> dict:
            from .whoop_truth import load_dir
            merged: dict[date, GroundTruth] = {}
            for d in dirs:
                for day, gt in load_dir(d).items():
                    # a later directory only fills gaps, never overwrites
                    merged.setdefault(day, gt)
            return dict(sorted(merged.items()))

        merged = disk_cached("ground_truth", fp, compute=_build)
        if merged:
            _GT_MEMO[fp] = merged
            return merged

    p = Path(path or DEFAULT_GT)
    if not p.exists():
        raise FileNotFoundError(f"ground truth not found: {p}")
    raw = json.loads(p.read_text())
    out: dict[date, GroundTruth] = {}
    for k, v in raw.items():
        try:
            d = datetime.strptime(k, "%Y-%m-%d").date()
        except ValueError:
            continue
        stages = v.get("sleep_stages") or {}
        stage_min = {}
        for name, key in (("wake", "awake_time"), ("light", "light_time"),
                          ("deep", "deep_time"), ("rem", "rem_time")):
            m = _hhmm_to_min(stages.get(key))
            if m is not None:
                stage_min[name] = m
        out[d] = GroundTruth(
            day=d,
            recovery=_num(v.get("recovery")),
            strain=_num(v.get("strain")),
            sleep_score=_num(v.get("sleep_score")),
            hrv_ms=_num(v.get("hrv_ms")),
            rhr_bpm=_num(v.get("rhr_bpm")),
            resp_rate=_num(v.get("resp_rate")),
            efficiency=_num(v.get("efficiency")),
            stage_min=stage_min,
        )
    return out


def available_days(db_path: Path | None = None, min_records: int = 20000) -> list[date]:
    """Days with enough sensor coverage to be worth scoring."""
    db = Path(db_path or DEFAULT_DB)
    return disk_cached("available_days", min_records, source_fingerprint(db),
                       compute=lambda: _available_days_uncached(db, min_records))


def _available_days_uncached(db: Path, min_records: int) -> list[date]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT date(timestamp,'unixepoch','+1 hour') AS d, COUNT(*) c "
            "FROM sensor_records WHERE timestamp > 1700000000 "
            "GROUP BY d HAVING c >= ? ORDER BY d", (min_records,)).fetchall()
    finally:
        con.close()
    return [datetime.strptime(r[0], "%Y-%m-%d").date() for r in rows]


def load_raw_night(start_ts: int, end_ts: int, db_path: Path | None = None,
                   use_cache: bool = True) -> pd.DataFrame:
    """Sensor rows shaped the way `algorithms/data/db_loader.py` shapes them.

    The algorithms already in `algorithms/` were trained on that exact frame
    (column names included), so wrapping them means handing them the same
    thing rather than a translated version of it. Canonical `Samples` stay the
    interface for anything written against this toolkit; this is the bridge for
    what already exists.
    """
    db = Path(db_path or DEFAULT_DB)
    if not db.exists():
        raise FileNotFoundError(f"sensor db not found: {db}")
    if not use_cache:
        return _load_raw_night_uncached(start_ts, end_ts, db)
    key = (int(start_ts), int(end_ts), source_fingerprint(db))
    return disk_cached("raw_night", *key,
                       compute=lambda: _load_raw_night_uncached(start_ts, end_ts, db))


def _load_raw_night_uncached(start_ts: int, end_ts: int, db: Path) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        df = pd.read_sql_query(
            "SELECT timestamp, heartRate, rrCount, rr1Ms, rr2Ms, rr3Ms, "
            "accelX, accelY, accelZ, gyro, spo2Percent, skin_temp "
            "FROM sensor_records WHERE timestamp >= ? AND timestamp < ? "
            "ORDER BY timestamp",
            con, params=(int(start_ts), int(end_ts)))
    finally:
        con.close()
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "hr", "rr_count", "rr1_ms", "rr2_ms",
                                     "acc_x", "acc_y", "acc_z", "movement", "gyro",
                                     "spo2", "skin_temp", "date"])

    def finite(col: str, limit: float):
        v = df[col].astype(float)
        return v.where(np.isfinite(v) & (v.abs() <= limit), 0.0)

    ax, ay, az = finite("accelX", 16.0), finite("accelY", 16.0), finite("accelZ", 16.0)
    mag = np.sqrt(ax ** 2 + ay ** 2 + az ** 2)
    rr = lambda c: df[c].where((df[c] > 200) & (df[c] < 2500), np.nan).astype(float)

    out = pd.DataFrame({
        "timestamp": df.timestamp.astype(np.int64),
        "hr": df.heartRate.astype(float),
        "rr_count": df.rrCount.fillna(0).astype(int),
        "rr1_ms": rr("rr1Ms"),
        "rr2_ms": rr("rr2Ms"),
        "acc_x": ax, "acc_y": ay, "acc_z": az,
        "movement": (mag - 1.0).where(np.isfinite(mag), 0.0).astype(float),
        "gyro": finite("gyro", 4000.0),
        "spo2": df.spo2Percent.astype(float).where(df.spo2Percent > 0, np.nan),
        "skin_temp": df.skin_temp.astype(float).where(df.skin_temp > 0, np.nan),
    })
    out["date"] = pd.to_datetime(out.timestamp, unit="s", utc=True).dt.date
    return out

