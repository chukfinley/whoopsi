"""Trends module — cross-day aggregation (weeks/months) over ALL day reports.

Runs once at the end of the pipeline, AFTER every per-day report is built.

  compute_all(reports: list[dict]) -> dict   (NOT the per-day compute(ctx))

Everything here is derived from OUR raw-computed per-day results. Whoop values
are pulled in only for the accuracy summary (comparison-only, never an input to
our numbers). Output is one JSON-serializable dict:

    {
      "n_days": int,
      "date_range": {"start": str|None, "end": str|None},
      "timeseries": { metric: [ {date, value}, ... ] },     # ours, sorted
      "rolling":    { metric: {"ma7": [...], "ma30": [...]} },
      "monthly":    { "YYYY-MM": { metric: mean } },
      "accuracy":   { metric: {n, mae, bias, corr, within_pct, tolerance} },
      "health":     { baseline_30d, trend, fitness_proxy, age },
      "errors":     [ ... ]    # present only if something went wrong
    }

Defensive throughout: every report field is accessed with .get(), every metric
extractor is wrapped, and the top-level call never raises — on failure it
returns whatever partial result it has plus an "errors" list.
"""

from __future__ import annotations

import math


# ---------------------------------------------------------------------------
# Metric extraction
#
# Each entry maps a timeseries key -> a function (report) -> our value (float)
# or None. These are deliberately tiny and defensive so a malformed day just
# yields None for that metric rather than blowing up the whole run.
# ---------------------------------------------------------------------------

def _f(x):
    """Best-effort float; returns None for None/NaN/non-numeric."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return v


def _g(d, *keys):
    """Nested .get() walk. Returns None if any hop is missing/not-a-dict."""
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


# Our-value extractors (the time series we actually plot).
OUR_EXTRACTORS = {
    "hrv_rmssd":        lambda r: _f(_g(r, "vitals", "hrv_rmssd", "value")),
    "rhr":              lambda r: _f(_g(r, "vitals", "rhr", "value")),
    "respiratory_rate": lambda r: _f(_g(r, "vitals", "respiratory_rate", "value")),
    "spo2":             lambda r: _f(_g(r, "vitals", "spo2_mean")),
    "skin_temp":        lambda r: _f(_g(r, "vitals", "skin_temp", "mean")),
    "recovery":         lambda r: _f(_g(r, "recovery", "score")),
    "strain":           lambda r: _f(_g(r, "strain", "score")),
    "sleep_duration":   lambda r: _f(_g(r, "sleep", "duration_min")),
    "sleep_performance": lambda r: _f(_g(r, "sleep", "performance_score")),
    "sleep_efficiency": lambda r: _f(_g(r, "sleep", "efficiency_pct")),
    "stress_avg":       lambda r: _f(_g(r, "stress", "stress_avg")),
    "calories":         lambda r: _f(_g(r, "calories", "total_kcal")),
    "steps":            lambda r: _f(_g(r, "steps", "steps")),
}

# Accuracy pairs: timeseries-key -> (ours_fn, whoop_fn, tolerance).
# Tolerance defines "within tolerance" (|ours - whoop| <= tol) per metric.
ACCURACY_SPECS = {
    "hrv_rmssd": (
        lambda r: _f(_g(r, "vitals", "hrv_rmssd", "value")),
        lambda r: _f(_g(r, "vitals", "hrv_rmssd", "whoop")),
        10.0,   # ms
    ),
    "rhr": (
        lambda r: _f(_g(r, "vitals", "rhr", "value")),
        lambda r: _f(_g(r, "vitals", "rhr", "whoop")),
        5.0,    # bpm
    ),
    "respiratory_rate": (
        lambda r: _f(_g(r, "vitals", "respiratory_rate", "value")),
        lambda r: _f(_g(r, "vitals", "respiratory_rate", "whoop")),
        1.5,    # breaths/min
    ),
    "recovery": (
        lambda r: _f(_g(r, "recovery", "vs_whoop", "value")),
        lambda r: _f(_g(r, "recovery", "vs_whoop", "whoop")),
        10.0,   # score points
    ),
    "strain": (
        lambda r: _f(_g(r, "strain", "vs_whoop", "value")),
        lambda r: _f(_g(r, "strain", "vs_whoop", "whoop")),
        2.0,    # strain points (0-21 scale)
    ),
    "sleep_duration": (
        lambda r: _f(_g(r, "sleep", "vs_whoop", "duration_min", "value")),
        lambda r: _f(_g(r, "sleep", "vs_whoop", "duration_min", "whoop")),
        30.0,   # minutes
    ),
    "sleep_performance": (
        lambda r: _f(_g(r, "sleep", "vs_whoop", "performance", "value")),
        lambda r: _f(_g(r, "sleep", "vs_whoop", "performance", "whoop")),
        10.0,   # score points
    ),
    "calories": (
        lambda r: _f(_g(r, "calories", "vs_whoop", "value")),
        lambda r: _f(_g(r, "calories", "vs_whoop", "whoop")),
        300.0,  # kcal
    ),
}

# Which metrics get rolling moving averages (Whoop's monthly trend view).
ROLLING_METRICS = ["hrv_rmssd", "rhr", "recovery", "sleep_duration"]


# ---------------------------------------------------------------------------
# Small stats helpers (no numpy dependency needed here)
# ---------------------------------------------------------------------------

def _round(x, nd):
    if x is None:
        return None
    try:
        return round(float(x), nd)
    except (TypeError, ValueError):
        return None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _pearson(xs, ys):
    """Pearson correlation over paired, both-present samples."""
    pairs = [(a, b) for a, b in zip(xs, ys) if a is not None and b is not None]
    n = len(pairs)
    if n < 2:
        return None
    ax = [p[0] for p in pairs]
    ay = [p[1] for p in pairs]
    mx = sum(ax) / n
    my = sum(ay) / n
    sxx = sum((x - mx) ** 2 for x in ax)
    syy = sum((y - my) ** 2 for y in ay)
    sxy = sum((x - mx) * (y - my) for x, y in zip(ax, ay))
    denom = math.sqrt(sxx * syy)
    if denom == 0:
        return None
    return sxy / denom


def _linslope(dates_idx, vals):
    """Least-squares slope of vals vs an integer day index. Returns slope per
    day, or None if < 2 points / degenerate."""
    pairs = [(i, v) for i, v in zip(dates_idx, vals) if v is not None]
    n = len(pairs)
    if n < 2:
        return None
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / sxx


def _trend_dir(slope, eps):
    if slope is None:
        return "unknown"
    if slope > eps:
        return "rising"
    if slope < -eps:
        return "falling"
    return "stable"


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def _build_timeseries(reports):
    """metric -> [{date, value}, ...] sorted by date (only days where value
    is present)."""
    out = {}
    for metric, fn in OUR_EXTRACTORS.items():
        series = []
        for r in reports:
            date = r.get("date")
            if date is None:
                continue
            try:
                v = fn(r)
            except Exception:
                v = None
            if v is not None:
                series.append({"date": date, "value": _round(v, 2)})
        series.sort(key=lambda d: d["date"])
        out[metric] = series
    return out


def _trailing_ma(series, window):
    """Trailing simple moving average aligned to each point. series is a list
    of {date, value} already sorted. Returns [{date, value}] where value is the
    mean of up to `window` most recent points (need >= ceil(window/3) to emit,
    so early days still show a partial MA like Whoop does)."""
    vals = [d["value"] for d in series]
    dates = [d["date"] for d in series]
    min_pts = max(1, window // 3)
    out = []
    for i in range(len(series)):
        lo = max(0, i - window + 1)
        wnd = [v for v in vals[lo:i + 1] if v is not None]
        if len(wnd) >= min_pts:
            out.append({"date": dates[i], "value": _round(sum(wnd) / len(wnd), 2)})
    return out


def _build_rolling(timeseries):
    out = {}
    for metric in ROLLING_METRICS:
        series = timeseries.get(metric, [])
        out[metric] = {
            "ma7": _trailing_ma(series, 7),
            "ma30": _trailing_ma(series, 30),
        }
    return out


def _build_monthly(reports):
    """'YYYY-MM' -> {metric: mean} across all metrics for days in that month."""
    buckets = {}  # month -> metric -> [values]
    for r in reports:
        date = r.get("date")
        if not isinstance(date, str) or len(date) < 7:
            continue
        month = date[:7]
        mb = buckets.setdefault(month, {})
        for metric, fn in OUR_EXTRACTORS.items():
            try:
                v = fn(r)
            except Exception:
                v = None
            if v is not None:
                mb.setdefault(metric, []).append(v)
    out = {}
    for month in sorted(buckets):
        mb = buckets[month]
        out[month] = {
            "n_days": max((len(v) for v in mb.values()), default=0),
            **{metric: _round(_mean(vals), 2) for metric, vals in sorted(mb.items())},
        }
    return out


def _build_accuracy(reports):
    """For every metric with a vs_whoop pair: n, MAE, bias, corr, within%."""
    out = {}
    for metric, (our_fn, whoop_fn, tol) in ACCURACY_SPECS.items():
        ours, whoops = [], []
        for r in reports:
            try:
                o = our_fn(r)
                w = whoop_fn(r)
            except Exception:
                o = w = None
            if o is not None and w is not None:
                ours.append(o)
                whoops.append(w)
        n = len(ours)
        if n == 0:
            out[metric] = {
                "n": 0, "mae": None, "bias": None, "corr": None,
                "within_pct": None, "tolerance": tol,
            }
            continue
        deltas = [o - w for o, w in zip(ours, whoops)]
        mae = sum(abs(d) for d in deltas) / n
        bias = sum(deltas) / n
        within = sum(1 for d in deltas if abs(d) <= tol) / n * 100.0
        out[metric] = {
            "n": n,
            "mae": _round(mae, 2),
            "bias": _round(bias, 2),
            "corr": _round(_pearson(ours, whoops), 3),
            "within_pct": _round(within, 1),
            "tolerance": tol,
        }
    return out


def _build_health(timeseries):
    """Latest 30-day baseline of resting vitals + trend direction + a crude
    fitness proxy. Chronological age is NOT derivable from sensor data."""

    def last30(metric):
        return [d["value"] for d in timeseries.get(metric, [])[-30:]]

    hrv30 = last30("hrv_rmssd")
    rhr30 = last30("rhr")
    resp30 = last30("respiratory_rate")

    # Trend slope over the full available series, reported per-week for a more
    # intuitive number.
    def trend_of(metric, eps_per_week):
        series = timeseries.get(metric, [])
        idx = list(range(len(series)))
        vals = [d["value"] for d in series]
        slope = _linslope(idx, vals)
        per_week = slope * 7 if slope is not None else None
        return {
            "slope_per_week": _round(per_week, 3),
            "direction": _trend_dir(per_week, eps_per_week),
            "n": len([v for v in vals if v is not None]),
        }

    baseline = {
        "hrv_rmssd": _round(_mean(hrv30), 1),
        "rhr": _round(_mean(rhr30), 1),
        "respiratory_rate": _round(_mean(resp30), 1),
        "window_days": max(len(hrv30), len(rhr30), len(resp30)),
    }

    # Crude fitness proxy: higher HRV + lower RHR => fitter. Combine the two
    # baselines into a 0-100-ish heuristic (NOT calibrated, directional only):
    #   proxy = clamp( (hrv_baseline - rhr_baseline) + 50 )
    fitness_proxy = None
    if baseline["hrv_rmssd"] is not None and baseline["rhr"] is not None:
        raw = (baseline["hrv_rmssd"] - baseline["rhr"]) + 50.0
        fitness_proxy = _round(max(0.0, min(100.0, raw)), 1)

    return {
        "baseline_30d": baseline,
        "trend": {
            # rising HRV = good, falling RHR = good; eps chosen to ignore noise
            "hrv_rmssd": trend_of("hrv_rmssd", 0.5),
            "rhr": trend_of("rhr", 0.3),
            "respiratory_rate": trend_of("respiratory_rate", 0.2),
            "recovery": trend_of("recovery", 1.0),
        },
        "fitness_proxy": {
            "value": fitness_proxy,
            "method": "(HRV_baseline - RHR_baseline) + 50, clamped 0-100; "
                      "directional heuristic, not a calibrated score",
        },
        "age": None,
        "age_note": "Chronological age cannot be derived from sensor data; "
                    "it is an external input (see calories.assumptions).",
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def compute_all(reports: list[dict]) -> dict:
    errors: list[str] = []
    result: dict = {"n_days": 0, "date_range": {"start": None, "end": None}}

    try:
        reports = [r for r in (reports or []) if isinstance(r, dict)]
        result["n_days"] = len(reports)
        dates = sorted(r["date"] for r in reports if isinstance(r.get("date"), str))
        if dates:
            result["date_range"] = {"start": dates[0], "end": dates[-1]}
    except Exception as e:  # pragma: no cover - defensive
        errors.append(f"setup: {type(e).__name__}: {e}")
        reports = []

    # Each block is independently guarded so one failure can't sink the rest.
    try:
        result["timeseries"] = _build_timeseries(reports)
    except Exception as e:
        result["timeseries"] = {}
        errors.append(f"timeseries: {type(e).__name__}: {e}")

    try:
        result["rolling"] = _build_rolling(result.get("timeseries", {}))
    except Exception as e:
        result["rolling"] = {}
        errors.append(f"rolling: {type(e).__name__}: {e}")

    try:
        result["monthly"] = _build_monthly(reports)
    except Exception as e:
        result["monthly"] = {}
        errors.append(f"monthly: {type(e).__name__}: {e}")

    try:
        result["accuracy"] = _build_accuracy(reports)
    except Exception as e:
        result["accuracy"] = {}
        errors.append(f"accuracy: {type(e).__name__}: {e}")

    try:
        result["health"] = _build_health(result.get("timeseries", {}))
    except Exception as e:
        result["health"] = {}
        errors.append(f"health: {type(e).__name__}: {e}")

    if errors:
        result["errors"] = errors
    return result
