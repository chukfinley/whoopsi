"""Algorithm NOOP — the NOOP app's own scoring engine, ported to Python.

This is a FAITHFUL PORT of the app's Dart analytics
(``noop/flutter_app/lib/analytics/*.dart``), which are themselves faithful
ports of the Kotlin ``com.noop.analytics`` package. The Dart files are the
source of truth for every constant/formula reproduced here:

    hrv_analyzer.dart   -> HrvAnalyzer   (RMSSD + range/Malik cleaning)
    baselines.dart      -> Baselines     (per-metric EWMA centre + spread)
    recovery_scorer.dart-> RecoveryScorer(resting HR + Charge logistic)
    strain_scorer.dart  -> StrainScorer  (Tanaka HRmax, Edwards TRIMP -> Effort)
    sleep_stager.dart   -> SleepStager   (HR-driven window + wake/light/deep/rem)
    engines.dart        -> rest/stress/sleep-need scorers
    daily_pipeline.dart -> DailyPipeline  (the per-day orchestration)

The scores it produces:
    - Charge  (Recovery, 0-100)          -> algo dict "recovery"
    - Rest    (Sleep performance, 0-100) -> algo dict "sleep_score"
    - Effort  (day strain, 0-100)        -> algo dict "strain"   [NOTE: 0-100,
                                            NOT Whoop's 0-21 scale — this is the
                                            app's native strain scale]
    - resting HR / RMSSD / sleep stages  -> algo dict "rhr"/"hrv"/"sleep"

Personal baselines are rolling EWMA state on the :class:`NoopEngine` instance;
create one engine and feed it days oldest -> newest (as ``analyze_all.py``
does), so day N is scored against the wearer's history up to day N-1.

Input is one calendar day's sensor rows (the same ``day_df`` the other engines
receive). Like the app's ``DailyPipeline`` (which groups the real capture by
local calendar day and self-detects the sleep window inside it), the NOOP
stager finds its own overnight low-HR bout within that day's samples — it does
not use the fixed 20:00->12:00 heuristic.

Pure port: only ``math``/``numpy``. Column adaptation vs the app: the app's
``movement`` is |accel| in g (~1.0 at rest) and it derives motion as
``|movement - 1.0|``; the whoop DB ``movement`` column is ALREADY
``|sqrt(ax^2+ay^2+az^2) - 1.0|`` (deviation from 1 g), so it is used directly.
"""

from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

# ---------------------------------------------------------------------------
# HrvAnalyzer  (port of hrv_analyzer.dart)
# ---------------------------------------------------------------------------

RR_MIN_MS = 300.0
RR_MAX_MS = 2000.0
HRV_MIN_BEATS = 20
ECTOPIC_THRESHOLD = 0.20
ECTOPIC_WINDOW_RADIUS = 2


def _median(values: List[float]) -> float:
    """Median of a list (Dart HrvAnalyzer.median; 0.0 for empty)."""
    n = len(values)
    if n == 0:
        return 0.0
    s = sorted(values)
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def _range_filter(rr: List[float]) -> List[float]:
    return [x for x in rr if RR_MIN_MS <= x <= RR_MAX_MS]


def _reject_ectopic(nn: List[float]) -> List[float]:
    """Malik-style centered-median ectopic rejection (radius 2 -> 5-beat win)."""
    if len(nn) <= ECTOPIC_WINDOW_RADIUS:
        return nn
    kept: List[float] = []
    n = len(nn)
    for i in range(n):
        lo = max(0, i - ECTOPIC_WINDOW_RADIUS)
        hi = min(n - 1, i + ECTOPIC_WINDOW_RADIUS)
        neighbours = [nn[j] for j in range(lo, hi + 1) if j != i]
        if len(neighbours) < 2:
            kept.append(nn[i])
            continue
        med = _median(neighbours)
        if med <= 0:
            kept.append(nn[i])
            continue
        deviation = abs(nn[i] - med) / med
        if deviation <= ECTOPIC_THRESHOLD:
            kept.append(nn[i])
        # else: drop as ectopic
    return kept


def _clean_rr(rr: List[float]) -> List[float]:
    return _reject_ectopic(_range_filter(rr))


def _rmssd_raw(nn: List[float]) -> Optional[float]:
    """Task Force (1996) RMSSD over clean NN intervals (ms)."""
    if len(nn) < 2:
        return None
    sum_sq = 0.0
    cnt = 0
    for i in range(1, len(nn)):
        d = nn[i] - nn[i - 1]
        sum_sq += d * d
        cnt += 1
    if cnt < 1:
        return None
    return math.sqrt(sum_sq / cnt)


def hrv_rmssd(raw_rr: List[float]) -> Optional[float]:
    """Full HrvAnalyzer.analyzeRaw RMSSD: range + ectopic clean, >=20 beats."""
    clean = _clean_rr(list(raw_rr))
    if len(clean) < HRV_MIN_BEATS:
        return None
    return _rmssd_raw(clean)


# ---------------------------------------------------------------------------
# Baselines  (port of baselines.dart)
# ---------------------------------------------------------------------------

# (min_val, max_val, floor_spread)
_BASELINE_CONFIGS = {
    "hrv": (5.0, 250.0, 5.0),
    "resting_hr": (30.0, 120.0, 2.0),
    "resp": (4.0, 40.0, 0.5),
    "skin_temp": (20.0, 42.0, 0.3),
}
_CENTER_HALF_LIFE = 14.0
_SPREAD_HALF_LIFE = 21.0
_EARLY_ADAPT_NIGHTS = 8
_YOUNG_CENTER_HALF_LIFE = 3.0


def _lambda(half_life: float) -> float:
    return 1.0 - math.pow(0.5, 1.0 / half_life)


class BaselineState:
    """Per-metric rolling EWMA centre + abs-dev spread (port of BaselineState).

    status: "calibrating" | "provisional" | "trusted" | "stale".
    ``usable`` == provisional or trusted.
    """

    def __init__(self):
        self.baseline = 0.0
        self.spread = 0.0
        self.n_valid = 0
        self.nights_since_update = 0
        self.status = "calibrating"

    @property
    def usable(self) -> bool:
        return self.status in ("provisional", "trusted")

    def update(self, metric: str, value: Optional[float]) -> None:
        cfg = _BASELINE_CONFIGS.get(metric, (0.0, 1e9, 0.1))
        min_val, max_val, floor_spread = cfg

        if value is None or value < min_val or value > max_val:
            self.nights_since_update += 1
            if self.n_valid >= 14 and self.nights_since_update > 14:
                self.status = "stale"
            return

        if self.n_valid == 0:
            self.baseline = value
            self.spread = floor_spread
            self.n_valid = 1
            self.nights_since_update = 0
            self.status = "calibrating"
            return

        young = self.n_valid < _EARLY_ADAPT_NIGHTS
        center_hl = _YOUNG_CENTER_HALF_LIFE if young else _CENTER_HALF_LIFE
        lam = _lambda(center_hl)
        lam_s = _lambda(_SPREAD_HALF_LIFE)
        band = 2.5 if young else 1.0

        # Outlier gate (suspended in young phase).
        if (not young) and abs(value - self.baseline) > 5 * self.spread:
            self.n_valid += 1  # seen, not folded
            self.nights_since_update = 0
            return

        lo = self.baseline - 3 * self.spread * band
        hi = self.baseline + 3 * self.spread * band
        clamped = min(max(value, lo), hi)
        self.baseline = lam * clamped + (1 - lam) * self.baseline
        self.spread = max(
            floor_spread,
            lam_s * abs(value - self.baseline) + (1 - lam_s) * self.spread,
        )
        self.n_valid += 1
        self.nights_since_update = 0

        if self.n_valid < 4:
            self.status = "calibrating"
        elif self.n_valid < 14:
            self.status = "provisional"
        else:
            self.status = "trusted"


def _z_from_state(value: float, s: BaselineState) -> float:
    return (value - s.baseline) / max(1.253 * s.spread, 1e-9)


def _z_raw(value: float, mean: float, spread: float) -> float:
    return (value - mean) / max(1.253 * spread, 1e-9)


# ---------------------------------------------------------------------------
# RecoveryScorer  (port of recovery_scorer.dart / engines.dart recoveryScore)
# ---------------------------------------------------------------------------

W_HRV = 0.55
W_RHR = 0.20
W_RESP = 0.05
W_SLEEP = 0.15
W_SKIN = 0.05
SKIN_TEMP_DEV_SCALE = 1.0
LOGISTIC_K = 1.6
LOGISTIC_Z0 = -0.20
POPULATION_MEAN = 58.0
SLEEP_PERF_CENTER = 0.85
SLEEP_PERF_SCALE = 0.12

RESTING_HR_WINDOW_S = 5 * 60
RESTING_HR_MIN_BIN_SAMPLES = 5
ROBUST_RESTING_HR_MIN_SAMPLES = 30
RESTING_HR_MIN_PLAUSIBLE_BPM = 25.0


def _percentile_sorted(sorted_vals: List[float], pct: float) -> float:
    """numpy-style linear-interpolated percentile over a sorted, non-empty list."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def resting_hr_robust(ts: np.ndarray, bpm: np.ndarray, start: int, end: int) -> Optional[int]:
    """Mean of P25 and median of in-window sleep HR (>30 bpm). Port of
    RecoveryScorer.restingHRRobust."""
    mask = (ts >= start) & (ts <= end) & (bpm > 30)
    vals = np.sort(bpm[mask]).tolist()
    if not vals:
        return None
    median = _percentile_sorted(vals, 50.0)
    if len(vals) < ROBUST_RESTING_HR_MIN_SAMPLES:
        return int(round(median))
    p25 = _percentile_sorted(vals, 25.0)
    return int(round((p25 + median) / 2.0))


def resting_hr(ts: np.ndarray, bpm: np.ndarray, start: int, end: int) -> Optional[int]:
    """5-min bin-min resting floor with #686 artifact hardening. Port of
    RecoveryScorer.restingHR."""
    mask = (ts >= start) & (ts <= end)
    seg_ts = ts[mask]
    seg_bpm = bpm[mask]
    if seg_ts.size == 0:
        return None

    means: List[float] = []
    qualified: List[float] = []
    t = start
    while t < end:
        bin_end = t + RESTING_HR_WINDOW_S
        bmask = (seg_ts >= t) & (seg_ts < bin_end)
        count = int(bmask.sum())
        if count > 0:
            mean = float(seg_bpm[bmask].mean())
            means.append(mean)
            if count >= RESTING_HR_MIN_BIN_SAMPLES and mean >= RESTING_HR_MIN_PLAUSIBLE_BPM:
                qualified.append(mean)
        t += RESTING_HR_WINDOW_S

    if qualified:
        floor = min(qualified)
    elif means:
        floor = min(means)
    else:
        floor = float(seg_bpm.mean())
    return int(round(floor))


def recovery(hrv, rhr, resp, hrv_base: BaselineState, rhr_base_usable: Optional[BaselineState],
             resp_base_usable: Optional[BaselineState], sleep_perf, skin_temp_dev,
             hrv_baseline_usable: bool) -> Optional[float]:
    """Z-score + logistic Charge in [0, 100]. Port of RecoveryScorer.recovery.

    Cold-start gate: returns None when the HRV baseline is not yet usable.
    RHR & resp are 'lower is better' (z of mean-value); skin temp is a symmetric
    penalty; sleep is centered at SLEEP_PERF_CENTER.
    """
    if not hrv_baseline_usable:
        return None

    terms = []  # (z, weight)
    terms.append((_z_raw(hrv, hrv_base.baseline, hrv_base.spread), W_HRV))
    if rhr_base_usable is not None:
        terms.append((_z_raw(rhr_base_usable.baseline, rhr, rhr_base_usable.spread), W_RHR))
    if resp is not None and resp_base_usable is not None:
        terms.append((_z_raw(resp_base_usable.baseline, resp, resp_base_usable.spread), W_RESP))
    if sleep_perf is not None:
        terms.append(((sleep_perf - SLEEP_PERF_CENTER) / SLEEP_PERF_SCALE, W_SLEEP))
    if skin_temp_dev is not None:
        terms.append((-abs(skin_temp_dev) / SKIN_TEMP_DEV_SCALE, W_SKIN))

    if not terms:
        return None
    total_weight = sum(w for _, w in terms)
    if total_weight <= 0.0:
        return None
    weighted_sum = sum(z * w for z, w in terms)
    z = weighted_sum / total_weight
    score = 100.0 / (1.0 + math.exp(-LOGISTIC_K * (z - LOGISTIC_Z0)))
    return max(0.0, min(100.0, score))


# ---------------------------------------------------------------------------
# StrainScorer  (port of strain_scorer.dart)
# ---------------------------------------------------------------------------

STRAIN_MIN_READINGS = 600
STRAIN_MIN_SPARSE_READINGS = 20
STRAIN_MIN_SPAN_SECONDS = 600
STRAIN_MAX = 100.0
STRAIN_DENOMINATOR = 7201.0
STRAIN_FALLBACK_SAMPLE_MIN = 1.0 / 60.0
# (%HRR threshold, weight), highest-first
_EDWARDS_ZONES = [(90.0, 5), (80.0, 4), (70.0, 3), (60.0, 2), (50.0, 1)]


def tanaka_hrmax(age: float) -> float:
    return 208.0 - 0.7 * age


def _zone_weight(bpm: float, resting: float, hr_reserve: float) -> int:
    pct = (bpm - resting) / hr_reserve * 100.0
    for threshold, weight in _EDWARDS_ZONES:
        if pct >= threshold:
            return weight
    return 0


def _sample_duration_minutes(ts: np.ndarray) -> float:
    if ts.size < 2:
        return STRAIN_FALLBACK_SAMPLE_MIN
    delta_s = abs(float(ts[1]) - float(ts[0]))
    return delta_s / 60.0 if delta_s > 0 else STRAIN_FALLBACK_SAMPLE_MIN


def strain_effort(ts: np.ndarray, bpm: np.ndarray, max_hr: float,
                  resting: float) -> Optional[float]:
    """Edwards-TRIMP Effort in [0, 100]. Port of StrainScorer.strain (Edwards).

    Returns None if the sample gate fails (fewer than 600 samples AND under
    600 s of coverage) or HRR <= 0.
    """
    n = int(bpm.size)
    if n >= STRAIN_MIN_READINGS:
        enough = True
    elif n >= STRAIN_MIN_SPARSE_READINGS:
        span = int(ts.max() - ts.min()) if ts.size else 0
        enough = span >= STRAIN_MIN_SPAN_SECONDS
    else:
        enough = False
    if not enough or max_hr <= resting:
        return None

    sample_dur = _sample_duration_minutes(ts)
    hr_reserve = max_hr - resting
    weighted = 0
    for b in bpm:
        weighted += _zone_weight(float(b), resting, hr_reserve)
    trimp = weighted * sample_dur
    if trimp <= 0:
        return 0.0
    value = STRAIN_MAX * math.log(trimp + 1.0) / math.log(STRAIN_DENOMINATOR)
    return round(value * 100) / 100.0


# ---------------------------------------------------------------------------
# engines.dart — Rest / sleep-need / Stress
# ---------------------------------------------------------------------------


def sleep_need_min(imported: Optional[float], history_min: List[float]) -> float:
    if imported is not None and imported > 0:
        return imported
    if not history_min:
        return 480.0
    return max(450.0, sum(history_min) / len(history_min))


def rest_score(asleep_sec: float, need_sec: float, efficiency01: float,
               deep_sec: float, rem_sec: float,
               consistency01: Optional[float] = None) -> Optional[float]:
    """Sleep performance ("Rest", 0-100). Port of engines.dart restScore."""
    if asleep_sec <= 0:
        return None
    duration = min(100.0, asleep_sec / need_sec * 100.0)
    efficiency = min(100.0, max(0.0, efficiency01 * 100.0))

    restorative_share = (deep_sec + rem_sec) / asleep_sec
    deep_adequacy = min(1.0, max(0.0, (deep_sec / asleep_sec) / 0.13))
    deep_factor = 0.5 + 0.5 * deep_adequacy
    restorative = min(100.0, restorative_share / 0.50 * 100.0) * deep_factor

    consistency = min(100.0, max(0.0, (consistency01 if consistency01 is not None else 0.5) * 100.0))

    rest = 0.50 * duration + 0.20 * efficiency + 0.20 * restorative + 0.10 * consistency
    return round(rest, 2)


def stress_score(today_rhr: float, mean_rhr: float, sd_rhr: float,
                 today_hrv: float, mean_hrv: float, sd_hrv: float) -> float:
    """Stress (0-3). Port of engines.dart stressScore."""
    raw = 0.0
    if sd_rhr > 1e-6:
        raw += (today_rhr - mean_rhr) / sd_rhr
    if sd_hrv > 1e-6:
        raw += (mean_hrv - today_hrv) / sd_hrv
    return min(3.0, max(0.0, 3.0 / (1.0 + math.exp(-raw))))


# ---------------------------------------------------------------------------
# SleepStager  (port of sleep_stager.dart)
# ---------------------------------------------------------------------------

EPOCH_SEC = 30
_MIN_WINDOW_EPOCHS = 240  # ~2h
_MOVE_WAKE = 0.12
_MAX_GAP_EPOCHS = 20  # ~10 min
_HR_SLEEP_MARGIN = 13.0
_HR_WAKE_MARGIN = 12.0

# stage constants
_AWAKE, _LIGHT, _DEEP, _REM = "awake", "light", "deep", "rem"


class SleepResult:
    __slots__ = (
        "start_ts", "end_ts", "in_bed_sec", "asleep_sec", "awake_sec",
        "light_sec", "deep_sec", "rem_sec", "efficiency", "resp_rate",
        "disturbances", "hypnogram",
    )

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def _longest_bout(flags: List[bool], n: int):
    """Longest run of True bridging <=_MAX_GAP_EPOCHS False. Earliest-longest wins."""
    best_lo = None
    best_hi = None
    i = 0
    while i < n:
        if not flags[i]:
            i += 1
            continue
        last_true = i
        j = i + 1
        while j < n:
            if flags[j]:
                last_true = j
                j += 1
            else:
                gap = 0
                while j < n and not flags[j]:
                    gap += 1
                    j += 1
                if gap > _MAX_GAP_EPOCHS or j >= n:
                    break
        length = last_true - i + 1
        if best_lo is None or length > (best_hi - best_lo + 1):
            best_lo = i
            best_hi = last_true
        i = last_true + 1
    if best_lo is None:
        return None
    return (best_lo, best_hi)


def _std(xs: List[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mean = sum(xs) / len(xs)
    v = sum((x - mean) ** 2 for x in xs) / len(xs)
    return math.sqrt(v)


def _estimate_resp_rate(epoch_hr, epoch_mv, lo: int, hi: int) -> Optional[float]:
    hr = []
    for i in range(lo, hi + 1):
        h = epoch_hr[i]
        if h is not None and epoch_mv[i] <= _MOVE_WAKE:
            hr.append(h)
    span = hi - lo + 1
    if len(hr) < 20 or len(hr) < span * 0.4:
        return None
    sm = [0.0] * len(hr)
    for i in range(len(hr)):
        a = hr[i - 1] if i > 0 else hr[0]
        b = hr[i]
        c = hr[i + 1] if i < len(hr) - 1 else hr[i]
        sm[i] = (a + b + c) / 3.0
    peaks = 0
    rising = False
    amp = _std(sm)
    min_delta = max(0.3, amp * 0.25)
    for i in range(1, len(sm)):
        d = sm[i] - sm[i - 1]
        if d > min_delta:
            rising = True
        elif d < -min_delta and rising:
            peaks += 1
            rising = False
    if peaks < 3:
        return None
    minutes = (len(hr) * EPOCH_SEC) / 60.0
    if minutes <= 0:
        return None
    rate = peaks / minutes
    return min(22.0, max(8.0, rate))


def detect_sleep(epoch_ts: List[int], epoch_hr: List[Optional[float]],
                 epoch_mv: List[float], day_hr_min: Optional[float]) -> Optional[SleepResult]:
    """Port of SleepStager.detect — HR-driven window + staging."""
    n = len(epoch_ts)
    if n < _MIN_WINDOW_EPOCHS:
        return None
    if len(epoch_hr) != n or len(epoch_mv) != n:
        return None

    hr_floor = day_hr_min if day_hr_min is not None else math.inf
    if not math.isfinite(hr_floor):
        for h in epoch_hr:
            if h is not None and h < hr_floor:
                hr_floor = h
    if not math.isfinite(hr_floor):
        hr_floor = 50.0

    sleepy = [
        (epoch_hr[i] is not None and epoch_hr[i] <= hr_floor + _HR_SLEEP_MARGIN)
        for i in range(n)
    ]

    win = _longest_bout(sleepy, n)
    if win is None:
        return None
    lo, hi = win
    if hi - lo + 1 < _MIN_WINDOW_EPOCHS:
        return None
    while lo < hi and not sleepy[lo]:
        lo += 1
    while hi > lo and not sleepy[hi]:
        hi -= 1
    if hi - lo + 1 < _MIN_WINDOW_EPOCHS:
        return None

    start_ts = epoch_ts[lo]
    end_ts = epoch_ts[hi] + EPOCH_SEC

    hr_sum = 0.0
    hr_cnt = 0
    for i in range(lo, hi + 1):
        h = epoch_hr[i]
        if h is not None and sleepy[i]:
            hr_sum += h
            hr_cnt += 1
    baseline = hr_sum / hr_cnt if hr_cnt > 0 else hr_floor
    win_len = hi - lo + 1
    deep_band = hr_floor + _HR_SLEEP_MARGIN * 0.5
    rem_band = baseline + 3.0

    stages = [_LIGHT] * win_len
    for i in range(lo, hi + 1):
        k = i - lo
        h = epoch_hr[i]
        mv = epoch_mv[i]
        night_frac = k / (win_len - 1) if win_len > 1 else 0.0
        if h is None or h > baseline + _HR_WAKE_MARGIN:
            stages[k] = _LIGHT if h is None else _AWAKE
        elif mv >= _MOVE_WAKE * 4 and h > baseline:
            stages[k] = _AWAKE
        elif h <= deep_band and night_frac < 0.65:
            stages[k] = _DEEP
        elif h >= rem_band and night_frac > 0.35:
            stages[k] = _REM
        else:
            stages[k] = _LIGHT

    # Merge consecutive same-stage epochs into segments.
    hypnogram = []  # (start_ts, duration_sec, stage)
    seg_start_rel = 0
    for k in range(1, win_len + 1):
        at_end = k == win_len
        if at_end or stages[k] != stages[k - 1]:
            seg_ts = epoch_ts[lo + seg_start_rel]
            seg_end = end_ts if at_end else epoch_ts[lo + k]
            hypnogram.append((seg_ts, seg_end - seg_ts, stages[seg_start_rel]))
            seg_start_rel = k

    light_sec = deep_sec = rem_sec = awake_sec = disturbances = 0
    for _ts, dur, stage in hypnogram:
        if stage == _LIGHT:
            light_sec += dur
        elif stage == _DEEP:
            deep_sec += dur
        elif stage == _REM:
            rem_sec += dur
        elif stage == _AWAKE:
            awake_sec += dur
            disturbances += 1

    in_bed_sec = end_ts - start_ts
    asleep_sec = light_sec + deep_sec + rem_sec
    efficiency = asleep_sec / in_bed_sec if in_bed_sec > 0 else 0.0
    resp_rate = _estimate_resp_rate(epoch_hr, epoch_mv, lo, hi)

    return SleepResult(
        start_ts=start_ts, end_ts=end_ts, in_bed_sec=in_bed_sec,
        asleep_sec=asleep_sec, awake_sec=awake_sec, light_sec=light_sec,
        deep_sec=deep_sec, rem_sec=rem_sec, efficiency=efficiency,
        resp_rate=resp_rate, disturbances=disturbances, hypnogram=hypnogram,
    )


# ---------------------------------------------------------------------------
# DailyPipeline  (port of daily_pipeline.dart) — the NoopEngine
# ---------------------------------------------------------------------------

_EMPTY_SLEEP = {
    "total_min": 0, "sleep_min": 0, "efficiency": 0,
    "deep_pct": 0, "light_pct": 0, "rem_pct": 0, "awake_pct": 0,
    "deep_min": 0, "light_min": 0, "rem_min": 0, "awake_min": 0,
}


def _np_percentile(sorted_vals: np.ndarray, pct: float) -> float:
    if sorted_vals.size == 0:
        return 0.0
    if sorted_vals.size == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (sorted_vals.size - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, sorted_vals.size - 1)
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo))


class NoopEngine:
    """The NOOP app's scoring engine (Charge / Rest / Effort / RHR / RMSSD).

    Rolling per-metric EWMA baselines persist on this instance across calls, so
    each day is scored against the wearer's history up to the previous day —
    exactly like the app's ``DailyPipeline``. Feed days oldest -> newest.

    Usage::

        engine = NoopEngine(age=30)
        for day in sorted(days):
            algo = engine.analyze_day(df[df["date"] == day])  # or None
    """

    NAME = "NOOP app"
    ID = "algo_noop"

    def __init__(self, age: int = 30, tz_offset_hours: int = 1):
        self.age = age
        self._tz_offset_sec = tz_offset_hours * 3600
        self._hrv_base = BaselineState()
        self._rhr_base = BaselineState()
        self._resp_base = BaselineState()
        self._rhr_hist: List[float] = []
        self._hrv_hist: List[float] = []
        self._sleep_min_hist: List[float] = []

    # -- helpers -----------------------------------------------------------

    def _hhmm(self, ts: int) -> str:
        secs = (ts + self._tz_offset_sec) % 86400
        return f"{secs // 3600:02d}:{(secs % 3600) // 60:02d}"

    def _build_epochs(self, ts: np.ndarray, hr: np.ndarray, mv: np.ndarray):
        """Port of DailyPipeline._buildEpochs. `mv` is ALREADY the deviation from
        1 g (whoop DB movement column), so no `-1.0` is subtracted."""
        if ts.size == 0:
            return [], [], []
        e = EPOCH_SEC
        start = int(ts[0]) - (int(ts[0]) % e)
        end = int(ts[-1])
        n_bins = ((end - start) // e) + 1
        sum_hr = np.zeros(n_bins)
        cnt_hr = np.zeros(n_bins, dtype=np.int64)
        sum_mv = np.zeros(n_bins)
        cnt_mv = np.zeros(n_bins, dtype=np.int64)

        b_idx = ((ts - start) // e).astype(np.int64)
        valid = (b_idx >= 0) & (b_idx < n_bins)
        b_idx = b_idx[valid]
        hr_v = hr[valid]
        mv_v = mv[valid]

        hr_pos = hr_v > 0
        np.add.at(sum_hr, b_idx[hr_pos], hr_v[hr_pos])
        np.add.at(cnt_hr, b_idx[hr_pos], 1)
        # movement: NaN-safe; whoop movement is the |accel-1g| deviation directly
        mv_finite = np.isfinite(mv_v)
        np.add.at(sum_mv, b_idx[mv_finite], mv_v[mv_finite])
        np.add.at(cnt_mv, b_idx[mv_finite], 1)

        raw_motion: List[Optional[float]] = [
            (sum_mv[b] / cnt_mv[b]) if cnt_mv[b] > 0 else None for b in range(n_bins)
        ]
        sampled = np.sort(np.array([m for m in raw_motion if m is not None]))
        quiet = _np_percentile(sampled, 10) if sampled.size else 0.0

        epoch_ts: List[int] = []
        epoch_hr: List[Optional[float]] = []
        epoch_mv: List[float] = []
        for b in range(n_bins):
            epoch_ts.append(start + b * e)
            epoch_hr.append((sum_hr[b] / cnt_hr[b]) if cnt_hr[b] > 0 else None)
            m = raw_motion[b]
            epoch_mv.append(5.0 if m is None else max(0.0, m - quiet))
        return epoch_ts, epoch_hr, epoch_mv

    @staticmethod
    def _mean(xs: List[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    @staticmethod
    def _sd(xs: List[float]) -> float:
        if len(xs) < 2:
            return 0.0
        m = sum(xs) / len(xs)
        v = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
        return math.sqrt(v)

    def _sleep_summary(self, s: SleepResult) -> dict:
        in_bed = s.in_bed_sec
        return {
            "total_min": round(in_bed / 60),
            "sleep_min": round(s.asleep_sec / 60),
            "efficiency": round(s.efficiency * 100, 1),
            "deep_pct": round(s.deep_sec / in_bed * 100, 1) if in_bed > 0 else 0,
            "light_pct": round(s.light_sec / in_bed * 100, 1) if in_bed > 0 else 0,
            "rem_pct": round(s.rem_sec / in_bed * 100, 1) if in_bed > 0 else 0,
            "awake_pct": round(s.awake_sec / in_bed * 100, 1) if in_bed > 0 else 0,
            "deep_min": round(s.deep_sec / 60),
            "light_min": round(s.light_sec / 60),
            "rem_min": round(s.rem_sec / 60),
            "awake_min": round(s.awake_sec / 60),
        }

    def _phases(self, s: SleepResult, epoch_ts, epoch_hr) -> List[dict]:
        """Sample the hypnogram every 5 min into dashboard phase points."""
        if not s.hypnogram:
            return []
        # quick epoch-hr lookup for the "hr" field
        hr_by_ts = {epoch_ts[i]: epoch_hr[i] for i in range(len(epoch_ts))}
        phases = []
        seg_idx = 0
        step = 300
        t = s.start_ts
        while t < s.end_ts:
            while (seg_idx < len(s.hypnogram) - 1 and
                   t >= s.hypnogram[seg_idx][0] + s.hypnogram[seg_idx][1]):
                seg_idx += 1
            # nearest epoch hr
            e_ts = t - (t % EPOCH_SEC)
            h = hr_by_ts.get(e_ts)
            phases.append({
                "time": self._hhmm(t),
                "phase": s.hypnogram[seg_idx][2],
                "hr": round(float(h), 1) if h is not None else 0,
            })
            t += step
        return phases

    # -- main --------------------------------------------------------------

    def analyze_day(self, day_df) -> Optional[dict]:
        """Score one calendar day; update rolling baselines. Returns the
        dashboard algo dict (id ``algo_noop``) or None if there's no wear.

        ``day_df`` needs columns: ``timestamp`` (unix s), ``hr``, ``movement``,
        and RR columns (``rr1_ms`` / optionally ``rr2_ms``, ``rr3_ms``).
        """
        if day_df is None or len(day_df) == 0:
            return None

        ts_all = day_df["timestamp"].to_numpy().astype(np.int64)
        hr_all = day_df["hr"].to_numpy().astype(float)
        mv_all = (day_df["movement"].to_numpy().astype(float)
                  if "movement" in day_df.columns else np.zeros(len(day_df)))

        order = np.argsort(ts_all, kind="stable")
        ts_all, hr_all, mv_all = ts_all[order], hr_all[order], mv_all[order]

        hr_pos = hr_all > 0
        ts_hr = ts_all[hr_pos]
        bpm = hr_all[hr_pos]
        if bpm.size < 60:  # essentially no wear this day
            return None

        day_hr_min = _np_percentile(np.sort(bpm), 5)

        epoch_ts, epoch_hr, epoch_mv = self._build_epochs(ts_all, hr_all, mv_all)
        sleep = detect_sleep(epoch_ts, epoch_hr, epoch_mv, day_hr_min)

        hrv = None
        resp = None
        sleep_perf = None
        rhr = None
        sleep_record = None
        phases: List[dict] = []
        sleep_summary = dict(_EMPTY_SLEEP)

        if sleep is not None:
            rhr = (resting_hr_robust(ts_hr, bpm, sleep.start_ts, sleep.end_ts)
                   or resting_hr(ts_hr, bpm, sleep.start_ts, sleep.end_ts))
            # RMSSD over real beat-to-beat RR inside the window.
            rr_cols = [c for c in ("rr1_ms", "rr2_ms", "rr3_ms") if c in day_df.columns]
            rr: List[float] = []
            if rr_cols:
                df_ts = day_df["timestamp"].to_numpy().astype(np.int64)
                dmask = (df_ts >= sleep.start_ts) & (df_ts <= sleep.end_ts)
                for c in rr_cols:
                    vals = day_df[c].to_numpy(dtype=float)[dmask]
                    rr.extend(float(v) for v in vals if np.isfinite(v) and v > 0)
            hrv = hrv_rmssd(rr) if rr else None
            resp = sleep.resp_rate
            sleep_perf = sleep.efficiency
            sleep_summary = self._sleep_summary(sleep)
            phases = self._phases(sleep, epoch_ts, epoch_hr)

        # -- Charge: score against history, THEN fold tonight in --------------
        hrv_usable = self._hrv_base.usable
        if hrv is not None and rhr is not None:
            rec = recovery(
                hrv=hrv,
                rhr=float(rhr),
                resp=resp,
                hrv_base=self._hrv_base,
                rhr_base_usable=self._rhr_base if self._rhr_base.usable else None,
                resp_base_usable=self._resp_base if self._resp_base.usable else None,
                sleep_perf=sleep_perf,
                skin_temp_dev=None,
                hrv_baseline_usable=hrv_usable,
            )
            charge = rec if rec is not None else POPULATION_MEAN
        else:
            charge = POPULATION_MEAN

        if hrv is not None:
            self._hrv_base.update("hrv", hrv)
        if rhr is not None:
            self._rhr_base.update("resting_hr", float(rhr))
        if resp is not None:
            self._resp_base.update("resp", resp)

        # -- Effort (day strain, 0..100) over the full day's HR ---------------
        rest_hr_for_strain = float(rhr) if rhr is not None else 60.0
        max_hr = tanaka_hrmax(float(self.age))
        effort = strain_effort(ts_hr, bpm, max_hr, rest_hr_for_strain)
        if effort is None:
            effort = 0.0

        # -- Rest (sleep performance 0..100) ----------------------------------
        rest = 0.0
        if sleep is not None and sleep.asleep_sec > 0:
            need_min = sleep_need_min(None, self._sleep_min_hist)
            r = rest_score(
                asleep_sec=float(sleep.asleep_sec),
                need_sec=need_min * 60.0,
                efficiency01=sleep.efficiency,
                deep_sec=float(sleep.deep_sec),
                rem_sec=float(sleep.rem_sec),
                consistency01=0.7,
            )
            rest = r if r is not None else 0.0

        # -- Stress (0..100) from trailing baselines --------------------------
        stress100 = 0.0
        if (len(self._rhr_hist) >= 7 and len(self._hrv_hist) >= 7
                and rhr is not None and hrv is not None):
            w = min(30, min(len(self._rhr_hist), len(self._hrv_hist)))
            rh = self._rhr_hist[-w:]
            hv = self._hrv_hist[-w:]
            stress = stress_score(
                today_rhr=float(rhr), mean_rhr=self._mean(rh), sd_rhr=self._sd(rh),
                today_hrv=hrv, mean_hrv=self._mean(hv), sd_hrv=self._sd(hv),
            )
            stress100 = min(100.0, max(0.0, stress / 3.0 * 100.0))

        # Update trailing histories AFTER stress (needs history-excluding-today).
        if rhr is not None:
            self._rhr_hist.append(float(rhr))
        if hrv is not None:
            self._hrv_hist.append(hrv)
        if sleep is not None:
            self._sleep_min_hist.append(sleep.asleep_sec / 60.0)

        return {
            "name": self.NAME,
            "id": self.ID,
            "recovery": int(round(charge)),
            "sleep_score": int(round(rest)),
            "strain": round(effort, 1),  # Effort on the app's native 0-100 scale
            "stress": round(stress100, 1),
            "sleep": sleep_summary,
            "phases": phases,
            "hrv": round(hrv, 1) if hrv is not None else 0,
            "rhr": round(float(rhr), 1) if rhr is not None else 0,
            "resp": round(resp, 1) if resp is not None else 0,
        }
