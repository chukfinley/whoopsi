"""
Sleep Phase Detection — Reverse-Engineered from Sleep as Android & Mi Health
=============================================================================

Faithful Python ports of the sleep-phase detection algorithms extracted from:

  1. **Sleep as Android** (com.urbandroid.sleep v2024+)
     - Real-time actigraphy pipeline: BaseAccelManager → ActivityAggregatorAccel
       → HighActivity.NormalizedAmplitudeBased → DeepSleepDetectorV8
     - Offline hypnogram: AdaptiveNormalizationFilter → SleepRecordHypnogramKt
     - Awake detection ensemble: AwakeWhenHighActivity,
       AwakeWhenHighActivityFrequency, AverageActivityOverThreshold
     - REM detection: RemDetectorV1 (state machine), RemDetectorV2 (interval)
     - Moving statistics: Moving.avg/sum/max/min/quantilePrecise/quantileScalable

  2. **Mi Health** (com.xiaomi.fitness v3.53+)
     - Phone-based sleep trace: SleepAnalyzerBeta (motion + screen + activity
       with 5-minute awake debounce), LogTranslatorV2 (day/night thresholds)
     - Accelerometer deep/light: AccCollector (5 Hz) → AccDataDeal → native
       PhoneSleepSDK (algorithm is in libPhoneSleepSDK.so, not decompilable)
     - Wake time prediction: WakeTimePrediction (trimmed mean + σ ≤ 30 min)
     - Sleep stage constants: SleepContract (AWAKE=6, SLEEPING=8, LIGHT=9,
       DEEP=10, REM=5, etc.)

Source files referenced by class name can be found under:
  sleep_decompiled/sources/com/urbandroid/sleep/
  mihealth_decompiled/sources/com/xiaomi/fitness/sleep/
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, IntEnum, auto
from typing import List, Optional, Tuple

import numpy as np


###############################################################################
# Part 1 — Sleep as Android
###############################################################################

# =============================================================================
# 1.0  Constants  (SleepService, SleepRecord, HighActivity)
# =============================================================================

FRAMERATE_MS = 10_000  # SleepService.FRAMERATE (one epoch = 10 s)
EPOCH_SECONDS = FRAMERATE_MS // 1000
EPOCH_MS = FRAMERATE_MS

WARMUP_CALLS = 30  # HighActivity: first 30 calls → no output
BOOTSTRAP_CALLS = 360  # HighActivity: first 360 calls → clamp max≥100
WINDOW_720 = 720  # 2-hour rolling window (720 × 10 s)

# SleepRecord version constants (SleepRecord.getCurrentSetupVersion)
VERSION_LEGACY = 10000
VERSION_NEWACTIGRAPHY_START = 10003
VERSION_NORMALIZED_START = 10005
VERSION_DHA_START = 10007
VERSION_EXPERIMENT3 = 10008


class SleepPhase(Enum):
    """Sleep phase as declared in DeepSleepDetector.SleepPhase."""

    UNKNOWN = auto()
    AWAKE = auto()
    LIGHT = auto()  # = LIGHT_SLEEP in original
    DEEP = auto()  # = DEEP_SLEEP in original
    REM = auto()


class Sensitivity(Enum):
    """Maps to com.urbandroid.sleep settings "smartWakeupSensitivity"."""

    VERY_LOW = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3


class SensorType(Enum):
    PHONE_ACCEL = auto()
    SMARTWATCH = auto()
    BLE_ACCEL = auto()
    SLEEPPHASER = auto()
    SONAR = auto()


# =============================================================================
# 1.1  Data Structures
# =============================================================================


@dataclass
class SleepInterval:
    """A contiguous interval of a single sleep phase."""

    start_epoch: int  # index into epoch array (inclusive)
    end_epoch: int  # exclusive
    phase: SleepPhase
    start_ms: int = 0  # absolute timestamp (ms) if known
    end_ms: int = 0

    @property
    def length_epochs(self) -> int:
        return self.end_epoch - self.start_epoch

    @property
    def length_ms(self) -> int:
        if self.end_ms or self.start_ms:
            return self.end_ms - self.start_ms
        return self.length_epochs * EPOCH_MS

    @property
    def length_minutes(self) -> float:
        return self.length_ms / 60_000


@dataclass
class SleepResult:
    """Complete result of an offline sleep analysis."""

    phases: np.ndarray  # SleepPhase per epoch
    intervals: List[SleepInterval]  # merged intervals
    deep_ratio: float  # deep / (deep + light)
    deep_cycles: int
    total_deep_min: float
    total_light_min: float
    total_rem_min: float
    total_awake_min: float


# =============================================================================
# 1.2  Moving-Window Statistics
#      Port of com.urbandroid.sleep.snoring.feature.Moving
# =============================================================================


class FloatRingBuffer:
    """Fixed-size circular buffer (FloatRingBuffer.java)."""

    __slots__ = ("_buf", "_cap", "_head", "_size")

    def __init__(self, capacity: int):
        self._buf = [0.0] * capacity
        self._cap = capacity
        self._head = 0
        self._size = 0

    def add(self, value: float) -> Optional[float]:
        """Append *value*.  Return the evicted element (or None)."""
        evicted = None
        if self._size == self._cap:
            evicted = self._buf[self._head]
        self._buf[self._head] = value
        self._head = (self._head + 1) % self._cap
        if self._size < self._cap:
            self._size += 1
        return evicted

    @property
    def size(self) -> int:
        return self._size

    @property
    def full(self) -> bool:
        return self._size == self._cap

    def to_list(self) -> List[float]:
        if self._size < self._cap:
            return list(self._buf[: self._size])
        start = self._head
        return [self._buf[(start + i) % self._cap] for i in range(self._cap)]


class MovingSum:
    """Moving.sum(period)  — sliding sum over *period* samples."""

    def __init__(self, period: int):
        self._ring = FloatRingBuffer(period)
        self._total = 0.0

    def apply(self, value: float) -> float:
        evicted = self._ring.add(value)
        self._total += value
        if evicted is not None:
            self._total -= evicted
        return self._total


class MovingAvg:
    """Moving.avg(period) — sliding average."""

    def __init__(self, period: int):
        self._ring = FloatRingBuffer(period)
        self._total = 0.0

    def apply(self, value: float) -> float:
        evicted = self._ring.add(value)
        self._total += value
        if evicted is not None:
            self._total -= evicted
        return self._total / self._ring.size if self._ring.size else 0.0


class MovingMax:
    """Moving.max(period) — sliding max using a priority queue."""

    def __init__(self, period: int):
        self._ring = FloatRingBuffer(period)
        self._heap: list = []  # max-heap (negated)
        self._counter = 0

    def apply(self, value: float) -> float:
        self._ring.add(value)
        heapq.heappush(self._heap, (-value, self._counter))
        self._counter += 1
        # Lazy deletion of stale entries
        window = self._ring.to_list()
        # Fallback: simply take max of the ring buffer (correct, O(n))
        return max(window) if window else value


class MovingQuantilePrecise:
    """Moving.quantilePrecise(period, quantile) — exact quantile via sort."""

    def __init__(self, period: int, quantile: float):
        self._ring = FloatRingBuffer(period)
        self._quantile = quantile

    def apply(self, value: float) -> float:
        self._ring.add(value)
        arr = sorted(self._ring.to_list())
        idx = int(self._quantile * (len(arr) - 1))
        idx = max(0, min(len(arr) - 1, idx))
        return arr[idx]


class MovingQuantileScalable:
    """Moving.quantileScalable(period, quantile) — approximate quantile using
    two-heap partitioning with ring-buffer eviction.

    Port of the two-heap approach in Moving.java: a max-heap for the lower
    partition and a min-heap for the upper partition, balanced so that the
    lower heap contains approximately `quantile * size` elements.
    """

    def __init__(self, period: int, quantile: float):
        self._ring = FloatRingBuffer(period)
        self._quantile = quantile
        # For correctness under eviction we fall back to sorted buffer.
        # The original Java uses heap + lazy deletion; functionally equivalent.

    def apply(self, value: float) -> float:
        self._ring.add(value)
        arr = sorted(self._ring.to_list())
        idx = int(self._quantile * (len(arr) - 1))
        idx = max(0, min(len(arr) - 1, idx))
        return arr[idx]


# =============================================================================
# 1.3  Accelerometer Pre-Processing
#      Port of BaseAccelManager + ActivityAggregatorAccel
# =============================================================================


def accel_magnitude_new(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """BaseAccelManager.onValuesUpdateNew: sqrt(x² + y² + z²)."""
    return np.sqrt(x**2 + y**2 + z**2)


def accel_magnitude_legacy(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
) -> np.ndarray:
    """BaseAccelManager.onValuesUpdateLegacy: |Δx| + |Δy| + |Δz|."""
    dx = np.abs(np.diff(x, prepend=x[0]))
    dy = np.abs(np.diff(y, prepend=y[0]))
    dz = np.abs(np.diff(z, prepend=z[0]))
    return dx + dy + dz


def epoch_max(raw: np.ndarray, samples_per_epoch: int) -> np.ndarray:
    """Take the max value within each 10 s epoch (BaseAccelManager batching)."""
    n = len(raw) // samples_per_epoch
    return raw[: n * samples_per_epoch].reshape(n, samples_per_epoch).max(axis=1)


def subtract_baseline(values: np.ndarray, window: int = 6) -> np.ndarray:
    """ActivityAggregatorAccel: subtract moving median(6) baseline.

    baseline = Moving.quantilePrecise(6, 0.5)
    actigraph = |raw − baseline|
    """
    actigraph = np.empty_like(values, dtype=float)
    median_filter = MovingQuantilePrecise(window, 0.5)
    for i, v in enumerate(values):
        baseline = median_filter.apply(float(v))
        actigraph[i] = abs(v - baseline)
    return actigraph


# =============================================================================
# 1.4  HighActivity — Real-Time Power Normalization
#      Port of HighActivity.NormalizedAmplitudeBased
# =============================================================================


@dataclass
class HighActivityResult:
    is_some_activity: bool = False
    is_high_activity: bool = False


def _get_ha_thresholds_experiment2() -> Tuple[float, float]:
    """Experiment-2 (isActigraphyImprovementsExperiment2) fixed thresholds."""
    return 2.5, 3.3  # someActivity, highActivity


def _get_ha_thresholds_default(
    sensitivity: Sensitivity,
    sensor_factor: float = 1.1,
) -> Tuple[float, float]:
    """Default path: sensitivity-mapped thresholds × sensor factor.

    sensor_factor: 1.1 for phone/watch, 0.9 for SleepPhaser.
    """
    _map = {
        Sensitivity.VERY_LOW: (4.0, 6.75),
        Sensitivity.LOW: (3.0, 4.5),
        Sensitivity.MEDIUM: (2.5, 3.0),
        Sensitivity.HIGH: (2.0, 2.0),
    }
    some, high = _map.get(sensitivity, (2.5, 3.0))
    return some * sensor_factor, high * sensor_factor


def classify_high_activity(
    actigraph: np.ndarray,
    *,
    use_experiment2: bool = True,
    use_experiment1: bool = True,
    sensitivity: Sensitivity = Sensitivity.MEDIUM,
    sensor_factor: float = 1.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Classify each epoch as some_activity / high_activity.

    Port of HighActivity.NormalizedAmplitudeBased.doUpdate().

    The power-normalization formula maps [0, max] → [0, 10]:
        score = pow(min(max, value), 1 / log10(max))

    Returns (is_some_activity, is_high_activity) boolean arrays.
    """
    if use_experiment2:
        some_thresh, high_thresh = _get_ha_thresholds_experiment2()
    else:
        some_thresh, high_thresh = _get_ha_thresholds_default(
            sensitivity,
            sensor_factor,
        )

    # Running statistics (720-sample / ~2-hour windows)
    median = MovingQuantileScalable(WINDOW_720, 0.5)
    if use_experiment1:
        maximum = MovingQuantileScalable(WINDOW_720, 0.995)
    else:
        maximum = MovingMax(WINDOW_720)

    n = len(actigraph)
    is_some = np.zeros(n, dtype=bool)
    is_high = np.zeros(n, dtype=bool)

    for i in range(n):
        abs_val = abs(float(actigraph[i]))

        # Feed the median regardless of warmup (it needs data to converge)
        med_val = median.apply(abs_val)

        if i < WARMUP_CALLS:
            # Also feed the maximum so it converges; but produce no output
            if med_val != 0:
                maximum.apply(abs_val / med_val)
            else:
                maximum.apply(abs_val)
            continue

        # Normalize by running median
        if med_val != 0:
            normalized = abs_val / med_val
        else:
            normalized = abs_val

        running_max = maximum.apply(normalized)

        if running_max <= 1.0:
            continue

        # Bootstrap: first hour → clamp max to at least 100
        if i < BOOTSTRAP_CALLS:
            running_max = max(100.0, running_max)

        # Power normalization: maps [0, max] → [0, 10]
        exponent = 1.0 / math.log10(running_max)
        score = math.pow(min(running_max, normalized), exponent)

        is_some[i] = score > some_thresh
        is_high[i] = score > high_thresh

    return is_some, is_high


# =============================================================================
# 1.5  DeepSleepDetectorV8 — Real-Time Deep/Light Classification
# =============================================================================


def _sensitivity_checks_v8(sensitivity: Sensitivity) -> int:
    """DeepSleepDetectorV8.getSmartWakeupSensitivityChecks mapping."""
    return {
        Sensitivity.VERY_LOW: 1,
        Sensitivity.LOW: 3,
        Sensitivity.MEDIUM: 3,  # default fallback is also 3
        Sensitivity.HIGH: 10,
    }.get(sensitivity, 3)


def detect_deep_light_realtime(
    is_some_activity: np.ndarray,
    is_high_activity: np.ndarray,
    *,
    is_smartwatch: bool = False,
    sensitivity: Sensitivity = Sensitivity.MEDIUM,
) -> np.ndarray:
    """Real-time deep/light classification per epoch.

    Port of DeepSleepDetectorV8.DeepSleepIndicator:
      - Short window: Moving.sum(6) phone, Moving.sum(12) watch
      - Long window:  Moving.sum(30)
      - DEEP if highCount < 1 OR someCount < sensitivityChecks
      - First 12 points → UNKNOWN (warmup)
    """
    sens_checks = _sensitivity_checks_v8(sensitivity)
    short_window = 12 if is_smartwatch else 6
    n = len(is_some_activity)
    phases = np.full(n, SleepPhase.UNKNOWN, dtype=object)

    high_sum = MovingSum(short_window)
    some_sum = MovingSum(30)
    points = 0

    for i in range(n):
        high_count = high_sum.apply(1.0 if is_high_activity[i] else 0.0)
        some_count = some_sum.apply(1.0 if is_some_activity[i] else 0.0)
        points += 1

        if points < 12:
            phases[i] = SleepPhase.UNKNOWN
        elif round(high_count) < 1 or round(some_count) < sens_checks:
            phases[i] = SleepPhase.DEEP
        else:
            phases[i] = SleepPhase.LIGHT

    return phases


# =============================================================================
# 1.6  Awake Detection
#      Port of AwakeWhenHighActivity + AverageActivityOverThreshold
#              + AwakeWhenHighActivityFrequency
# =============================================================================


def _awake_threshold(
    sensor_type: SensorType,
    sensitivity: Sensitivity,
) -> float:
    """AverageActivityOverThreshold base threshold × sensitivity scaling.

    Phone: base 1.5,  Watch/BLE: base 2.5,  scaling factor: 1.5
    Low → ×1.5, Medium → ×1, High → ÷1.5
    """
    base = 2.5 if sensor_type in (SensorType.SMARTWATCH, SensorType.BLE_ACCEL) else 1.5
    scaling = 1.5
    if sensitivity == Sensitivity.LOW:
        base *= scaling
    elif sensitivity == Sensitivity.HIGH:
        base /= scaling
    return base


def detect_awake_activity(
    actigraph: np.ndarray,
    *,
    sensor_type: SensorType = SensorType.PHONE_ACCEL,
    sensitivity: Sensitivity = Sensitivity.MEDIUM,
) -> np.ndarray:
    """AwakeWhenHighActivity → AverageActivityOverThreshold.

    30-sample moving average of raw actigraph; awake if avg > threshold
    AND ≥ 30 consecutive epochs above threshold.
    """
    threshold = _awake_threshold(sensor_type, sensitivity)

    n = len(actigraph)
    is_awake = np.zeros(n, dtype=bool)
    avg = MovingAvg(30)
    call_count = 0

    for i in range(n):
        val = float(actigraph[i])
        # milli-G auto-detection (AverageActivityOverThreshold)
        effective_thresh = threshold
        if val > 150.0:
            effective_thresh = threshold * 100.0

        avg_val = avg.apply(val)
        call_count += 1

        if call_count >= 30 and avg_val > effective_thresh:
            is_awake[i] = True

    return is_awake


def detect_awake_ha_frequency(
    normalized_actigraph: np.ndarray,
    *,
    sensitivity: Sensitivity = Sensitivity.MEDIUM,
    ha_threshold: float = 3.0,
    window_size: int = 30,
) -> np.ndarray:
    """AwakeWhenHighActivityFrequency.

    1. Flag epochs where normalized value > 3.0
    2. Moving average of flags over window_size (30)
    3. Awake if frequency > sensitivity-dependent threshold
    """
    freq_thresholds = {
        Sensitivity.LOW: 0.475,
        Sensitivity.MEDIUM: 0.35,
        Sensitivity.HIGH: 0.25,
    }
    freq_thresh = freq_thresholds.get(sensitivity, float("inf"))

    n = len(normalized_actigraph)
    ha_flags = (np.asarray(normalized_actigraph) > ha_threshold).astype(float)
    is_awake = np.zeros(n, dtype=bool)
    avg = MovingAvg(window_size)

    for i in range(n):
        freq = avg.apply(float(ha_flags[i]))
        is_awake[i] = freq >= freq_thresh

    return is_awake


# =============================================================================
# 1.7  AdaptiveNormalizationFilter — Offline Normalization
#      Port of AdaptiveNormalizationFilter.normalizeAmplitudes()
# =============================================================================


@dataclass
class NormalizationResult:
    raw: np.ndarray
    normalized: np.ndarray
    noise_estimate: float
    upper_bound: float
    exponent: float
    high_activity_flags: np.ndarray  # bool per epoch

    def aggregate_output(self, factor: int) -> np.ndarray:
        """ANFResult.aggregateOutput: Moving.max(factor), then decimate."""
        result = []
        mx = MovingMax(factor)
        for i, v in enumerate(self.normalized):
            m = mx.apply(float(v))
            if (i + 1) % factor == 0 or i == len(self.normalized) - 1:
                result.append(m)
        return np.array(result)


def adaptive_normalize(
    values: np.ndarray,
    excluded: Optional[np.ndarray] = None,
) -> NormalizationResult:
    """AdaptiveNormalizationFilter.normalizeAmplitudes.

    Parameters
    ----------
    values : actigraph history (one value per epoch)
    excluded : optional boolean mask — True for epochs to exclude
               from percentile computation (awake, paused, walking, alarm)

    Pipeline
    --------
    1. Noise estimate = median of non-negative, non-excluded values
       (falls back to 70th, 90th, 95th percentile if median is 0)
    2. Divide by noise
    3. Conservative upper bound = 99.7–99.9th percentile
    4. Power compression: pow(min(upper, val), 1/log10(upper))
    5. High-activity flags where normalized > 2.5
    """
    n = len(values)
    if excluded is None:
        excluded = np.zeros(n, dtype=bool)

    # Collect non-negative, non-excluded values
    mask = (values >= 0) & ~excluded
    non_neg = values[mask].astype(float)

    if len(non_neg) < 3:
        return NormalizationResult(
            values,
            values.copy().astype(float),
            0.0,
            0.0,
            1.0,
            np.zeros(n, dtype=bool),
        )

    # Step 1: noise estimate via percentiles
    noise = float(np.percentile(non_neg, 50))
    if noise <= 0:
        noise = float(np.percentile(non_neg, 70))
    if noise <= 0:
        noise = float(np.percentile(non_neg, 90))
    if noise <= 0:
        noise = float(np.percentile(non_neg, 95))
    if noise <= 0:
        return NormalizationResult(
            values,
            values.copy().astype(float),
            0.0,
            0.0,
            1.0,
            np.zeros(n, dtype=bool),
        )

    # Step 2: divide by noise
    normalized = values.copy().astype(float)
    pos = normalized >= 0
    normalized[pos] /= noise

    # For excluded indices, replace with 1.0 for percentile computation
    for_pct = normalized.copy()
    for_pct[excluded] = 1.0

    # Step 3: conservative upper bound
    if n < 1000:
        pct = 99.7
    elif n < 2500:
        pct = 99.8
    else:
        pct = 99.9
    non_neg_norm = for_pct[for_pct >= 0]
    upper_bound = (
        float(np.percentile(non_neg_norm, pct)) if len(non_neg_norm) > 0 else 1.0
    )

    if upper_bound <= 1.0:
        return NormalizationResult(
            values,
            normalized,
            noise,
            upper_bound,
            1.0,
            np.zeros(n, dtype=bool),
        )

    # Step 4: power compression
    exponent = 1.0 / math.log10(upper_bound)
    for i in range(n):
        if normalized[i] >= 0:
            normalized[i] = math.pow(min(upper_bound, normalized[i]), exponent)

    # Step 5: high-activity flags (threshold = 2.5)
    ha_flags = normalized > 2.5

    return NormalizationResult(
        values,
        normalized,
        noise,
        upper_bound,
        exponent,
        ha_flags,
    )


# =============================================================================
# 1.8  Offline Hypnogram (SleepRecordHypnogram + SleepRecordHypnogramKt)
# =============================================================================


def get_deep_sleep_threshold(version: int, history: np.ndarray) -> float:
    """SleepRecordHypnogram.getDeepSleepThreshold."""
    if version >= VERSION_EXPERIMENT3:
        return 3.1
    if version >= VERSION_NORMALIZED_START:
        return 3.3
    # Older versions: 65th percentile or mean
    non_neg = history[history >= 0]
    if len(non_neg) == 0:
        return 3.3
    if version > 10001:
        return float(np.percentile(non_neg, 65))
    return float(np.mean(non_neg))


def get_min_deep_sleep_ms(
    version: int,
    is_watch_or_sonar: bool = False,
) -> int:
    """SleepRecordHypnogram.getMinDeepSleepLength (milliseconds)."""
    if version >= VERSION_EXPERIMENT3:
        return 900_000  # 15 min
    if version >= VERSION_NORMALIZED_START:  # 10005–10007
        return 600_000 if is_watch_or_sonar else 900_000
    if version >= VERSION_NEWACTIGRAPHY_START:  # 10003–10004
        return 960_000  # 16 min
    # Legacy
    return 960_000 if is_watch_or_sonar else 1_190_000


def _compute_excluded_indices(
    n: int,
    awake_epochs: Optional[np.ndarray] = None,
    paused_epochs: Optional[np.ndarray] = None,
) -> np.ndarray:
    """SleepRecordHypnogram.computeExcludedIndices.

    Excludes first min(n/5, 60) epochs plus any awake/paused intervals
    (with ±6-epoch padding ≈ ±60 s).  If >66% excluded → clear all.
    """
    excluded = np.zeros(n, dtype=bool)
    first_n = min(n // 5, 60)
    excluded[:first_n] = True

    pad = 6  # ±60 s padding at FRAMERATE_MS = 10 s
    for mask in (awake_epochs, paused_epochs):
        if mask is not None:
            idxs = np.where(mask)[0]
            for idx in idxs:
                lo = max(0, idx - pad)
                hi = min(n, idx + pad + 1)
                excluded[lo:hi] = True

    if excluded.sum() > 0.66 * n:
        excluded[:] = False

    return excluded


def _aggregate_history(
    history: np.ndarray,
    version: int,
    awake_epochs: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """SleepRecordHypnogram.aggregateHistoryNew.

    Returns (filtered_history, ha_freq, aggregation_factor).
    """
    n = len(history)
    if n < 90:
        agg = 3
    elif n < 360:
        agg = 6
    else:
        agg = 30

    excluded = _compute_excluded_indices(n, awake_epochs)
    norm = adaptive_normalize(history, excluded)

    # Store DHA flags at threshold 2.5 (version ≥ 10007)
    ha_flags = norm.high_activity_flags

    # Aggregate: moving max then decimate
    filtered = norm.aggregate_output(agg)

    # High-activity frequency
    ha_freq = _get_high_activity_frequency(ha_flags, len(filtered), agg)

    return filtered, ha_freq, agg


def _get_high_activity_frequency(
    ha_flags: np.ndarray,
    target_size: int,
    aggregation: int,
) -> np.ndarray:
    """SleepRecordHypnogramKt.getHighActivityFrequency.

    Convert flags → float → movingAverage(aggregation) → decimate.
    """
    n_raw = min(len(ha_flags), target_size * aggregation)
    expanded = ha_flags[:n_raw].astype(float)

    # Moving average
    if aggregation > 1 and len(expanded) >= aggregation:
        kernel = np.ones(aggregation) / aggregation
        averaged = np.convolve(expanded, kernel, mode="same")
    else:
        averaged = expanded

    # Decimate
    result = averaged[aggregation - 1 :: aggregation][:target_size]
    if len(result) < target_size:
        result = np.pad(result, (0, target_size - len(result)))
    return result


def classify_activity_segments(
    filtered_history: np.ndarray,
    ha_freq: np.ndarray,
    *,
    deep_threshold: float,
    from_time_ms: int = 0,
    millis_per_point: int = EPOCH_MS,
) -> List[SleepInterval]:
    """SleepRecordHypnogramKt.classifyActivitySegments.

    Deep if value < deep_threshold AND ha_freq < 0.35; else Light.
    """
    n = len(filtered_history)
    if n == 0:
        return []

    intervals: List[SleepInterval] = []
    current_phase = SleepPhase.UNKNOWN
    start = 0

    for i in range(n):
        val = float(filtered_history[i])
        freq = float(ha_freq[i]) if i < len(ha_freq) else 0.0

        if val < deep_threshold and freq < 0.35:
            phase = SleepPhase.DEEP
        else:
            phase = SleepPhase.LIGHT

        if phase != current_phase:
            if current_phase != SleepPhase.UNKNOWN and i > start:
                intervals.append(
                    SleepInterval(
                        start_epoch=start,
                        end_epoch=i,
                        phase=current_phase,
                        start_ms=from_time_ms + start * millis_per_point,
                        end_ms=from_time_ms + i * millis_per_point,
                    )
                )
            current_phase = phase
            start = i

    if current_phase != SleepPhase.UNKNOWN and n > start:
        intervals.append(
            SleepInterval(
                start_epoch=start,
                end_epoch=n,
                phase=current_phase,
                start_ms=from_time_ms + start * millis_per_point,
                end_ms=from_time_ms + n * millis_per_point,
            )
        )
    return intervals


def postprocess_deep_intervals(
    intervals: List[SleepInterval],
    min_deep_ms: int,
) -> List[SleepInterval]:
    """SleepRecordHypnogramKt.postProcessDeepIntervals.

    Reclassify too-short deep intervals as light, then merge adjacent lights.
    """
    result = []
    for iv in intervals:
        if iv.phase == SleepPhase.DEEP and iv.length_ms < min_deep_ms:
            result.append(
                SleepInterval(
                    iv.start_epoch,
                    iv.end_epoch,
                    SleepPhase.LIGHT,
                    iv.start_ms,
                    iv.end_ms,
                )
            )
        else:
            result.append(iv)

    # Merge adjacent LIGHT
    merged: List[SleepInterval] = []
    for iv in result:
        if (
            merged
            and merged[-1].phase == SleepPhase.LIGHT
            and iv.phase == SleepPhase.LIGHT
        ):
            merged[-1] = SleepInterval(
                merged[-1].start_epoch,
                iv.end_epoch,
                SleepPhase.LIGHT,
                merged[-1].start_ms,
                iv.end_ms,
            )
        else:
            merged.append(iv)
    return merged


def detect_rem_posthoc(
    intervals: List[SleepInterval],
    sleep_start_ms: int = 0,
) -> List[SleepInterval]:
    """SleepRecordHypnogramKt.detectREM — offline REM from hypnogram.

    For each (DEEP ≥ 10 min, LIGHT ≥ 15 min) pair:
      REM starts at light_start + 10 min
      REM length = min(remaining, min(50 min, max(5 min, round_5(half))))
      No REM in first 50 min from sleep start.
    """
    MIN_DEEP_MS = 10 * 60_000
    MIN_LIGHT_MS = 15 * 60_000
    REM_OFFSET_MS = 10 * 60_000
    MIN_REM_MS = 5 * 60_000
    MAX_REM_MS = 50 * 60_000
    NO_REM_BEFORE_MS = 50 * 60_000

    if not intervals:
        return []

    first_start = intervals[0].start_ms or sleep_start_ms
    earliest_rem = first_start + NO_REM_BEFORE_MS

    rem_intervals: List[SleepInterval] = []

    for i in range(1, len(intervals)):
        prev = intervals[i - 1]
        curr = intervals[i]

        if prev.phase != SleepPhase.DEEP or prev.length_ms < MIN_DEEP_MS:
            continue
        if curr.phase != SleepPhase.LIGHT or curr.length_ms < MIN_LIGHT_MS:
            continue

        rem_start = curr.start_ms + REM_OFFSET_MS
        remaining = curr.length_ms - REM_OFFSET_MS
        if remaining <= 0:
            continue

        # REM length: round down (remaining/2) to 5-min blocks
        # Original: ceil((remaining / MIN_REM + 1) / 2) * MIN_REM
        half_rounded = ((remaining // MIN_REM_MS + 1) // 2) * MIN_REM_MS
        rem_length = min(remaining, min(MAX_REM_MS, max(MIN_REM_MS, half_rounded)))
        rem_end = rem_start + rem_length

        # Enforce no-REM-before boundary
        if rem_start < earliest_rem:
            if rem_end - earliest_rem >= MIN_REM_MS:
                rem_start = earliest_rem
                rem_length = rem_end - rem_start
            else:
                continue

        # Convert to epoch indices
        start_epoch = curr.start_epoch + int(REM_OFFSET_MS / EPOCH_MS)
        end_epoch = start_epoch + int(rem_length / EPOCH_MS)

        rem_intervals.append(
            SleepInterval(
                start_epoch=start_epoch,
                end_epoch=min(end_epoch, curr.end_epoch),
                phase=SleepPhase.REM,
                start_ms=rem_start,
                end_ms=rem_start + rem_length,
            )
        )

    return rem_intervals


# =============================================================================
# 1.9  Full Offline Pipeline
# =============================================================================


def compute_hypnogram(
    actigraph_epochs: np.ndarray,
    *,
    from_time_ms: int = 0,
    to_time_ms: int = 0,
    version: int = VERSION_EXPERIMENT3,
    is_smartwatch: bool = False,
    sensitivity: Sensitivity = Sensitivity.MEDIUM,
) -> SleepResult:
    """Complete offline sleep-phase analysis.

    Input: actigraph_epochs — one value per 10 s epoch, baseline-subtracted.

    Pipeline:
      1. Adaptive normalization + aggregation
      2. Segment classification (deep vs light)
      3. Post-process short deep intervals
      4. REM detection
      5. Awake overlay
    """
    n = len(actigraph_epochs)
    if n == 0:
        return SleepResult(np.array([]), [], 0.0, 0, 0.0, 0.0, 0.0, 0.0)

    mpp = EPOCH_MS
    if from_time_ms and to_time_ms and n > 0:
        mpp = int((to_time_ms - from_time_ms) / n)

    deep_threshold = get_deep_sleep_threshold(version, actigraph_epochs)
    min_deep_ms = get_min_deep_sleep_ms(version, is_smartwatch)

    # --- Step 1: Normalize + aggregate ---
    filtered, ha_freq, agg = _aggregate_history(actigraph_epochs, version)

    # --- Step 2: Classify segments ---
    segments = classify_activity_segments(
        filtered,
        ha_freq,
        deep_threshold=deep_threshold,
        from_time_ms=from_time_ms,
        millis_per_point=mpp * agg,
    )

    # --- Step 3: Post-process deep ---
    segments = postprocess_deep_intervals(segments, min_deep_ms)

    # --- Step 4: REM ---
    rem_intervals = detect_rem_posthoc(segments, from_time_ms)

    # --- Step 5: Awake ---
    is_some, is_high = classify_high_activity(actigraph_epochs)
    awake_act = detect_awake_activity(
        actigraph_epochs,
        sensor_type=SensorType.SMARTWATCH if is_smartwatch else SensorType.PHONE_ACCEL,
        sensitivity=sensitivity,
    )
    norm_for_awake = adaptive_normalize(actigraph_epochs)
    awake_freq = detect_awake_ha_frequency(
        norm_for_awake.normalized,
        sensitivity=sensitivity,
    )
    awake_combined = awake_act | awake_freq

    # --- Build per-epoch phase array ---
    phases = np.full(n, SleepPhase.LIGHT, dtype=object)

    for iv in segments:
        raw_start = iv.start_epoch * agg
        raw_end = min(iv.end_epoch * agg, n)
        for j in range(raw_start, raw_end):
            phases[j] = iv.phase

    for iv in rem_intervals:
        raw_start = iv.start_epoch * agg
        raw_end = min(iv.end_epoch * agg, n)
        for j in range(raw_start, raw_end):
            phases[j] = SleepPhase.REM

    for j in range(n):
        if awake_combined[j]:
            phases[j] = SleepPhase.AWAKE

    # --- Merge into intervals ---
    all_intervals = _merge_phase_array(phases, from_time_ms, mpp)

    # --- Summary ---
    deep_ms = sum(iv.length_ms for iv in all_intervals if iv.phase == SleepPhase.DEEP)
    light_ms = sum(iv.length_ms for iv in all_intervals if iv.phase == SleepPhase.LIGHT)
    rem_ms = sum(iv.length_ms for iv in all_intervals if iv.phase == SleepPhase.REM)
    awake_ms = sum(iv.length_ms for iv in all_intervals if iv.phase == SleepPhase.AWAKE)
    total_sleep = deep_ms + light_ms
    deep_ratio = deep_ms / total_sleep if total_sleep > 0 else 0.0
    deep_cycles = sum(1 for iv in all_intervals if iv.phase == SleepPhase.DEEP)

    return SleepResult(
        phases=phases,
        intervals=all_intervals,
        deep_ratio=deep_ratio,
        deep_cycles=deep_cycles,
        total_deep_min=deep_ms / 60_000,
        total_light_min=light_ms / 60_000,
        total_rem_min=rem_ms / 60_000,
        total_awake_min=awake_ms / 60_000,
    )


def _merge_phase_array(
    phases: np.ndarray,
    from_time_ms: int,
    millis_per_point: int,
) -> List[SleepInterval]:
    """Merge consecutive same-phase epochs into intervals."""
    if len(phases) == 0:
        return []
    intervals: List[SleepInterval] = []
    current = phases[0]
    start = 0
    for i in range(1, len(phases)):
        if phases[i] != current:
            intervals.append(
                SleepInterval(
                    start,
                    i,
                    current,
                    from_time_ms + start * millis_per_point,
                    from_time_ms + i * millis_per_point,
                )
            )
            current = phases[i]
            start = i
    intervals.append(
        SleepInterval(
            start,
            len(phases),
            current,
            from_time_ms + start * millis_per_point,
            from_time_ms + len(phases) * millis_per_point,
        )
    )
    return intervals


# =============================================================================
# 1.10  Real-Time Streaming Tracker
# =============================================================================


class SleepTracker:
    """Real-time sleep phase tracker combining all Sleep-as-Android components.

    Usage::

        tracker = SleepTracker(sensor_type=SensorType.SMARTWATCH)
        for epoch_value in sensor_stream:
            phase = tracker.update(epoch_value)
    """

    def __init__(
        self,
        *,
        sensor_type: SensorType = SensorType.PHONE_ACCEL,
        sensitivity: Sensitivity = Sensitivity.MEDIUM,
        use_experiment1: bool = True,
        use_experiment2: bool = True,
    ):
        self.sensor_type = sensor_type
        self.sensitivity = sensitivity
        is_watch = sensor_type in (SensorType.SMARTWATCH, SensorType.BLE_ACCEL)

        # HighActivity thresholds
        if use_experiment2:
            self.some_thresh, self.high_thresh = _get_ha_thresholds_experiment2()
        else:
            factor = 0.9 if sensor_type == SensorType.SLEEPPHASER else 1.1
            self.some_thresh, self.high_thresh = _get_ha_thresholds_default(
                sensitivity,
                factor,
            )

        # Baseline subtraction (6-sample median)
        self.median_baseline = MovingQuantilePrecise(6, 0.5)

        # HighActivity running stats
        self.norm_median = MovingQuantileScalable(WINDOW_720, 0.5)
        if use_experiment1:
            self.norm_maximum = MovingQuantileScalable(WINDOW_720, 0.995)
        else:
            self.norm_maximum = MovingMax(WINDOW_720)
        self.call_count = 0

        # DeepSleepDetectorV8.DeepSleepIndicator
        short_window = 12 if is_watch else 6
        self.high_sum = MovingSum(short_window)
        self.some_sum = MovingSum(30)
        self.points_count = 0
        self.sens_checks = _sensitivity_checks_v8(sensitivity)

        # SleepPhaseIntentBroadcast state
        self.deep_from_epoch = -1
        self.in_deep = False
        self.broadcast_phase = SleepPhase.UNKNOWN
        self._deep_broadcast_threshold = 30  # 5 min = 30 epochs

        # Awake (AverageActivityOverThreshold)
        self.awake_threshold = _awake_threshold(sensor_type, sensitivity)
        self.awake_avg = MovingAvg(30)
        self.awake_call_count = 0
        self._is_awake = False

        # History
        self.actigraph_history: List[float] = []
        self.phase_history: List[SleepPhase] = []
        self.current_phase = SleepPhase.UNKNOWN

    def update(self, raw_accel_magnitude: float) -> SleepPhase:
        """Process one 10 s epoch."""
        self.call_count += 1

        # --- Baseline subtraction ---
        baseline = self.median_baseline.apply(raw_accel_magnitude)
        actigraph = abs(raw_accel_magnitude - baseline)
        self.actigraph_history.append(actigraph)

        # --- HighActivity ---
        abs_val = abs(actigraph)
        med_val = self.norm_median.apply(abs_val)
        normalized = abs_val / med_val if med_val != 0 else abs_val

        is_some = False
        is_high = False

        if self.call_count >= WARMUP_CALLS:
            running_max = self.norm_maximum.apply(normalized)
            if running_max > 1.0:
                if self.call_count < BOOTSTRAP_CALLS:
                    running_max = max(100.0, running_max)
                exponent = 1.0 / math.log10(running_max)
                score = math.pow(min(running_max, normalized), exponent)
                is_some = score > self.some_thresh
                is_high = score > self.high_thresh
        else:
            # Still feed the maximum during warmup
            self.norm_maximum.apply(normalized)

        # --- DeepSleepIndicator ---
        high_count = self.high_sum.apply(1.0 if is_high else 0.0)
        some_count = self.some_sum.apply(1.0 if is_some else 0.0)
        self.points_count += 1

        if self.points_count < 12:
            phase = SleepPhase.UNKNOWN
        elif round(high_count) < 1 or round(some_count) < self.sens_checks:
            phase = SleepPhase.DEEP
        else:
            phase = SleepPhase.LIGHT

        # --- Awake ---
        self.awake_call_count += 1
        avg_val = self.awake_avg.apply(actigraph)
        if self.awake_call_count >= 30 and avg_val > self.awake_threshold:
            self._is_awake = True
            phase = SleepPhase.AWAKE
        else:
            self._is_awake = False

        self.current_phase = phase
        self.phase_history.append(phase)
        return phase

    def is_awake(self) -> bool:
        return self._is_awake

    def get_phase_history(self) -> List[SleepPhase]:
        return list(self.phase_history)


# =============================================================================
# 1.11  RemDetectorV1 — Real-Time State Machine (for lucid dreaming cues)
# =============================================================================


class RemDetectorV1:
    """Port of RemDetectorV1 — state-machine REM detection.

    States: INIT → DEEP → LIGHT → REM
    Used for firing lucid dreaming cues in real-time.
    """

    INIT, DEEP, LIGHT, REM = range(4)

    def __init__(self) -> None:
        self.state = self.INIT
        self.deep_start_ms: int = 0
        self.light_start_ms: int = 0
        self.now_ms: int = 0
        self.lucid_cue_count: int = 0

    def set_time(self, now_ms: int) -> None:
        self.now_ms = now_ms

    def handle_deep_sleep(self) -> Optional[str]:
        if self.state == self.INIT:
            self.state = self.DEEP
            self.deep_start_ms = self.now_ms - 5 * 60_000
            return None
        if self.state == self.DEEP:
            return None
        # LIGHT or REM → reset
        self._reset()
        return None

    def handle_light_sleep(self) -> Optional[str]:
        if self.state == self.DEEP:
            if self.now_ms - self.deep_start_ms > 15 * 60_000:
                self.state = self.LIGHT
                self.light_start_ms = self.now_ms
            else:
                self._reset()
            return None

        if self.state == self.LIGHT:
            elapsed = self.now_ms - self.light_start_ms
            if elapsed > 10 * 60_000 and self.lucid_cue_count == 0:
                self.state = self.REM
                self.lucid_cue_count = 1
                return "LUCID_CUE_1"
            return None

        if self.state == self.REM:
            elapsed = self.now_ms - self.light_start_ms
            if elapsed > 20 * 60_000 and self.lucid_cue_count == 1:
                self.lucid_cue_count = 2
                self._reset()
                return "LUCID_CUE_2"
            return None

        self._reset()
        return None

    def handle_awake(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self.state = self.INIT
        self.deep_start_ms = 0
        self.light_start_ms = 0


# =============================================================================
# 1.12  RemDetectorV2 — Interval-Based REM Detection (Experiment 1)
# =============================================================================


@dataclass
class _TimeInterval:
    start_ms: int
    end_ms: int

    @property
    def length_ms(self) -> int:
        return self.end_ms - self.start_ms


class RemDetectorV2:
    """Port of RemDetectorV2 — interval-tracking REM detection.

    Sensitivity presets:
      Low:    deepWindow=15min, minDeep=13min, maxAwake=0,   maxCues=2
      Medium: deepWindow=20min, minDeep=9min,  maxAwake=0,   maxCues=2
      High:   deepWindow=20min, minDeep=5min,  maxAwake=7min, maxCues=3
    """

    DEEP = 0
    LIGHT = 1

    _PRESETS = {
        Sensitivity.LOW: (15, 13, 0, 2),
        Sensitivity.MEDIUM: (20, 9, 0, 2),
        Sensitivity.HIGH: (20, 5, 7, 3),
    }

    def __init__(
        self,
        sensitivity: Sensitivity = Sensitivity.MEDIUM,
        sleep_start_ms: int = 0,
    ):
        mins = self._PRESETS.get(sensitivity, self._PRESETS[Sensitivity.MEDIUM])
        self.deep_window_ms = mins[0] * 60_000
        self.min_deep_ms = mins[1] * 60_000
        self.max_awake_ms = mins[2] * 60_000
        self.max_cues = mins[3]

        self.sleep_start_ms = sleep_start_ms
        self.state = self.DEEP
        self.deep_intervals: List[_TimeInterval] = []
        self.light_intervals: List[_TimeInterval] = []
        self.awake_intervals: List[_TimeInterval] = []
        self.cue_count = 0
        self.cue_interval_start_ms = 0
        self.now_ms = 0

    def set_time(self, now_ms: int) -> None:
        self.now_ms = now_ms

    def handle_deep_sleep(self) -> None:
        if self.state == self.DEEP and self.deep_intervals:
            self.deep_intervals[-1].end_ms = self.now_ms
        else:
            self.state = self.DEEP
            self.deep_intervals.append(
                _TimeInterval(self.now_ms - 5 * 60_000, self.now_ms),
            )

    def handle_light_sleep(self) -> Optional[str]:
        if self.state == self.LIGHT and self.light_intervals:
            self.light_intervals[-1].end_ms = self.now_ms
        else:
            self.state = self.LIGHT
            self.light_intervals.append(
                _TimeInterval(self.now_ms - EPOCH_MS, self.now_ms),
            )
            self.cue_count = 0
            self.cue_interval_start_ms = self.now_ms - EPOCH_MS
        return self._evaluate_rem()

    def handle_awake(self) -> None:
        if (
            self.awake_intervals
            and self.now_ms - self.awake_intervals[-1].end_ms <= 3 * 60_000
        ):
            self.awake_intervals[-1].end_ms = self.now_ms
        else:
            self.awake_intervals.append(
                _TimeInterval(self.now_ms - 3 * 60_000, self.now_ms),
            )

    def _evaluate_rem(self) -> Optional[str]:
        now = self.now_ms
        if now - self.sleep_start_ms < 55 * 60_000:
            return None
        if self.cue_count >= self.max_cues:
            return None
        if now - self.cue_interval_start_ms < 10 * 60_000:
            return None
        if self.awake_intervals and now - self.awake_intervals[-1].end_ms < 5 * 60_000:
            return None

        # Check awake overlap in current light interval
        if self.light_intervals:
            light = self.light_intervals[-1]
            awake_overlap = sum(
                max(0, min(a.end_ms, light.end_ms) - max(a.start_ms, light.start_ms))
                for a in self.awake_intervals
            )
            if awake_overlap > self.max_awake_ms:
                return None

            # Check deep sleep in window before light
            light_from = light.start_ms
            window_start = light_from - self.deep_window_ms
            deep_in_window = sum(
                max(0, min(d.end_ms, light_from) - max(d.start_ms, window_start))
                for d in self.deep_intervals
            )
            if deep_in_window < self.min_deep_ms:
                return None

        self.cue_count += 1
        self.cue_interval_start_ms = now
        return f"LUCID_CUE_{self.cue_count}"


# =============================================================================
# 1.13  Convenience: Raw Sensor → Full Result
# =============================================================================


def analyze_sleep_from_raw_accel(
    timestamps_ms: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    sample_rate_hz: float = 25.0,
    sensor_type: SensorType = SensorType.PHONE_ACCEL,
    sensitivity: Sensitivity = Sensitivity.MEDIUM,
    version: int = VERSION_EXPERIMENT3,
) -> SleepResult:
    """Complete pipeline: raw 3-axis accelerometer → sleep phases."""
    is_watch = sensor_type in (SensorType.SMARTWATCH, SensorType.BLE_ACCEL)

    # Magnitude
    magnitude = accel_magnitude_new(x, y, z)

    # Epoch (10 s windows, take max)
    samples_per_epoch = int(sample_rate_hz * EPOCH_SECONDS)
    epoched = epoch_max(magnitude, samples_per_epoch)

    # Baseline subtract
    actigraph = subtract_baseline(epoched)

    from_ms = int(timestamps_ms[0]) if len(timestamps_ms) > 0 else 0
    to_ms = int(timestamps_ms[-1]) if len(timestamps_ms) > 0 else 0

    return compute_hypnogram(
        actigraph,
        from_time_ms=from_ms,
        to_time_ms=to_ms,
        version=version,
        is_smartwatch=is_watch,
        sensitivity=sensitivity,
    )


###############################################################################
# Part 2 — Mi Health (com.xiaomi.fitness)
###############################################################################

# =============================================================================
# 2.0  Sleep Stage Constants  (SleepContract.java)
# =============================================================================


class MiSleepStage(IntEnum):
    """com.xiaomi.fitness.sleep.trace.analyze.SleepContract."""

    COLLECT_FAIL = -2
    ANALYZE_FAIL = -1
    UNKNOWN = 0
    STAGE_1ST = 1
    STAGE_2ND = 2
    STAGE_3RD = 3
    STAGE_4TH = 4
    REM = 5
    AWAKE = 6
    ON_BED = 7
    SLEEPING = 8  # generic sleep (no deep/light distinction)
    LIGHT = 9
    DEEP = 10

    @classmethod
    def is_sleep(cls, stage: int) -> bool:
        return stage in (
            cls.SLEEPING,
            cls.LIGHT,
            cls.DEEP,
            cls.REM,
            cls.STAGE_1ST,
            cls.STAGE_2ND,
            cls.STAGE_3RD,
            cls.STAGE_4TH,
        )

    @classmethod
    def is_awake(cls, stage: int) -> bool:
        return stage == cls.AWAKE

    @classmethod
    def has_deep_light(cls, stage: int) -> bool:
        """isOneOfDeepSleepStages: deep, light, or REM."""
        return stage in (cls.DEEP, cls.LIGHT, cls.REM)


# =============================================================================
# 2.1  Timing Constants  (SleepAnalyzeContract.java)
# =============================================================================

MI_UNPROTECTED_SLEEP_MS = 30 * 60_000  # 30 min
MI_SLEEPING_CYCLE_MS = 90 * 60_000  # 90 min
MI_MAX_LIGHT_SLEEP_MS = int(110 * 60_000 * 0.8)  # 88 min
MI_DEFAULT_PREPARE_SLEEP_MS = 2 * 60 * 60_000  # 2 hours
MI_AWAKE_DEBOUNCE_MS = 5 * 60_000  # 5 min (Beta)


# =============================================================================
# 2.2  LogTranslatorV2 — Event Classification from Sensor Logs
# =============================================================================


@dataclass
class MiSleepLog:
    """One row from the sleep_trace_log database table."""

    timestamp_ms: int
    event: int  # 1=motion, 2=interactive, 3=activity
    desc_bool: bool = False
    desc_float: float = 0.0
    hour_of_day: int = 0  # derived from timestamp


def log_has_motion(log: MiSleepLog) -> bool:
    """LogTranslatorV2.hasMotion: event==1 AND desc is true."""
    return log.event == 1 and log.desc_bool


def log_has_interactive(log: MiSleepLog) -> bool:
    """LogTranslatorV2.hasInteractive: event==2 AND desc is true."""
    return log.event == 2 and log.desc_bool


def log_has_activity(log: MiSleepLog) -> bool:
    """LogTranslatorV2.hasActivity: event==3 AND desc_float >= threshold.

    Threshold:  night (hour < 5 or hour > 19) → 30.0
                day   (5 ≤ hour ≤ 19)         → 70.0
    """
    if log.event != 3:
        return False
    threshold = 30.0 if (log.hour_of_day < 5 or log.hour_of_day > 19) else 70.0
    return log.desc_float >= threshold


# =============================================================================
# 2.3  SleepAnalyzerAlpha — Direct Event Mapping (version 8)
# =============================================================================


def analyze_alpha(log: MiSleepLog) -> int:
    """SleepAnalyzerAlpha: 1:1 mapping from event type to stage.

    motion/interactive → AWAKE (6), activity → SLEEPING (8), else → UNKNOWN (0)
    """
    if log.event == 1:  # motion
        return MiSleepStage.AWAKE
    if log.event == 2:  # interactive (screen)
        return MiSleepStage.AWAKE
    if log.event == 3:  # activity recognition
        return MiSleepStage.SLEEPING
    return MiSleepStage.UNKNOWN


# =============================================================================
# 2.4  SleepAnalyzerBeta — Debounced Analyzer (version 7)
# =============================================================================


class MiSleepAnalyzerBeta:
    """Port of SleepAnalyzerBeta.

    Uses 5-minute awake debounce window to consolidate brief awakenings.
    Integrates with UserSleepModel for sleep-state awareness.
    """

    def __init__(self, is_sleep_time: bool = True):
        """
        Parameters
        ----------
        is_sleep_time : if True, treats the analysis window as confirmed
                        sleep time (UserSleepModel state == 2).  If False,
                        activity events are not classified as AWAKE.
        """
        self.is_sleep_time = is_sleep_time
        self._awake_time_ms: int = -1
        self._last_stage: int = -1
        self._last_stage_time_ms: int = -1
        self._results: List[Tuple[int, int]] = []  # (timestamp_ms, stage)

    def process(self, log: MiSleepLog) -> List[Tuple[int, int]]:
        """Process one log entry; return list of (timestamp_ms, stage) pairs.

        May return 0, 1, or 2 pairs due to debounce hold-back logic.
        """
        stage = self._classify(log)
        if stage == MiSleepStage.UNKNOWN:
            return []
        return self._debounce(log.timestamp_ms, stage)

    def _classify(self, log: MiSleepLog) -> int:
        """SleepAnalyzerBeta.parseSleepLogStage."""
        if log_has_motion(log) or log_has_interactive(log):
            return MiSleepStage.AWAKE

        if self.is_sleep_time and log_has_activity(log):
            return MiSleepStage.AWAKE

        if self.is_sleep_time:
            return MiSleepStage.SLEEPING

        return MiSleepStage.UNKNOWN

    def _debounce(self, ts_ms: int, stage: int) -> List[Tuple[int, int]]:
        """SleepAnalyzerBeta.onParseSleepStage — 5-min awake consolidation."""
        out: List[Tuple[int, int]] = []

        if stage == MiSleepStage.AWAKE:
            if self._awake_time_ms == -1:
                # First awake event
                self._awake_time_ms = ts_ms
                out.append((ts_ms, stage))
            elif ts_ms - self._awake_time_ms <= MI_AWAKE_DEBOUNCE_MS:
                # Within 5-min window → hold back, emit AWAKE extension
                self._last_stage = stage
                self._last_stage_time_ms = ts_ms
                out.append((ts_ms - 1, MiSleepStage.AWAKE))
            else:
                # Window expired → release held stage, then emit current
                if self._last_stage != -1:
                    out.append((self._last_stage_time_ms, self._last_stage))
                self._awake_time_ms = ts_ms
                self._last_stage = -1
                out.append((ts_ms, stage))
        else:
            if (
                self._awake_time_ms != -1
                and ts_ms - self._awake_time_ms <= MI_AWAKE_DEBOUNCE_MS
            ):
                # Non-awake within debounce window → hold
                self._last_stage = stage
                self._last_stage_time_ms = ts_ms
                out.append((ts_ms - 1, MiSleepStage.AWAKE))
            else:
                # Outside window or no active debounce
                if self._last_stage != -1:
                    out.append((self._last_stage_time_ms, self._last_stage))
                    self._last_stage = -1
                self._awake_time_ms = -1
                out.append((ts_ms, stage))

        return out


# =============================================================================
# 2.5  SleepStageAnalyzer — Core Analysis Pipeline
# =============================================================================


@dataclass
class MiSleepStageBlock:
    """A contiguous block of a single sleep stage."""

    stage: int
    begin_ms: int
    end_ms: int

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.begin_ms


@dataclass
class MiSleepReport:
    """Result of Mi Health phone-based sleep analysis."""

    sleep_time_ms: int
    wake_time_ms: int
    stages: List[MiSleepStageBlock]

    @property
    def total_sleep_ms(self) -> int:
        return self.wake_time_ms - self.sleep_time_ms

    @property
    def total_awake_ms(self) -> int:
        return sum(s.duration_ms for s in self.stages if s.stage == MiSleepStage.AWAKE)


def mi_merge_stages(
    points: List[Tuple[int, int]],
) -> List[MiSleepStageBlock]:
    """SleepStageAnalyzer.StageMerger: merge consecutive same-stage points.

    For SLEEPING (8): end extends to next event's timestamp.
    For non-SLEEPING: end stays at last observed point in the block.
    UNKNOWN (0) is dropped.
    """
    if not points:
        return []

    blocks: List[MiSleepStageBlock] = []
    cur_stage = -1
    cur_begin = 0
    cur_end = 0

    for ts, stage in points:
        if stage == MiSleepStage.UNKNOWN:
            continue
        if stage == cur_stage:
            cur_end = ts
        else:
            if cur_stage > 0:
                blocks.append(MiSleepStageBlock(cur_stage, cur_begin, cur_end))
            cur_stage = stage
            cur_begin = ts
            cur_end = ts

    if cur_stage > 0:
        blocks.append(MiSleepStageBlock(cur_stage, cur_begin, cur_end))

    # Extend SLEEPING blocks: end = start of next block
    for i in range(len(blocks) - 1):
        if blocks[i].stage == MiSleepStage.SLEEPING:
            blocks[i] = MiSleepStageBlock(
                blocks[i].stage,
                blocks[i].begin_ms,
                blocks[i + 1].begin_ms,
            )

    return blocks


def mi_trim_stages(
    blocks: List[MiSleepStageBlock],
    *,
    prepare_sleep_ms: int = MI_DEFAULT_PREPARE_SLEEP_MS,
    unprotected_sleep_ms: int = MI_UNPROTECTED_SLEEP_MS,
) -> List[MiSleepStageBlock]:
    """SleepStageAnalyzer.trimStageList.

    Trim from front: first SLEEPING block ≥ prepare_sleep_ms.
    Trim from end:   last  SLEEPING block ≥ unprotected_sleep_ms.
    """
    # Find first qualifying sleep block
    first = -1
    for i, b in enumerate(blocks):
        if b.stage == MiSleepStage.SLEEPING and b.duration_ms >= prepare_sleep_ms:
            first = i
            break

    # Find last qualifying sleep block
    last = -1
    for i in range(len(blocks) - 1, -1, -1):
        if (
            blocks[i].stage == MiSleepStage.SLEEPING
            and blocks[i].duration_ms >= unprotected_sleep_ms
        ):
            last = i
            break

    if first == -1 or last == -1 or first > last:
        return []

    return blocks[first : last + 1]


def mi_analyze_sleep(
    logs: List[MiSleepLog],
    *,
    use_beta: bool = True,
    is_sleep_time: bool = True,
    has_custom_schedule: bool = False,
) -> Optional[MiSleepReport]:
    """Full Mi Health phone-based sleep analysis pipeline.

    1. Classify each log (Alpha or Beta analyzer)
    2. Merge into stage blocks
    3. Trim to valid sleep boundaries
    4. Build report
    """
    if not logs:
        return None

    # Step 1: classify
    if use_beta:
        analyzer = MiSleepAnalyzerBeta(is_sleep_time=is_sleep_time)
        points: List[Tuple[int, int]] = []
        for log in logs:
            points.extend(analyzer.process(log))
    else:
        points = [(log.timestamp_ms, analyze_alpha(log)) for log in logs]
        points = [(ts, s) for ts, s in points if s != MiSleepStage.UNKNOWN]

    if not points:
        return None

    # Step 2: merge
    blocks = mi_merge_stages(points)
    if not blocks:
        return None

    # Step 3: trim
    prepare_ms = (
        MI_MAX_LIGHT_SLEEP_MS if has_custom_schedule else MI_DEFAULT_PREPARE_SLEEP_MS
    )
    trimmed = mi_trim_stages(
        blocks,
        prepare_sleep_ms=prepare_ms,
        unprotected_sleep_ms=MI_UNPROTECTED_SLEEP_MS,
    )
    if not trimmed:
        return None

    # Remove non-sleep stages
    trimmed = [
        b
        for b in trimmed
        if MiSleepStage.is_sleep(b.stage) or MiSleepStage.is_awake(b.stage)
    ]
    if not trimmed:
        return None

    return MiSleepReport(
        sleep_time_ms=trimmed[0].begin_ms,
        wake_time_ms=trimmed[-1].end_ms,
        stages=trimmed,
    )


# =============================================================================
# 2.6  Mi Health Accelerometer Deep/Light  (AccCollector + PhoneSleepSDK)
# =============================================================================

MI_ACC_SAMPLING_HZ = 5  # AccCollector: 200 ms period
MI_ACC_SENTINEL = 100.0  # gap-fill value for all 3 axes
MI_ACC_MAX_MISSING_RATIO = 0.3  # 30% data loss tolerance


def mi_acc_gap_fill(
    timestamps_ms: np.ndarray,
    values: np.ndarray,
    *,
    min_gap_ms: int = 1000,
    fill_interval_ms: int = 500,
    sentinel: float = MI_ACC_SENTINEL,
) -> Tuple[np.ndarray, np.ndarray]:
    """AccCollector.insertUseLessData — fill gaps with sentinel values.

    If gap between consecutive samples ≥ min_gap_ms, insert sentinels
    every fill_interval_ms.
    """
    filled_ts: List[float] = []
    filled_val: List[float] = []

    for i in range(len(timestamps_ms)):
        if i > 0:
            gap = timestamps_ms[i] - timestamps_ms[i - 1]
            if gap >= min_gap_ms:
                n_fill = int(gap / fill_interval_ms)
                for k in range(n_fill):
                    filled_ts.append(timestamps_ms[i - 1] + (k + 1) * fill_interval_ms)
                    filled_val.append(sentinel)
        filled_ts.append(float(timestamps_ms[i]))
        filled_val.append(float(values[i]))

    return np.array(filled_ts), np.array(filled_val)


def mi_acc_check_collection(
    data_size: int,
    sleep_duration_units: int,
) -> bool:
    """AccDataDeal.collectSuccessful: ≤ 30% missing is acceptable.

    expected = sleep_duration * 2  (2 samples per time unit)
    """
    expected = sleep_duration_units * 2
    if expected <= 0:
        return False
    missing = (expected - data_size) / expected
    return missing <= MI_ACC_MAX_MISSING_RATIO


# =============================================================================
# 2.7  Wake Time Prediction  (WakeTimePrediction.java)
# =============================================================================

MI_PREDICTION_SAMPLE_SIZE = 14
MI_MAX_STDDEV_MINUTES = 30.0


def mi_predict_wake_time(
    wake_samples_minutes: List[float],
) -> Optional[float]:
    """WakeTimePrediction.SampleGroupModel.performCalc.

    Requires ≥ 3 samples.  Trimmed mean (remove min + max), then σ.
    Returns predicted minute-of-day if σ ≤ 30, else None.

    wake_samples_minutes: wake times as minute-of-day (e.g. 7:30 = 450).
    """
    if len(wake_samples_minutes) < 3:
        return None

    arr = sorted(wake_samples_minutes)
    # Trimmed mean: remove min and max
    trimmed = arr[1:-1]
    mean = sum(trimmed) / len(trimmed)

    # Standard deviation of trimmed set
    var = sum((v - mean) ** 2 for v in trimmed) / len(trimmed)
    stddev = math.sqrt(var)

    if stddev > MI_MAX_STDDEV_MINUTES:
        return None

    # Predicted wake = mean − σ (biased slightly earlier)
    predicted = mean - stddev
    if predicted < 0:
        predicted += 1440
    return predicted


###############################################################################
# Part 3 — Demo / Self-Test
###############################################################################

if __name__ == "__main__":
    print("=" * 72)
    print("Sleep Phase Detection — Reverse-Engineered Algorithm Demo")
    print("=" * 72)

    # --- Part A: Sleep as Android pipeline ---
    np.random.seed(42)
    n_epochs = 2880  # 8 hours at 10 s epochs

    # Simulate realistic movement: 5 sleep cycles of ~96 min
    t = np.arange(n_epochs)
    movement = np.zeros(n_epochs)
    cycle_len = 576

    for c in range(5):
        start = c * cycle_len
        end = min(start + cycle_len, n_epochs)
        for i in range(start, end):
            pos = (i - start) / cycle_len
            if pos < 0.35:
                movement[i] = np.random.exponential(0.02)
            elif pos < 0.45:
                frac = (pos - 0.35) / 0.10
                base = 0.02 * (1 - frac) + 0.15 * frac
                movement[i] = base + np.random.exponential(0.05)
            elif pos < 0.80:
                movement[i] = 0.1 + np.random.exponential(0.15)
            else:
                frac = (pos - 0.80) / 0.20
                base = 0.15 * (1 - frac) + 0.02 * frac
                movement[i] = base + np.random.exponential(0.03)

    # Awake periods
    movement[:36] = np.random.exponential(1.5, 36) + 1.0
    movement[1400:1430] = np.random.exponential(0.8, 30) + 0.8
    movement[-72:] = np.random.exponential(2.0, 72) + 1.5

    print(f"\nSimulated {n_epochs} epochs ({n_epochs * 10 / 3600:.1f} hours)")
    print(f"Movement range: {movement.min():.4f} – {movement.max():.2f}")

    result = compute_hypnogram(
        movement,
        from_time_ms=0,
        to_time_ms=n_epochs * EPOCH_MS,
    )

    print(f"\n--- Sleep as Android: Offline Hypnogram ---")
    print(
        f"Deep:   {result.total_deep_min:6.0f} min  "
        f"({result.deep_ratio * 100:.1f}% of deep+light)"
    )
    print(f"Light:  {result.total_light_min:6.0f} min")
    print(f"REM:    {result.total_rem_min:6.0f} min")
    print(f"Awake:  {result.total_awake_min:6.0f} min")
    print(f"Cycles: {result.deep_cycles}")

    print(f"\nIntervals:")
    for iv in result.intervals:
        s = iv.start_epoch * 10 / 60
        e = iv.end_epoch * 10 / 60
        print(
            f"  {s:6.1f}–{e:6.1f} min  {iv.phase.name:8s}  "
            f"({iv.length_minutes:.1f} min)"
        )

    # --- Part B: Real-time tracker ---
    print(f"\n--- Sleep as Android: Real-Time Tracker ---")
    tracker = SleepTracker()
    counts = {p: 0 for p in SleepPhase}
    for val in movement:
        phase = tracker.update(float(val))
        counts[phase] += 1

    for phase, cnt in counts.items():
        print(f"  {phase.name:8s}: {cnt * 10 / 60:6.1f} min  ({cnt} epochs)")

    # --- Part C: Mi Health phone sleep ---
    print(f"\n--- Mi Health: Phone-Based Sleep Trace ---")
    # Simulate a night of logs: sleep from 23:00 to 07:00
    logs: List[MiSleepLog] = []
    base_ts = 1_700_000_000_000  # arbitrary base

    # 23:00–23:15: still using phone (screen events)
    for m in range(0, 15):
        logs.append(
            MiSleepLog(base_ts + m * 60_000, event=2, desc_bool=True, hour_of_day=23)
        )
    # 23:15–06:45: sleeping (occasional motion sensor checks, no activity)
    for m in range(15, 465):
        hour = (23 + m // 60) % 24
        logs.append(
            MiSleepLog(base_ts + m * 60_000, event=1, desc_bool=False, hour_of_day=hour)
        )
    # 03:00: brief wake (motion detected for 2 min)
    for m in range(240, 242):
        logs[m] = MiSleepLog(
            base_ts + m * 60_000, event=1, desc_bool=True, hour_of_day=3
        )
    # 06:45–07:00: waking up (screen + motion)
    for m in range(465, 480):
        logs.append(
            MiSleepLog(base_ts + m * 60_000, event=2, desc_bool=True, hour_of_day=7)
        )

    report = mi_analyze_sleep(logs, use_beta=True)
    if report:
        total_h = report.total_sleep_ms / 3_600_000
        awake_m = report.total_awake_ms / 60_000
        print(f"Sleep: {total_h:.1f} hours, Awake: {awake_m:.0f} min")
        print(f"Stages: {len(report.stages)} blocks")
        for blk in report.stages:
            name = MiSleepStage(blk.stage).name
            dur = blk.duration_ms / 60_000
            print(f"  {name:10s}  {dur:6.1f} min")
    else:
        print("No sleep detected (check log data)")

    # --- Part D: Wake prediction ---
    print(f"\n--- Mi Health: Wake Time Prediction ---")
    samples: List[float] = [
        420.0,
        425.0,
        430.0,
        415.0,
        435.0,
        420.0,
        428.0,
        422.0,
        418.0,
        432.0,
        425.0,
        420.0,
        430.0,
        425.0,
        419.0,
    ]  # ~7:00 ± 7 min
    pred = mi_predict_wake_time(samples)
    if pred is not None:
        h, m = divmod(int(pred), 60)
        print(f"Predicted wake: {h:02d}:{m:02d} ({pred:.0f} min of day)")
    else:
        print("Prediction: insufficient data or σ > 30 min")

    print("\nDone.")
