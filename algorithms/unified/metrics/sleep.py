"""Sleep metric module — from RAW sensor data only.

Pipeline:
  1. detect_sleep_window(night_df) -> (onset_ts, offset_ts): find the main sleep
     bout from HR drop below a personal threshold + sustained low movement/gyro.
  2. Run the algo12_seq v3 hypnogram (4-state Viterbi over gate-driven emissions)
     over the detected window -> per-2-min Awake/Light/Deep/REM stages.
  3. Derive duration, time-in-bed, efficiency, WASO, latency, stage minutes/pct,
     and a 0-100 sleep performance score.
  4. Compare to Whoop ground truth (deep_dive start/end + per-second stage labels,
     and ctx.gt['sleep_score']) via cmp_block — comparison only, never an input.

Publishes into ctx: ctx.sleep_df, ctx.extras['sleep_window'], ctx.extras['hypnogram'].
Never raises — degrades gracefully on missing RR, short nights, or no ground truth.
"""

import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..contract import DayContext, cmp_block

# ─────────────────────────── paths / imports of project code ──────────────────
ALGO_ROOT = Path(__file__).resolve().parent.parent.parent  # .../algorithms
for p in (str(ALGO_ROOT), str(ALGO_ROOT / "algo12_seq")):
    if p not in sys.path:
        sys.path.insert(0, p)

# UTC+1 (the project's local offset, see CLAUDE.md). timestamps are epoch seconds.
_LOCAL_TZ = timezone(timedelta(hours=1))

STAGE_NAMES = {0: "awake", 1: "light", 2: "deep", 3: "rem"}
SLEEP_NEED_MIN = 480.0  # ~8h target for performance score
_WINDOW_MIN = 2.0       # one hypnogram window = 2 min (WINDOW_SEC=120)

# Lazy singletons — model load is cheap relative to DB load but only do it once.
_V3_MODEL = None
_V3_FAILED = False
_PARSE_BOUNDS = None


def _get_model():
    """Load the algo12_seq v3 stager (CascadeModelV3). Returns None on failure
    so the caller can fall back."""
    global _V3_MODEL, _V3_FAILED
    if _V3_MODEL is not None or _V3_FAILED:
        return _V3_MODEL
    try:
        from predict_v3 import CascadeModelV3  # noqa: E402
        _V3_MODEL = CascadeModelV3()
    except Exception:
        _V3_FAILED = True
        _V3_MODEL = None
    return _V3_MODEL


def _get_bounds_parser():
    global _PARSE_BOUNDS
    if _PARSE_BOUNDS is None:
        try:
            from algo5_ml.features import _parse_deep_dive_sleep_bounds
            _PARSE_BOUNDS = _parse_deep_dive_sleep_bounds
        except Exception:
            _PARSE_BOUNDS = False  # sentinel: tried and unavailable
    return _PARSE_BOUNDS if _PARSE_BOUNDS else None


def _iso(ts):
    if ts is None:
        return None
    return datetime.fromtimestamp(float(ts), tz=_LOCAL_TZ).isoformat()


# ─────────────────────────── sleep-window detection ──────────────────────────
# Detection constants. Calibrated OFFLINE against Whoop deep_dive ground-truth
# bounds over 80 nights (Jan–May 2026); see commit notes. compute() runs on RAW
# data only — these are baked-in constants, not a runtime ground-truth input.
#
# Tuning result (vs the previous core-anchoring detector):
#   duration MAE 162.6 → 58.2 min,  bias −118 → +5,  within-±30min 24% → 48%,
#   onset MAE 157 → 62,  offset MAE 96 → 58  (median |dur err| 40 min).
#
# The old detector eroded the leading/trailing edges via a quiet-density "core"
# anchor, systematically clipping the real light sleep Whoop counts at the night's
# start and end. The new detector instead:
#   1. smooths per-minute HR (median filter) and finds the longest sustained
#      below-band block (gap-bridged) — this is the robust sleep core,
#   2. extends the ONSET backward over the evening HR descent (Whoop counts the
#      settling-in light sleep, whose HR is still above the deep band),
#   3. trims the OFFSET inward by a fixed amount — Whoop scores final-wake several
#      minutes before the wrist HR actually climbs out of the sleep band.
_SM_WIN = 16        # HR median-smoothing half-window (minutes)
_BAND_FRAC = 0.40   # sleep band cut = p10 + frac*(p90-p10) of the night's HR
_GAP_MIN = 70       # max non-quiet minutes bridged inside one sleep bout
_EDGE_FRAC = 0.50   # onset back-extension band (relative, higher = more permissive)
_EDGE_DIP = 40      # tolerated consecutive above-band minutes during back-extension
_OFF_TRIM = 15      # minutes trimmed off the trailing edge (Whoop wakes earlier)
_MIN_BLOCK_MIN = 30  # never trim/shrink a bout below this


def _ffill(a):
    """Forward- then back-fill NaNs so HR is defined across coverage gaps."""
    out = a.copy()
    last = np.nan
    for i in range(len(out)):
        if np.isfinite(out[i]):
            last = out[i]
        else:
            out[i] = last
    last = np.nan
    for i in range(len(out) - 1, -1, -1):
        if np.isfinite(out[i]):
            last = out[i]
        elif np.isfinite(last):
            out[i] = last
    return out


def _median_smooth(a, w):
    """Centered median filter of half-width w (minutes)."""
    n = len(a)
    out = np.full(n, np.nan)
    for i in range(n):
        seg = a[max(0, i - w):min(n, i + w + 1)]
        seg = seg[np.isfinite(seg)]
        if len(seg):
            out[i] = np.median(seg)
    return out


def detect_sleep_window(night_df: pd.DataFrame):
    """Detect the main sleep bout from raw sensor data.

    Strategy (all from raw signals, no Whoop input — see constants above):
      * Resample HR to 1-min bins over the night search span, forward/back-fill
        coverage gaps, and median-smooth.
      * Sleep "band" = HR below ``p10 + _BAND_FRAC*(p90-p10)`` of the night's HR
        distribution. The longest gap-bridged below-band run is the sleep core.
      * Extend the onset backward over the evening HR descent (a more permissive
        band) so early light sleep is included; trim the offset inward a little
        because Whoop's final-wake precedes the wrist HR climbing out of band.

    Returns (onset_ts, offset_ts) as epoch seconds, or (None, None) if the night
    is too sparse to detect anything.
    """
    if night_df is None or len(night_df) < 30:
        return None, None

    df = night_df.sort_values("timestamp")
    ts = df["timestamp"].values.astype(float)
    hr = pd.to_numeric(df.get("hr"), errors="coerce").values.astype(float)

    valid_hr = hr[(hr > 30) & (hr < 200)]
    if len(valid_hr) < 20:
        return None, None

    t0 = ts.min()
    minute = ((ts - t0) // 60).astype(int)
    n_min = int(minute.max()) + 1
    if n_min < 20:
        return None, None

    # per-minute median HR
    hr_m = np.full(n_min, np.nan)
    for m in range(n_min):
        sel = minute == m
        if not sel.any():
            continue
        h = hr[sel]
        h = h[(h > 30) & (h < 200)]
        if len(h):
            hr_m[m] = np.median(h)

    have_hr = np.isfinite(hr_m)
    if have_hr.sum() < 20:
        return None, None

    hr_f = _ffill(hr_m)
    hr_s = _median_smooth(hr_f, _SM_WIN)

    # personal sleep band from the night's own HR distribution
    hv = hr_m[have_hr]
    p10 = np.percentile(hv, 10)
    p90 = np.percentile(hv, 90)
    band = p10 + _BAND_FRAC * (p90 - p10)
    quiet = np.isfinite(hr_s) & (hr_s <= band)

    # longest gap-bridged below-band run = sleep core
    runs = []
    i = 0
    while i < n_min:
        if quiet[i]:
            j = i
            gap = 0
            last_quiet = i
            while j < n_min:
                if quiet[j]:
                    last_quiet = j
                    gap = 0
                else:
                    gap += 1
                    if gap > _GAP_MIN:
                        break
                j += 1
            runs.append((i, last_quiet))
            i = last_quiet + 1
        else:
            i += 1

    if not runs:
        return None, None

    lo, hi = max(runs, key=lambda r: r[1] - r[0])

    # ONSET: extend backward over the evening HR descent (more permissive band).
    relax = p10 + _EDGE_FRAC * (p90 - p10)
    onset_min = lo
    dip = 0
    k = lo
    while k - 1 >= 0:
        k -= 1
        if np.isfinite(hr_s[k]) and hr_s[k] <= relax:
            onset_min = k
            dip = 0
        else:
            dip += 1
            if dip > _EDGE_DIP:
                break

    # OFFSET: trim inward — Whoop's final wake precedes the wrist HR climb.
    offset_min = hi - _OFF_TRIM
    if offset_min < onset_min + _MIN_BLOCK_MIN:
        offset_min = hi

    onset_ts = float(t0 + onset_min * 60)
    offset_ts = float(t0 + (offset_min + 1) * 60)  # inclusive of last quiet minute
    return onset_ts, offset_ts


# ─────────────────────────── hypnogram ───────────────────────────────────────
def _run_hypnogram(night_df, onset_ts, offset_ts):
    """Run the v3 stager. Returns (timestamps array, int phase array, stager_name)."""
    model = _get_model()
    if model is not None:
        try:
            tss, phases = model.predict(night_df, onset_ts, offset_ts)
            if len(phases):
                return np.asarray(tss, float), np.asarray(phases, int), "algo12_v3"
        except Exception:
            pass
    # fallback: algo5_ml engine phase predictor (returns 2-min-aligned dict list)
    try:
        from algo5_ml.engine import MLScoringEngine  # type: ignore
        from common.preprocessing import compute_rhr
        from algo5_ml.features import PHASE_TO_INT
        eng = MLScoringEngine()
        eng.load()
        sleep_df = night_df[(night_df["timestamp"] >= onset_ts)
                            & (night_df["timestamp"] < offset_ts)].copy()
        rhr = compute_rhr(sleep_df)
        res = eng.predict_phases(sleep_df, rhr, onset_ts, offset_ts)
        if res:
            # windows are WINDOW_SEC-strided from onset_ts in order
            tss = [float(onset_ts) + i * 120 for i in range(len(res))]
            phases = [PHASE_TO_INT.get(r["phase"], 1) for r in res]
            return np.asarray(tss, float), np.asarray(phases, int), "algo5_fallback"
    except Exception:
        pass
    return np.array([]), np.array([]), "none"


def _to_2min(tss, phases):
    """Collapse the 1-min-stride hypnogram onto non-overlapping 2-min slots so each
    physical 2 minutes gets one stage label (majority of overlapping windows)."""
    if len(tss) == 0:
        return [], np.array([])
    t0 = tss.min()
    slot = ((tss - t0) // 120).astype(int)
    out_ts, out_ph = [], []
    for s in range(int(slot.max()) + 1):
        sel = slot == s
        if not sel.any():
            continue
        vals = phases[sel]
        # majority vote, tie -> lowest stage int (favours awake/light over deep/rem)
        counts = np.bincount(vals, minlength=4)
        out_ph.append(int(np.argmax(counts)))
        out_ts.append(float(t0 + s * 120))
    return out_ts, np.array(out_ph, int)


# ─────────────────────────── ground-truth helpers ────────────────────────────
def _whoop_bounds_and_stages(date_str):
    """Returns (start_ts, end_ts, stage_pct dict, total_secs) from deep_dive, or
    (None, None, None, None)."""
    parser = _get_bounds_parser()
    if parser is None:
        return None, None, None, None
    try:
        second_gt, s, e = parser(date_str)
    except Exception:
        return None, None, None, None
    if not second_gt or s is None or e is None:
        return None, None, None, None
    counts = {"awake": 0, "light": 0, "deep": 0, "rem": 0}
    for phase in second_gt.values():
        if phase in counts:
            counts[phase] += 1
    total = sum(counts.values())
    if total == 0:
        return s, e, None, None
    pct = {k: 100.0 * v / total for k, v in counts.items()}
    return s, e, pct, total


# ─────────────────────────── main entry ──────────────────────────────────────
def compute(ctx: DayContext) -> dict:
    try:
        return _compute(ctx)
    except Exception as e:  # absolute safety net — must never raise
        return {"status": "error", "error": f"{type(e).__name__}: {e}"}


def _compute(ctx: DayContext) -> dict:
    night = ctx.night_df()
    onset_ts, offset_ts = detect_sleep_window(night)

    if onset_ts is None or offset_ts is None or (offset_ts - onset_ts) < 60 * 30:
        # not enough to score a night
        ctx.sleep_df = night.iloc[0:0].copy() if night is not None else None
        ctx.extras["sleep_window"] = {"onset_ts": None, "offset_ts": None}
        ctx.extras["hypnogram"] = []
        return {"status": "no_sleep_detected",
                "onset": None, "offset": None, "duration_min": None}

    # publish the real sleep window + sliced sensor rows for downstream modules
    sleep_df = night[(night["timestamp"] >= onset_ts) & (night["timestamp"] < offset_ts)].copy()
    ctx.sleep_df = sleep_df
    ctx.extras["sleep_window"] = {"onset_ts": float(onset_ts), "offset_ts": float(offset_ts)}

    tss, phases, stager = _run_hypnogram(night, onset_ts, offset_ts)
    out_ts, out_ph = _to_2min(tss, phases)
    ctx.extras["hypnogram"] = [
        {"ts": _iso(t), "stage": STAGE_NAMES[int(p)]} for t, p in zip(out_ts, out_ph)
    ]

    tib_min = (offset_ts - onset_ts) / 60.0

    # stage minutes (each 2-min slot = 2 min)
    stage_min = {"awake": 0.0, "light": 0.0, "deep": 0.0, "rem": 0.0}
    for p in out_ph:
        stage_min[STAGE_NAMES[int(p)]] += _WINDOW_MIN
    staged_total = sum(stage_min.values())

    if staged_total <= 0:
        # hypnogram failed; report window-only metrics
        return {
            "status": "no_hypnogram",
            "stager": stager,
            "onset": _iso(onset_ts), "offset": _iso(offset_ts),
            "duration_min": round(tib_min, 1), "tib_min": round(tib_min, 1),
            "efficiency_pct": None, "latency_min": None, "waso_min": None,
            "stages_min": None, "stages_pct": None, "performance_score": None,
            "vs_whoop": {},
        }

    asleep_min = stage_min["light"] + stage_min["deep"] + stage_min["rem"]
    waso_min = stage_min["awake"]
    efficiency = 100.0 * asleep_min / staged_total if staged_total else None

    # sleep latency: minutes from window onset until first non-awake 2-min slot
    latency_min = 0.0
    for p in out_ph:
        if int(p) == 0:
            latency_min += _WINDOW_MIN
        else:
            break

    stage_pct = {k: (100.0 * v / staged_total if staged_total else None)
                 for k, v in stage_min.items()}

    # performance score 0-100: sleep-need fulfilment, efficiency, and a WASO
    # penalty (Whoop's score drops with fragmentation even when duration is met).
    need_ratio = min(1.0, asleep_min / SLEEP_NEED_MIN)
    eff_ratio = (efficiency or 0.0) / 100.0
    waso_pen = max(0.0, 1.0 - waso_min / 90.0)  # full credit <=0 WASO, 0 at 90 min
    performance = round(100.0 * (0.55 * need_ratio + 0.30 * eff_ratio
                                 + 0.15 * waso_pen), 1)

    # ─────────────── ground-truth comparison (never an input) ───────────────
    w_start, w_end, w_pct, _ = _whoop_bounds_and_stages(ctx.date)
    sleep_score_gt = None
    if ctx.gt:
        v = ctx.gt.get("sleep_score")
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            sleep_score_gt = float(v)

    vs = {}
    # onset / offset diffs (minutes; + means we are later than Whoop)
    if w_start is not None:
        vs["onset_diff_min"] = cmp_block((onset_ts - w_start) / 60.0, 0.0, round_to=1)
    else:
        vs["onset_diff_min"] = cmp_block(None, None, round_to=1)
    if w_end is not None:
        vs["offset_diff_min"] = cmp_block((offset_ts - w_end) / 60.0, 0.0, round_to=1)
    else:
        vs["offset_diff_min"] = cmp_block(None, None, round_to=1)

    whoop_dur = ((w_end - w_start) / 60.0) if (w_start is not None and w_end is not None) else None
    vs["duration_min"] = cmp_block(tib_min, whoop_dur, round_to=1)

    for st in ("awake", "light", "deep", "rem"):
        vs[f"{st}_pct"] = cmp_block(stage_pct[st],
                                    (w_pct[st] if w_pct else None), round_to=1)

    vs["performance"] = cmp_block(performance, sleep_score_gt, round_to=1)

    # short returned hypnogram (compact stage list); full one is in ctx.extras
    short_hyp = [STAGE_NAMES[int(p)][0].upper() for p in out_ph]  # e.g. ['A','L','D','R',...]

    return {
        "status": "ok",
        "stager": stager,
        "onset": _iso(onset_ts),
        "offset": _iso(offset_ts),
        "duration_min": round(tib_min, 1),
        "tib_min": round(tib_min, 1),
        "total_sleep_min": round(asleep_min, 1),
        "efficiency_pct": round(efficiency, 1) if efficiency is not None else None,
        "latency_min": round(latency_min, 1),
        "waso_min": round(waso_min, 1),
        "stages_min": {k: round(v, 1) for k, v in stage_min.items()},
        "stages_pct": {k: (round(v, 1) if v is not None else None) for k, v in stage_pct.items()},
        "performance_score": performance,
        "vs_whoop": vs,
        "hypnogram": short_hyp,
    }
