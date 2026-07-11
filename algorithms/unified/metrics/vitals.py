"""Vitals module — HRV (RMSSD/SDNN/pNN50), RHR, respiratory rate, SpO2, skin
temperature, computed from RAW sensor data only.

Whoop measures these during sleep (specifically RHR/HRV during slow-wave sleep),
so we prefer ctx.sleep_df when the sleep module has published it. When sleep_df
is unavailable (sleep module not run / no detected window), we fall back to a
"quiet night" frame: the lowest-HR, lowest-movement portion of the night search
span (prev-day 18:00 -> this-day 14:00). As a last resort we use the whole day.

compute_vitals(df) is exposed so the recovery module can reuse the exact same
RAW-derived vitals (import unified.metrics.vitals; vitals.compute_vitals(frame)).

RHR + respiratory rate are calibrated OFFLINE against Whoop ground truth (78
nights, 2026-06-17) and the constants baked in here; at runtime they are computed
from RAW data only. See module-level CAL_* constants and the rationale below.

  RHR: Whoop's RHR ~= HR during the deepest/most-restful sleep, NOT the absolute
  5-min minimum (which sat ~5 bpm too low: MAE 5.9, bias -5.3, corr 0.48). We now
  take the P25 of HR over the detected DEEP-sleep windows (when a hypnogram is
  available) + a small calibrated offset. Validated LONO: MAE 1.4, bias ~0,
  corr 0.84. When no per-stage hypnogram is available (compute_vitals called
  standalone) we approximate deep sleep with a whole-sleep HR percentile + offset
  (MAE ~1.1, corr ~0.72).

  Respiratory rate: the old single global RSA PSD peak grabbed noise (MAE 3.0,
  corr 0.01, bias -3.0). We now slide overlapping 3-min windows over the sleep
  RR-interval series, reject windows with too few / irregular beats, take the
  dominant frequency in a tightened 0.13-0.40 Hz band per window, and report the
  MEDIAN across windows + a small calibrated offset. Validated: MAE ~1.0, bias ~0.
  (Whoop's resp_rate GT has very little night-to-night variance (std ~0.35 bpm),
  so we calibrate bias/MAE rather than chasing a slope that would not generalize.)

Whoop ground truth (gt['hrv_ms'], gt['rhr_bpm'], gt['resp_rate']) is used ONLY
for the {value, whoop, delta} comparison blocks, never as an input.
"""

import numpy as np
import pandas as pd

from ..contract import DayContext, cmp_block
from common.preprocessing import (
    compute_hrv_rmssd,
    compute_hrv_sdnn,
    compute_pnn50,
)

# ── Calibration constants (fit offline vs Whoop GT, 77 nights, 2026-06-17) ──
# RHR over detected deep-sleep windows: P25 of HR + offset.
CAL_RHR_DEEP_PCT = 25
CAL_RHR_DEEP_OFFSET = 1.23
# RHR fallback (no hypnogram): whole-sleep HR percentile + offset.
CAL_RHR_SLEEP_PCT = 40
CAL_RHR_SLEEP_OFFSET = 2.08
# Respiratory rate windowed-median estimator.
CAL_RESP_OFFSET = 0.65
CAL_RESP_BAND = (0.13, 0.40)      # Hz  (~7.8-24 breaths/min)
CAL_RESP_WIN_SEC = 180            # Welch segment length per window
CAL_RESP_MIN_BEATS = 60          # reject sparse windows
CAL_RESP_MAX_ARTIFACT = 0.15      # reject windows with >15% big RR jumps


def _quiet_night_frame(ctx: DayContext) -> pd.DataFrame:
    """Best-available sleep-like frame when ctx.sleep_df is missing.

    Take the night search span and keep its quiet portion (low HR + low
    movement), which approximates the asleep window Whoop measures over.
    """
    night = ctx.night_df()
    if night is None or night.empty:
        return ctx.day_df

    hr = night["hr"]
    valid = hr[hr > 0]
    if len(valid) < 60:
        # Not enough usable HR in the night span; just use the day.
        return ctx.day_df if not ctx.day_df.empty else night

    # Keep rows in the bottom HR band (asleep is the low-HR regime).
    hr_thr = float(np.percentile(valid, 40))
    mask = (night["hr"] > 0) & (night["hr"] <= hr_thr)

    # Add a movement filter when movement data is usable.
    mv = night.get("movement")
    if mv is not None and mv.notna().any():
        mv_thr = float(np.nanpercentile(mv.values, 60))
        mask = mask & (mv.fillna(mv_thr) <= mv_thr)

    quiet = night[mask]
    if len(quiet) >= 300:
        return quiet.copy()

    # Relax to HR-only band if the combined filter was too aggressive.
    relaxed = night[(night["hr"] > 0) & (night["hr"] <= hr_thr)]
    if len(relaxed) >= 60:
        return relaxed.copy()
    return night.copy()


def _best_frame(ctx: DayContext) -> pd.DataFrame:
    """Pick the frame to compute vitals over, mirroring Whoop's sleep window."""
    sdf = getattr(ctx, "sleep_df", None)
    if sdf is not None and not sdf.empty and (sdf["hr"] > 0).sum() >= 60:
        return sdf
    return _quiet_night_frame(ctx)


def _deep_mask_from_ctx(ctx: DayContext, frame: pd.DataFrame):
    """Per-row boolean mask marking deep-sleep rows in `frame`, from the sleep
    module's published hypnogram (ctx.extras['hypnogram'], 2-min slots). Returns
    None when no usable hypnogram is available (caller falls back to the
    whole-sleep percentile proxy)."""
    try:
        hyp = (getattr(ctx, "extras", None) or {}).get("hypnogram") or []
        if not hyp or frame is None or frame.empty or "timestamp" not in frame:
            return None
        hyp_ts = np.array([pd.Timestamp(h["ts"]).timestamp() for h in hyp], dtype=float)
        hyp_st = np.array([str(h.get("stage", "")) for h in hyp])
        if len(hyp_ts) == 0:
            return None
        order = np.argsort(hyp_ts)
        hyp_ts = hyp_ts[order]
        hyp_st = hyp_st[order]
        rows = frame["timestamp"].values.astype(float)
        idx = np.clip(np.searchsorted(hyp_ts, rows, side="right") - 1, 0, len(hyp_st) - 1)
        return hyp_st[idx] == "deep"
    except Exception:
        return None


def _safe(fn, df, default=None):
    try:
        v = fn(df)
        if v is None:
            return default
        v = float(v)
        if not np.isfinite(v):
            return default
        return v
    except Exception:
        return default


def _rhr_from_deep(df: pd.DataFrame, deep_mask) -> float | None:
    """RHR = P25 of HR over detected deep-sleep rows + calibrated offset.

    Falls back to a whole-sleep HR percentile + offset when the deep mask is
    missing or has too few rows (keeps compute_vitals usable standalone)."""
    try:
        if "hr" not in df.columns:
            return None
        hr = df["hr"].values.astype(float)
        pos = hr > 0
        if pos.sum() < 5:
            return None

        if deep_mask is not None:
            try:
                dm = np.asarray(deep_mask, dtype=bool)
                if dm.shape[0] == hr.shape[0]:
                    sub = hr[dm & pos]
                    if len(sub) >= 30:
                        v = float(np.percentile(sub, CAL_RHR_DEEP_PCT)) + CAL_RHR_DEEP_OFFSET
                        return v if np.isfinite(v) else None
            except Exception:
                pass

        # Fallback: whole-sleep HR percentile + offset (proxies deep sleep).
        sub = hr[pos]
        if len(sub) < 5:
            return None
        v = float(np.percentile(sub, CAL_RHR_SLEEP_PCT)) + CAL_RHR_SLEEP_OFFSET
        return v if np.isfinite(v) else None
    except Exception:
        return None


def _resp_windowed(df: pd.DataFrame) -> float | None:
    """Respiratory rate from RSA: median of per-window dominant frequencies.

    Slides overlapping windows over the RR-interval series, rejects sparse /
    irregular windows, picks the dominant freq in the tightened resp band per
    window, returns the median + calibrated offset. None when no clean estimate."""
    try:
        if "rr1_ms" not in df.columns:
            return None
        from scipy.interpolate import interp1d
        from scipy.signal import welch

        rr = df["rr1_ms"].values.astype(float)
        rr = rr[(~np.isnan(rr)) & (rr > 200) & (rr < 2500)]
        if len(rr) < 60:
            return None

        cumtime = np.cumsum(rr) / 1000.0
        cumtime -= cumtime[0]
        total = float(cumtime[-1])
        if total < 90:
            return None

        fs = 4.0
        lo, hi = CAL_RESP_BAND
        win = CAL_RESP_WIN_SEC
        step = win * 0.5
        peaks = []
        t0 = 0.0
        while t0 + win <= total + 1e-6:
            m = (cumtime >= t0) & (cumtime < t0 + win)
            seg_rr = rr[m]
            seg_t = cumtime[m]
            t0 += step
            if len(seg_rr) < CAL_RESP_MIN_BEATS:
                continue
            d = np.abs(np.diff(seg_rr))
            if len(d) == 0 or np.mean(d > 200) >= CAL_RESP_MAX_ARTIFACT:
                continue
            t_u = np.arange(seg_t[0], seg_t[-1], 1.0 / fs)
            if len(t_u) < 128:
                continue
            kind = "cubic" if len(seg_rr) > 4 else "linear"
            try:
                fi = interp1d(seg_t, seg_rr, kind=kind, fill_value="extrapolate")
            except Exception:
                fi = interp1d(seg_t, seg_rr, kind="linear", fill_value="extrapolate")
            ru = fi(t_u)
            ru = ru - np.mean(ru)
            nper = min(len(ru), 512)
            freqs, psd = welch(ru, fs=fs, nperseg=nper)
            band = (freqs >= lo) & (freqs <= hi)
            if not band.any() or psd[band].max() <= 0:
                continue
            peaks.append(float(freqs[band][np.argmax(psd[band])] * 60.0))

        if len(peaks) < 3:
            return None
        v = float(np.median(peaks)) + CAL_RESP_OFFSET
        return v if np.isfinite(v) else None
    except Exception:
        return None


def compute_vitals(df: pd.DataFrame, deep_mask=None) -> dict:
    """RAW-derived vitals for a given frame. Robust to missing RR / SpO2.

    deep_mask (optional): per-row boolean array marking detected deep-sleep rows
    in `df`, used to compute Whoop-style RHR. When omitted (e.g. recovery.py
    calling compute_vitals(frame)), RHR falls back to a whole-sleep HR percentile.

    Returns: hrv_rmssd, hrv_sdnn, pnn50, rhr, resp_rate, spo2_mean, spo2_min,
    plus skin_temp mean/min/max (None when unavailable).
    """
    out = {
        "hrv_rmssd": None,
        "hrv_sdnn": None,
        "pnn50": None,
        "rhr": None,
        "resp_rate": None,
        "spo2_mean": None,
        "spo2_min": None,
        "skin_temp_mean": None,
        "skin_temp_min": None,
        "skin_temp_max": None,
    }
    if df is None or len(df) == 0:
        return out

    # --- HRV family (needs RR intervals) ---
    has_rr = "rr1_ms" in df.columns and df["rr1_ms"].notna().any()
    if has_rr:
        rmssd = _safe(lambda d: compute_hrv_rmssd(d, method="sws"), df)
        # compute_hrv_rmssd returns 0.0 on too-few beats; treat 0 as missing.
        out["hrv_rmssd"] = rmssd if (rmssd and rmssd > 0) else None
        sdnn = _safe(compute_hrv_sdnn, df)
        out["hrv_sdnn"] = sdnn if (sdnn and sdnn > 0) else None
        pnn = _safe(compute_pnn50, df)
        out["pnn50"] = pnn  # 0 is a legitimate value here
        # Improved windowed-median RSA respiratory estimator (calibrated).
        out["resp_rate"] = _resp_windowed(df)

    # --- RHR (HR-based, deep-sleep-anchored + calibrated, always attempt) ---
    if "hr" in df.columns and (df["hr"] > 0).any():
        out["rhr"] = _rhr_from_deep(df, deep_mask)

    # --- SpO2 ---
    # The raw 0x2F SpO2 field in this dataset is largely uncalibrated PPG-contact
    # noise (most values sit far below any physiological floor). Restrict to a
    # plausible oximetry range; if almost nothing survives, report None rather
    # than emitting a misleading sub-physiological "percentage".
    if "spo2" in df.columns:
        spo2 = df["spo2"].dropna()
        spo2 = spo2[(spo2 >= 85) & (spo2 <= 100)]
        if len(spo2) >= 10:
            out["spo2_mean"] = float(spo2.mean())
            out["spo2_min"] = float(spo2.min())

    # --- Skin temperature ---
    if "skin_temp" in df.columns:
        st = df["skin_temp"].dropna()
        # Plausible wrist skin temp range; drop sensor garbage.
        st = st[(st > 20) & (st < 45)]
        if len(st) > 0:
            out["skin_temp_mean"] = float(st.mean())
            out["skin_temp_min"] = float(st.min())
            out["skin_temp_max"] = float(st.max())

    return out


def compute(ctx: DayContext) -> dict:
    frame = _best_frame(ctx)
    deep_mask = _deep_mask_from_ctx(ctx, frame)
    v = compute_vitals(frame, deep_mask=deep_mask)

    gt = ctx.gt or {}

    def _gt(key):
        val = gt.get(key)
        if val is None:
            return None
        try:
            val = float(val)
            return val if np.isfinite(val) else None
        except (TypeError, ValueError):
            return None

    report = {
        # Metrics Whoop reports -> wrapped comparison blocks.
        "hrv_rmssd": cmp_block(v["hrv_rmssd"], _gt("hrv_ms"), round_to=1),
        "rhr": cmp_block(v["rhr"], _gt("rhr_bpm"), round_to=1),
        "respiratory_rate": cmp_block(v["resp_rate"], _gt("resp_rate"), round_to=1),
        # No Whoop GT -> raw values only.
        "hrv_sdnn": round(v["hrv_sdnn"], 1) if v["hrv_sdnn"] is not None else None,
        "pnn50": round(v["pnn50"], 1) if v["pnn50"] is not None else None,
        "spo2_mean": round(v["spo2_mean"], 1) if v["spo2_mean"] is not None else None,
        "spo2_min": round(v["spo2_min"], 1) if v["spo2_min"] is not None else None,
        "skin_temp": {
            "mean": round(v["skin_temp_mean"], 2) if v["skin_temp_mean"] is not None else None,
            "min": round(v["skin_temp_min"], 2) if v["skin_temp_min"] is not None else None,
            "max": round(v["skin_temp_max"], 2) if v["skin_temp_max"] is not None else None,
        },
        # Provenance: where did we measure (helps debugging the fallback path).
        "source": (
            "sleep_df"
            if (getattr(ctx, "sleep_df", None) is not None and not ctx.sleep_df.empty
                and (ctx.sleep_df["hr"] > 0).sum() >= 60)
            else "quiet_night"
        ),
        "frame_samples": int(len(frame)) if frame is not None else 0,
        "rhr_anchor": "deep_sleep" if deep_mask is not None else "sleep_pctl",
    }
    return report
