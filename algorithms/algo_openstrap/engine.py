"""Faithful Python port of OpenStrap/analytics (TypeScript).

Each function mirrors the upstream `src/*.ts` math 1:1 (same constants,
thresholds, edge-cases). Comments cite the upstream file. Where the upstream
consumes already-decoded "minute" objects, build_minutes() reproduces
rollup.ts + the decode.ts `activity = stddev(|accel|(g))` actigraphy signal
from our raw sensor DataFrame.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
import pandas as pd

PHASES = ["awake", "light", "deep", "rem"]


# ─────────────────────────────────────────────────────────────────────────────
# Minute rollups  (rollup.ts + decode.ts activity signal)
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Minute:
    ts: int
    hr_avg: float
    hr_min: float
    hr_max: float
    activity: float   # actigraphy = stddev of |accel|(g) within the minute
    wrist_on: bool


def build_minutes(df: pd.DataFrame) -> list[Minute]:
    """Fold raw sensor rows into per-minute buckets (rollup.ts).

    decode.ts defines activity = stddev of per-sample |accel|(g). Our loader
    already exposes `movement = sqrt(ax^2+ay^2+az^2) - 1`. We take the
    per-minute stddev of |movement| as the actigraphy intensity — the same
    g-scale, std-based signal the upstream emits. wrist_on = any worn sample
    (hr>30) in the minute. hr_avg over worn samples only.
    """
    if df.empty:
        return []
    ts = df["timestamp"].values.astype(np.int64)
    bucket = (ts // 60) * 60
    hr = df["hr"].values.astype(float)
    mv = np.abs(df["movement"].values.astype(float)) if "movement" in df else np.zeros(len(df))
    out: list[Minute] = []
    for b in np.unique(bucket):
        m = bucket == b
        hrm = hr[m]
        worn = hrm[hrm > 30]
        act = float(np.std(mv[m])) if m.sum() > 1 else 0.0
        out.append(Minute(
            ts=int(b),
            hr_avg=float(np.mean(worn)) if len(worn) else 0.0,
            hr_min=float(np.min(worn)) if len(worn) else 0.0,
            hr_max=float(np.max(worn)) if len(worn) else 0.0,
            activity=act,
            wrist_on=len(worn) > 0,
        ))
    out.sort(key=lambda x: x.ts)
    return out


def is_hr_usable(m: Minute) -> bool:
    return m.wrist_on and m.hr_avg > 0


# ─────────────────────────────────────────────────────────────────────────────
# Sleep  (sleep.ts) — Cole-Kripke + HR-dip fusion + percentile-band stages
# ─────────────────────────────────────────────────────────────────────────────
CK_W = [1.06, 0.54, 0.58, 0.76, 2.3, 0.74, 0.67]  # window [-4..+2]
MAX_GAP_MIN = 20
MAX_SLEEP_MIN = 14 * 60


def _estimate_stages(sleep_epochs: list[Minute], rhr: float):
    """BETA stage estimator (sleep.ts estimateStages). Bands the night's OWN
    sleeping-HR distribution: bottom ~22% + quiet -> deep, top ~21% + quiet ->
    rem, erratic mid-band -> rem, else light. NO variability gating (upstream
    found it mis-fired on minute-averaged HR)."""
    if not sleep_epochs:
        return None
    hrs = [m.hr_avg for m in sleep_epochs if m.hr_avg > 0]
    mean_hr = float(np.mean(hrs)) if hrs else rhr
    acts = [m.activity for m in sleep_epochs]
    mean_act = float(np.mean(acts)) if acts else 0.0

    s = sorted(hrs)

    def q(p):
        if not s:
            return mean_hr
        return s[min(len(s) - 1, int(p * len(s)))]

    deep_edge = q(0.22)
    rem_edge = q(0.79)
    hr_spread = max(1.0, q(0.9) - q(0.1)) if hrs else 1.0
    big_jump = max(6.0, hr_spread * 0.6)

    light = deep = rem = 0
    labels = []
    for i, m in enumerate(sleep_epochs):
        low_act = m.activity <= mean_act
        hr = m.hr_avg if m.hr_avg > 0 else mean_hr
        prev = sleep_epochs[i - 1].hr_avg if i > 0 and sleep_epochs[i - 1].hr_avg > 0 else hr
        nxt = sleep_epochs[i + 1].hr_avg if i + 1 < len(sleep_epochs) and sleep_epochs[i + 1].hr_avg > 0 else hr
        hr_jump = max(abs(hr - prev), abs(hr - nxt))
        if low_act and hr <= deep_edge:
            deep += 1; labels.append("deep")
        elif low_act and hr >= rem_edge:
            rem += 1; labels.append("rem")
        elif low_act and hr_jump > big_jump:
            rem += 1; labels.append("rem")
        else:
            light += 1; labels.append("light")
    return {"light_min": light, "deep_min": deep, "rem_min": rem, "labels": labels}


def _segment(asleep: list[bool], max_gap: int):
    """Longest consolidated period: grows over asleep epochs + short interior
    awake gaps (<= max_gap); a longer awake run ends the period."""
    n = len(asleep)
    best = (-1, -1, 0)
    pf = pl = -1
    pa = 0
    gap = 0

    def close(best, pf, pl, pa):
        if pf >= 0 and pa > best[2]:
            best = (pf, pl, pa)
        return best

    for i in range(n):
        if asleep[i]:
            if pf < 0:
                pf = i
            pl = i
            pa += 1
            gap = 0
        elif pf >= 0:
            gap += 1
            if gap > max_gap:
                best = close(best, pf, pl, pa)
                pf = pl = -1; pa = 0; gap = 0
    best = close(best, pf, pl, pa)
    return best  # (start, end, asleep_count)


def calc_sleep(minutes: list[Minute], rhr: float):
    """sleep.ts calcSleep. Returns dict with onset/wake ts, durations, efficiency,
    per-minute phase labels (over the main sleep period), stage minute counts.

    Per-minute phase semantics for the dashboard: epochs inside the main period
    get their stage label; interior awake epochs -> 'awake'; everything outside
    the main period is not emitted (caller treats as awake)."""
    sorted_m = sorted(minutes, key=lambda x: x.ts)
    n = len(sorted_m)
    empty = dict(onset_ts=None, wake_ts=None, duration_min=0, in_bed_min=0,
                 efficiency=0.0, stages=None, phases=[], confidence=0.0)
    if n == 0:
        return empty

    # 1. Cole-Kripke + HR-dip fusion -> asleep per epoch.
    asleep = [False] * n
    for i in range(n):
        sc = 0.0
        for k in range(len(CK_W)):
            idx = i + (k - 4)
            if 0 <= idx < n:
                sc += CK_W[k] * sorted_m[idx].activity
        sc *= 0.001
        m = sorted_m[i]
        if not m.wrist_on:
            asleep[i] = False
            continue
        a = sc < 1
        if m.hr_avg > 0:
            if m.hr_avg < 0.95 * rhr:
                a = True
            elif m.hr_avg > 1.15 * rhr:
                a = False
        asleep[i] = a

    # 2. Main consolidated period.
    start, end, ba = _segment(asleep, MAX_GAP_MIN)
    if start < 0 or ba == 0:
        return empty

    # 2a. Plausibility guard (>14h) -> re-segment with tighter gaps.
    if end - start + 1 > MAX_SLEEP_MIN:
        for tighter in (10, 5, 2):
            bs, be, _ = _segment(asleep, tighter)
            if bs >= 0:
                start, end = bs, be
                if be - bs + 1 <= MAX_SLEEP_MIN:
                    break
        if end - start + 1 > MAX_SLEEP_MIN:
            end = start + MAX_SLEEP_MIN - 1

    onset_ts = sorted_m[start].ts
    wake_ts = sorted_m[end].ts
    in_bed = sorted_m[start:end + 1]
    in_bed_min = len(in_bed)
    duration_min = sum(1 for i in range(start, end + 1) if asleep[i])
    efficiency = duration_min / in_bed_min if in_bed_min else 0.0

    # 3. Stages over asleep epochs within main sleep.
    sleep_epochs = [in_bed[i] for i in range(len(in_bed)) if asleep[start + i]]
    stages = _estimate_stages(sleep_epochs, rhr)

    # Build a per-minute phase timeline over [onset, wake]. asleep epochs get
    # their stage; interior awake epochs -> awake.
    phases = []
    si = 0
    stage_labels = stages["labels"] if stages else []
    for i in range(start, end + 1):
        ts = sorted_m[i].ts
        if asleep[i]:
            lab = stage_labels[si] if si < len(stage_labels) else "light"
            si += 1
            phases.append({"ts": ts, "phase": lab})
        else:
            phases.append({"ts": ts, "phase": "awake"})

    # 4. Confidence.
    has_hr = any(m.wrist_on and m.hr_avg > 0 for m in in_bed)
    has_act = any(m.activity > 0 for m in in_bed)
    completeness = (int(has_hr) + int(has_act)) / 3  # temp unavailable here
    coverage = min(1.0, in_bed_min / 240)
    confidence = completeness * coverage

    return dict(onset_ts=onset_ts, wake_ts=wake_ts, duration_min=duration_min,
                in_bed_min=in_bed_min, efficiency=round(efficiency, 4),
                stages={k: stages[k] for k in ("light_min", "deep_min", "rem_min")} if stages else None,
                phases=phases, confidence=round(confidence, 4))


# ─────────────────────────────────────────────────────────────────────────────
# HRV  (hrv.ts) — RMSSD/SDNN/pNN50, Lomb-Scargle LF/HF, Baevsky SI
# ─────────────────────────────────────────────────────────────────────────────
VLF_BAND = (0.0033, 0.04)
LF_BAND = (0.04, 0.15)
HF_BAND = (0.15, 0.4)


def clean_rr(rr: list[float]) -> list[float]:
    """Physiological 300-2000ms + successive-diff <=200ms artifact rejection."""
    physio = [x for x in rr if 300 <= x <= 2000]
    if len(physio) < 2:
        return physio
    out = [physio[0]]
    for i in range(1, len(physio)):
        if abs(physio[i] - out[-1]) <= 200:
            out.append(physio[i])
    return out


def time_domain_hrv(rr_raw: list[float]) -> dict:
    rr = clean_rr(rr_raw)
    n = len(rr)
    if n < 20:
        return dict(rmssd=None, sdnn=None, pnn50=None, mean_rr=None, mean_hr=None, n_beats=n)
    arr = np.array(rr, dtype=float)
    mean_rr = float(arr.mean())
    sdnn = float(np.sqrt(((arr - mean_rr) ** 2).sum() / (n - 1)))
    d = np.diff(arr)
    rmssd = float(np.sqrt((d ** 2).sum() / (n - 1)))
    pnn50 = float((np.abs(d) > 50).sum() / (n - 1) * 100)
    return dict(rmssd=round(rmssd, 1), sdnn=round(sdnn, 1), pnn50=round(pnn50, 1),
                mean_rr=round(mean_rr, 1), mean_hr=round(60000 / mean_rr, 1), n_beats=n)


def _lomb_scargle_band(t, x, f_lo, f_hi, df):
    t = np.asarray(t); x = np.asarray(x)
    power = 0.0; peak_power = -1.0; peak_freq = 0.0
    f = f_lo
    while f < f_hi:
        w = 2 * math.pi * f
        s2 = np.sin(2 * w * t).sum()
        c2 = np.cos(2 * w * t).sum()
        tau = math.atan2(s2, c2) / (2 * w)
        arg = w * (t - tau)
        cosv = np.cos(arg); sinv = np.sin(arg)
        xc = (x * cosv).sum(); xs = (x * sinv).sum()
        cc = (cosv * cosv).sum(); ss = (sinv * sinv).sum()
        p = 0.5 * ((xc * xc / cc if cc > 0 else 0) + (xs * xs / ss if ss > 0 else 0))
        power += p * df
        if p > peak_power:
            peak_power = p; peak_freq = f
        f += df
    return power, peak_freq, peak_power


def freq_domain_hrv(rr_raw: list[float]) -> dict:
    rr = clean_rr(rr_raw)
    none = dict(lf=None, hf=None, lf_hf=None, total_power=None, resp_rate=None, resp_conf=0.0)
    if len(rr) < 30:
        return none
    t = np.cumsum(np.array(rr) / 1000.0)
    mean = float(np.mean(rr))
    x = np.array(rr) - mean
    if t[-1] - t[0] < 60:
        return none
    df = 0.005
    lf, _, _ = _lomb_scargle_band(t, x, *LF_BAND, df)
    hf_p, hf_freq, hf_peak = _lomb_scargle_band(t, x, *HF_BAND, df)
    vlf, _, _ = _lomb_scargle_band(t, x, *VLF_BAND, df)
    total = vlf + lf + hf_p
    mean_hf = hf_p / ((HF_BAND[1] - HF_BAND[0]) / df)
    prominence = hf_peak / mean_hf if mean_hf > 0 else 0
    resp_conf = max(0.0, min(1.0, (prominence - 1) / 4))
    resp_rate = hf_freq * 60
    return dict(lf=round(lf, 1), hf=round(hf_p, 1),
                lf_hf=round(lf / hf_p, 3) if hf_p > 0 else None,
                total_power=round(total, 1),
                resp_rate=round(resp_rate, 1) if resp_conf >= 0.3 else None,
                resp_conf=round(resp_conf, 3))


def baevsky_si(rr_raw: list[float]) -> dict:
    rr = clean_rr(rr_raw)
    if len(rr) < 30:
        return dict(si=None, sqrt_si=None, n_beats=len(rr))
    BIN = 50
    bins = {}
    mx, mn = -math.inf, math.inf
    for r in rr:
        b = round(r / BIN) * BIN
        bins[b] = bins.get(b, 0) + 1
        mx = max(mx, r); mn = min(mn, r)
    mode_bin = max(bins, key=bins.get)
    mode_count = bins[mode_bin]
    Mo = mode_bin / 1000
    AMo = mode_count / len(rr) * 100
    MxDMn = (mx - mn) / 1000
    if Mo <= 0 or MxDMn <= 0:
        return dict(si=None, sqrt_si=None, n_beats=len(rr))
    si = AMo / (2 * Mo * MxDMn)
    return dict(si=round(si, 1), sqrt_si=round(math.sqrt(si), 2), n_beats=len(rr))


# ─────────────────────────────────────────────────────────────────────────────
# Recovery (recovery.ts) — Plews lnRMSSD z-score
# ─────────────────────────────────────────────────────────────────────────────
def calc_recovery(rmssd_today, baseline_rmssd: list[float]) -> dict:
    usable = [x for x in baseline_rmssd if x > 0]
    none = dict(score=None, rmssd=rmssd_today, baseline_rmssd=None, z=None, confidence=0.0)
    if rmssd_today is None or rmssd_today <= 0 or len(usable) < 5:
        return none
    ln_base = np.log(usable)
    m = float(ln_base.mean())
    sd = float(ln_base.std(ddof=1)) if len(ln_base) > 1 else 0.0
    base_rmssd = math.exp(m)
    if sd <= 0:
        return dict(score=None, rmssd=round(rmssd_today, 1),
                    baseline_rmssd=round(base_rmssd, 1), z=None, confidence=0.2)
    z = (math.log(rmssd_today) - m) / sd
    score = max(0, min(100, round(50 + 25 * z)))
    confidence = min(1.0, len(usable) / 21)
    return dict(score=score, rmssd=round(rmssd_today, 1), baseline_rmssd=round(base_rmssd, 1),
                z=round(z, 2), confidence=round(confidence, 4))


# ─────────────────────────────────────────────────────────────────────────────
# Strain (strain.ts) — Banister TRIMP over HR-reserve, log-scaled 0..21
# ─────────────────────────────────────────────────────────────────────────────
def calc_strain(minutes: list[Minute], rhr: float, max_hr: float, sex: str | None = None) -> dict:
    worn = [m for m in minutes if is_hr_usable(m)]
    k, b = (0.86, 1.67) if sex == "f" else (0.64, 1.92)
    trimp = 0.0
    denom = max_hr - rhr
    for m in worn:
        if denom <= 0:
            continue
        ratio = min(1.0, max(0.0, (m.hr_avg - rhr) / denom))
        trimp += ratio * k * math.exp(b * ratio)
    score = min(21.0, math.log(trimp + 1) / math.log(1.5))
    confidence = min(1.0, max(0.0, len(worn) / 30))
    return dict(score=round(score, 2), trimp=round(trimp, 4),
                max_hr_used=max_hr, confidence=round(confidence, 4))


# ─────────────────────────────────────────────────────────────────────────────
# Stress (stress.ts) — Baevsky SI z-score (personal-relative)
# ─────────────────────────────────────────────────────────────────────────────
def calc_stress(rr: list[float], baseline_si: list[float]) -> dict:
    si = baevsky_si(rr)
    fd = freq_domain_hrv(rr)
    td = time_domain_hrv(rr)
    none = dict(score=None, si=si["si"], lf_hf=fd["lf_hf"], rmssd=td["rmssd"], level=None, confidence=0.0)
    if si["si"] is None:
        return none
    usable = [x for x in baseline_si if x > 0]
    if len(usable) < 5:
        return dict(score=None, si=si["si"], lf_hf=fd["lf_hf"], rmssd=td["rmssd"], level=None,
                    confidence=round(min(0.4, si["n_beats"] / 300), 4))
    ln_base = np.log(usable)
    m = float(ln_base.mean()); sd = float(ln_base.std(ddof=1)) if len(ln_base) > 1 else 0.0
    score = z = None
    if sd > 0:
        z = (math.log(si["si"]) - m) / sd
        score = max(0, min(100, round(50 + 25 * z)))
    level = None if score is None else ("low" if score < 40 else "moderate" if score <= 70 else "elevated")
    confidence = min(1.0, len(usable) / 21) * min(1.0, si["n_beats"] / 300)
    return dict(score=score, si=si["si"], lf_hf=fd["lf_hf"], rmssd=td["rmssd"],
                level=level, confidence=round(confidence, 4))
