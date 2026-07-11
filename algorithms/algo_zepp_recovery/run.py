"""Build per-night Zepp readiness features from raw RR/HR, score them with the
ported Zepp algorithm, and validate against Whoop recovery ground truth.

Usage:
    cd algorithms && source .venv/bin/activate
    python3 algo_zepp_recovery/run.py

Outputs (algo_zepp_recovery/):
    features.csv        per-night RMSSD / RHR / subscores / recovery + Whoop GT
    results.json        correlation / MAE summary for every variant
    dashboard.html      Zepp-recovery vs Whoop-recovery scatter + time series
"""

import json
import sqlite3
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
ALGO_ROOT = HERE.parent
sys.path.insert(0, str(ALGO_ROOT))

from algo_zepp_recovery import zepp_recovery as zr  # noqa: E402
from data.loader import load_ground_truth            # noqa: E402

DB_PATH = ALGO_ROOT / "data" / "raw" / "whoop_unified.db"
BERLIN = timedelta(hours=1)

# Deep-locked RMSSD: our own sleep stager (algo12 "hybrid", deep recall ~86.8%
# OOF) supplies the slow-wave-sleep windows in production (no Whoop GT needed).
# Restricting RR to deep sleep + the Zepp artifact filter brings RMSSD to the
# ~85 ms Whoop scale (r~0.70 vs Whoop HRV) WITHOUT any calibration scalar.
_STAGER_DIR = ALGO_ROOT / "algo12_seq"
_DEEP_WIN_SEC = 120
_DEEP_INT = 2  # 0=awake 1=light 2=deep 3=rem


def load_stager_deep_secs():
    """Return {wake_date_str: set(unix-second)} of DEEP windows from the
    algo12 hybrid OOF predictions.  Empty dict if artifacts are missing."""
    npz = _STAGER_DIR / "dataset.npz"
    pred = _STAGER_DIR / "preds" / "hybrid.npy"
    if not (npz.exists() and pred.exists()):
        return {}
    d = np.load(npz, allow_pickle=True)
    nid, ts, dates = d["night_ids"], d["timestamps"], list(d["dates"])
    stage = np.load(pred)
    if len(stage) != len(nid):
        return {}
    out = {}
    for k, n in enumerate(sorted(set(nid))):
        if k >= len(dates):
            continue
        idx = np.where(nid == n)[0]
        secs = set()
        for w in ts[idx[stage[idx] == _DEEP_INT]]:
            secs.update(range(int(w), int(w) + _DEEP_WIN_SEC))
        out[str(dates[k])] = secs
    return out


# --- assumed profile (no birthdate in exports) -----------------------------
# Owner: Dietrich Munier. user_body_measurement.json -> max_heart_rate 189.
# 208 - 0.7*age = 189  => age ~= 27.  Assume age 28, male.  age<=50 => "young"
# HRV/RHR branch (threshold 101 ms).  Gender is unused by HRV/RHR subscores.
ASSUMED_AGE = 28


# ---------------------------------------------------------------------------
# 1. Load raw RR + HR, build per-night sleep windows
# ---------------------------------------------------------------------------
def load_raw():
    con = sqlite3.connect(DB_PATH)
    # valid 2025-2027 only; keep records with HR>30
    q = """
        SELECT timestamp, heartRate, rr1Ms, rr2Ms, rr3Ms, rrCount,
               accelX, accelY, accelZ
        FROM sensor_records
        WHERE timestamp BETWEEN strftime('%s','2025-01-01')
                            AND strftime('%s','2027-01-01')
          AND heartRate > 30
        ORDER BY timestamp
    """
    df = pd.read_sql_query(q, con)
    con.close()
    df["dt_local"] = (pd.to_datetime(df["timestamp"], unit="s", utc=True)
                      .dt.tz_localize(None) + BERLIN)
    # movement magnitude (deviation from 1g)
    for c in ("accelX", "accelY", "accelZ"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
        df.loc[df[c].abs() >= 20, c] = 0.0
    df["mov"] = (np.sqrt(df.accelX**2 + df.accelY**2 + df.accelZ**2) - 1.0).abs()
    return df


def rr_series(sub):
    """Ordered RR(ms) sequence from rr1/rr2/rr3 columns over a time slice."""
    out = []
    for r1, r2, r3 in zip(sub.rr1Ms.values, sub.rr2Ms.values, sub.rr3Ms.values):
        for v in (r1, r2, r3):
            if v is not None and not pd.isna(v) and 200 < v < 2500:
                out.append(float(v))
    return out


def detect_sleep_window(night_df):
    """Return (asleep_mask, rhr) for the main sleep period in a night slice.

    Sleep = contiguous low-HR + low-movement region.  RHR = lowest rolling
    5-min mean HR inside the window (matches common/preprocessing.compute_rhr).
    """
    if len(night_df) < 600:           # need >~10 min of data
        return None, None, None
    g = night_df.sort_values("timestamp").reset_index(drop=True)
    hr = g.heartRate.astype(float).values
    mov = g.mov.values

    # smooth HR (~3 min) to find low-HR sleep plateau
    win = 180
    s = pd.Series(hr).rolling(win, center=True, min_periods=30).mean().values
    thr = np.nanpercentile(s, 20) + 8.0       # near nightly minimum + margin
    asleep = (s <= thr) & (mov < 0.06)
    if asleep.sum() < 1200:                   # <20 min asleep -> reject
        return None, None, None

    # resting HR: lowest 5-min (300s) rolling mean within asleep region
    hr_sleep = pd.Series(np.where(asleep, hr, np.nan))
    roll = hr_sleep.rolling(300, min_periods=150).mean()
    rhr = float(np.nanmin(roll.values)) if np.isfinite(roll.values).any() else None

    # deep-sleep proxy for HRV: the asleep samples with the lowest smoothed HR
    # (most stable, artifact-free) -- matches how Whoop/Zepp sample HRV in SWS
    s_asleep = np.where(asleep, s, np.nan)
    finite = s_asleep[np.isfinite(s_asleep)]
    deep = np.zeros_like(asleep)
    if finite.size > 600:
        deep_thr = np.nanpercentile(finite, 25)        # lowest-quartile HR
        deep = asleep & (s_asleep <= deep_thr)
    return asleep, rhr, deep


def build_nights(df):
    """One row per wake-up date D using sleep night (D-1 evening .. D morning)."""
    rows = []
    deep_map = load_stager_deep_secs()      # {date_str: set(deep unix-seconds)}
    dates = sorted(df.dt_local.dt.date.unique())
    for d in dates:
        # window: previous day 19:00 -> day D 12:00 (local)
        start = datetime.combine(d, datetime.min.time()) - timedelta(hours=5)   # D-1 19:00
        end = datetime.combine(d, datetime.min.time()) + timedelta(hours=12)     # D 12:00
        mask = (df.dt_local >= start) & (df.dt_local < end)
        night = df.loc[mask]
        if len(night) < 1200:
            continue
        asleep, rhr, deep = detect_sleep_window(night)
        if asleep is None:
            continue
        sleep_df = night.iloc[np.where(asleep)[0]]
        # DEEP-LOCKED RMSSD (validated 2026-06-25): restrict RR to slow-wave
        # sleep, then apply the Zepp [0.75,1.5]xmean + 3-SD filter.  Deep windows
        # come from our own stager (algo12 hybrid) in production; if the stager
        # artifacts are unavailable we fall back to the lowest-HR-quartile `deep`
        # proxy from detect_sleep_window.  This lands RMSSD at the ~85 ms Whoop
        # scale (r~0.70 vs Whoop HRV) with NO post-hoc calibration scalar.
        date_str = d.isoformat()
        deep_secs = deep_map.get(date_str)
        if deep_secs:
            deep_mask = sleep_df["timestamp"].astype(int).isin(deep_secs).values
            deep_df = sleep_df.iloc[np.where(deep_mask)[0]]
        else:
            deep_idx = np.where(asleep & deep)[0]
            deep_df = night.iloc[deep_idx]
        rr = rr_series(deep_df)
        if len(rr) < 30:                       # too little deep RR -> full window
            rr = rr_series(sleep_df)
        rmssd = zr.compute_rmssd(rr) if len(rr) >= 30 else 0.0

        # crude sleep timing for the optional sleep subscore (no GT leakage)
        ts_sleep = sleep_df.dt_local
        dur_h = len(sleep_df) / 3600.0
        onset_hour = ts_sleep.iloc[0].hour + ts_sleep.iloc[0].minute / 60.0
        # WASO proxy: low-HR gaps inside the sleep span (very approximate)
        span = (ts_sleep.iloc[-1] - ts_sleep.iloc[0]).total_seconds() / 3600.0
        waso_min = max(0.0, (span - dur_h) * 60.0)

        rows.append({
            "date": d.isoformat(),
            "n_rr": len(rr),
            "rmssd_ms": round(rmssd, 1) if rmssd else np.nan,
            "rhr_bpm": round(rhr, 1) if rhr else np.nan,
            "sleep_h": round(dur_h, 2),
            "onset_hour": round(onset_hour, 2),
            "waso_min": round(waso_min, 1),
        })
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Score chronologically with rolling personal baseline
# ---------------------------------------------------------------------------
# NOTE: the old RMSSD_CAL=0.69 device->physiological scalar is REMOVED.  It was
# a band-aid for whole-night RMSSD running ~1.4x hot.  Deep-locking RMSSD to
# slow-wave sleep (build_nights) lands the median at ~85 ms natively, so no
# calibration scalar is needed or wanted.


def score_nights(feat):
    hrv_hist, rhr_hist = [], []
    last_hrv = last_rhr = None
    recs = []
    for _, r in feat.iterrows():
        rmssd = r.rmssd_ms if pd.notna(r.rmssd_ms) and r.rmssd_ms > 0 else None
        rhr = r.rhr_bpm if pd.notna(r.rhr_bpm) and r.rhr_bpm > 0 else None

        hrv_s = zr.hrv_subscore(rmssd, hrv_hist, last_hrv, age=ASSUMED_AGE)
        rhr_s = zr.rhr_subscore(rhr, rhr_hist, last_rhr)
        slp_s = zr.sleep_subscore(r.sleep_h, r.onset_hour, r.waso_min, 1,
                                  age=ASSUMED_AGE) if pd.notna(r.sleep_h) else None

        rec_hrv = zr.fuse([hrv_s])
        rec_rhr = zr.fuse([rhr_s])
        rec_hrv_rhr = zr.recovery_from_subs(hrv=hrv_s, rhr=rhr_s)
        rec_full = zr.recovery_from_subs(hrv=hrv_s, rhr=rhr_s, ment=slp_s)

        recs.append({
            "hrv_sub": hrv_s, "rhr_sub": rhr_s, "sleep_sub": slp_s,
            "zepp_hrv_only": rec_hrv, "zepp_rhr_only": rec_rhr,
            "zepp_hrv_rhr": rec_hrv_rhr, "zepp_full": rec_full,
        })

        # update rolling state with today's valid values
        if rmssd is not None:
            hrv_hist.append(rmssd)
            last_hrv = hrv_s
        if rhr is not None:
            rhr_hist.append(rhr)
            last_rhr = rhr_s

    return pd.concat([feat.reset_index(drop=True), pd.DataFrame(recs)], axis=1)


def score_from_whoop_inputs(merged):
    """Score the Zepp recovery formula using Whoop's reported HRV(ms)/RHR(bpm)
    as the physiological inputs, with the same chronological rolling baseline.
    Tests whether the Zepp *formula* tracks Whoop recovery independent of our
    RR extraction quality."""
    df = merged.sort_values("date").reset_index(drop=True)
    hrv_hist, rhr_hist = [], []
    last_hrv = last_rhr = None
    out = []
    for _, r in df.iterrows():
        hrv = float(r.whoop_hrv_ms) if pd.notna(r.whoop_hrv_ms) else None
        rhr = float(r.whoop_rhr_bpm) if pd.notna(r.whoop_rhr_bpm) else None
        hs = zr.hrv_subscore(hrv, hrv_hist, last_hrv, age=ASSUMED_AGE)
        rs = zr.rhr_subscore(rhr, rhr_hist, last_rhr)
        out.append({
            "zepp_whoopin_hrv": zr.fuse([hs]),
            "zepp_whoopin_rhr": zr.fuse([rs]),
            "zepp_whoopin_hrv_rhr": zr.recovery_from_subs(hrv=hs, rhr=rs),
        })
        if hrv is not None:
            hrv_hist.append(hrv); last_hrv = hs
        if rhr is not None:
            rhr_hist.append(rhr); last_rhr = rs
    return pd.concat([df, pd.DataFrame(out)], axis=1)


# ---------------------------------------------------------------------------
# 3. Validate against Whoop recovery GT
# ---------------------------------------------------------------------------
def metrics(pred, truth):
    m = pred.notna() & truth.notna()
    p, t = pred[m].astype(float), truth[m].astype(float)
    if len(p) < 3:
        return {"n": int(len(p)), "pearson": None, "spearman": None, "mae": None}
    return {
        "n": int(len(p)),
        "pearson": round(float(pearsonr(p, t)[0]), 3),
        "spearman": round(float(spearmanr(p, t)[0]), 3),
        "mae": round(float(np.abs(p - t).mean()), 2),
    }


def main():
    print("Loading raw RR/HR ...")
    df = load_raw()
    print(f"  {len(df):,} records  {df.dt_local.dt.date.min()} .. {df.dt_local.dt.date.max()}")

    print("Building per-night features ...")
    feat = build_nights(df)
    print(f"  {len(feat)} nights with a usable sleep window")

    print("Scoring chronologically (rolling baseline) ...")
    scored = score_nights(feat)

    print("Loading Whoop recovery ground truth ...")
    gt = load_ground_truth()
    gt = gt[["date", "recovery_score", "hrv_ms", "rhr_bpm"]].rename(
        columns={"hrv_ms": "whoop_hrv_ms", "rhr_bpm": "whoop_rhr_bpm"})
    merged = scored.merge(gt, on="date", how="left")

    have_gt = merged.recovery_score.notna()
    n_gt = int(have_gt.sum())
    print(f"  {n_gt} nights matched a Whoop recovery score")

    # Diagnostic: run the SAME Zepp formula on Whoop's OWN HRV/RHR inputs
    # (isolates formula fidelity from our noisy RR-derived RMSSD).
    merged = score_from_whoop_inputs(merged)

    variants = {
        "HRV-only": "zepp_hrv_only",
        "RHR-only": "zepp_rhr_only",
        "HRV+RHR": "zepp_hrv_rhr",
        "HRV+RHR+Sleep": "zepp_full",
        "HRV+RHR (Whoop inputs)": "zepp_whoopin_hrv_rhr",
        "HRV-only (Whoop inputs)": "zepp_whoopin_hrv",
        "RHR-only (Whoop inputs)": "zepp_whoopin_rhr",
    }
    results = {"n_nights_total": int(len(merged)),
               "n_nights_with_gt": n_gt,
               "assumed_age": ASSUMED_AGE,
               "variants": {}}
    print("\n=== Zepp recovery vs Whoop recovery ===")
    for name, col in variants.items():
        mm = metrics(merged[col], merged.recovery_score)
        results["variants"][name] = mm
        print(f"  {name:16s} n={mm['n']:3d}  r={mm['pearson']}  "
              f"rho={mm['spearman']}  MAE={mm['mae']}")

    # sanity: our RMSSD/RHR vs Whoop's reported HRV/RHR
    results["sensor_vs_whoop"] = {
        "rmssd_vs_whoop_hrv": metrics(merged.rmssd_ms, merged.whoop_hrv_ms),
        "rhr_vs_whoop_rhr": metrics(merged.rhr_bpm, merged.whoop_rhr_bpm),
    }
    print("\n=== Sensor-derived vs Whoop-reported (sanity) ===")
    print(f"  RMSSD vs Whoop HRV: {results['sensor_vs_whoop']['rmssd_vs_whoop_hrv']}")
    print(f"  RHR   vs Whoop RHR: {results['sensor_vs_whoop']['rhr_vs_whoop_rhr']}")

    # save artifacts
    merged.to_csv(HERE / "features.csv", index=False)
    (HERE / "results.json").write_text(json.dumps(results, indent=2))
    make_dashboard(merged, results)
    print(f"\nSaved: {HERE/'features.csv'}")
    print(f"       {HERE/'results.json'}")
    print(f"       {HERE/'dashboard.html'}")
    return merged, results


def make_dashboard(merged, results):
    gt = merged[merged.recovery_score.notna()].copy()
    gt["d"] = pd.to_datetime(gt.date)

    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    # scatter: sensor-RR vs formula-ceiling (Whoop inputs)
    ax[0].scatter(gt.recovery_score, gt.zepp_hrv_rhr, alpha=0.6,
                  label="sensor RR (raw)", color="#888")
    ax[0].scatter(gt.recovery_score, gt.zepp_whoopin_hrv_rhr, alpha=0.7,
                  label="Whoop HRV/RHR inputs", color="#2a7")
    ax[0].plot([0, 100], [0, 100], "k--", lw=1, alpha=0.5)
    ax[0].set_xlabel("Whoop recovery")
    ax[0].set_ylabel("Zepp recovery (HRV+RHR)")
    vs = results["variants"]["HRV+RHR"]
    vw = results["variants"]["HRV+RHR (Whoop inputs)"]
    ax[0].set_title(f"sensor r={vs['pearson']}  |  Whoop-inputs r={vw['pearson']} "
                    f"MAE={vw['mae']}  n={vw['n']}")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    # time series
    ax[1].plot(gt.d, gt.recovery_score, "-o", ms=3, label="Whoop", color="#c33")
    ax[1].plot(gt.d, gt.zepp_whoopin_hrv_rhr, "-o", ms=3,
               label="Zepp (Whoop inputs)", color="#2a7")
    ax[1].plot(gt.d, gt.zepp_hrv_rhr, "-o", ms=2, alpha=0.5,
               label="Zepp (sensor RR)", color="#888")
    ax[1].set_title("Recovery over time")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    png = HERE / "scatter.png"
    fig.savefig(png, dpi=90)
    plt.close(fig)

    rows = "".join(
        f"<tr><td>{k}</td><td>{m['n']}</td><td>{m['pearson']}</td>"
        f"<td>{m['spearman']}</td><td>{m['mae']}</td></tr>"
        for k, m in results["variants"].items())
    html = f"""<!doctype html><html><head><meta charset=utf-8>
<title>Zepp Recovery vs Whoop</title>
<style>body{{font-family:system-ui,Arial;margin:24px;background:#111;color:#eee}}
table{{border-collapse:collapse;margin:12px 0}}td,th{{border:1px solid #444;padding:6px 12px}}
th{{background:#222}}img{{max-width:100%;background:#fff;border-radius:8px}}
.cav{{color:#bbb;max-width:900px;line-height:1.5}}</style></head><body>
<h1>Zepp / Huami readiness vs Whoop recovery</h1>
<p class=cav>Nights with a usable sleep window: <b>{results['n_nights_total']}</b> &middot;
matched to a Whoop recovery score: <b>{results['n_nights_with_gt']}</b> &middot;
assumed age {results['assumed_age']} (young branch).</p>
<table><tr><th>Variant</th><th>n</th><th>Pearson r</th><th>Spearman &rho;</th><th>MAE</th></tr>
{rows}</table>
<img src="scatter.png">
<p class=cav>Subscores included: HRV (RMSSD&rarr;baseline+population+blend) and RHR
(same shape). The fuller variant adds a sleep subscore from sensor-detected sleep
duration/onset (WASO is a coarse proxy). Skin-temperature, AHI, AFib and
body-battery subscores are excluded (native 0xFF), as they need binary LUTs /
per-minute passes not ported here.</p>
</body></html>"""
    (HERE / "dashboard.html").write_text(html)


if __name__ == "__main__":
    main()
