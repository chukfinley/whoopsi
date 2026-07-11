"""M2 — STRICT artifact / ectopic rejection on full-night beat-to-beat RR.

Question under test
-------------------
Our full-night RR->RMSSD runs ~1.4x HOT (median ~132 ms vs Whoop ~91 ms,
corr 0.65, MAE ~45 ms).  Hypothesis: missed/extra beats and ectopics from
wrist PPG inflate successive |dRR| and therefore RMSSD.  Aggressive,
standard HRV artifact-correction over the whole sleep window should deflate
RMSSD toward the Whoop ~91 ms scale.

This module implements the standard correction families, sweeps their
thresholds, and scores each against Whoop's per-night HRV (rMSSD-style):
  1. Malik / relative filter   (reject RR if >X% from previous valid RR)
  2. Kubios-style local filter (reject RR outside median +- k*local-std)
  3. Absolute physiological    (keep [300,2000] ms; reject dRR > X ms)
  4. Combined best-of, with exclude vs linear-interpolation reconstruction.

RMSSD = sqrt(mean(dRR^2)) on the survivors.  Metrics vs Whoop per-night HRV:
Pearson r, MAE (ms), median RMSSD (target ~91 ms).  The best config is then
plugged into the ported Zepp recovery pipeline (HRV+RHR fusion) and scored
against Whoop recovery.

Reuses the GT load + sleep-window detection + date alignment from run.py.

Usage:
    cd algorithms && source .venv/bin/activate
    python3 algo_zepp_recovery/rmssd_m2_artifact.py
"""

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
ALGO_ROOT = HERE.parent
sys.path.insert(0, str(ALGO_ROOT))

import algo_zepp_recovery.run as run        # noqa: E402  (load_raw / detect_sleep_window / rr_series)
from algo_zepp_recovery import zepp_recovery as zr  # noqa: E402
from data.loader import load_ground_truth   # noqa: E402

ASSUMED_AGE = run.ASSUMED_AGE


# ---------------------------------------------------------------------------
# RMSSD core
# ---------------------------------------------------------------------------
def rmssd_of(rr):
    """RMSSD (ms) = sqrt(mean(dRR^2)) on an ordered survivor RR sequence."""
    rr = np.asarray(rr, dtype=float)
    if rr.size < 5:
        return np.nan
    d = np.diff(rr)
    if d.size == 0:
        return np.nan
    return float(np.sqrt(np.mean(d ** 2)))


def apply_mask(rr, good, mode="exclude"):
    """Reconstruct an RR series from a boolean 'good' mask.

    mode='exclude'  : drop flagged beats, diff the survivors (gaps closed).
    mode='interp'   : linearly interpolate flagged beats over their index
                      (preserves series length & local timing).
    """
    rr = np.asarray(rr, dtype=float)
    good = np.asarray(good, dtype=bool)
    if good.sum() < 5:
        return np.array([])
    if mode == "exclude":
        return rr[good]
    # interpolate the bad indices from the good ones
    idx = np.arange(rr.size)
    out = rr.copy()
    out[~good] = np.interp(idx[~good], idx[good], rr[good])
    return out


# ---------------------------------------------------------------------------
# Artifact-rejection masks  (all return a boolean 'good' mask)
# ---------------------------------------------------------------------------
def malik_mask(rr, thresh=0.20):
    """Malik/relative: flag RR differing > thresh fraction from previous valid."""
    rr = np.asarray(rr, dtype=float)
    mask = np.ones(rr.size, dtype=bool)
    if rr.size == 0:
        return mask
    last = rr[0]
    for i in range(1, rr.size):
        if last > 0 and abs(rr[i] - last) / last <= thresh:
            last = rr[i]
        else:
            mask[i] = False        # reject; reference stays at last valid
    return mask


def kubios_mask(rr, win=11, k=4.0):
    """Kubios-style local median filter: flag RR outside median +- k*local-std
    over a centred sliding window."""
    rr = np.asarray(rr, dtype=float)
    if rr.size < win:
        return np.ones(rr.size, dtype=bool)
    s = pd.Series(rr)
    med = s.rolling(win, center=True, min_periods=3).median()
    std = s.rolling(win, center=True, min_periods=3).std()
    std = std.fillna(s.std()).replace(0.0, s.std()).fillna(1.0)
    good = (np.abs(rr - med.values) <= k * std.values)
    good = good | med.isna().values        # endpoints w/o full window: keep
    return good


def absolute_mask(rr, lo=300.0, hi=2000.0, dmax=200.0):
    """Absolute physiological: keep [lo,hi] ms and flag dRR > dmax vs prev valid."""
    rr = np.asarray(rr, dtype=float)
    mask = (rr >= lo) & (rr <= hi)
    last = None
    for i in range(rr.size):
        if not mask[i]:
            continue
        if last is not None and abs(rr[i] - last) > dmax:
            mask[i] = False
        else:
            last = rr[i]
    return mask


def combined_mask(rr, malik_thr=0.20, dmax=200.0, sd_k=3.0):
    """Best-of pipeline: absolute physiological -> Malik relative -> global k-SD.
    Stages compose (intersection of survivors)."""
    rr = np.asarray(rr, dtype=float)
    good = absolute_mask(rr, 300.0, 2000.0, dmax)
    g2 = malik_mask(rr, malik_thr)
    good = good & g2
    surv = rr[good]
    if surv.size >= 5:
        m, sd = surv.mean(), surv.std()
        if sd > 0:
            keep_sd = np.abs(rr - m) <= sd_k * sd
            good = good & keep_sd
    return good


# ---------------------------------------------------------------------------
# Config registry  ->  function(rr) -> RMSSD (ms)
# ---------------------------------------------------------------------------
def make_configs():
    cfg = {}
    # references
    cfg["raw (no filter)"] = lambda rr: rmssd_of(rr)
    cfg["zepp baseline (0.75-1.5x + 3SD)"] = lambda rr: zr.compute_rmssd(list(rr))

    # 1. Malik / relative
    for t in (0.15, 0.20, 0.25):
        cfg[f"malik {int(t*100)}% (exclude)"] = (
            lambda rr, t=t: rmssd_of(apply_mask(rr, malik_mask(rr, t), "exclude")))
    cfg["malik 20% (interp)"] = (
        lambda rr: rmssd_of(apply_mask(rr, malik_mask(rr, 0.20), "interp")))

    # 2. Kubios-style
    for k in (3.0, 4.0, 5.0):
        cfg[f"kubios k={k:g} (exclude)"] = (
            lambda rr, k=k: rmssd_of(apply_mask(rr, kubios_mask(rr, 11, k), "exclude")))

    # 3. Absolute physiological + dRR cap
    for dm in (100.0, 150.0, 200.0):
        cfg[f"absolute dRR<={int(dm)} (exclude)"] = (
            lambda rr, dm=dm: rmssd_of(apply_mask(rr, absolute_mask(rr, 300, 2000, dm), "exclude")))

    # 4. Combined best-of (exclude vs interp), a couple of strictness levels
    cfg["combined malik20+abs200+3SD (exclude)"] = (
        lambda rr: rmssd_of(apply_mask(rr, combined_mask(rr, 0.20, 200, 3.0), "exclude")))
    cfg["combined malik15+abs150+3SD (exclude)"] = (
        lambda rr: rmssd_of(apply_mask(rr, combined_mask(rr, 0.15, 150, 3.0), "exclude")))
    cfg["combined malik20+abs200+3SD (interp)"] = (
        lambda rr: rmssd_of(apply_mask(rr, combined_mask(rr, 0.20, 200, 3.0), "interp")))
    cfg["combined malik15+abs150+2.5SD (exclude)"] = (
        lambda rr: rmssd_of(apply_mask(rr, combined_mask(rr, 0.15, 150, 2.5), "exclude")))
    return cfg


# ---------------------------------------------------------------------------
# Build per-night raw RR over the detected sleep window
# ---------------------------------------------------------------------------
def build_night_rr(df):
    rows = []
    dates = sorted(df.dt_local.dt.date.unique())
    for d in dates:
        start = datetime.combine(d, datetime.min.time()) - timedelta(hours=5)
        end = datetime.combine(d, datetime.min.time()) + timedelta(hours=12)
        mask = (df.dt_local >= start) & (df.dt_local < end)
        night = df.loc[mask]
        if len(night) < 1200:
            continue
        asleep, rhr, deep = run.detect_sleep_window(night)
        if asleep is None:
            continue
        sleep_df = night.iloc[np.where(asleep)[0]]
        rr = run.rr_series(sleep_df)
        if len(rr) < 30:
            continue
        ts_sleep = sleep_df.dt_local
        dur_h = len(sleep_df) / 3600.0
        onset_hour = ts_sleep.iloc[0].hour + ts_sleep.iloc[0].minute / 60.0
        span = (ts_sleep.iloc[-1] - ts_sleep.iloc[0]).total_seconds() / 3600.0
        waso_min = max(0.0, (span - dur_h) * 60.0)
        rows.append({
            "date": d.isoformat(),
            "rr": rr,
            "n_rr": len(rr),
            "rhr_bpm": round(rhr, 1) if rhr else np.nan,
            "sleep_h": round(dur_h, 2),
            "onset_hour": round(onset_hour, 2),
            "waso_min": round(waso_min, 1),
        })
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def metrics(pred, truth):
    pred = pd.Series(pred).astype(float)
    truth = pd.Series(truth).astype(float)
    m = pred.notna() & truth.notna()
    p, t = pred[m].values, truth[m].values
    if len(p) < 3:
        return {"n": int(len(p)), "pearson": None, "spearman": None,
                "mae": None, "median_pred": None}
    return {
        "n": int(len(p)),
        "pearson": round(float(pearsonr(p, t)[0]), 3),
        "spearman": round(float(spearmanr(p, t)[0]), 3),
        "mae": round(float(np.abs(p - t).mean()), 2),
        "median_pred": round(float(np.median(p)), 1),
    }


# ---------------------------------------------------------------------------
# Recovery scoring (rolling personal baseline) for a chosen RMSSD column
# ---------------------------------------------------------------------------
def score_recovery(feat, rmssd_col):
    hrv_hist, rhr_hist = [], []
    last_hrv = last_rhr = None
    recs = []
    for _, r in feat.iterrows():
        rmssd = r[rmssd_col] if pd.notna(r[rmssd_col]) and r[rmssd_col] > 0 else None
        rhr = r.rhr_bpm if pd.notna(r.rhr_bpm) and r.rhr_bpm > 0 else None
        hrv_s = zr.hrv_subscore(rmssd, hrv_hist, last_hrv, age=ASSUMED_AGE)
        rhr_s = zr.rhr_subscore(rhr, rhr_hist, last_rhr)
        recs.append({
            "rec_hrv_only": zr.fuse([hrv_s]),
            "rec_hrv_rhr": zr.recovery_from_subs(hrv=hrv_s, rhr=rhr_s),
        })
        if rmssd is not None:
            hrv_hist.append(rmssd); last_hrv = hrv_s
        if rhr is not None:
            rhr_hist.append(rhr); last_rhr = rhr_s
    return pd.DataFrame(recs)


# ---------------------------------------------------------------------------
def main():
    print("Loading raw RR/HR ...")
    df = run.load_raw()
    print(f"  {len(df):,} records  {df.dt_local.dt.date.min()} .. {df.dt_local.dt.date.max()}")

    print("Building per-night raw RR over sleep window ...")
    feat = build_night_rr(df)
    print(f"  {len(feat)} nights with sleep window + >=30 RR "
          f"(median {int(feat.n_rr.median())} beats/night)")

    # ground truth
    gt = load_ground_truth()
    gt = gt[["date", "recovery_score", "hrv_ms", "rhr_bpm"]].rename(
        columns={"hrv_ms": "whoop_hrv_ms", "rhr_bpm": "whoop_rhr_bpm"})
    # dedupe GT dates (some duplicates exist)
    gt = gt.dropna(subset=["whoop_hrv_ms"]).drop_duplicates("date", keep="first")
    merged = feat.merge(gt, on="date", how="left")
    n_hrv_gt = int(merged.whoop_hrv_ms.notna().sum())
    n_rec_gt = int(merged.recovery_score.notna().sum())
    whoop_hrv_median = round(float(merged.loc[merged.whoop_hrv_ms.notna(),
                                              "whoop_hrv_ms"].median()), 1)
    print(f"  matched Whoop HRV on {n_hrv_gt} nights "
          f"(Whoop HRV median {whoop_hrv_median} ms), recovery on {n_rec_gt} nights")

    # compute every config's RMSSD per night
    configs = make_configs()
    for name, fn in configs.items():
        merged[name] = merged.rr.apply(lambda rr: fn(rr))

    # evaluate RMSSD vs Whoop HRV
    print("\n=== M2 RMSSD configs vs Whoop per-night HRV (target median ~"
          f"{whoop_hrv_median} ms) ===")
    cfg_results = {}
    for name in configs:
        m = metrics(merged[name], merged.whoop_hrv_ms)
        cfg_results[name] = m
        print(f"  {name:42s} n={m['n']:2d}  med={m['median_pred']:>6}  "
              f"r={m['pearson']}  MAE={m['mae']}")

    # pick best config: minimise |median - whoop_median| while keeping decent corr.
    # rank by composite: |median gap| (scale) + MAE penalty, require corr>=0.4.
    def quality(name):
        m = cfg_results[name]
        if m["pearson"] is None:
            return 1e9
        gap = abs(m["median_pred"] - whoop_hrv_median)
        # primary = scale match; secondary = MAE; reject weak corr
        corr_pen = 0.0 if m["pearson"] >= 0.4 else 50.0
        return gap + 0.5 * m["mae"] + corr_pen
    rankable = [n for n in configs if n not in
                ("raw (no filter)", "zepp baseline (0.75-1.5x + 3SD)")]
    best = min(rankable, key=quality)
    # also identify the config whose median is simply closest to Whoop's
    closest_scale = min(
        (n for n in configs if cfg_results[n]["median_pred"] is not None),
        key=lambda n: abs(cfg_results[n]["median_pred"] - whoop_hrv_median))
    print(f"\nBest composite config : {best}")
    print(f"Closest-median config  : {closest_scale} "
          f"(median {cfg_results[closest_scale]['median_pred']} ms)")

    # recovery: best config + the raw-zepp baseline for comparison
    print("\n=== Recovery vs Whoop recovery (rolling baseline, HRV+RHR) ===")
    rec_results = {}
    for tag, col in [("M2 best (" + best + ")", best),
                     ("zepp baseline (full-night)", "zepp baseline (0.75-1.5x + 3SD)")]:
        rec = score_recovery(merged, col)
        for sub in ("rec_hrv_only", "rec_hrv_rhr"):
            mm = metrics(rec[sub], merged.recovery_score)
            rec_results[f"{tag} | {sub}"] = mm
            print(f"  {tag:40s} {sub:14s} n={mm['n']:2d}  r={mm['pearson']}  MAE={mm['mae']}")

    # how much of the scale gap does pure artifact rejection close?
    base_med = cfg_results["raw (no filter)"]["median_pred"]
    best_med = cfg_results[best]["median_pred"]
    gap_total = base_med - whoop_hrv_median
    gap_closed = base_med - best_med
    pct_closed = round(100.0 * gap_closed / gap_total, 1) if gap_total else None

    results = {
        "n_nights_rr": int(len(merged)),
        "n_nights_hrv_gt": n_hrv_gt,
        "n_nights_recovery_gt": n_rec_gt,
        "assumed_age": ASSUMED_AGE,
        "whoop_hrv_median_ms": whoop_hrv_median,
        "median_beats_per_night": int(feat.n_rr.median()),
        "rmssd_vs_whoop_hrv": cfg_results,
        "best_config": best,
        "closest_median_config": closest_scale,
        "recovery_vs_whoop": rec_results,
        "scale_gap_analysis": {
            "raw_median_ms": base_med,
            "best_median_ms": best_med,
            "whoop_median_ms": whoop_hrv_median,
            "gap_raw_to_whoop_ms": round(gap_total, 1),
            "gap_closed_ms": round(gap_closed, 1),
            "pct_of_gap_closed_by_artifact_rejection": pct_closed,
        },
    }
    (HERE / "rmssd_m2_results.json").write_text(json.dumps(results, indent=2))
    # save per-night RMSSD table (drop the bulky rr lists)
    out_cols = [c for c in merged.columns if c != "rr"]
    merged[out_cols].to_csv(HERE / "rmssd_m2_features.csv", index=False)
    print(f"\nScale gap: raw {base_med} -> best {best_med} ms vs Whoop {whoop_hrv_median} ms "
          f"({pct_closed}% of the {round(gap_total,1)} ms gap closed)")
    print(f"\nSaved: {HERE/'rmssd_m2_results.json'}")
    print(f"       {HERE/'rmssd_m2_features.csv'}")
    return results


if __name__ == "__main__":
    main()
