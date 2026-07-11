"""Production-realistic validation of the deep-locked RMSSD recipe.

The M3 winner (`deep_only | zepp`) used the WHOOP GT hypnogram to pick deep-sleep
windows -- that is the CEILING.  In production we have no GT, so we must use OUR
OWN sleep stager (algo12_v3 "hybrid", deep recall ~86.8% OOF) to choose the deep
windows.  This script reports BOTH side by side:

  * production  : deep windows from algo12 hybrid OOF predictions (preds/hybrid.npy)
  * ceiling     : deep windows from the Whoop GT hypnogram (dataset.npz y == deep)

Both apply the same Zepp artifact filter ([0.75,1.5]*mean + 3-SD) and segment-aware
RMSSD.  We then feed the PRODUCTION RMSSD into the ported Zepp recovery pipeline
(HRV+RHR fusion, RHR from run.build_nights) and report recovery corr/MAE.

USAGE
    cd algorithms && source .venv/bin/activate
    python3 algo_zepp_recovery/rmssd_production.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
ALGO_ROOT = HERE.parent
sys.path.insert(0, str(ALGO_ROOT))

from algo_zepp_recovery import zepp_recovery as zr            # noqa: E402
from algo_zepp_recovery import run as zrun                     # noqa: E402
from algo_zepp_recovery.rmssd_m3_combined import (             # noqa: E402
    load_rr_beats, _rmssd_from_runs, _keep_zepp, WHOOP_TARGET_MEDIAN,
)
from data.loader import load_ground_truth                      # noqa: E402

STAGER_DIR = ALGO_ROOT / "algo12_seq"
WINDOW_SEC = 120         # algo12 2-min windows
DEEP_INT = 2             # 0=awake 1=light 2=deep 3=rem
ASSUMED_AGE = zrun.ASSUMED_AGE


# ---------------------------------------------------------------------------
# Deep-second sets per night, from a per-window stage array
# ---------------------------------------------------------------------------
def deep_seconds_by_date(stage_arr):
    """Return {date: set(unix-second)} for windows labelled DEEP in stage_arr."""
    d = np.load(STAGER_DIR / "dataset.npz", allow_pickle=True)
    nid, ts, dates = d["night_ids"], d["timestamps"], list(d["dates"])
    out = {}
    for k, n in enumerate(sorted(set(nid))):
        date = dates[k] if k < len(dates) else None
        if date is None:
            continue
        idx = np.where(nid == n)[0]
        deep_idx = idx[stage_arr[idx] == DEEP_INT]
        secs = set()
        for w in ts[deep_idx]:
            secs.update(range(int(w), int(w) + WINDOW_SEC))
        out[str(date)] = secs
    return out


def night_deep_rmssd(beats_ts, beats_rr, deep_secs):
    """Zepp-filtered, segment-aware RMSSD over RR beats whose second is DEEP."""
    if not deep_secs:
        return np.nan
    keep_in = np.fromiter((int(t) in deep_secs for t in beats_ts), bool, len(beats_ts))
    ts = beats_ts[keep_in]
    rr = beats_rr[keep_in]
    if len(rr) < 8:
        return np.nan
    keep = _keep_zepp(rr)
    if keep.sum() < 6:
        return np.nan
    val, _ = _rmssd_from_runs(ts, rr, keep)
    return val


def build_deep_rmssd(beats, deep_map):
    """One RMSSD per date from a {date: deep_seconds} map."""
    ts_all = beats["timestamp"].values.astype(np.int64)
    rr_all = beats["rr"].values.astype(float)
    rows = []
    for date, secs in deep_map.items():
        if not secs:
            rows.append((date, np.nan)); continue
        lo, hi = min(secs), max(secs)
        i0 = np.searchsorted(ts_all, lo)
        i1 = np.searchsorted(ts_all, hi + 1)
        val = night_deep_rmssd(ts_all[i0:i1], rr_all[i0:i1], secs)
        rows.append((date, round(val, 2) if np.isfinite(val) else np.nan))
    return pd.DataFrame(rows, columns=["date", "rmssd_ms"])


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def m_vs(pred, truth, target=WHOOP_TARGET_MEDIAN):
    m = pred.notna() & truth.notna()
    p, t = pred[m].astype(float), truth[m].astype(float)
    if len(p) < 4:
        return {"n": int(len(p))}
    return {
        "n": int(len(p)),
        "pearson": round(float(pearsonr(p, t)[0]), 3),
        "spearman": round(float(spearmanr(p, t)[0]), 3),
        "mae": round(float(np.abs(p - t).mean()), 2),
        "median_pred": round(float(np.median(p)), 1),
        "median_ratio": round(float(np.median(p) / target), 3),
    }


def m_rec(pred, truth):
    m = pred.notna() & truth.notna()
    p, t = pred[m].astype(float), truth[m].astype(float)
    if len(p) < 4:
        return {"n": int(len(p))}
    return {"n": int(len(p)),
            "pearson": round(float(pearsonr(p, t)[0]), 3),
            "spearman": round(float(spearmanr(p, t)[0]), 3),
            "mae": round(float(np.abs(p - t).mean()), 2)}


def score_recovery(feat, rmssd_col):
    df = feat.sort_values("date").reset_index(drop=True)
    hrv_hist, rhr_hist = [], []
    last_hrv = last_rhr = None
    out = []
    for _, r in df.iterrows():
        rmssd = r[rmssd_col] if pd.notna(r[rmssd_col]) and r[rmssd_col] > 0 else None
        rhr = r.rhr_bpm if pd.notna(r.rhr_bpm) and r.rhr_bpm > 0 else None
        hs = zr.hrv_subscore(rmssd, hrv_hist, last_hrv, age=ASSUMED_AGE)
        rs = zr.rhr_subscore(rhr, rhr_hist, last_rhr)
        out.append({"rec_hrv_only": zr.fuse([hs]),
                    "rec_hrv_rhr": zr.recovery_from_subs(hrv=hs, rhr=rs)})
        if rmssd is not None:
            hrv_hist.append(rmssd); last_hrv = hs
        if rhr is not None:
            rhr_hist.append(rhr); last_rhr = rs
    return pd.concat([df, pd.DataFrame(out)], axis=1)


def main():
    print("Loading RR beats ...")
    beats = load_rr_beats()
    print(f"  {len(beats):,} beats")

    print("Loading stager hypnograms (algo12 hybrid OOF + GT) ...")
    d = np.load(STAGER_DIR / "dataset.npz", allow_pickle=True)
    y = d["y"]
    hybrid = np.load(STAGER_DIR / "preds" / "hybrid.npy")
    prod_map = deep_seconds_by_date(hybrid)     # OUR stager (production)
    ceil_map = deep_seconds_by_date(y)          # Whoop GT (ceiling)
    print(f"  {len(prod_map)} nights")

    prod = build_deep_rmssd(beats, prod_map).rename(columns={"rmssd_ms": "rmssd_prod"})
    ceil = build_deep_rmssd(beats, ceil_map).rename(columns={"rmssd_ms": "rmssd_ceil"})

    print("Loading Whoop GT + RHR baseline ...")
    gt = load_ground_truth()[["date", "recovery_score", "hrv_ms", "rhr_bpm"]].rename(
        columns={"hrv_ms": "whoop_hrv_ms", "rhr_bpm": "whoop_rhr_bpm"})
    base = zrun.build_nights(zrun.load_raw())[["date", "rhr_bpm"]]

    df = (prod.merge(ceil, on="date", how="outer")
              .merge(gt, on="date", how="left")
              .merge(base, on="date", how="left"))

    prod_hrv = m_vs(df.rmssd_prod, df.whoop_hrv_ms)
    ceil_hrv = m_vs(df.rmssd_ceil, df.whoop_hrv_ms)

    print("\n=== RMSSD vs Whoop HRV (deep-locked + Zepp filter) ===")
    print(f"  PRODUCTION (algo12 hybrid deep): {prod_hrv}")
    print(f"  CEILING    (Whoop GT deep)     : {ceil_hrv}")

    # recovery with production RMSSD (no 0.69 scalar)
    scored = score_recovery(df, "rmssd_prod")
    rec_prod = m_rec(scored["rec_hrv_rhr"], df["recovery_score"])
    rec_prod_hrv = m_rec(scored["rec_hrv_only"], df["recovery_score"])

    scored_c = score_recovery(df, "rmssd_ceil")
    rec_ceil = m_rec(scored_c["rec_hrv_rhr"], df["recovery_score"])

    # ceiling for the formula itself (Whoop's own HRV/RHR)
    fdf = df.sort_values("date").reset_index(drop=True)
    hh, rh = [], []; lh = lr = None; preds = []
    for _, r in fdf.iterrows():
        hrv = float(r.whoop_hrv_ms) if pd.notna(r.whoop_hrv_ms) else None
        rhr = float(r.whoop_rhr_bpm) if pd.notna(r.whoop_rhr_bpm) else None
        hs = zr.hrv_subscore(hrv, hh, lh, age=ASSUMED_AGE)
        rs = zr.rhr_subscore(rhr, rh, lr)
        preds.append(zr.recovery_from_subs(hrv=hs, rhr=rs))
        if hrv is not None: hh.append(hrv); lh = hs
        if rhr is not None: rh.append(rhr); lr = rs
    rec_formula_ceiling = m_rec(pd.Series(preds), fdf.recovery_score)

    print("\n=== Recovery (Zepp HRV+RHR vs Whoop recovery) ===")
    print(f"  PRODUCTION RMSSD (HRV+RHR): {rec_prod}")
    print(f"  PRODUCTION RMSSD (HRV-only): {rec_prod_hrv}")
    print(f"  CEILING RMSSD    (HRV+RHR): {rec_ceil}")
    print(f"  FORMULA CEILING (Whoop HRV+RHR inputs): {rec_formula_ceiling}")

    results = {
        "n_nights_total": int(len(df)),
        "window": "deep_only (our stager: algo12 hybrid OOF, deep recall 86.8%)",
        "artifact": "zepp ([0.75,1.5]*mean + 3-SD)",
        "rmssd_cal_scalar_removed": True,
        "rmssd_vs_whoop_hrv": {"production": prod_hrv, "ceiling_gt_deep": ceil_hrv},
        "recovery_vs_whoop": {
            "production_hrv_rhr": rec_prod,
            "production_hrv_only": rec_prod_hrv,
            "ceiling_gt_deep_hrv_rhr": rec_ceil,
            "formula_ceiling_whoop_inputs": rec_formula_ceiling,
        },
    }
    (HERE / "rmssd_production_results.json").write_text(json.dumps(results, indent=2))
    df.to_csv(HERE / "rmssd_production_features.csv", index=False)
    print(f"\nSaved: {HERE/'rmssd_production_results.json'}")
    return results


if __name__ == "__main__":
    main()
