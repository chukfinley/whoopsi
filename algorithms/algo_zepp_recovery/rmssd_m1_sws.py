"""M1 -- SWS-locked nightly RMSSD.

Hypothesis: our full-night wrist-RR -> RMSSD runs ~1.4x HOT vs Whoop's per-night
HRV (median 132 ms vs 91 ms) because the whole night includes REM + arousals
whose higher beat-to-beat variability inflates RMSSD.  Whoop is believed to
compute HRV during slow-wave (deep) sleep.  This script tests whether locking
RMSSD to GT deep-sleep windows brings our scale in line with Whoop's ~91 ms.

Method:
  * Use the Whoop GT hypnogram (deep_dive) deep-sleep windows for a CLEAN test
    of the hypothesis (production would use our own stager).
  * Compute RMSSD over RR intervals falling ONLY in the chosen stage windows,
    with the Zepp physiological window [0.75*meanRR, 1.5*meanRR] + 3-SD ectopic
    rejection (zepp_recovery.compute_rmssd).
  * Variants:
      full_sleep   : all GT sleep (light+deep+rem), wake excluded  -- baseline
      deep_all     : all deep-sleep periods                         (M1a)
      deep_last    : the LAST deep episode                          (M1b)
      deep_longest : the single LONGEST deep episode                (M1b')
      nrem         : deep+light, REM+wake excluded                  (M1c)
  * Metrics vs Whoop per-night HRV(ms): Pearson r, MAE(ms), median RMSSD
    (target ~91 ms).
  * Best variant fed through the Zepp recovery pipeline (HRV+RHR fusion,
    chronological rolling baseline) -> recovery corr/MAE vs Whoop recovery.

Usage:
    cd algorithms && source .venv/bin/activate
    python3 algo_zepp_recovery/rmssd_m1_sws.py

Outputs (algo_zepp_recovery/):
    rmssd_m1_sws_results.json
"""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
ALGO_ROOT = HERE.parent
sys.path.insert(0, str(ALGO_ROOT))

from algo_zepp_recovery import zepp_recovery as zr            # noqa: E402
from data.loader import load_ground_truth                     # noqa: E402
from algo5_ml.features import _parse_deep_dive_sleep_bounds    # noqa: E402

DB_PATH = ALGO_ROOT / "data" / "raw" / "whoop_unified.db"
ASSUMED_AGE = 28          # young branch (matches run.py)
RMSSD_CAL = 0.69          # device->physio calibration used by run.py (for ref)
MERGE_GAP_S = 120         # merge stage runs separated by <= this many seconds
MIN_RR = 30               # need >= this many RR to compute RMSSD for a night


# ---------------------------------------------------------------------------
# RR loader: one global frame keyed by unix-second
# ---------------------------------------------------------------------------
def load_rr_hr():
    con = sqlite3.connect(DB_PATH)
    q = """
        SELECT timestamp, heartRate, rr1Ms, rr2Ms, rr3Ms
        FROM sensor_records
        WHERE timestamp BETWEEN strftime('%s','2025-01-01')
                            AND strftime('%s','2027-01-01')
          AND heartRate > 30
        ORDER BY timestamp
    """
    df = pd.read_sql_query(q, con)
    con.close()
    return df


def rr_in_window(df, lo_ts, hi_ts):
    """Ordered RR(ms) sequence from records whose timestamp is in [lo_ts, hi_ts]."""
    sub = df[(df.timestamp >= lo_ts) & (df.timestamp <= hi_ts)]
    out = []
    for r1, r2, r3 in zip(sub.rr1Ms.values, sub.rr2Ms.values, sub.rr3Ms.values):
        for v in (r1, r2, r3):
            if v is not None and 200 < v < 2500:
                out.append(float(v))
    return out


def rr_in_segments(df, segments):
    """Concatenate ordered RR over a list of (lo_ts, hi_ts) segments (time order)."""
    out = []
    for lo, hi in sorted(segments):
        out.extend(rr_in_window(df, lo, hi))
    return out


def rhr_from_window(df, lo_ts, hi_ts):
    """RHR = lowest 5-min rolling mean HR within the GT sleep window."""
    sub = df[(df.timestamp >= lo_ts) & (df.timestamp <= hi_ts)].sort_values("timestamp")
    if len(sub) < 150:
        return None
    hr = sub.heartRate.astype(float)
    roll = hr.rolling(300, min_periods=150).mean()
    v = float(np.nanmin(roll.values)) if np.isfinite(roll.values).any() else None
    return v


# ---------------------------------------------------------------------------
# Build stage segments from the GT hypnogram
# ---------------------------------------------------------------------------
def stage_segments(second_gt, want):
    """Contiguous (lo_ts, hi_ts) runs of seconds whose phase is in `want`,
    merging runs separated by <= MERGE_GAP_S seconds."""
    secs = sorted(s for s, ph in second_gt.items() if ph in want)
    if not secs:
        return []
    segs = []
    run_lo = run_hi = secs[0]
    for s in secs[1:]:
        if s - run_hi <= MERGE_GAP_S:
            run_hi = s
        else:
            segs.append((run_lo, run_hi))
            run_lo = run_hi = s
    segs.append((run_lo, run_hi))
    return segs


def build_nights(rr_df, gt):
    """One row per GT night with RMSSD for every stage variant + RHR + sleep window."""
    rows = []
    for date_str in sorted(gt.date.unique()):
        second_gt, start_ts, end_ts = _parse_deep_dive_sleep_bounds(date_str)
        if not second_gt:
            continue

        sleep_segs = stage_segments(second_gt, {"light", "deep", "rem"})
        deep_segs = stage_segments(second_gt, {"deep"})
        nrem_segs = stage_segments(second_gt, {"light", "deep"})
        if not sleep_segs:
            continue

        # full sleep RR (light+deep+rem)
        rr_full = rr_in_segments(rr_df, sleep_segs)
        rr_deep_all = rr_in_segments(rr_df, deep_segs)
        rr_nrem = rr_in_segments(rr_df, nrem_segs)

        # last & longest deep episode
        rr_deep_last = rr_deep_longest = []
        if deep_segs:
            last_ep = max(deep_segs, key=lambda s: s[1])         # latest end
            longest_ep = max(deep_segs, key=lambda s: s[1] - s[0])
            rr_deep_last = rr_in_window(rr_df, *last_ep)
            rr_deep_longest = rr_in_window(rr_df, *longest_ep)

        def rmssd(rr):
            return round(zr.compute_rmssd(rr), 1) if len(rr) >= MIN_RR else np.nan

        # RHR over full GT sleep window (consistent input for recovery pipeline)
        rhr = rhr_from_window(rr_df, start_ts, end_ts)

        rows.append({
            "date": date_str,
            "n_deep_eps": len(deep_segs),
            "deep_min": round(sum(h - l for l, h in deep_segs) / 60.0, 1),
            "sleep_min": round(sum(h - l for l, h in sleep_segs) / 60.0, 1),
            "n_rr_full": len(rr_full),
            "n_rr_deep": len(rr_deep_all),
            "rmssd_full_sleep": rmssd(rr_full),
            "rmssd_deep_all": rmssd(rr_deep_all),
            "rmssd_deep_last": rmssd(rr_deep_last),
            "rmssd_deep_longest": rmssd(rr_deep_longest),
            "rmssd_nrem": rmssd(rr_nrem),
            "rhr_bpm": round(rhr, 1) if rhr else np.nan,
        })
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def metrics(pred, truth):
    m = pred.notna() & truth.notna()
    p, t = pred[m].astype(float), truth[m].astype(float)
    if len(p) < 3:
        return {"n": int(len(p)), "pearson": None, "spearman": None,
                "mae_ms": None, "median": None}
    return {
        "n": int(len(p)),
        "pearson": round(float(pearsonr(p, t)[0]), 3),
        "spearman": round(float(spearmanr(p, t)[0]), 3),
        "mae_ms": round(float(np.abs(p - t).mean()), 1),
        "median": round(float(np.median(p)), 1),
    }


# ---------------------------------------------------------------------------
# Recovery pipeline (chronological rolling baseline, HRV+RHR fusion)
# ---------------------------------------------------------------------------
def score_recovery(feat, rmssd_col):
    hrv_hist, rhr_hist = [], []
    last_hrv = last_rhr = None
    out = []
    for _, r in feat.sort_values("date").iterrows():
        rmssd = r[rmssd_col] if pd.notna(r[rmssd_col]) and r[rmssd_col] > 0 else None
        rhr = r.rhr_bpm if pd.notna(r.rhr_bpm) and r.rhr_bpm > 0 else None
        hrv_s = zr.hrv_subscore(rmssd, hrv_hist, last_hrv, age=ASSUMED_AGE)
        rhr_s = zr.rhr_subscore(rhr, rhr_hist, last_rhr)
        out.append({
            "rec_hrv_rhr": zr.recovery_from_subs(hrv=hrv_s, rhr=rhr_s),
            "rec_hrv_only": zr.fuse([hrv_s]),
        })
        if rmssd is not None:
            hrv_hist.append(rmssd); last_hrv = hrv_s
        if rhr is not None:
            rhr_hist.append(rhr); last_rhr = rhr_s
    return pd.DataFrame(out, index=feat.sort_values("date").index)


def main():
    print("Loading RR/HR from unified DB ...")
    rr_df = load_rr_hr()
    print(f"  {len(rr_df):,} sensor records")

    print("Loading Whoop ground truth (HRV/RHR/recovery) ...")
    gt = load_ground_truth()
    gt = gt[["date", "recovery_score", "hrv_ms", "rhr_bpm"]].rename(
        columns={"hrv_ms": "whoop_hrv_ms", "rhr_bpm": "whoop_rhr_bpm"})
    gt = gt.drop_duplicates(subset="date", keep="first")   # cycles merge can dupe dates

    print("Building per-night SWS-locked RMSSD variants ...")
    feat = build_nights(rr_df, gt)
    merged = feat.merge(gt, on="date", how="left")
    print(f"  {len(feat)} nights with a GT hypnogram & usable RR")

    variants = {
        "full_sleep":   "rmssd_full_sleep",
        "deep_all":     "rmssd_deep_all",
        "deep_last":    "rmssd_deep_last",
        "deep_longest": "rmssd_deep_longest",
        "nrem":         "rmssd_nrem",
    }

    results = {
        "n_nights": int(len(feat)),
        "n_nights_with_whoop_hrv": int(merged.whoop_hrv_ms.notna().sum()),
        "whoop_hrv_median": round(float(merged.whoop_hrv_ms.median()), 1),
        "assumed_age": ASSUMED_AGE,
        "rmssd_vs_whoop_hrv": {},
        "recovery": {},
    }

    print("\n=== RMSSD variant vs Whoop per-night HRV (target median ~91 ms) ===")
    print(f"  Whoop HRV median = {results['whoop_hrv_median']} ms "
          f"(n={results['n_nights_with_whoop_hrv']})")
    for name, col in variants.items():
        mm = metrics(merged[col], merged.whoop_hrv_ms)
        # also raw median over ALL nights (incl. those without whoop hrv)
        mm["median_all"] = round(float(merged[col].median()), 1)
        mm["n_valid"] = int(merged[col].notna().sum())
        results["rmssd_vs_whoop_hrv"][name] = mm
        print(f"  {name:14s} n={mm['n']:3d}  r={mm['pearson']}  rho={mm['spearman']}  "
              f"MAE={mm['mae_ms']}ms  median={mm['median']}ms")

    # pick best variant: closest median to Whoop AND highest |r|.  Rank by a
    # combined honest criterion: lowest MAE among variants whose median is
    # within 25 ms of Whoop; tie-break by correlation.
    cand = {k: v for k, v in results["rmssd_vs_whoop_hrv"].items()
            if v["mae_ms"] is not None}
    target = results["whoop_hrv_median"]
    # rank by per-night MAE (honest), tie-break by correlation
    best = min(cand.items(),
               key=lambda kv: (kv[1]["mae_ms"], -(kv[1]["pearson"] or 0)))
    best_name, best_col = best[0], variants[best[0]]
    results["best_variant"] = best_name
    print(f"\nBest match to Whoop ({target} ms) by per-night MAE: "
          f"{best_name} (median {cand[best_name]['median']} ms, "
          f"r={cand[best_name]['pearson']}, MAE={cand[best_name]['mae_ms']} ms)")

    # also report the highest-correlation variant (r-ceiling) regardless of scale
    best_r = max(cand.items(), key=lambda kv: (kv[1]["pearson"] or -1))
    results["best_corr_variant"] = best_r[0]
    print(f"Highest RMSSD<->WhoopHRV correlation: {best_r[0]} "
          f"r={best_r[1]['pearson']} (r-ceiling)")

    # ---- recovery pipeline for every variant (so we can compare) ----
    print("\n=== Recovery (Zepp HRV+RHR fusion) vs Whoop recovery ===")
    for name, col in variants.items():
        sc = score_recovery(merged, col)
        m2 = merged.sort_values("date").copy()
        m2["rec_hrv_rhr"] = sc["rec_hrv_rhr"].values
        m2["rec_hrv_only"] = sc["rec_hrv_only"].values
        # honest eval: only nights where this RMSSD variant is actually valid
        m2 = m2[m2[col].notna()]
        rm = metrics(m2.rec_hrv_rhr, m2.recovery_score)
        rm_hrv = metrics(m2.rec_hrv_only, m2.recovery_score)
        results["recovery"][name] = {"hrv_rhr": rm, "hrv_only": rm_hrv}
        tag = "  <-- best-scale" if name == best_name else ""
        print(f"  {name:14s} HRV+RHR: n={rm['n']:3d} r={rm['pearson']} "
              f"MAE={rm['mae_ms']}  | HRV-only: r={rm_hrv['pearson']} "
              f"MAE={rm_hrv['mae_ms']}{tag}")

    # save artifacts
    merged.to_csv(HERE / "rmssd_m1_sws_features.csv", index=False)
    (HERE / "rmssd_m1_sws_results.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved: {HERE/'rmssd_m1_sws_features.csv'}")
    print(f"       {HERE/'rmssd_m1_sws_results.json'}")
    return merged, results


if __name__ == "__main__":
    main()
