"""M3 — Combined RMSSD-extraction recipe search (SWS-locked window + strict
artifact rejection together) to match Whoop's HRV scale.

PROBLEM
-------
Our full-night RR->RMSSD runs ~1.4x HOT: median ~132 ms vs Whoop ~91 ms
(corr ~0.65, MAE ~45 ms vs Whoop per-night HRV).  Two physiological levers:
  (A) restrict the RR series to deep/slow-wave-sleep windows (GT hypnogram);
  (B) stricter ectopic / artifact rejection.
This module combines BOTH and grids window x artifact, scoring every combo
against Whoop's reported HRV(ms) -- the physiological GT -- NOT the recovery
score (no fitting to the target).  The winner is then plugged into the ported
Zepp recovery pipeline (zepp_recovery.py) to read off recovery corr/MAE.

USAGE
-----
    cd algorithms && source .venv/bin/activate
    python3 algo_zepp_recovery/rmssd_m3_combined.py

OUTPUTS (algo_zepp_recovery/)
    rmssd_m3_results.json      full grid + ladder + winner
    rmssd_m3_summary.md        small markdown table
"""

import json
import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
ALGO_ROOT = HERE.parent
sys.path.insert(0, str(ALGO_ROOT))

from algo_zepp_recovery import zepp_recovery as zr            # noqa: E402
from algo_zepp_recovery import run as zrun                     # noqa: E402
from algo5_ml.features import _parse_deep_dive_sleep_bounds    # noqa: E402
from data.loader import load_ground_truth                      # noqa: E402

DB_PATH = ALGO_ROOT / "data" / "raw" / "whoop_unified.db"
WHOOP_TARGET_MEDIAN = 91.0   # Whoop per-night HRV median (ms) we calibrate toward
MAX_GAP_SEC = 12             # split RR runs where the time gap exceeds this
ASSUMED_AGE = zrun.ASSUMED_AGE


# ===========================================================================
# 1. Load RR beats in long format (one row per beat) with unix timestamps
# ===========================================================================
def load_rr_beats():
    """Return DataFrame[timestamp(int,UTC), rr(ms), seq] one row per RR beat.

    seq preserves the rr1<rr2<rr3 ordering inside a single record so successive
    differences are computed between truly consecutive beats."""
    con = sqlite3.connect(DB_PATH)
    q = """
        SELECT timestamp, rr1Ms, rr2Ms, rr3Ms
        FROM sensor_records
        WHERE timestamp BETWEEN strftime('%s','2025-01-01')
                            AND strftime('%s','2027-01-01')
        ORDER BY timestamp
    """
    df = pd.read_sql_query(q, con)
    con.close()
    ts = df["timestamp"].values.astype(np.int64)
    cols = [df["rr1Ms"].values, df["rr2Ms"].values, df["rr3Ms"].values]
    out_ts, out_rr, out_seq = [], [], []
    for k, col in enumerate(cols):
        v = pd.to_numeric(pd.Series(col), errors="coerce").values
        m = np.isfinite(v) & (v > 200) & (v < 2500)
        out_ts.append(ts[m]); out_rr.append(v[m])
        out_seq.append(np.full(m.sum(), k, dtype=np.int8))
    beats = pd.DataFrame({
        "timestamp": np.concatenate(out_ts),
        "rr": np.concatenate(out_rr).astype(float),
        "seq": np.concatenate(out_seq),
    }).sort_values(["timestamp", "seq"], kind="mergesort").reset_index(drop=True)
    return beats


# ===========================================================================
# 2. Window selection from the GT hypnogram
# ===========================================================================
def gt_phase_lookup(date_str):
    """Return (phase_by_sec dict, start_ts, end_ts) or (None,...)."""
    sg, s, e = _parse_deep_dive_sleep_bounds(date_str)
    return sg, s, e


def _contiguous_segments(secs_set, gap=60):
    """Group a set of unix seconds into contiguous [lo,hi] segments
    (a gap > `gap` seconds starts a new segment)."""
    if not secs_set:
        return []
    xs = sorted(secs_set)
    segs = []
    lo = prev = xs[0]
    for s in xs[1:]:
        if s - prev > gap:
            segs.append((lo, prev))
            lo = s
        prev = s
    segs.append((lo, prev))
    return segs


def select_window_beats(beats_night, phase_by_sec, window):
    """Return the RR-beat sub-frame for the requested window definition.

    window in {whole_night, deep_only, last_deep, deep_light}.
    `beats_night` is already sliced to [start_ts, end_ts]."""
    ts = beats_night["timestamp"].values
    if window == "whole_night":
        # all beats whose second carries ANY sleep label (awake incl.) i.e. inside sleep span
        keep = np.array([int(t) in phase_by_sec for t in ts])
        return beats_night[keep]

    deep_secs = {k for k, v in phase_by_sec.items() if v == "deep"}
    if window == "deep_only":
        keep = np.array([int(t) in deep_secs for t in ts])
        return beats_night[keep]
    if window == "deep_light":
        dl = {k for k, v in phase_by_sec.items() if v in ("deep", "light")}
        keep = np.array([int(t) in dl for t in ts])
        return beats_night[keep]
    if window == "last_deep":
        segs = _contiguous_segments(deep_secs, gap=120)
        if not segs:
            return beats_night.iloc[0:0]
        lo, hi = segs[-1]               # last contiguous deep episode
        keep = (ts >= lo) & (ts <= hi + 1)
        return beats_night[keep]
    raise ValueError(window)


# ===========================================================================
# 3. Artifact-rejection methods + segment-aware RMSSD
# ===========================================================================
def _rmssd_from_runs(ts, rr, keep):
    """RMSSD over successive differences, computed only between consecutive
    KEPT beats that are temporally adjacent (gap <= MAX_GAP_SEC).  Pools the
    squared successive differences across all runs."""
    sq = []
    last_t = None
    last_v = None
    for t, v, k in zip(ts, rr, keep):
        if not k:
            last_t = None
            last_v = None
            continue
        if last_v is not None and (t - last_t) <= MAX_GAP_SEC:
            d = v - last_v
            sq.append(d * d)
        last_t = t
        last_v = v
    if len(sq) < 5:
        return np.nan, len(sq)
    return float(np.sqrt(np.mean(sq))), len(sq)


def _keep_zepp(rr):
    """Zepp physiological window [0.75,1.5]*mean + 3-SD ectopic rejection."""
    keep = np.ones(len(rr), dtype=bool)
    m = rr.mean()
    lo, hi = 0.75 * m, 1.5 * m
    keep &= (rr >= lo) & (rr < hi)
    if keep.sum() >= 5:
        sub = rr[keep]
        mm, sd = sub.mean(), sub.std()
        if sd > 0:
            keep &= np.abs(rr - mm) <= 3.0 * sd
    return keep


def _keep_malik(rr, frac=0.20):
    """Malik rule: reject a beat if it differs from the previous KEPT beat by
    more than `frac` (20%)."""
    keep = np.zeros(len(rr), dtype=bool)
    last = None
    for i, v in enumerate(rr):
        if last is None:
            keep[i] = True
            last = v
        elif abs(v - last) <= frac * last:
            keep[i] = True
            last = v
        else:
            keep[i] = False           # reject, keep previous reference
    return keep


def _keep_kubios(rr, rel=0.25, win=5):
    """Kubios-style local-median filter: reject beats deviating from the local
    median (window `win`) by more than `rel` of that median."""
    n = len(rr)
    keep = np.ones(n, dtype=bool)
    half = win // 2
    for i in range(n):
        a = max(0, i - half)
        b = min(n, i + half + 1)
        med = np.median(rr[a:b])
        if med > 0 and abs(rr[i] - med) > rel * med:
            keep[i] = False
    return keep


def _keep_abscap(rr, cap=150.0):
    """Absolute successive-difference cap: reject a beat whose |dRR| from the
    previous KEPT beat exceeds `cap` ms."""
    keep = np.zeros(len(rr), dtype=bool)
    last = None
    for i, v in enumerate(rr):
        if last is None or abs(v - last) <= cap:
            keep[i] = True
            last = v
        else:
            keep[i] = False
    return keep


ARTIFACTS = {
    "zepp":        lambda rr: _keep_zepp(rr),
    "malik20":     lambda rr: _keep_malik(rr, 0.20),
    "kubios25":    lambda rr: _keep_kubios(rr, 0.25, 5),
    "abscap150":   lambda rr: _keep_abscap(rr, 150.0),
    "zepp+malik":  lambda rr: _keep_zepp(rr) & _keep_malik(rr, 0.20),
}
WINDOWS = ["whole_night", "deep_light", "deep_only", "last_deep"]


def night_rmssd(beats_night, phase_by_sec, window, artifact):
    sub = select_window_beats(beats_night, phase_by_sec, window)
    if len(sub) < 8:
        return np.nan, 0
    ts = sub["timestamp"].values.astype(np.int64)
    rr = sub["rr"].values.astype(float)
    keep = ARTIFACTS[artifact](rr)
    if keep.sum() < 6:
        return np.nan, int(keep.sum())
    return _rmssd_from_runs(ts, rr, keep)


# ===========================================================================
# 4. Build the per-night RMSSD grid
# ===========================================================================
def build_grid(beats, gt_dates):
    """For every night with a GT hypnogram, compute RMSSD for every
    (window x artifact) combo.  Returns long DataFrame."""
    rows = []
    beats_ts = beats["timestamp"].values.astype(np.int64)
    for date_str in gt_dates:
        phase_by_sec, s, e = gt_phase_lookup(date_str)
        if not phase_by_sec:
            continue
        i0 = np.searchsorted(beats_ts, s)
        i1 = np.searchsorted(beats_ts, e)
        if i1 - i0 < 30:
            continue
        bn = beats.iloc[i0:i1]
        rec = {"date": date_str}
        for w in WINDOWS:
            for a in ARTIFACTS:
                r, nb = night_rmssd(bn, phase_by_sec, w, a)
                rec[f"{w}|{a}"] = round(r, 2) if np.isfinite(r) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


# ===========================================================================
# 5. Metrics vs Whoop HRV
# ===========================================================================
def _metrics(pred, truth):
    m = pred.notna() & truth.notna()
    p, t = pred[m].astype(float), truth[m].astype(float)
    if len(p) < 4:
        return None
    return {
        "n": int(len(p)),
        "pearson": round(float(pearsonr(p, t)[0]), 3),
        "spearman": round(float(spearmanr(p, t)[0]), 3),
        "mae": round(float(np.abs(p - t).mean()), 2),
        "median_pred": round(float(np.median(p)), 1),
        "median_ratio": round(float(np.median(p) / WHOOP_TARGET_MEDIAN), 3),
    }


# ===========================================================================
# 6. Recovery scoring with a given per-night RMSSD column (no extra calib.)
# ===========================================================================
def score_recovery(feat, rmssd_col):
    """Chronological rolling-baseline Zepp recovery from the recipe RMSSD +
    RHR (RHR fixed from run.build_nights).  Returns df with recovery columns."""
    df = feat.sort_values("date").reset_index(drop=True)
    hrv_hist, rhr_hist = [], []
    last_hrv = last_rhr = None
    out = []
    for _, r in df.iterrows():
        rmssd = r[rmssd_col] if pd.notna(r[rmssd_col]) and r[rmssd_col] > 0 else None
        rhr = r.rhr_bpm if pd.notna(r.rhr_bpm) and r.rhr_bpm > 0 else None
        hs = zr.hrv_subscore(rmssd, hrv_hist, last_hrv, age=ASSUMED_AGE)
        rs = zr.rhr_subscore(rhr, rhr_hist, last_rhr)
        out.append({
            "rec_hrv_only": zr.fuse([hs]),
            "rec_hrv_rhr": zr.recovery_from_subs(hrv=hs, rhr=rs),
        })
        if rmssd is not None:
            hrv_hist.append(rmssd); last_hrv = hs
        if rhr is not None:
            rhr_hist.append(rhr); last_rhr = rs
    return pd.concat([df, pd.DataFrame(out)], axis=1)


# ===========================================================================
# main
# ===========================================================================
def main():
    print("Loading RR beats (long format) ...")
    beats = load_rr_beats()
    print(f"  {len(beats):,} RR beats "
          f"{datetime.utcfromtimestamp(beats.timestamp.min()).date()} .. "
          f"{datetime.utcfromtimestamp(beats.timestamp.max()).date()}")

    print("Loading Whoop ground truth (HRV/RHR/recovery) ...")
    gt = load_ground_truth()[["date", "recovery_score", "hrv_ms", "rhr_bpm"]].rename(
        columns={"hrv_ms": "whoop_hrv_ms", "rhr_bpm": "whoop_rhr_bpm"})
    gt_dates = sorted(gt.dropna(subset=["whoop_hrv_ms"]).date.unique())
    print(f"  {len(gt_dates)} dates with a Whoop HRV value")

    print("Building per-night RHR baseline (run.build_nights) ...")
    df_raw = zrun.load_raw()
    base = zrun.build_nights(df_raw)[["date", "rhr_bpm", "sleep_h",
                                      "onset_hour", "waso_min"]]
    print(f"  {len(base)} nights with RHR / sleep window")

    print("Computing window x artifact RMSSD grid ...")
    grid = build_grid(beats, gt_dates)
    print(f"  {len(grid)} nights with a GT hypnogram + RR")

    merged = grid.merge(gt, on="date", how="inner").merge(base, on="date", how="left")
    combo_cols = [f"{w}|{a}" for w in WINDOWS for a in ARTIFACTS]

    # ---- score every combo vs Whoop HRV -----------------------------------
    print("\n=== RMSSD recipe vs Whoop HRV (physiological GT) ===")
    grid_results = {}
    for c in combo_cols:
        m = _metrics(merged[c], merged.whoop_hrv_ms)
        if m:
            grid_results[c] = m
    # rank: minimise |median_ratio-1| while maximising pearson.
    # composite score = pearson - |median_ratio - 1|  (both matter, equal weight)
    def composite(m):
        return m["pearson"] - abs(m["median_ratio"] - 1.0)
    ranked = sorted(grid_results.items(), key=lambda kv: composite(kv[1]), reverse=True)
    print(f"  {'combo':24s} {'n':>3} {'r':>6} {'MAE':>6} {'medP':>6} "
          f"{'ratio':>6} {'comp':>6}")
    for c, m in ranked:
        print(f"  {c:24s} {m['n']:3d} {m['pearson']:6.3f} {m['mae']:6.1f} "
              f"{m['median_pred']:6.1f} {m['median_ratio']:6.3f} "
              f"{composite(m):6.3f}")

    winner = ranked[0][0]
    win_w, win_a = winner.split("|")
    print(f"\nWINNER: window={win_w}  artifact={win_a}  -> {grid_results[winner]}")

    # ---- recovery ladder ----------------------------------------------------
    # baseline = whole_night|zepp (== current run.py recipe family);
    # +window  = best window with the SAME zepp artifact;
    # winner   = full combined recipe.
    baseline_col = "whole_night|zepp"
    # Lever A only: best window with the SAME zepp artifact.
    zepp_only = {c: grid_results[c] for c in grid_results if c.endswith("|zepp")}
    window_lever = max(zepp_only.items(), key=lambda kv: composite(kv[1]))[0]
    # Lever B only: whole-night window with the best (non-zepp) artifact.
    wn_only = {c: grid_results[c] for c in grid_results
               if c.startswith("whole_night|") and c != baseline_col}
    artifact_lever = max(wn_only.items(), key=lambda kv: composite(kv[1]))[0]

    ladder_specs = [
        ("whole-night baseline (zepp)", baseline_col),
        (f"lever B only / artifact ({artifact_lever})", artifact_lever),
        (f"lever A only / window ({window_lever})", window_lever),
        (f"WINNER combined ({winner})", winner),
    ]
    # de-dup while keeping order
    seen = set(); ladder_specs = [x for x in ladder_specs
                                  if not (x[1] in seen or seen.add(x[1]))]

    print("\n=== Recovery ladder (Zepp HRV+RHR vs Whoop recovery) ===")
    ladder = []
    for label, col in ladder_specs:
        scored = score_recovery(merged, col)
        sm = scored.merge(gt[["date", "recovery_score"]].drop_duplicates(),
                          on="date", how="left", suffixes=("", "_gt"))
        # recovery_score already present; align
        rec_truth = merged.set_index("date")["recovery_score"]
        pred = scored.set_index("date")["rec_hrv_rhr"]
        common = pred.index.intersection(rec_truth.index)
        rm = _recovery_metrics(pred.loc[common], rec_truth.loc[common])
        hrv_vs = grid_results.get(col)
        ladder.append({
            "label": label, "combo": col,
            "rmssd_vs_whoophrv": hrv_vs,
            "recovery_hrv_rhr": rm,
        })
        print(f"  {label:36s} HRV: r={hrv_vs['pearson']} MAE={hrv_vs['mae']} "
              f"med={hrv_vs['median_pred']} ratio={hrv_vs['median_ratio']}  ||  "
              f"REC: r={rm['pearson']} MAE={rm['mae']} n={rm['n']}")

    # ---- ceiling diagnostic: Zepp formula on Whoop's OWN HRV/RHR -----------
    ceil = score_recovery(
        merged.assign(_wh=merged.whoop_hrv_ms).rename(columns={"_wh": "whoop_hrv_for_score"}),
        "whoop_hrv_for_score") if False else None
    # simpler: feed Whoop HRV directly
    ceiling = _recovery_ceiling(merged, gt)
    print(f"\n=== Ceiling (Zepp formula fed Whoop's OWN HRV+RHR) ===")
    print(f"  recovery r={ceiling['pearson']} MAE={ceiling['mae']} n={ceiling['n']}")

    # ---- persist ------------------------------------------------------------
    results = {
        "n_nights": int(len(merged)),
        "whoop_target_median_ms": WHOOP_TARGET_MEDIAN,
        "windows": WINDOWS,
        "artifacts": list(ARTIFACTS.keys()),
        "grid_vs_whoop_hrv": grid_results,
        "ranking_composite": "pearson - |median_ratio - 1|",
        "winner": {"combo": winner, "window": win_w, "artifact": win_a,
                   "metrics": grid_results[winner]},
        "window_lever_only": {"combo": window_lever,
                              "metrics": grid_results[window_lever]},
        "recovery_ladder": ladder,
        "recovery_ceiling_whoop_inputs": ceiling,
    }
    (HERE / "rmssd_m3_results.json").write_text(json.dumps(results, indent=2))
    _write_markdown(results)
    print(f"\nSaved: {HERE/'rmssd_m3_results.json'}")
    print(f"       {HERE/'rmssd_m3_summary.md'}")
    return results


def _recovery_metrics(pred, truth):
    m = pred.notna() & truth.notna()
    p, t = pred[m].astype(float), truth[m].astype(float)
    if len(p) < 4:
        return {"n": int(len(p)), "pearson": None, "mae": None}
    return {
        "n": int(len(p)),
        "pearson": round(float(pearsonr(p, t)[0]), 3),
        "spearman": round(float(spearmanr(p, t)[0]), 3),
        "mae": round(float(np.abs(p - t).mean()), 2),
    }


def _recovery_ceiling(merged, gt):
    """Score the Zepp recovery formula using Whoop's OWN reported HRV/RHR as
    inputs -- the formula-fidelity ceiling, independent of RR extraction."""
    df = merged.sort_values("date").reset_index(drop=True)
    hrv_hist, rhr_hist = [], []
    last_hrv = last_rhr = None
    preds = []
    for _, r in df.iterrows():
        hrv = float(r.whoop_hrv_ms) if pd.notna(r.whoop_hrv_ms) else None
        rhr = float(r.whoop_rhr_bpm) if pd.notna(r.whoop_rhr_bpm) else None
        hs = zr.hrv_subscore(hrv, hrv_hist, last_hrv, age=ASSUMED_AGE)
        rs = zr.rhr_subscore(rhr, rhr_hist, last_rhr)
        preds.append(zr.recovery_from_subs(hrv=hs, rhr=rs))
        if hrv is not None:
            hrv_hist.append(hrv); last_hrv = hs
        if rhr is not None:
            rhr_hist.append(rhr); last_rhr = rs
    return _recovery_metrics(pd.Series(preds), df.recovery_score)


def _write_markdown(results):
    g = results["grid_vs_whoop_hrv"]
    def comp(m):
        return round(m["pearson"] - abs(m["median_ratio"] - 1.0), 3)
    ranked = sorted(g.items(), key=lambda kv: comp(kv[1]), reverse=True)
    lines = [
        "# M3 — Combined RMSSD Recipe (SWS window x artifact rejection)",
        "",
        f"Nights: **{results['n_nights']}** with GT hypnogram + RR + Whoop HRV.  "
        f"Calibration target = Whoop HRV median **{results['whoop_target_median_ms']} ms** "
        "(physiological GT, NOT recovery).",
        "",
        "## RMSSD recipe vs Whoop HRV",
        "",
        "| combo (window \\| artifact) | n | Pearson r | MAE (ms) | median RMSSD | median÷91 | composite |",
        "|---|--:|--:|--:|--:|--:|--:|",
    ]
    for c, m in ranked:
        lines.append(f"| {c.replace('|', ' \\| ')} | {m['n']} | {m['pearson']} | {m['mae']} | "
                     f"{m['median_pred']} | {m['median_ratio']} | {comp(m)} |")
    w = results["winner"]
    lines += [
        "",
        f"**Winner: `{w['combo']}`** (window=`{w['window']}`, artifact=`{w['artifact']}`) — "
        f"r={w['metrics']['pearson']}, MAE={w['metrics']['mae']} ms, "
        f"median={w['metrics']['median_pred']} ms (ratio {w['metrics']['median_ratio']}).",
        "",
        "## Recovery ladder (Zepp HRV+RHR vs Whoop recovery)",
        "",
        "| step | combo | HRV r | HRV MAE | HRV median | ratio | Recovery r | Recovery MAE |",
        "|---|---|--:|--:|--:|--:|--:|--:|",
    ]
    for s in results["recovery_ladder"]:
        h = s["rmssd_vs_whoophrv"]; rr = s["recovery_hrv_rhr"]
        lines.append(f"| {s['label'].replace('|', ' \\| ')} | {s['combo'].replace('|', ' \\| ')} | "
                     f"{h['pearson']} | {h['mae']} | "
                     f"{h['median_pred']} | {h['median_ratio']} | {rr['pearson']} | {rr['mae']} |")
    c = results["recovery_ceiling_whoop_inputs"]
    lines += [
        "",
        f"**Ceiling** (Zepp formula fed Whoop's OWN HRV+RHR): "
        f"recovery r={c['pearson']}, MAE={c['mae']} (n={c['n']}). "
        "This is the best recovery correlation the ported formula can reach; "
        "the gap from the winner to this ceiling is the residual RR-extraction loss, "
        "the gap from the ceiling to r=1.0 is formula/feature loss (Whoop also uses "
        "skin-temp, resp-rate, SpO2 which we do not port).",
    ]
    (HERE / "rmssd_m3_summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
