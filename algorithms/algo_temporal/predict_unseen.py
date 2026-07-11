#!/usr/bin/env python3
"""Predict sleep phases for nights WITHOUT ground truth.

Trains on all labeled nights, predicts Apr 7-19 (no GT yet).
Generates dashboard showing labeled (with comparison) + unlabeled (predictions only).

Usage:
    python3 -m algo_temporal.predict_unseen
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from collections import Counter
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.db_loader import load_from_db
from algo5_ml.features import (
    _parse_deep_dive_sleep_bounds,
    _parse_deep_dive_stress,
    extract_window_features,
    FEATURE_NAMES,
    PHASE_TO_INT,
    INT_TO_PHASE,
    WINDOW_SEC,
    STRIDE_SEC,
)
from common.preprocessing import compute_rhr
from algo_temporal.run import (
    build_training_data,
    learn_transition_matrix,
    learn_initial_probs,
    viterbi_decode,
    apply_duration_prior,
    compute_temporal_metrics,
    extract_segments,
    generate_dashboard,
    ts_to_hhmm,
    get_oof_proba,
    augment_with_prev_preds,
)


def build_features_for_night(df, date_str, sleep_start_ts=None, sleep_end_ts=None):
    """Build features for a night without ground truth.

    If sleep_start_ts/end not given, infer from HR activity (night=sleep hours).
    """
    mask = (df["timestamp"] >= sleep_start_ts) & (df["timestamp"] <= sleep_end_ts)
    sleep_df = df[mask]
    if len(sleep_df) < 30:
        return None, None

    # Night stats
    night_hr = sleep_df["hr"].values
    night_hr_valid = night_hr[(night_hr > 30) & (night_hr < 200)]
    night_stats = None
    if len(night_hr_valid) >= 10:
        night_stats = {
            "p5": float(np.percentile(night_hr_valid, 5)),
            "p10": float(np.percentile(night_hr_valid, 10)),
            "median": float(np.median(night_hr_valid)),
            "p95": float(np.percentile(night_hr_valid, 95)),
            "hr_mean_night": float(np.mean(night_hr_valid)),
            "hr_std_night": float(np.std(night_hr_valid)) if len(night_hr_valid) > 10 else 1.0,
        }
    if 'skin_temp' in sleep_df.columns:
        tv = sleep_df['skin_temp'].values
        tv = tv[(tv > 25) & (tv < 42)]
        if len(tv) >= 10:
            if night_stats is None:
                night_stats = {}
            night_stats["temp_median"] = float(np.median(tv))
        elif night_stats is not None:
            night_stats["temp_median"] = None

    ts_arr = sleep_df["timestamp"].values
    if len(ts_arr) > 10 and float(np.median(np.diff(ts_arr[:200]))) < 1.5:
        sleep_df = sleep_df.iloc[::2].reset_index(drop=True)

    rhr = compute_rhr(sleep_df)
    prev_feats = None
    history = []
    features = []
    timestamps_list = []

    win_start = int(sleep_start_ts)
    while win_start + WINDOW_SEC <= int(sleep_end_ts):
        win_end = win_start + WINDOW_SEC
        chunk = sleep_df[(sleep_df["timestamp"] >= win_start) & (sleep_df["timestamp"] < win_end)]
        if len(chunk) < 30:
            win_start += STRIDE_SEC
            continue
        feats = extract_window_features(
            chunk, rhr, sleep_start_ts=sleep_start_ts, sleep_end_ts=sleep_end_ts,
            prev_features=prev_feats, history=history, night_stats=night_stats,
        )
        if feats is None:
            win_start += STRIDE_SEC
            continue
        feats["stress_mean"] = 1.0
        vec = [feats.get(name, 0.0) for name in FEATURE_NAMES]
        features.append(vec)
        timestamps_list.append(win_start)
        prev_feats = feats
        history.append(feats)
        win_start += STRIDE_SEC

    if not features:
        return None, None
    return np.array(features), np.array(timestamps_list)


def detect_sleep_window(df, date_str):
    """Find sleep window: fixed 22:00 prev_day → 10:00 target_day (local UTC+1).

    Simple window based on target date. Model doesn't need precise bounds —
    windows without sleep get filtered by feature extractor (min samples).
    """
    from datetime import timedelta, date as date_cls
    target_date = datetime.strptime(date_str, "%Y-%m-%d").date()
    prev_date = target_date - timedelta(days=1)

    # Fixed window: 22:00 prev → 10:00 target (12h in local UTC+1)
    start_local = datetime.combine(prev_date, datetime.min.time()).replace(hour=22)
    end_local = datetime.combine(target_date, datetime.min.time()).replace(hour=10)
    start_ts = start_local.timestamp() - 3600  # -3600 = UTC+1 → UTC
    end_ts = end_local.timestamp() - 3600

    # Check if enough records in window
    mask = (df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)
    night_df = df[mask]
    if len(night_df) < 300:
        return None, None

    # Trim to actual data range within window
    actual_ts = night_df["timestamp"].values
    return int(actual_ts.min()), int(actual_ts.max())

    # Below unused — kept for type consistency
    midnight_utc1 = 0

    mask = (df["date"] == prev_date) | (df["date"] == target_date)
    day_df = df[mask].sort_values("timestamp")
    if len(day_df) < 500:
        return None, None

    hr = day_df["hr"].values
    ts = day_df["timestamp"].values
    hr_valid = hr[hr > 30]
    if len(hr_valid) < 500:
        return None, None

    night_min = np.percentile(hr_valid, 5)
    hr_threshold = night_min + 15
    is_low = (hr > 30) & (hr < hr_threshold)

    # Find ALL runs and pick the one that crosses midnight_utc1 (or closest)
    runs = []
    n = len(is_low)
    i = 0
    while i < n:
        if is_low[i]:
            j = i
            gap = 0
            while j < n:
                if is_low[j]:
                    gap = 0
                else:
                    gap += 1
                    if gap > 120:
                        break
                j += 1
            run_end = j - gap
            run_len = run_end - i
            if run_len >= 3600:  # at least ~1h
                runs.append((i, run_end, run_len))
            i = j
        else:
            i += 1

    if not runs:
        return None, None

    # Find run covering midnight target_date
    for start_idx, end_idx, rlen in runs:
        t_start = ts[start_idx]
        t_end = ts[min(end_idx, len(ts) - 1)]
        if t_start <= midnight_utc1 <= t_end:
            dur = (t_end - t_start) / 3600
            if 2 <= dur <= 14:
                return int(t_start), int(t_end)

    # Fallback: longest run starting in target_date evening / ending in target_date morning
    for start_idx, end_idx, rlen in sorted(runs, key=lambda r: -r[2]):
        t_start = ts[start_idx]
        t_end = ts[min(end_idx, len(ts) - 1)]
        dur = (t_end - t_start) / 3600
        # Must end in target_date before 14:00 local
        end_local_hour = (t_end + 3600) % 86400 / 3600
        end_date_ts = int((t_end + 3600) // 86400)
        target_date_ts = int(midnight_utc1 // 86400) + 1
        if end_date_ts == target_date_ts and end_local_hour < 14 and 2 <= dur <= 14:
            return int(t_start), int(t_end)

    return None, None


def main():
    print("Loading sensor data...")
    df = load_from_db()
    print(f"Total records: {len(df)}")

    # Step 1: Build training data (nights with GT)
    print("\nBuilding training data from labeled nights...")
    X, y, night_ids, night_dates, timestamps = build_training_data(df)
    print(f"Labeled: {len(X)} windows, {len(night_dates)} nights ({night_dates[0]} → {night_dates[-1]})")

    # Step 2: Train stacked model on ALL labeled data
    print("\nTraining stage 1 on all labeled nights...")
    weight_map = {0: 3.0, 1: 1.5, 2: 1.5, 3: 1.2}
    sw = np.array([weight_map.get(int(l), 1.0) for l in y])

    model1 = HistGradientBoostingClassifier(
        max_iter=200, max_depth=3, learning_rate=0.05,
        min_samples_leaf=15, l2_regularization=0.01,
        max_bins=128, class_weight="balanced", random_state=42,
    )
    model1.fit(X, y, sample_weight=sw)

    print("Computing OOF predictions for stacking...")
    oof = get_oof_proba(X, y, night_ids, sw, n_splits=3)
    sort_idx = np.lexsort((timestamps, night_ids))
    X_s = X[sort_idx]
    oof_s = oof[sort_idx]
    nids_s = night_ids[sort_idx]
    y_s = y[sort_idx]
    sw_s = sw[sort_idx]
    X_aug = augment_with_prev_preds(X_s, oof_s, nids_s, timestamps[sort_idx])

    print("Training stage 2 (stacked)...")
    model2 = HistGradientBoostingClassifier(
        max_iter=200, max_depth=3, learning_rate=0.05,
        min_samples_leaf=15, l2_regularization=0.01,
        max_bins=128, class_weight="balanced", random_state=7,
    )
    model2.fit(X_aug, y_s, sample_weight=sw_s)

    log_trans = learn_transition_matrix(y, night_ids, boost=1.1, sleep_cap=0.95)
    log_init = learn_initial_probs(y, night_ids)

    tc = Counter(y)
    tt = len(y)
    target_fractions = {p: tc.get(p, 0) / tt for p in range(4)}

    # Step 3: Find unlabeled nights (have sensor data but no GT)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from algo5_ml.features import _find_deep_dive_file

    # Only dates in valid range (not future garbage from corrupted timestamps)
    all_sensor_dates = sorted(set(
        str(d) for d in df["date"].unique()
        if hasattr(d, "year") and 2025 <= d.year <= 2026
    ))
    labeled_set = set(night_dates)
    unlabeled_dates = []
    for d in all_sensor_dates:
        if d in labeled_set:
            continue
        # Need enough records for valid sleep window
        mask = df["date"].astype(str) == d
        if mask.sum() < 5000:
            continue
        unlabeled_dates.append(d)

    print(f"\nUnlabeled nights to predict: {len(unlabeled_dates)}")
    for d in unlabeled_dates:
        print(f"  {d}")

    # Step 4: Predict each unlabeled night
    unlabeled_results = []
    for date_str in unlabeled_dates:
        start_ts, end_ts = detect_sleep_window(df, date_str)
        if start_ts is None:
            print(f"  {date_str}: no sleep window detected, skip")
            continue

        X_pred, ts_pred = build_features_for_night(df, date_str, start_ts, end_ts)
        if X_pred is None or len(X_pred) < 20:
            print(f"  {date_str}: insufficient windows, skip")
            continue

        # Sort by timestamp, stage1 → augment → stage2
        si = np.argsort(ts_pred)
        X_pred_s = X_pred[si]
        ts_pred_s = ts_pred[si]
        proba1 = model1.predict_proba(X_pred_s)
        prev = np.full_like(proba1, 0.25)
        prev[1:] = proba1[:-1]
        X_pred_aug = np.hstack([X_pred_s, prev])
        proba = model2.predict_proba(X_pred_aug)
        ts_pred = ts_pred_s  # use sorted order for downstream
        lp = apply_duration_prior(proba, target_fractions, strength=0.5)
        pred = viterbi_decode(lp, log_trans, log_init)

        print(f"  {date_str}: {len(X_pred)} windows, sleep {ts_to_hhmm(start_ts)}-{ts_to_hhmm(end_ts)}")

        # Fake GT (all light) so dashboard still renders — will be clearly marked
        fake_gt = np.full(len(pred), 1)

        # Compute phase distribution for display
        from collections import Counter as C
        phase_counts = C(pred)
        total = len(pred)
        dist_str = " ".join(
            f"{INT_TO_PHASE[p]}:{phase_counts.get(p, 0) / total * 100:.0f}%"
            for p in range(4)
        )
        print(f"    predicted: {dist_str}")

        # Build result dict in format dashboard expects
        result = {
            "night_id": -1,
            "date": date_str,
            "n_windows": len(pred),
            "iou": {p: 0.0 for p in range(4)},  # no GT, no IoU
            "mean_iou": 0.0,
            "onset_errors": {},
            "mean_onset_err": float("inf"),
            "duration_errors": {p: 0 for p in range(4)},
            "mean_dur_err": 0.0,
            "transition_score": 0.0,
            "temporal_score": 0.0,
            "accuracy": 0.0,
            "gt_labels": fake_gt.tolist(),
            "pred_labels": pred.tolist(),
            "timestamps": ts_pred.tolist(),
            "unlabeled": True,
        }
        unlabeled_results.append(result)

    print(f"\nPredicted {len(unlabeled_results)} unlabeled nights")

    # Step 5: Also run LONO on labeled nights for comparison
    print("\nRunning LONO on labeled nights for comparison...")
    from algo_temporal.run import run_lono_cv
    labeled_results, _, _ = run_lono_cv(X, y, night_ids, night_dates, timestamps, quick=False)

    # Combine
    all_results = labeled_results + unlabeled_results

    # Custom dashboard generation — mark unlabeled vs labeled
    output_path = Path(__file__).parent.parent / "temporal_with_predictions.html"
    generate_combined_dashboard(labeled_results, unlabeled_results, output_path)
    print(f"\nCombined dashboard: {output_path}")
    print(f"Serve: cd algorithms && python3 -m http.server 8080")


def generate_combined_dashboard(labeled_results, unlabeled_results, output_path):
    """Dashboard with labeled (GT comparison) and unlabeled (prediction only) sections."""
    from algo_temporal.run import generate_dashboard as _gen
    # Use existing generator for labeled (it skips IoU for unlabeled=True)
    # Build a special view

    phase_names = {0: "Awake", 1: "Light", 2: "Deep", 3: "REM"}
    phase_colors = {0: "#ef4444", 1: "#64b5f6", 2: "#7986cb", 3: "#ba68c8"}
    phase_y = {0: 20, 1: 55, 2: 90, 3: 125}

    labeled_results = sorted(labeled_results, key=lambda r: r["date"])
    unlabeled_results = sorted(unlabeled_results, key=lambda r: r["date"])

    mean_temporal = np.mean([r["temporal_score"] for r in labeled_results]) if labeled_results else 0
    mean_iou = np.mean([r["mean_iou"] for r in labeled_results]) if labeled_results else 0
    mean_onset = np.mean([r["mean_onset_err"] for r in labeled_results if r["mean_onset_err"] < float("inf")]) if labeled_results else 0
    mean_dur = np.mean([r["mean_dur_err"] for r in labeled_results]) if labeled_results else 0

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Temporal Sleep Dashboard — Labeled + Predictions</title>
<style>
body {{ font-family: 'SF Mono', 'Fira Code', monospace; background: #0f0f0f; color: #e0e0e0; margin: 20px; }}
h1 {{ color: #64b5f6; margin-bottom: 5px; }}
h2 {{ color: #ba68c8; margin-top: 30px; border-bottom: 2px solid #333; padding-bottom: 6px; }}
h3 {{ color: #e0e0e0; margin-top: 20px; }}
.summary {{ background: #1a1a2e; padding: 15px; border-radius: 8px; margin: 15px 0; display: flex; gap: 20px; flex-wrap: wrap; }}
.metric {{ text-align: center; min-width: 120px; }}
.metric .value {{ font-size: 28px; font-weight: bold; }}
.metric .label {{ font-size: 12px; color: #888; margin-top: 4px; }}
.good {{ color: #4caf50; }}
.mid {{ color: #ff9800; }}
.bad {{ color: #ef4444; }}
.info {{ background: #1a2e1a; border-left: 4px solid #4caf50; padding: 10px 15px; margin: 15px 0; }}
.night {{ background: #1a1a1a; border: 1px solid #333; border-radius: 8px; padding: 15px; margin: 15px 0; }}
.night.unlabeled {{ border-color: #ba68c8; background: #181426; }}
.night-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }}
.night-title {{ font-size: 18px; font-weight: bold; color: #64b5f6; }}
.night-title.unlabeled {{ color: #ba68c8; }}
.badge {{ background: #ba68c8; color: white; padding: 2px 8px; border-radius: 3px; font-size: 11px; margin-left: 8px; }}
.badge.labeled {{ background: #4caf50; }}
.night-metrics {{ display: flex; gap: 15px; font-size: 13px; }}
.night-metrics span {{ padding: 3px 8px; border-radius: 4px; background: #252535; }}
svg.hypnogram {{ width: 100%; height: 140px; }}
.hypno-label {{ font-size: 12px; color: #888; margin-bottom: 2px; font-weight: bold; }}
.phase-legend {{ display: flex; gap: 15px; margin: 10px 0; font-size: 12px; }}
.phase-legend span {{ display: flex; align-items: center; gap: 4px; }}
.phase-legend .dot {{ width: 12px; height: 12px; border-radius: 3px; display: inline-block; }}
.phase-dist {{ display: flex; gap: 10px; margin: 8px 0; font-size: 12px; }}
.phase-dist span {{ padding: 3px 8px; border-radius: 3px; }}
</style>
</head><body>
<h1>Temporal Sleep Dashboard</h1>
<p style="color:#888">Labeled Evaluation (LONO) + Unlabeled Predictions (Apr 7-19, no GT yet)</p>

<div class="summary">
  <div class="metric">
    <div class="value good">{mean_temporal:.1%}</div>
    <div class="label">Temporal (labeled)</div>
  </div>
  <div class="metric">
    <div class="value good">{mean_iou:.1%}</div>
    <div class="label">Mean IoU</div>
  </div>
  <div class="metric">
    <div class="value">{mean_onset:.0f}m</div>
    <div class="label">Onset Error</div>
  </div>
  <div class="metric">
    <div class="value">{mean_dur:.0f}m</div>
    <div class="label">Duration Error</div>
  </div>
  <div class="metric">
    <div class="value" style="color:#ba68c8">{len(unlabeled_results)}</div>
    <div class="label">Unlabeled Nights</div>
  </div>
  <div class="metric">
    <div class="value" style="color:#4caf50">{len(labeled_results)}</div>
    <div class="label">Labeled Nights</div>
  </div>
</div>

<div class="phase-legend">
  <span><span class="dot" style="background:#ef4444"></span> Awake</span>
  <span><span class="dot" style="background:#64b5f6"></span> Light</span>
  <span><span class="dot" style="background:#7986cb"></span> Deep</span>
  <span><span class="dot" style="background:#ba68c8"></span> REM</span>
</div>

<div class="info">
<b>Unten:</b> Oben die <b>unlabeled Nächte</b> (Apr 7-19) — nur Algorithmus-Vorhersagen, noch keine Whoop-GT. Danach die <b>labeled Nächte</b> mit Vergleich gegen Whoop Ground Truth (LONO).
</div>

<h2>Unlabeled Predictions (Apr 7-19)</h2>
<p style="color:#888">Sensor data available, Whoop GT not yet pulled. Pure algorithm output.</p>
"""

    def make_svg(labels, timestamps, label_text, color="#e0e0e0"):
        if not timestamps:
            return ""
        t_min = min(timestamps)
        t_max = max(timestamps) + WINDOW_SEC
        span = max(t_max - t_min, 1)
        svg_width = 900
        svg_h = 145
        margin_left = 55
        plot_width = svg_width - margin_left - 10

        points = []
        for i, (lbl, t) in enumerate(zip(labels, timestamps)):
            x = margin_left + (t - t_min) / span * plot_width
            y_val = phase_y[int(lbl)]
            if i == 0:
                points.append(f"M {x:.1f} {y_val}")
            else:
                points.append(f"H {x:.1f} V {y_val}")
        x_end = margin_left + (timestamps[-1] + WINDOW_SEC - t_min) / span * plot_width
        points.append(f"H {x_end:.1f}")
        path_d = " ".join(points)

        seg_rects = []
        for i, (lbl, t) in enumerate(zip(labels, timestamps)):
            x = margin_left + (t - t_min) / span * plot_width
            w = WINDOW_SEC / span * plot_width
            seg_rects.append(
                f'<rect x="{x:.1f}" y="10" width="{max(w, 1):.1f}" height="125" '
                f'fill="{phase_colors[int(lbl)]}" opacity="0.15"/>'
            )

        y_labels = ""
        for phase_id, y_pos in phase_y.items():
            y_labels += f'<text x="50" y="{y_pos+4}" text-anchor="end" font-size="10" fill="#666">{phase_names[phase_id]}</text>'

        n_ticks = 8
        time_labels = ""
        for i in range(n_ticks + 1):
            t = t_min + i * span / n_ticks
            x = margin_left + i * plot_width / n_ticks
            time_labels += f'<text x="{x:.1f}" y="{svg_h-2}" text-anchor="middle" font-size="9" fill="#555">{ts_to_hhmm(int(t))}</text>'

        grid = ""
        for phase_id, y_pos in phase_y.items():
            grid += f'<line x1="{margin_left}" y1="{y_pos}" x2="{svg_width-10}" y2="{y_pos}" stroke="#222" stroke-width="0.5" stroke-dasharray="3,3"/>'

        return f"""<div class="hypno-label">{label_text}</div>
<svg class="hypnogram" viewBox="0 0 {svg_width} {svg_h}">
  {grid}{"".join(seg_rects)}
  <path d="{path_d}" fill="none" stroke="{color}" stroke-width="2"/>
  {y_labels}{time_labels}
</svg>"""

    # Unlabeled section
    for r in unlabeled_results:
        pred = r["pred_labels"]
        ts = r["timestamps"]
        total = len(pred)
        pc = Counter(pred)
        dist_html = "".join(
            f'<span style="background:{phase_colors[p]}44; color:{phase_colors[p]}">'
            f'{phase_names[p]}: {pc.get(p, 0) / total * 100:.0f}%</span>'
            for p in range(4)
        )
        html += f"""
<div class="night unlabeled">
  <div class="night-header">
    <span class="night-title unlabeled">{r['date']}<span class="badge">UNLABELED</span></span>
    <div class="night-metrics">
      <span>{total} windows</span>
      <span>{ts_to_hhmm(ts[0])} → {ts_to_hhmm(ts[-1] + WINDOW_SEC)}</span>
    </div>
  </div>
  <div class="phase-dist">{dist_html}</div>
  {make_svg(pred, ts, "Our Algorithm — Predicted", color="#ba68c8")}
</div>
"""

    html += "<h2>Labeled Nights (LONO Evaluation vs Whoop GT)</h2>\n"

    for r in labeled_results:
        gt = r["gt_labels"]
        pred = r["pred_labels"]
        ts = r["timestamps"]
        iou_html = ""
        for phase_id in [2, 3, 1, 0]:
            val = r["iou"].get(phase_id, 0) if isinstance(r["iou"], dict) else r["iou"][phase_id]
            if phase_id not in set(int(x) for x in gt):
                continue
            color = phase_colors[phase_id]
            iou_html += f"""<div style="display:flex; align-items:center; gap:8px; margin:3px 0; font-size:12px;">
  <span style="width:50px; text-align:right; color:#888">{phase_names[phase_id]}</span>
  <div style="flex:1; background:#1a1a2e; border-radius:3px; height:14px;">
    <div style="width:{val*100:.0f}%; background:{color}; height:14px; border-radius:3px;"></div>
  </div>
  <span style="width:40px; color:#ccc">{val:.0%}</span>
</div>"""

        onset_str = f"{r['mean_onset_err']:.0f}m" if r['mean_onset_err'] < float('inf') else "—"
        tc_str = "good" if r["temporal_score"] > 0.6 else "mid" if r["temporal_score"] > 0.4 else "bad"

        html += f"""
<div class="night">
  <div class="night-header">
    <span class="night-title">{r['date']}<span class="badge labeled">LABELED</span></span>
    <div class="night-metrics">
      <span class="{tc_str}">Temporal: {r['temporal_score']:.0%}</span>
      <span>IoU: {r['mean_iou']:.0%}</span>
      <span>Onset: {onset_str}</span>
      <span>Dur: {r['mean_dur_err']:.0f}m</span>
      <span style="color:#888">Acc: {r['accuracy']:.0%}</span>
    </div>
  </div>
  {make_svg(gt, ts, "Whoop (Ground Truth)")}
  {make_svg(pred, ts, "Our Algorithm")}
  <div style="margin-top:10px;">
    <div style="font-size:12px; color:#888; margin-bottom:5px; font-weight:bold;">Phase IoU (temporal overlap)</div>
    {iou_html}
  </div>
</div>
"""

    html += "</body></html>"
    output_path.write_text(html)


if __name__ == "__main__":
    main()
