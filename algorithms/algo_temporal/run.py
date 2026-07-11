#!/usr/bin/env python3
"""Temporal sleep phase classifier — optimizes for TIME alignment, not aggregate accuracy.

Principle: The hypnogram curves must visually match. Deep sleep at the right time,
REM at the right time, transitions in the right order. Aggregate accuracy is secondary.

Metrics that matter:
- Segment IoU per phase (temporal overlap of predicted vs ground truth segments)
- Phase onset error (how many minutes off is the start of each phase)
- Phase duration error (how many minutes off is the total duration)
- Transition order accuracy (does the phase sequence match)

Usage:
    cd algorithms
    python3 -m algo_temporal.run                    # Train + evaluate + generate dashboard
    python3 -m algo_temporal.run --night 2026-03-20  # Single night analysis
    python3 -m algo_temporal.run --quick             # 4-fold CV (faster)
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.db_loader import load_from_db
from algo5_ml.features import (
    _parse_deep_dive_sleep_bounds,
    extract_window_features,
    FEATURE_NAMES,
    PHASE_TO_INT,
    INT_TO_PHASE,
    WINDOW_SEC,
    STRIDE_SEC,
    _parse_deep_dive_stress,
)
from common.preprocessing import compute_rhr

# ─── Temporal Evaluation Metrics ──────────────────────────────────────────────

def extract_segments(labels, timestamps):
    """Extract contiguous segments from a label sequence.

    Returns list of dicts: {phase, start_ts, end_ts, duration_min}
    """
    if len(labels) == 0:
        return []

    segments = []
    current_phase = labels[0]
    seg_start = timestamps[0]

    for i in range(1, len(labels)):
        if labels[i] != current_phase:
            segments.append({
                "phase": int(current_phase),
                "start_ts": int(seg_start),
                "end_ts": int(timestamps[i - 1] + WINDOW_SEC),
                "duration_min": (timestamps[i - 1] + WINDOW_SEC - seg_start) / 60.0,
            })
            current_phase = labels[i]
            seg_start = timestamps[i]

    # Last segment
    segments.append({
        "phase": int(current_phase),
        "start_ts": int(seg_start),
        "end_ts": int(timestamps[-1] + WINDOW_SEC),
        "duration_min": (timestamps[-1] + WINDOW_SEC - seg_start) / 60.0,
    })

    return segments


def segment_iou_per_phase(gt_labels, pred_labels, timestamps):
    """Compute temporal IoU for each phase.

    For each phase: find all seconds covered by GT segments and predicted segments,
    compute intersection / union. This measures temporal overlap, not window accuracy.
    """
    gt_seconds = defaultdict(set)
    pred_seconds = defaultdict(set)

    for i, (gl, pl) in enumerate(zip(gt_labels, pred_labels)):
        t_start = int(timestamps[i])
        t_end = t_start + WINDOW_SEC
        for s in range(t_start, t_end):
            gt_seconds[int(gl)].add(s)
            pred_seconds[int(pl)].add(s)

    iou = {}
    for phase in range(4):
        gt_set = gt_seconds[phase]
        pred_set = pred_seconds[phase]
        if not gt_set and not pred_set:
            iou[phase] = 1.0  # both empty = perfect
            continue
        intersection = len(gt_set & pred_set)
        union = len(gt_set | pred_set)
        iou[phase] = intersection / union if union > 0 else 0.0

    return iou


def phase_onset_errors(gt_labels, pred_labels, timestamps):
    """Compute onset time error per phase (minutes).

    For each phase: find first occurrence in GT and prediction,
    compute absolute difference in minutes.
    """
    errors = {}
    for phase in range(4):
        gt_first = None
        pred_first = None
        for i, (gl, pl) in enumerate(zip(gt_labels, pred_labels)):
            if int(gl) == phase and gt_first is None:
                gt_first = timestamps[i]
            if int(pl) == phase and pred_first is None:
                pred_first = timestamps[i]
            if gt_first is not None and pred_first is not None:
                break

        if gt_first is not None and pred_first is not None:
            errors[phase] = abs(pred_first - gt_first) / 60.0
        elif gt_first is not None:
            errors[phase] = float("inf")  # phase exists in GT but not predicted
        # If phase not in GT, skip

    return errors


def phase_duration_errors(gt_labels, pred_labels, timestamps):
    """Compute total duration error per phase (minutes).

    Absolute difference in total time spent in each phase.
    """
    gt_durations = Counter()
    pred_durations = Counter()

    for gl, pl in zip(gt_labels, pred_labels):
        gt_durations[int(gl)] += WINDOW_SEC / 60.0
        pred_durations[int(pl)] += WINDOW_SEC / 60.0

    errors = {}
    for phase in range(4):
        gt_dur = gt_durations.get(phase, 0)
        pred_dur = pred_durations.get(phase, 0)
        errors[phase] = abs(pred_dur - gt_dur)

    return errors


def transition_sequence_score(gt_labels, pred_labels):
    """Score how well the sequence of phase transitions matches.

    Extract ordered list of phase transitions (ignoring self-transitions),
    compute longest common subsequence ratio.
    """
    def get_transitions(labels):
        trans = []
        for i in range(1, len(labels)):
            if labels[i] != labels[i - 1]:
                trans.append((int(labels[i - 1]), int(labels[i])))
        return trans

    gt_trans = get_transitions(gt_labels)
    pred_trans = get_transitions(pred_labels)

    if not gt_trans:
        return 1.0 if not pred_trans else 0.0

    # LCS
    m, n = len(gt_trans), len(pred_trans)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if gt_trans[i - 1] == pred_trans[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs_len = dp[m][n]
    return lcs_len / max(m, n) if max(m, n) > 0 else 1.0


def compute_temporal_metrics(gt_labels, pred_labels, timestamps):
    """Compute all temporal metrics for one night."""
    iou = segment_iou_per_phase(gt_labels, pred_labels, timestamps)
    onset = phase_onset_errors(gt_labels, pred_labels, timestamps)
    duration = phase_duration_errors(gt_labels, pred_labels, timestamps)
    trans_score = transition_sequence_score(gt_labels, pred_labels)

    # Mean IoU across phases present in GT
    gt_phases = set(int(x) for x in gt_labels)
    mean_iou = np.mean([iou[p] for p in gt_phases]) if gt_phases else 0

    # Mean onset error (only for phases present in both)
    onset_errors = [v for v in onset.values() if v < float("inf")]
    mean_onset_err = np.mean(onset_errors) if onset_errors else float("inf")

    # Mean duration error
    dur_errors = [duration[p] for p in gt_phases]
    mean_dur_err = np.mean(dur_errors) if dur_errors else 0

    # Composite temporal score (higher = better)
    # Weights: IoU most important, then onset, then duration, then transitions
    temporal_score = (
        0.40 * mean_iou
        + 0.25 * max(0, 1.0 - mean_onset_err / 30.0)  # penalty for >30min onset error
        + 0.20 * max(0, 1.0 - mean_dur_err / 60.0)  # penalty for >60min duration error
        + 0.15 * trans_score
    )

    return {
        "iou": iou,
        "mean_iou": mean_iou,
        "onset_errors": onset,
        "mean_onset_err": mean_onset_err,
        "duration_errors": duration,
        "mean_dur_err": mean_dur_err,
        "transition_score": trans_score,
        "temporal_score": temporal_score,
        "accuracy": float(np.mean(np.array(gt_labels) == np.array(pred_labels))),
    }


# ─── Viterbi Decoder ─────────────────────────────────────────────────────────

def get_oof_proba(X_tr, y_tr, nids_tr, sw_tr, n_splits=3, random_state=99):
    """Out-of-fold predictions using night-aware KFold.

    Required for stacking: second model trains on predictions from first model,
    but must not see predictions on its own training data directly (leakage).
    """
    from sklearn.model_selection import KFold
    oof = np.zeros((len(y_tr), 4))
    un = np.unique(nids_tr)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for tr_i, te_i in kf.split(un):
        tn = set(un[tr_i])
        tn2 = set(un[te_i])
        m_tr = np.array([nid in tn for nid in nids_tr])
        m_te = np.array([nid in tn2 for nid in nids_tr])
        mod = HistGradientBoostingClassifier(
            max_iter=200, max_depth=3, learning_rate=0.05,
            min_samples_leaf=15, l2_regularization=0.01,
            max_bins=128, class_weight='balanced', random_state=42)
        mod.fit(X_tr[m_tr], y_tr[m_tr], sample_weight=sw_tr[m_tr])
        oof[m_te] = mod.predict_proba(X_tr[m_te])
    return oof


def augment_with_prev_preds(X, proba, nids, timestamps):
    """Augment features with prev-window predictions. Assumes data is sorted by (nid, ts)."""
    n = len(X)
    prev = np.full_like(proba, 0.25)
    prev[1:] = proba[:-1]
    # Reset at night boundaries
    for i in range(1, n):
        if nids[i] != nids[i-1]:
            prev[i] = 0.25
    return np.hstack([X, prev])


def add_night_zscore_features(X, nids):
    """Append per-night robust z-scored features (median/MAD) as extra columns.

    Rationale: night-to-night baseline shifts (illness, stress, alcohol) mean
    the same HR/HRV absolute value can imply different phases on different nights.
    Per-night normalization cancels baseline drift and lets the model learn
    within-night relative patterns.
    """
    Xz = np.zeros_like(X, dtype=np.float32)
    for nid in np.unique(nids):
        m = nids == nid
        block = X[m]
        med = np.median(block, axis=0)
        mad = np.median(np.abs(block - med), axis=0)
        mad = np.where(mad < 1e-6, 1.0, mad)
        Xz[m] = (block - med) / (1.4826 * mad)
    Xz = np.clip(Xz, -6.0, 6.0)
    return np.hstack([X, Xz]).astype(np.float32)


def apply_duration_prior(proba_matrix, target_fractions, strength=0.5):
    """Adjust emission probabilities to match target phase fractions.

    Computes current predicted fractions (argmax) and adds log-bias per class
    to shift toward target. Global per-night adjustment, not per-window.

    Key for Duration Error: model predicts wrong phase proportions (e.g., too much
    Deep/REM, too little Light), this corrects globally while preserving relative
    per-window confidence.
    """
    from collections import Counter
    n = len(proba_matrix)
    preds = np.argmax(proba_matrix, axis=1)
    current = Counter(preds)
    current_frac = {p: current.get(p, 0) / n for p in range(4)}

    lp = np.log(proba_matrix + 1e-10)
    for p in range(4):
        if current_frac[p] > 0 and target_fractions.get(p, 0) > 0:
            bias = np.log(target_fractions[p] / current_frac[p]) * strength
            lp[:, p] += bias
    return lp


def smooth_emissions(log_probs, alpha=0.3, lookback=3):
    """Smooth emission probabilities by blending with recent neighbors.

    Reduces single-window noise before Viterbi. Each window gets blended
    with the mean of its lookback predecessors.
    """
    T, K = log_probs.shape
    probs = np.exp(log_probs)
    smoothed = probs.copy()

    for i in range(1, T):
        start = max(0, i - lookback)
        neighbor_mean = probs[start:i].mean(axis=0)
        smoothed[i] = (1 - alpha) * probs[i] + alpha * neighbor_mean

    # Re-normalize and back to log
    smoothed = smoothed / smoothed.sum(axis=1, keepdims=True)
    return np.log(smoothed + 1e-10)


def learn_phase_priors(y, night_ids, timestamps, bins=20):
    """Learn P(phase | night_fraction) from training data per-night.

    Returns (bins, 4) log-prior array.
    """
    priors = np.zeros((bins, 4))
    counts = np.zeros(bins)

    for nid in np.unique(night_ids):
        mask = night_ids == nid
        ts = timestamps[mask]
        labels = y[mask]
        if len(ts) < 10:
            continue
        t_start, t_end = ts.min(), ts.max()
        span = max(t_end - t_start, 1)
        for i in range(len(ts)):
            frac = (ts[i] - t_start) / span
            b = min(int(frac * bins), bins - 1)
            priors[b, int(labels[i])] += 1
            counts[b] += 1

    # Laplace smoothing
    priors = (priors + 1.0) / (counts[:, None].clip(min=1) + 4.0)
    return np.log(priors + 1e-10)


def apply_learned_prior(log_probs, timestamps, sleep_start_ts, sleep_end_ts,
                        log_priors, strength=0.5):
    """Apply learned phase priors as additive log-space bias (centered)."""
    T, K = log_probs.shape
    bins = log_priors.shape[0]
    total_dur = max(sleep_end_ts - sleep_start_ts, 1)
    adjusted = log_probs.copy()

    # Center: subtract mean log-prior so uniform distribution stays unchanged
    mean_prior = log_priors.mean(axis=0)

    for i in range(T):
        frac = (timestamps[i] - sleep_start_ts) / total_dur
        frac = max(0, min(0.9999, frac))
        b = min(int(frac * bins), bins - 1)
        adjusted[i] += strength * (log_priors[b] - mean_prior)

    return adjusted


def add_temporal_prior(log_probs, timestamps, sleep_start_ts, sleep_end_ts):
    """Add temporal prior: deep sleep early, REM late in the night.

    Based on known sleep architecture:
    - Deep sleep (SWS) concentrates in first 1/3 of night
    - REM concentrates in second half, especially last 1/3
    - Light sleep fills gaps throughout
    - Awake more likely at start and end
    """
    T, K = log_probs.shape
    total_dur = max(sleep_end_ts - sleep_start_ts, 1)
    adjusted = log_probs.copy()

    for i in range(T):
        frac = (timestamps[i] - sleep_start_ts) / total_dur
        frac = max(0, min(1, frac))

        # Deep sleep prior: peaks in first third, fades after
        if frac < 0.35:
            adjusted[i, 2] += 0.3  # boost deep early
        elif frac > 0.65:
            adjusted[i, 2] -= 0.3  # penalize deep late

        # REM prior: increases through the night
        if frac < 0.2:
            adjusted[i, 3] -= 0.3  # penalize REM very early
        elif frac > 0.5:
            adjusted[i, 3] += 0.15  # boost REM late

        # Awake prior: slightly more likely at transitions
        if frac < 0.05 or frac > 0.95:
            adjusted[i, 0] += 0.2  # boost awake at edges

    return adjusted


def merge_short_segments(path, min_windows=3):
    """Merge segments shorter than min_windows into their neighbors.

    Short segments (< min_windows × 2min = 6min default) get absorbed
    by the surrounding dominant phase. This eliminates flicker.
    """
    if len(path) < 2:
        return path.copy()

    result = path.copy()

    # Multiple passes to handle cascading merges
    for _ in range(3):
        segments = []
        start = 0
        for i in range(1, len(result)):
            if result[i] != result[start]:
                segments.append((start, i, result[start]))
                start = i
        segments.append((start, len(result), result[start]))

        changed = False
        for seg_idx, (s, e, phase) in enumerate(segments):
            seg_len = e - s
            if seg_len < min_windows:
                # Find best neighbor to merge into
                left_phase = segments[seg_idx - 1][2] if seg_idx > 0 else -1
                right_phase = segments[seg_idx + 1][2] if seg_idx < len(segments) - 1 else -1

                if left_phase >= 0 and right_phase >= 0:
                    # Merge into longer neighbor
                    left_len = segments[seg_idx - 1][1] - segments[seg_idx - 1][0]
                    right_len = segments[seg_idx + 1][1] - segments[seg_idx + 1][0]
                    merge_into = left_phase if left_len >= right_len else right_phase
                elif left_phase >= 0:
                    merge_into = left_phase
                elif right_phase >= 0:
                    merge_into = right_phase
                else:
                    continue

                result[s:e] = merge_into
                changed = True

        if not changed:
            break

    return result


def viterbi_decode(log_probs, log_trans, log_init):
    """Standard Viterbi in log-space."""
    T, K = log_probs.shape
    V = np.full((T, K), -np.inf)
    ptr = np.zeros((T, K), dtype=int)

    V[0] = log_init + log_probs[0]

    for t in range(1, T):
        for j in range(K):
            scores = V[t - 1] + log_trans[:, j]
            ptr[t, j] = np.argmax(scores)
            V[t, j] = scores[ptr[t, j]] + log_probs[t, j]

    # Backtrack
    path = np.zeros(T, dtype=int)
    path[-1] = np.argmax(V[-1])
    for t in range(T - 2, -1, -1):
        path[t] = ptr[t + 1, path[t + 1]]

    return path


def learn_transition_matrix(y, night_ids, boost=1.1, awake_cap=0.95, sleep_cap=0.95):
    """Learn transition matrix. sleep_cap alias for cap in main path."""
    K = 4
    counts = np.full((K, K), 0.1)
    for nid in np.unique(night_ids):
        mask = night_ids == nid
        labels = y[mask]
        for i in range(1, len(labels)):
            counts[labels[i - 1], labels[i]] += 1

    forbidden = [(2, 3), (3, 2), (0, 2)]
    trans = counts / counts.sum(axis=1, keepdims=True)

    if boost > 1.0:
        for i in range(K):
            cap = awake_cap if i == 0 else sleep_cap
            trans[i, i] = min(trans[i, i] * boost, cap)

    trans = trans / trans.sum(axis=1, keepdims=True)
    log_trans = np.log(trans + 1e-10)

    for f, t in forbidden:
        log_trans[f, t] = -20.0

    return log_trans


def learn_initial_probs(y, night_ids):
    """Learn initial state probabilities from training nights."""
    K = 4
    counts = np.full(K, 0.1)
    for nid in np.unique(night_ids):
        mask = night_ids == nid
        labels = y[mask]
        if len(labels) > 0:
            counts[labels[0]] += 1
    probs = counts / counts.sum()
    return np.log(probs + 1e-10)


# ─── Data Building ────────────────────────────────────────────────────────────

def build_training_data(df):
    """Build feature matrix + labels from sensor DB + deep_dive ground truth.

    Returns X, y, night_ids, night_dates, timestamps
    """
    from algo5_ml.features import build_training_data as _build
    return _build(df, overlap=True)


# ─── LONO Cross-Validation with Temporal Metrics ──────────────────────────────

def run_lono_cv(X, y, night_ids, night_dates, timestamps, quick=False):
    """Leave-one-night-out (or k-fold) CV with temporal metrics.

    Returns per-night results with temporal metrics + predictions.
    """
    if quick:
        # 4-fold CV
        unique_nights = np.unique(night_ids)
        kf = KFold(n_splits=min(4, len(unique_nights)), shuffle=True, random_state=42)
        folds = list(kf.split(unique_nights))
        splits = []
        for train_night_idx, test_night_idx in folds:
            train_nights = set(unique_nights[train_night_idx])
            test_nights = set(unique_nights[test_night_idx])
            train_mask = np.array([nid in train_nights for nid in night_ids])
            test_mask = np.array([nid in test_nights for nid in night_ids])
            splits.append((train_mask, test_mask, test_nights))
    else:
        # LONO
        unique_nights = np.unique(night_ids)
        splits = []
        for test_nid in unique_nights:
            train_mask = night_ids != test_nid
            test_mask = night_ids == test_nid
            splits.append((train_mask, test_mask, {test_nid}))

    all_results = []
    all_gt = []
    all_pred = []

    # Per-night z-score augmentation (doubles column count)
    X = add_night_zscore_features(X, night_ids)

    for train_mask, test_mask, test_night_set in splits:
        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]
        ts_test = timestamps[test_mask]
        ts_train = timestamps[train_mask]
        nids_test = night_ids[test_mask]
        nids_train = night_ids[train_mask]

        # Stage 1: train baseline model
        model1 = HistGradientBoostingClassifier(
            max_iter=200, max_depth=3, learning_rate=0.05,
            min_samples_leaf=15, l2_regularization=0.01,
            max_bins=128, class_weight="balanced", random_state=42,
        )
        weight_map = {0: 3.0, 1: 1.5, 2: 1.5, 3: 1.2}
        sample_weights = np.array([weight_map.get(label, 1.0) for label in y_train])
        model1.fit(X_train, y_train, sample_weight=sample_weights)

        # Stage 2: stacked model with prev-window predictions as features
        # Get OOF predictions for training data (no leakage)
        oof = get_oof_proba(X_train, y_train, nids_train, sample_weights, n_splits=3)
        # Sort by (nid, ts) for proper sequential prev-prediction
        sort_idx = np.lexsort((ts_train, nids_train))
        X_train_s = X_train[sort_idx]
        oof_s = oof[sort_idx]
        nids_train_s = nids_train[sort_idx]
        y_train_s = y_train[sort_idx]
        sw_s = sample_weights[sort_idx]
        X_train_aug = augment_with_prev_preds(X_train_s, oof_s, nids_train_s, ts_train[sort_idx])
        model2 = HistGradientBoostingClassifier(
            max_iter=200, max_depth=3, learning_rate=0.05,
            min_samples_leaf=15, l2_regularization=0.01,
            max_bins=128, class_weight="balanced", random_state=7,
        )
        model2.fit(X_train_aug, y_train_s, sample_weight=sw_s)

        # Learn transitions with slight boost
        log_trans = learn_transition_matrix(y_train, nids_train, boost=1.1, sleep_cap=0.95)
        log_init = learn_initial_probs(y_train, nids_train)

        from collections import Counter as _Counter
        _train_counts = _Counter(y_train)
        _total_train = len(y_train)
        target_fractions = {p: _train_counts.get(p, 0) / _total_train for p in range(4)}

        # Predict per test night
        for test_nid in sorted(test_night_set):
            night_mask = nids_test == test_nid
            if not np.any(night_mask):
                continue

            X_night = X_test[night_mask]
            y_night = y_test[night_mask]
            ts_night = ts_test[night_mask]

            # Sort by timestamp for correct prev-prediction
            si = np.argsort(ts_night)
            X_night_s = X_night[si]
            y_night_s = y_night[si]
            ts_night_s = ts_night[si]

            # Stage 1 probabilities
            proba1 = model1.predict_proba(X_night_s)

            # Stage 2: augment with prev-window predictions, re-predict
            prev = np.full_like(proba1, 0.25)
            prev[1:] = proba1[:-1]
            X_night_aug = np.hstack([X_night_s, prev])
            proba = model2.predict_proba(X_night_aug)

            log_probs = apply_duration_prior(proba, target_fractions, strength=0.5)

            # Viterbi decode
            pred = viterbi_decode(log_probs, log_trans, log_init)

            # Restore original order for output
            y_night = y_night_s
            ts_night = ts_night_s

            # Compute temporal metrics
            metrics = compute_temporal_metrics(y_night, pred, ts_night)

            night_date = night_dates[test_nid] if test_nid < len(night_dates) else f"night_{test_nid}"

            result = {
                "night_id": int(test_nid),
                "date": night_date,
                "n_windows": len(y_night),
                **metrics,
                "gt_labels": y_night.tolist(),
                "pred_labels": pred.tolist(),
                "timestamps": ts_night.tolist(),
            }
            all_results.append(result)
            all_gt.extend(y_night.tolist())
            all_pred.extend(pred.tolist())

    return all_results, all_gt, all_pred


# ─── HTML Dashboard Generator ────────────────────────────────────────────────

def ts_to_hhmm(ts):
    """Convert unix timestamp to HH:MM string (local time, UTC+1)."""
    dt = datetime.utcfromtimestamp(ts + 3600)  # UTC+1
    return dt.strftime("%H:%M")


def generate_dashboard(results, output_path):
    """Generate HTML dashboard with dual hypnograms for each night."""
    phase_names = {0: "Awake", 1: "Light", 2: "Deep", 3: "REM"}
    phase_colors = {0: "#ef4444", 1: "#64b5f6", 2: "#7986cb", 3: "#ba68c8"}
    # Y positions for hypnogram (inverted: deep at bottom, awake at top)
    phase_y = {0: 20, 1: 55, 2: 90, 3: 125}

    # Sort by date
    results = sorted(results, key=lambda r: r["date"])

    # Summary stats
    mean_iou = np.mean([r["mean_iou"] for r in results])
    mean_onset = np.mean([r["mean_onset_err"] for r in results if r["mean_onset_err"] < float("inf")])
    mean_dur = np.mean([r["mean_dur_err"] for r in results])
    mean_trans = np.mean([r["transition_score"] for r in results])
    mean_temporal = np.mean([r["temporal_score"] for r in results])
    mean_acc = np.mean([r["accuracy"] for r in results])

    html_parts = []
    html_parts.append(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Temporal Sleep Phase Dashboard</title>
<style>
body {{ font-family: 'SF Mono', 'Fira Code', monospace; background: #0f0f0f; color: #e0e0e0; margin: 20px; }}
h1 {{ color: #64b5f6; margin-bottom: 5px; }}
h2 {{ color: #ba68c8; margin-top: 30px; }}
.summary {{ background: #1a1a2e; padding: 15px; border-radius: 8px; margin: 15px 0; display: flex; gap: 20px; flex-wrap: wrap; }}
.metric {{ text-align: center; min-width: 120px; }}
.metric .value {{ font-size: 28px; font-weight: bold; }}
.metric .label {{ font-size: 12px; color: #888; margin-top: 4px; }}
.good {{ color: #4caf50; }}
.mid {{ color: #ff9800; }}
.bad {{ color: #ef4444; }}
.night {{ background: #1a1a1a; border: 1px solid #333; border-radius: 8px; padding: 15px; margin: 15px 0; }}
.night-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }}
.night-title {{ font-size: 18px; font-weight: bold; color: #64b5f6; }}
.night-metrics {{ display: flex; gap: 15px; font-size: 13px; }}
.night-metrics span {{ padding: 3px 8px; border-radius: 4px; background: #252535; }}
.hypnogram-container {{ position: relative; height: 300px; margin: 10px 0; }}
svg.hypnogram {{ width: 100%; height: 140px; }}
.hypno-label {{ font-size: 12px; color: #888; margin-bottom: 2px; font-weight: bold; }}
.timeline {{ display: flex; height: 24px; border-radius: 4px; overflow: hidden; margin: 2px 0; }}
.timeline-seg {{ height: 100%; }}
.phase-legend {{ display: flex; gap: 15px; margin: 10px 0; font-size: 12px; }}
.phase-legend span {{ display: flex; align-items: center; gap: 4px; }}
.phase-legend .dot {{ width: 12px; height: 12px; border-radius: 3px; display: inline-block; }}
.iou-bar {{ display: flex; align-items: center; gap: 8px; margin: 3px 0; font-size: 12px; }}
.iou-bar .bar {{ height: 14px; border-radius: 3px; transition: width 0.3s; }}
.iou-bar .name {{ width: 50px; text-align: right; color: #888; }}
.iou-bar .val {{ width: 40px; color: #ccc; }}
table {{ border-collapse: collapse; width: 100%; margin: 15px 0; font-size: 13px; }}
th {{ background: #1a1a2e; padding: 8px; text-align: left; border-bottom: 2px solid #333; }}
td {{ padding: 6px 8px; border-bottom: 1px solid #222; }}
tr:hover {{ background: #1a1a2e; }}
.time-axis {{ display: flex; justify-content: space-between; font-size: 10px; color: #666; margin-top: 2px; }}
</style>
</head><body>
<h1>Temporal Sleep Phase Dashboard</h1>
<p style="color:#888">Optimiert auf zeitliche Übereinstimmung, nicht Aggregate. {len(results)} Nächte evaluiert.</p>

<div class="summary">
  <div class="metric">
    <div class="value {'good' if mean_temporal > 0.6 else 'mid' if mean_temporal > 0.4 else 'bad'}">{mean_temporal:.1%}</div>
    <div class="label">Temporal Score</div>
  </div>
  <div class="metric">
    <div class="value {'good' if mean_iou > 0.5 else 'mid' if mean_iou > 0.3 else 'bad'}">{mean_iou:.1%}</div>
    <div class="label">Mean IoU</div>
  </div>
  <div class="metric">
    <div class="value {'good' if mean_onset < 10 else 'mid' if mean_onset < 20 else 'bad'}">{mean_onset:.0f}m</div>
    <div class="label">Onset Error</div>
  </div>
  <div class="metric">
    <div class="value {'good' if mean_dur < 15 else 'mid' if mean_dur < 30 else 'bad'}">{mean_dur:.0f}m</div>
    <div class="label">Duration Error</div>
  </div>
  <div class="metric">
    <div class="value {'good' if mean_trans > 0.5 else 'mid' if mean_trans > 0.3 else 'bad'}">{mean_trans:.1%}</div>
    <div class="label">Transition Match</div>
  </div>
  <div class="metric">
    <div class="value" style="color:#888">{mean_acc:.1%}</div>
    <div class="label">Accuracy (secondary)</div>
  </div>
</div>

<div class="phase-legend">
  <span><span class="dot" style="background:#ef4444"></span> Awake</span>
  <span><span class="dot" style="background:#64b5f6"></span> Light</span>
  <span><span class="dot" style="background:#7986cb"></span> Deep</span>
  <span><span class="dot" style="background:#ba68c8"></span> REM</span>
</div>
""")

    # Per-night summary table
    html_parts.append("""<h2>Per-Night Summary</h2>
<table>
<tr><th>Date</th><th>Temporal</th><th>IoU</th><th>Onset Err</th><th>Dur Err</th><th>Trans</th><th>Acc</th><th>Windows</th></tr>
""")
    for r in results:
        onset_str = f"{r['mean_onset_err']:.0f}m" if r['mean_onset_err'] < float('inf') else "—"
        html_parts.append(
            f"<tr><td>{r['date']}</td>"
            f"<td class='{'good' if r['temporal_score']>0.6 else 'mid' if r['temporal_score']>0.4 else 'bad'}'>"
            f"{r['temporal_score']:.1%}</td>"
            f"<td>{r['mean_iou']:.1%}</td>"
            f"<td>{onset_str}</td>"
            f"<td>{r['mean_dur_err']:.0f}m</td>"
            f"<td>{r['transition_score']:.1%}</td>"
            f"<td style='color:#888'>{r['accuracy']:.1%}</td>"
            f"<td>{r['n_windows']}</td></tr>\n"
        )
    html_parts.append("</table>")

    # Per-night dual hypnograms
    for r in results:
        gt = r["gt_labels"]
        pred = r["pred_labels"]
        ts = r["timestamps"]

        if not ts:
            continue

        t_min = min(ts)
        t_max = max(ts) + WINDOW_SEC
        span = max(t_max - t_min, 1)

        # Build SVG hypnogram
        svg_width = 900
        svg_h = 145
        margin_left = 55
        plot_width = svg_width - margin_left - 10

        def make_hypnogram_svg(labels, timestamps, label_text, opacity=1.0):
            points = []
            for i, (lbl, t) in enumerate(zip(labels, timestamps)):
                x = margin_left + (t - t_min) / span * plot_width
                y_val = phase_y[int(lbl)]
                if i == 0:
                    points.append(f"M {x:.1f} {y_val}")
                else:
                    # Step function: horizontal then vertical
                    points.append(f"H {x:.1f} V {y_val}")
            # Extend last point
            x_end = margin_left + (timestamps[-1] + WINDOW_SEC - t_min) / span * plot_width
            points.append(f"H {x_end:.1f}")
            path_d = " ".join(points)

            # Background colored segments
            seg_rects = []
            for i, (lbl, t) in enumerate(zip(labels, timestamps)):
                x = margin_left + (t - t_min) / span * plot_width
                w = WINDOW_SEC / span * plot_width
                y_top = 10
                h = svg_h - 20
                color = phase_colors[int(lbl)]
                seg_rects.append(
                    f'<rect x="{x:.1f}" y="{y_top}" width="{max(w, 1):.1f}" height="{h}" '
                    f'fill="{color}" opacity="0.15"/>'
                )

            # Y-axis labels
            y_labels = ""
            for phase_id, y_pos in phase_y.items():
                y_labels += f'<text x="{margin_left-5}" y="{y_pos+4}" text-anchor="end" font-size="10" fill="#666">{phase_names[phase_id]}</text>'

            # Time axis
            n_ticks = 8
            time_labels = ""
            for i in range(n_ticks + 1):
                t = t_min + i * span / n_ticks
                x = margin_left + i * plot_width / n_ticks
                time_labels += f'<text x="{x:.1f}" y="{svg_h-2}" text-anchor="middle" font-size="9" fill="#555">{ts_to_hhmm(int(t))}</text>'
                time_labels += f'<line x1="{x:.1f}" y1="10" x2="{x:.1f}" y2="{svg_h-12}" stroke="#222" stroke-width="0.5"/>'

            # Grid lines
            grid = ""
            for phase_id, y_pos in phase_y.items():
                grid += f'<line x1="{margin_left}" y1="{y_pos}" x2="{svg_width-10}" y2="{y_pos}" stroke="#222" stroke-width="0.5" stroke-dasharray="3,3"/>'

            return f"""<div class="hypno-label">{label_text}</div>
<svg class="hypnogram" viewBox="0 0 {svg_width} {svg_h}">
  {grid}
  {"".join(seg_rects)}
  <path d="{path_d}" fill="none" stroke="#e0e0e0" stroke-width="2" opacity="{opacity}"/>
  {y_labels}
  {time_labels}
</svg>"""

        # IoU bars
        iou_html = ""
        for phase_id in [2, 3, 1, 0]:  # deep, rem, light, awake
            val = r["iou"].get(phase_id, 0) if isinstance(r["iou"], dict) else r["iou"][phase_id]
            if phase_id not in set(gt):
                continue
            color = phase_colors[phase_id]
            css_class = "good" if val > 0.5 else "mid" if val > 0.3 else "bad"
            iou_html += f"""<div class="iou-bar">
  <span class="name">{phase_names[phase_id]}</span>
  <div style="flex:1; background:#1a1a2e; border-radius:3px; height:14px;">
    <div class="bar" style="width:{val*100:.0f}%; background:{color};"></div>
  </div>
  <span class="val {css_class}">{val:.0%}</span>
</div>"""

        onset_str = f"{r['mean_onset_err']:.0f}m" if r['mean_onset_err'] < float('inf') else "—"
        temporal_class = "good" if r["temporal_score"] > 0.6 else "mid" if r["temporal_score"] > 0.4 else "bad"

        html_parts.append(f"""
<div class="night">
  <div class="night-header">
    <span class="night-title">{r['date']}</span>
    <div class="night-metrics">
      <span class="{temporal_class}">Temporal: {r['temporal_score']:.0%}</span>
      <span>IoU: {r['mean_iou']:.0%}</span>
      <span>Onset: {onset_str}</span>
      <span>Dur: {r['mean_dur_err']:.0f}m</span>
      <span style="color:#888">Acc: {r['accuracy']:.0%}</span>
    </div>
  </div>

  {make_hypnogram_svg(gt, ts, "Whoop (Ground Truth)")}
  {make_hypnogram_svg(pred, ts, "Our Algorithm")}

  <div style="display:flex; gap:30px; margin-top:10px;">
    <div style="flex:1;">
      <div style="font-size:12px; color:#888; margin-bottom:5px; font-weight:bold;">Phase IoU (temporal overlap)</div>
      {iou_html}
    </div>
  </div>
</div>
""")

    html_parts.append("</body></html>")

    output_path = Path(output_path)
    output_path.write_text("\n".join(html_parts))
    print(f"\nDashboard: {output_path}")
    return output_path


# ─── Main ─────────────────────────────────────────────────────────────────────

def grid_search_temporal(X, y, night_ids, night_dates, timestamps):
    """Grid search over Viterbi + post-processing params.

    Key optimization: train model ONCE per fold, cache predictions,
    then sweep Viterbi/smoothing/merge params on cached predictions.
    """
    from itertools import product

    self_trans_boosts = [1.0, 1.2, 1.3, 1.5, 1.8, 2.0, 2.5]
    self_trans_caps = [0.90, 0.92, 0.94, 0.96]
    smoothing_configs = [
        (0.0, 0),     # no smoothing
        (0.1, 2),     # very light
        (0.2, 2),     # light
        (0.3, 3),     # medium
    ]
    merge_configs = [0, 2, 3]  # min_windows (0 = no merging)

    # Step 1: Pre-compute model predictions per fold (slow part, done once)
    print("Pre-computing model predictions per fold...")
    unique_nights = np.unique(night_ids)
    kf = KFold(n_splits=min(4, len(unique_nights)), shuffle=True, random_state=42)

    cached_folds = []
    for fold_idx, (train_night_idx, test_night_idx) in enumerate(kf.split(unique_nights)):
        train_nights = set(unique_nights[train_night_idx])
        test_nights = set(unique_nights[test_night_idx])
        train_mask = np.array([nid in train_nights for nid in night_ids])
        test_mask = np.array([nid in test_nights for nid in night_ids])

        X_train, y_train = X[train_mask], y[train_mask]
        nids_train = night_ids[train_mask]

        model = HistGradientBoostingClassifier(
            max_iter=200, max_depth=3, learning_rate=0.05,
            min_samples_leaf=15, l2_regularization=0.01,
            max_bins=128, class_weight="balanced", random_state=42,
        )
        sw = np.array([{0: 5.0, 1: 1.0, 2: 3.0, 3: 1.8}.get(l, 1.0) for l in y_train])
        model.fit(X_train, y_train, sample_weight=sw)

        # Cache per-night predictions
        fold_nights = []
        X_test = X[test_mask]
        y_test = y[test_mask]
        ts_test = timestamps[test_mask]
        nids_test = night_ids[test_mask]

        for test_nid in sorted(test_nights):
            night_mask = nids_test == test_nid
            if not np.any(night_mask):
                continue
            X_n = X_test[night_mask]
            y_n = y_test[night_mask]
            ts_n = ts_test[night_mask]
            proba = model.predict_proba(X_n)
            log_probs = np.log(proba + 1e-10)
            fold_nights.append({
                "log_probs": log_probs, "y": y_n, "ts": ts_n, "nid": test_nid
            })

        cached_folds.append({"nids_train": nids_train, "y_train": y_train, "nights": fold_nights})
        print(f"  Fold {fold_idx+1}: {len(fold_nights)} test nights cached")

    # Step 2: Sweep Viterbi/post-processing params (fast part)
    configs = list(product(self_trans_boosts, self_trans_caps, smoothing_configs, merge_configs))
    print(f"Sweeping {len(configs)} post-processing configs...")

    best_score = -1
    best_config = None
    results_log = []

    for idx, (boost, cap, (smooth_alpha, smooth_lb), merge_min) in enumerate(configs):
        night_results = []

        for fold in cached_folds:
            log_trans = learn_transition_matrix(fold["y_train"], fold["nids_train"], boost=boost, sleep_cap=cap)
            log_init = learn_initial_probs(fold["y_train"], fold["nids_train"])

            for night in fold["nights"]:
                lp = night["log_probs"].copy()

                if smooth_alpha > 0:
                    lp = smooth_emissions(lp, alpha=smooth_alpha, lookback=smooth_lb)

                pred = viterbi_decode(lp, log_trans, log_init)

                if merge_min > 0:
                    pred = merge_short_segments(pred, min_windows=merge_min)

                metrics = compute_temporal_metrics(night["y"], pred, night["ts"])
                night_results.append(metrics)

        mean_temporal = np.mean([r["temporal_score"] for r in night_results])
        mean_iou = np.mean([r["mean_iou"] for r in night_results])
        mean_dur = np.mean([r["mean_dur_err"] for r in night_results])
        mean_onset = np.mean([r["mean_onset_err"] for r in night_results if r["mean_onset_err"] < float("inf")])

        results_log.append({
            "boost": boost, "cap": cap, "smooth": smooth_alpha,
            "merge": merge_min, "temporal": mean_temporal,
            "iou": mean_iou, "dur_err": mean_dur, "onset_err": mean_onset,
        })

        if mean_temporal > best_score:
            best_score = mean_temporal
            best_config = (boost, cap, smooth_alpha, smooth_lb, merge_min)
            print(f"  [{idx+1}/{len(configs)}] NEW BEST: temporal={mean_temporal:.1%} "
                  f"(IoU={mean_iou:.1%} dur={mean_dur:.0f}m onset={mean_onset:.0f}m) "
                  f"boost={boost} cap={cap} smooth={smooth_alpha} merge={merge_min}")

    print(f"\nBest config: boost={best_config[0]} cap={best_config[1]} "
          f"smooth_alpha={best_config[2]} smooth_lb={best_config[3]} "
          f"merge_min={best_config[4]} → temporal={best_score:.1%}")

    return best_config, results_log


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Temporal sleep phase classifier")
    parser.add_argument("--quick", action="store_true", help="4-fold CV instead of LONO")
    parser.add_argument("--night", type=str, help="Single night analysis (date string)")
    parser.add_argument("--grid", action="store_true", help="Grid search over Viterbi params")
    args = parser.parse_args()

    print("Loading sensor data...")
    df = load_from_db()
    if df.empty:
        print("No sensor data found!")
        return

    print(f"Building training data ({len(df)} records)...")
    X, y, night_ids, night_dates, timestamps = build_training_data(df)
    if len(X) == 0:
        print("No training data (need sensor + deep-dive overlap)!")
        return

    n_nights = len(night_dates)
    print(f"Training data: {len(X)} windows, {n_nights} nights")
    print(f"  Nights: {', '.join(night_dates[:5])}{'...' if n_nights > 5 else ''}")
    print(f"  Class distribution: {dict(Counter(y))}")
    print(f"    awake={sum(y==0)} light={sum(y==1)} deep={sum(y==2)} rem={sum(y==3)}")

    if args.grid:
        best_config, log = grid_search_temporal(X, y, night_ids, night_dates, timestamps)
        print("\nTop 10 configs:")
        log.sort(key=lambda x: -x["temporal"])
        for entry in log[:10]:
            print(f"  temporal={entry['temporal']:.1%} IoU={entry['iou']:.1%} dur={entry['dur_err']:.0f}m | "
                  f"boost={entry['boost']} cap={entry['cap']} smooth={entry['smooth']} merge={entry['merge']}")
        return

    if args.night:
        # Single night analysis
        if args.night not in night_dates:
            print(f"Night {args.night} not found. Available: {night_dates}")
            return
        nid = night_dates.index(args.night)
        train_mask = night_ids != nid
        test_mask = night_ids == nid
        results = run_single_night(X, y, night_ids, timestamps, train_mask, test_mask, nid, night_dates)
        output_path = Path(__file__).parent.parent / f"temporal_{args.night}.html"
        generate_dashboard([results], output_path)
    else:
        # Full LONO or quick CV
        mode = "4-fold CV" if args.quick else "LONO-CV"
        print(f"\nRunning {mode}...")
        results, all_gt, all_pred = run_lono_cv(X, y, night_ids, night_dates, timestamps, quick=args.quick)

        # Print summary
        print(f"\n{'='*70}")
        print(f"TEMPORAL METRICS ({mode}, {len(results)} nights)")
        print(f"{'='*70}")

        mean_iou = np.mean([r["mean_iou"] for r in results])
        mean_onset = np.mean([r["mean_onset_err"] for r in results if r["mean_onset_err"] < float("inf")])
        mean_dur = np.mean([r["mean_dur_err"] for r in results])
        mean_trans = np.mean([r["transition_score"] for r in results])
        mean_temporal = np.mean([r["temporal_score"] for r in results])
        mean_acc = np.mean([r["accuracy"] for r in results])

        print(f"  Temporal Score:     {mean_temporal:.1%}")
        print(f"  Mean IoU:           {mean_iou:.1%}")
        print(f"  Mean Onset Error:   {mean_onset:.1f} min")
        print(f"  Mean Duration Error:{mean_dur:.1f} min")
        print(f"  Transition Match:   {mean_trans:.1%}")
        print(f"  Accuracy (secondary):{mean_acc:.1%}")

        # Per-phase IoU
        print(f"\nPer-phase IoU:")
        for phase in range(4):
            vals = [r["iou"][phase] for r in results if phase in set(r["gt_labels"])]
            if vals:
                print(f"  {INT_TO_PHASE[phase]:8s}: {np.mean(vals):.1%} (n={len(vals)})")

        # Per-night breakdown
        print(f"\nPer-night temporal score:")
        for r in sorted(results, key=lambda x: x["temporal_score"]):
            onset = f"{r['mean_onset_err']:.0f}m" if r['mean_onset_err'] < float('inf') else "—"
            print(f"  {r['date']}: temporal={r['temporal_score']:.0%}  "
                  f"IoU={r['mean_iou']:.0%}  onset={onset}  "
                  f"dur={r['mean_dur_err']:.0f}m  acc={r['accuracy']:.0%}")

        # Generate dashboard
        output_path = Path(__file__).parent.parent / "temporal_dashboard.html"
        generate_dashboard(results, output_path)

        print(f"\nServe: cd algorithms && python3 -m http.server 8080")


def run_single_night(X, y, night_ids, timestamps, train_mask, test_mask, nid, night_dates):
    """Train and evaluate on a single held-out night."""
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    ts_test = timestamps[test_mask]
    nids_train = night_ids[train_mask]

    model = HistGradientBoostingClassifier(
        max_iter=200, max_depth=3, learning_rate=0.05,
        min_samples_leaf=15, l2_regularization=0.01,
        max_bins=128, class_weight="balanced", random_state=42,
    )
    weight_map = {0: 3.0, 1: 1.5, 2: 1.5, 3: 1.2}
    sw = np.array([weight_map.get(l, 1.0) for l in y_train])
    model.fit(X_train, y_train, sample_weight=sw)

    log_trans = learn_transition_matrix(y_train, nids_train, boost=1.1, awake_cap=0.70, sleep_cap=0.95)
    log_init = learn_initial_probs(y_train, nids_train)

    from collections import Counter as _C
    tc = _C(y_train)
    tt = len(y_train)
    target_fractions = {p: tc.get(p, 0) / tt for p in range(4)}

    proba = model.predict_proba(X_test)
    log_probs = apply_duration_prior(proba, target_fractions, strength=0.5)
    pred = viterbi_decode(log_probs, log_trans, log_init)

    metrics = compute_temporal_metrics(y_test, pred, ts_test)

    return {
        "night_id": int(nid),
        "date": night_dates[nid],
        "n_windows": len(y_test),
        **metrics,
        "gt_labels": y_test.tolist(),
        "pred_labels": pred.tolist(),
        "timestamps": ts_test.tolist(),
    }


if __name__ == "__main__":
    main()
