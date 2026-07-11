#!/usr/bin/env python3
"""Leave-One-Night-Out cross-validation for sleep phase classification.

Evaluates per-2-minute-block accuracy matching Whoop's ground truth timeline.
Includes Viterbi post-processing with biologically-informed transition probs.

Usage:
    python eval_lono.py                    # Full LONO CV
    python eval_lono.py --quick            # 4-fold CV (faster)
    python eval_lono.py --no-viterbi       # Without Viterbi post-processing
    python eval_lono.py --model-params 200 3 0.05  # Custom max_iter max_depth lr
"""

import sys
import time
import numpy as np
from pathlib import Path
from collections import Counter
from datetime import date as date_cls

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data.db_loader import load_from_db as load_sensor_db
from algo5_ml.features import (
    build_training_data,
    FEATURE_NAMES,
    PHASE_TO_INT,
    INT_TO_PHASE,
    WINDOW_SEC,
)
from algo5_ml.engine import _smooth_isolated, apply_post_processing
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix


# ── Viterbi post-processing ──────────────────────────────────────────


def viterbi_decode(log_probs, log_trans, log_init):
    """Viterbi algorithm for most likely state sequence.

    Args:
        log_probs: (T, K) log emission probabilities per timestep
        log_trans: (K, K) log transition matrix [from][to]
        log_init: (K,) log initial state probabilities

    Returns:
        path: (T,) optimal state sequence
    """
    T, K = log_probs.shape
    V = np.full((T, K), -np.inf)
    backptr = np.zeros((T, K), dtype=int)

    V[0] = log_init + log_probs[0]

    for t in range(1, T):
        for j in range(K):
            scores = V[t - 1] + log_trans[:, j]
            best_i = np.argmax(scores)
            V[t, j] = scores[best_i] + log_probs[t, j]
            backptr[t, j] = best_i

    # Backtrace
    path = np.zeros(T, dtype=int)
    path[-1] = np.argmax(V[-1])
    for t in range(T - 2, -1, -1):
        path[t] = backptr[t + 1, path[t + 1]]

    return path


def learn_transition_matrix(y, night_ids):
    """Learn transition probabilities from ground truth labels.

    Counts transitions within each night (not across night boundaries).
    Uses Laplace smoothing to avoid zero probabilities.
    """
    K = 4  # number of states
    counts = np.ones((K, K)) * 0.1  # Laplace smoothing

    unique_nights = sorted(set(night_ids))
    for night in unique_nights:
        mask = night_ids == night
        night_labels = y[mask]
        for i in range(len(night_labels) - 1):
            counts[night_labels[i], night_labels[i + 1]] += 1

    # Normalize rows
    trans = counts / counts.sum(axis=1, keepdims=True)

    # Boost self-transitions to enforce longer segments
    for ii in range(K):
        boost = 1.5
        trans[ii, ii] = min(0.95, trans[ii, ii] * boost)
        off_diag_sum = trans[ii].sum() - trans[ii, ii]
        if off_diag_sum > 0:
            scale = (1.0 - trans[ii, ii]) / off_diag_sum
            for jj in range(K):
                if jj != ii:
                    trans[ii, jj] *= scale

    log_trans = np.log(np.clip(trans, 1e-10, 1.0))

    # Forbidden transitions: set to very low probability
    n_states = K
    forbidden = [(2, 3), (3, 2), (2, 0), (0, 2), (3, 0)]  # deep<->rem, deep<->awake, rem->awake
    for i, j in forbidden:
        if i < n_states and j < n_states:
            log_trans[i, j] = -20.0  # effectively impossible

    # Convert back to probability space for callers that expect a prob matrix
    trans = np.exp(log_trans)
    trans = trans / trans.sum(axis=1, keepdims=True)
    return trans


def learn_time_varying_transitions(y, night_ids):
    """Learn 3 separate transition matrices: early/mid/late night.

    Returns (trans_early, trans_mid, trans_late) - each is a K×K probability matrix.
    """
    K = 4
    counts_early = np.ones((K, K)) * 0.1
    counts_mid = np.ones((K, K)) * 0.1
    counts_late = np.ones((K, K)) * 0.1

    unique_nights = sorted(set(night_ids))
    for night in unique_nights:
        mask = night_ids == night
        night_labels = y[mask]
        n = len(night_labels)
        if n < 6:
            continue
        third = n // 3
        for i in range(len(night_labels) - 1):
            from_state = night_labels[i]
            to_state = night_labels[i + 1]
            if i < third:
                counts_early[from_state, to_state] += 1
            elif i < 2 * third:
                counts_mid[from_state, to_state] += 1
            else:
                counts_late[from_state, to_state] += 1

    forbidden = [(2, 3), (3, 2), (2, 0), (0, 2), (3, 0)]

    result = []
    for counts in [counts_early, counts_mid, counts_late]:
        trans = counts / counts.sum(axis=1, keepdims=True)
        # Boost self-transitions to enforce longer segments
        for ii in range(K):
            boost = 1.5
            trans[ii, ii] = min(0.95, trans[ii, ii] * boost)
            off_diag_sum = trans[ii].sum() - trans[ii, ii]
            if off_diag_sum > 0:
                scale = (1.0 - trans[ii, ii]) / off_diag_sum
                for jj in range(K):
                    if jj != ii:
                        trans[ii, jj] *= scale
        log_t = np.log(np.clip(trans, 1e-10, 1.0))
        for i, j in forbidden:
            log_t[i, j] = -20.0
        trans = np.exp(log_t)
        trans = trans / trans.sum(axis=1, keepdims=True)
        result.append(trans)

    return result[0], result[1], result[2]


def viterbi_decode_tv(log_probs, trans_early, trans_mid, trans_late, log_init):
    """Viterbi with time-varying transition matrices (early/mid/late thirds of night)."""
    T, K = log_probs.shape
    V = np.full((T, K), -np.inf)
    backptr = np.zeros((T, K), dtype=int)

    V[0] = log_init + log_probs[0]
    third = T // 3

    for t in range(1, T):
        if t < third:
            log_trans_t = np.log(np.clip(trans_early, 1e-10, 1.0))
        elif t < 2 * third:
            log_trans_t = np.log(np.clip(trans_mid, 1e-10, 1.0))
        else:
            log_trans_t = np.log(np.clip(trans_late, 1e-10, 1.0))

        for j in range(K):
            scores = V[t - 1] + log_trans_t[:, j]
            best_i = np.argmax(scores)
            V[t, j] = scores[best_i] + log_probs[t, j]
            backptr[t, j] = best_i

    path = np.zeros(T, dtype=int)
    path[-1] = np.argmax(V[-1])
    for t in range(T - 2, -1, -1):
        path[t] = backptr[t + 1, path[t + 1]]

    return path


def learn_initial_probs(y, night_ids):
    """Learn initial state probabilities from ground truth."""
    K = 4
    counts = np.ones(K) * 0.1
    unique_nights = sorted(set(night_ids))
    for night in unique_nights:
        mask = night_ids == night
        night_labels = y[mask]
        if len(night_labels) > 0:
            counts[night_labels[0]] += 1
    return counts / counts.sum()


def get_transition_matrix():
    """Default biologically-informed transition probabilities (fallback)."""
    trans = np.array(
        [
            [0.80, 0.15, 0.02, 0.03],
            [0.05, 0.82, 0.08, 0.05],
            [0.01, 0.09, 0.89, 0.01],
            [0.04, 0.06, 0.01, 0.89],
        ]
    )
    return trans


def get_initial_probs():
    """Default initial state probabilities."""
    return np.array([0.30, 0.55, 0.10, 0.05])


def context_blend_proba(proba, alpha=0.2, lookback=3):
    """Smooth probabilities by blending each window with recent predictions.

    This creates autoregressive context: if the last few windows were predicted
    as "deep", the current window gets a prior toward "deep" too. This reduces
    noisy single-window flips before Viterbi even runs.

    Args:
        proba: (T, K) probability matrix (modified in-place)
        alpha: blending weight for context (0 = no blending, 1 = only context)
        lookback: number of previous windows to average
    Returns:
        proba: the blended probability matrix
    """
    proba = proba.copy()
    n_classes = proba.shape[1]
    for i in range(1, len(proba)):
        prev_avg = np.zeros(n_classes)
        count = 0
        for offset in range(1, lookback + 1):
            if i >= offset:
                prev_avg += proba[i - offset]
                count += 1
        if count > 0:
            prev_avg /= count
            proba[i] = (1 - alpha) * proba[i] + alpha * prev_avg
    # Re-normalize rows
    row_sums = proba.sum(axis=1, keepdims=True)
    proba = proba / np.maximum(row_sums, 1e-10)
    return proba


def apply_viterbi(proba, night_ids_test=None):
    """Apply Viterbi decoding to probability matrix.

    If night_ids_test is provided, applies Viterbi per-night separately.
    Otherwise applies to the entire sequence.
    """
    trans = get_transition_matrix()
    init_probs = get_initial_probs()

    log_trans = np.log(np.clip(trans, 1e-10, 1.0))
    log_init = np.log(np.clip(init_probs, 1e-10, 1.0))

    if night_ids_test is None:
        # Single sequence
        log_probs = np.log(np.clip(proba, 1e-10, 1.0))
        return viterbi_decode(log_probs, log_trans, log_init)

    # Per-night decoding
    result = np.zeros(len(proba), dtype=int)
    unique_nights = sorted(set(night_ids_test))
    for night in unique_nights:
        mask = night_ids_test == night
        indices = np.where(mask)[0]
        night_proba = proba[indices]
        log_probs = np.log(np.clip(night_proba, 1e-10, 1.0))
        path = viterbi_decode(log_probs, log_trans, log_init)
        result[indices] = path

    return result


# ── CV functions ─────────────────────────────────────────────────────


def run_lono_cv(
    X,
    y,
    night_ids,
    night_dates,
    max_iter=200,
    max_depth=3,
    learning_rate=0.05,
    min_samples_leaf=15,
    use_viterbi=True,
    verbose=True,
    window_timestamps=None,
):
    """Run Leave-One-Night-Out cross-validation."""
    unique_nights = sorted(set(night_ids))
    n_nights = len(unique_nights)

    all_preds = []
    all_preds_no_viterbi = []
    all_true = []
    night_accs = {}
    night_accs_no_viterbi = {}

    t0 = time.time()

    for fold_i, test_night in enumerate(unique_nights):
        train_mask = night_ids != test_night
        test_mask = night_ids == test_night

        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]
        train_night_ids = night_ids[train_mask]

        model = HistGradientBoostingClassifier(
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=0.1,
            max_bins=128,
            max_features=0.8,
            random_state=42,
        )
        weight_map = {0: 5.0, 1: 1.0, 2: 3.0, 3: 1.8}
        sample_weights = np.array([weight_map[lbl] for lbl in y_train])
        model.fit(X_train, y_train, sample_weight=sample_weights)

        # Raw predictions
        raw_preds = model.predict(X_test)
        raw_preds = np.array(_smooth_isolated(list(raw_preds)))

        acc_raw = float(np.mean(raw_preds == y_test) * 100)
        night_accs_no_viterbi[night_dates[test_night]] = acc_raw
        all_preds_no_viterbi.extend(raw_preds)

        if use_viterbi:
            # Learn transition matrix from training data
            trans = learn_transition_matrix(y_train, train_night_ids)
            init_probs = learn_initial_probs(y_train, train_night_ids)
            log_init = np.log(np.clip(init_probs, 1e-10, 1.0))

            # Learn time-varying transitions (early/mid/late night)
            trans_early, trans_mid, trans_late = learn_time_varying_transitions(
                y_train, train_night_ids
            )

            proba = model.predict_proba(X_test)
            # Context blending: smooth probabilities with recent predictions
            proba = context_blend_proba(proba, alpha=0.2, lookback=3)
            # Boost awake (class 0) emission probability to improve recall
            # Class indices: 0=awake, 1=light, 2=deep, 3=rem
            proba_boosted = proba.copy()
            proba_boosted[:, 0] *= 1.9  # boost awake — tuned 2026-05-20 (was 1.5)
            proba_boosted[:, 2] *= 0.9  # damp deep — tuned 2026-05-20 (was 1.2, deep was over-predicted)
            # Renormalize rows to sum to 1
            row_sums = proba_boosted.sum(axis=1, keepdims=True)
            proba_boosted = proba_boosted / row_sums
            log_probs = np.log(np.clip(proba_boosted, 1e-10, 1.0))
            preds = viterbi_decode_tv(log_probs, trans_early, trans_mid, trans_late, log_init)
        else:
            preds = raw_preds

        # Apply post-processing rules (physiological constraints)
        if window_timestamps is not None:
            test_ts = window_timestamps[test_mask]
            preds = np.array(apply_post_processing(list(preds), list(test_ts)))

        acc = float(np.mean(preds == y_test) * 100)
        night_accs[night_dates[test_night]] = acc

        all_preds.extend(preds)
        all_true.extend(y_test)

        if verbose:
            elapsed = time.time() - t0
            vit_str = (
                f" (raw={acc_raw:.1f}%)"
                if use_viterbi and abs(acc - acc_raw) > 0.1
                else ""
            )
            print(
                f"  [{fold_i + 1}/{n_nights}] {night_dates[test_night]}: "
                f"{acc:.1f}%{vit_str} ({len(y_test)} windows) [{elapsed:.1f}s]"
            )

    all_preds = np.array(all_preds)
    all_preds_no_viterbi = np.array(all_preds_no_viterbi)
    all_true = np.array(all_true)
    overall_acc = float(np.mean(all_preds == all_true) * 100)
    overall_acc_raw = float(np.mean(all_preds_no_viterbi == all_true) * 100)

    return night_accs, overall_acc, all_true, all_preds, overall_acc_raw


def run_kfold_cv(
    X,
    y,
    night_ids,
    night_dates,
    k=4,
    max_iter=200,
    max_depth=3,
    learning_rate=0.05,
    min_samples_leaf=15,
    use_viterbi=True,
    verbose=True,
    window_timestamps=None,
):
    """Run k-fold CV (grouping nights into folds)."""
    unique_nights = sorted(set(night_ids))

    fold_assignment = {}
    for i, night in enumerate(unique_nights):
        fold_assignment[night] = i % k

    all_preds = []
    all_preds_no_viterbi = []
    all_true = []
    fold_accs = {}

    t0 = time.time()

    for fold in range(k):
        test_nights = [n for n, f in fold_assignment.items() if f == fold]
        train_nights = [n for n, f in fold_assignment.items() if f != fold]

        train_mask = np.isin(night_ids, train_nights)
        test_mask = np.isin(night_ids, test_nights)

        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]
        test_night_ids = night_ids[test_mask]
        train_night_ids = night_ids[train_mask]

        model = HistGradientBoostingClassifier(
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=0.1,
            max_bins=128,
            max_features=0.8,
            random_state=42,
        )
        weight_map = {0: 5.0, 1: 1.0, 2: 3.0, 3: 1.8}
        sample_weights = np.array([weight_map[lbl] for lbl in y_train])
        model.fit(X_train, y_train, sample_weight=sample_weights)

        raw_preds = model.predict(X_test)
        raw_preds = np.array(_smooth_isolated(list(raw_preds)))
        all_preds_no_viterbi.extend(raw_preds)

        if use_viterbi:
            # Learn transition matrix from training data
            trans = learn_transition_matrix(y_train, train_night_ids)
            init_probs = learn_initial_probs(y_train, train_night_ids)
            log_init = np.log(np.clip(init_probs, 1e-10, 1.0))

            # Learn time-varying transitions (early/mid/late night)
            trans_early, trans_mid, trans_late = learn_time_varying_transitions(
                y_train, train_night_ids
            )

            proba = model.predict_proba(X_test)
            # Context blending: smooth probabilities with recent predictions (per-night)
            unique_test_nights_cb = sorted(set(test_night_ids))
            for night in unique_test_nights_cb:
                mask_cb = test_night_ids == night
                indices_cb = np.where(mask_cb)[0]
                proba[indices_cb] = context_blend_proba(proba[indices_cb], alpha=0.2, lookback=3)
            # Apply Viterbi per-night with awake boost and time-varying transitions
            result = np.zeros(len(proba), dtype=int)
            unique_test_nights = sorted(set(test_night_ids))
            for night in unique_test_nights:
                mask = test_night_ids == night
                indices = np.where(mask)[0]
                night_proba = proba[indices]
                # Boost awake (class 0) emission probability to improve recall
                # Class indices: 0=awake, 1=light, 2=deep, 3=rem
                night_proba_boosted = night_proba.copy()
                night_proba_boosted[:, 0] *= 1.9  # tuned 2026-05-20
                night_proba_boosted[:, 2] *= 0.9  # tuned 2026-05-20
                # Renormalize rows to sum to 1
                row_sums = night_proba_boosted.sum(axis=1, keepdims=True)
                night_proba_boosted = night_proba_boosted / row_sums
                log_probs = np.log(np.clip(night_proba_boosted, 1e-10, 1.0))
                path = viterbi_decode_tv(
                    log_probs, trans_early, trans_mid, trans_late, log_init
                )
                result[indices] = path
            preds = result
        else:
            preds = raw_preds

        # Apply post-processing per-night (physiological constraints)
        if window_timestamps is not None:
            test_ts = window_timestamps[test_mask]
            pp_preds = np.array(preds, copy=True)
            unique_test_nights_pp = sorted(set(test_night_ids))
            for night in unique_test_nights_pp:
                mask_n = test_night_ids == night
                indices_n = np.where(mask_n)[0]
                night_preds = list(pp_preds[indices_n])
                night_ts = list(test_ts[indices_n])
                pp_night = apply_post_processing(night_preds, night_ts)
                pp_preds[indices_n] = pp_night
            preds = pp_preds

        acc = float(np.mean(preds == y_test) * 100)
        test_dates = [night_dates[n] for n in test_nights]
        fold_accs[f"fold{fold + 1} ({', '.join(test_dates)})"] = acc

        all_preds.extend(preds)
        all_true.extend(y_test)

        if verbose:
            acc_raw = float(np.mean(raw_preds == y_test) * 100)
            elapsed = time.time() - t0
            vit_str = f" (raw={acc_raw:.1f}%)" if use_viterbi else ""
            print(
                f"  [Fold {fold + 1}/{k}] {acc:.1f}%{vit_str} "
                f"({len(y_test)} windows, nights: {', '.join(test_dates)}) [{elapsed:.1f}s]"
            )

    all_preds = np.array(all_preds)
    all_preds_no_viterbi = np.array(all_preds_no_viterbi)
    all_true = np.array(all_true)
    overall_acc = float(np.mean(all_preds == all_true) * 100)
    overall_acc_raw = float(np.mean(all_preds_no_viterbi == all_true) * 100)

    return fold_accs, overall_acc, all_true, all_preds, overall_acc_raw


def run_twostage_cv(X, y, night_ids, night_dates, max_iter=200, max_depth=3,
                     learning_rate=0.05, min_samples_leaf=15, use_viterbi=True,
                     verbose=True, window_timestamps=None):
    """Two-stage CV: Stage 1 = Wake vs Sleep, Stage 2 = Light/Deep/REM."""
    unique_nights = sorted(set(night_ids))
    n_nights = len(unique_nights)
    all_preds = []
    all_true = []
    night_accs = {}
    t0 = time.time()

    for fold_i, test_night in enumerate(unique_nights):
        train_mask = night_ids != test_night
        test_mask = night_ids == test_night
        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]

        # Stage 1: Wake (0) vs Sleep (1)
        y_binary = (y_train > 0).astype(int)  # 0=awake, 1=any sleep
        model1 = HistGradientBoostingClassifier(
            max_iter=150, max_depth=3, learning_rate=0.05,
            min_samples_leaf=10, l2_regularization=0.1,
            max_bins=128, random_state=42)
        # Heavy awake weight for stage 1
        sw1 = np.where(y_binary == 0, 5.0, 1.0)
        model1.fit(X_train, y_binary, sample_weight=sw1)

        # Stage 2: Light(1) vs Deep(2) vs REM(3) — only train on sleep windows
        sleep_mask_train = y_train > 0
        X_sleep = X_train[sleep_mask_train]
        y_sleep = y_train[sleep_mask_train]
        model2 = HistGradientBoostingClassifier(
            max_iter=200, max_depth=3, learning_rate=0.05,
            min_samples_leaf=15, l2_regularization=0.1,
            max_bins=128, max_features=0.8, random_state=42)
        sw2 = np.array([{1: 1.0, 2: 2.5, 3: 2.0}[lbl] for lbl in y_sleep])
        model2.fit(X_sleep, y_sleep, sample_weight=sw2)

        # Predict on test
        wake_proba = model1.predict_proba(X_test)  # P(awake), P(sleep)
        sleep_proba = model2.predict_proba(X_test)  # P(light), P(deep), P(rem)

        # Combine: final 4-class probabilities
        # P(awake) = stage1_P(wake)
        # P(light) = stage1_P(sleep) * stage2_P(light)
        # P(deep) = stage1_P(sleep) * stage2_P(deep)
        # P(rem) = stage1_P(sleep) * stage2_P(rem)
        n_test = len(X_test)
        combined_proba = np.zeros((n_test, 4))

        # Map stage2 classes back to 0-indexed
        stage2_classes = model2.classes_  # should be [1, 2, 3]

        for i in range(n_test):
            p_wake = wake_proba[i, 0] if model1.classes_[0] == 0 else wake_proba[i, 1]
            p_sleep = 1.0 - p_wake
            combined_proba[i, 0] = p_wake  # awake
            for j, cls in enumerate(stage2_classes):
                combined_proba[i, cls] = p_sleep * sleep_proba[i, j]

        # Normalize
        row_sums = combined_proba.sum(axis=1, keepdims=True)
        combined_proba = combined_proba / np.maximum(row_sums, 1e-10)

        # Context blending: smooth combined probabilities with recent predictions
        combined_proba = context_blend_proba(combined_proba, alpha=0.2, lookback=3)

        # Apply Viterbi on combined probabilities
        if use_viterbi:
            train_night_ids = night_ids[train_mask]
            trans = learn_transition_matrix(y_train, train_night_ids)
            init_probs = learn_initial_probs(y_train, train_night_ids)
            trans_e, trans_m, trans_l = learn_time_varying_transitions(y_train, train_night_ids)
            log_init = np.log(np.clip(init_probs, 1e-10, 1.0))

            # Boost awake emission
            combined_proba[:, 0] *= 1.3
            combined_proba[:, 2] *= 1.2
            row_sums = combined_proba.sum(axis=1, keepdims=True)
            combined_proba = combined_proba / row_sums

            log_probs = np.log(np.clip(combined_proba, 1e-10, 1.0))
            preds = viterbi_decode_tv(log_probs, trans_e, trans_m, trans_l, log_init)
        else:
            preds = np.argmax(combined_proba, axis=1)

        # Post-processing
        if window_timestamps is not None:
            test_ts = window_timestamps[test_mask]
            preds = np.array(apply_post_processing(list(preds), list(test_ts)))

        acc = float(np.mean(preds == y_test) * 100)
        night_accs[night_dates[test_night]] = acc
        all_preds.extend(preds)
        all_true.extend(y_test)

        if verbose:
            elapsed = time.time() - t0
            print(f"  [{fold_i+1}/{n_nights}] {night_dates[test_night]}: {acc:.1f}% ({len(y_test)} windows) [{elapsed:.1f}s]")

    all_preds = np.array(all_preds)
    all_true = np.array(all_true)
    overall_acc = float(np.mean(all_preds == all_true) * 100)
    return night_accs, overall_acc, all_true, all_preds, None


def run_twostage_kfold_cv(X, y, night_ids, night_dates, k=4, max_iter=200, max_depth=3,
                           learning_rate=0.05, min_samples_leaf=15, use_viterbi=True,
                           verbose=True, window_timestamps=None):
    """Two-stage k-fold CV: Stage 1 = Wake vs Sleep, Stage 2 = Light/Deep/REM."""
    unique_nights = sorted(set(night_ids))
    fold_assignment = {}
    for i, night in enumerate(unique_nights):
        fold_assignment[night] = i % k

    all_preds = []
    all_preds_no_viterbi = []
    all_true = []
    fold_accs = {}
    t0 = time.time()

    for fold in range(k):
        test_nights = [n for n, f in fold_assignment.items() if f == fold]
        train_nights = [n for n, f in fold_assignment.items() if f != fold]

        train_mask = np.isin(night_ids, train_nights)
        test_mask = np.isin(night_ids, test_nights)

        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]
        test_night_ids = night_ids[test_mask]
        train_night_ids = night_ids[train_mask]

        # Stage 1: Wake (0) vs Sleep (1)
        y_binary = (y_train > 0).astype(int)
        model1 = HistGradientBoostingClassifier(
            max_iter=150, max_depth=3, learning_rate=0.05,
            min_samples_leaf=10, l2_regularization=0.1,
            max_bins=128, random_state=42)
        sw1 = np.where(y_binary == 0, 5.0, 1.0)
        model1.fit(X_train, y_binary, sample_weight=sw1)

        # Stage 2: Light(1) vs Deep(2) vs REM(3) — only train on sleep windows
        sleep_mask_train = y_train > 0
        X_sleep = X_train[sleep_mask_train]
        y_sleep = y_train[sleep_mask_train]
        model2 = HistGradientBoostingClassifier(
            max_iter=200, max_depth=3, learning_rate=0.05,
            min_samples_leaf=15, l2_regularization=0.1,
            max_bins=128, max_features=0.8, random_state=42)
        sw2 = np.array([{1: 1.0, 2: 2.5, 3: 2.0}[lbl] for lbl in y_sleep])
        model2.fit(X_sleep, y_sleep, sample_weight=sw2)

        # Predict on test
        wake_proba = model1.predict_proba(X_test)
        sleep_proba = model2.predict_proba(X_test)

        # Combine: final 4-class probabilities
        n_test = len(X_test)
        combined_proba = np.zeros((n_test, 4))
        stage2_classes = model2.classes_

        for i in range(n_test):
            p_wake = wake_proba[i, 0] if model1.classes_[0] == 0 else wake_proba[i, 1]
            p_sleep = 1.0 - p_wake
            combined_proba[i, 0] = p_wake
            for j, cls in enumerate(stage2_classes):
                combined_proba[i, cls] = p_sleep * sleep_proba[i, j]

        row_sums = combined_proba.sum(axis=1, keepdims=True)
        combined_proba = combined_proba / np.maximum(row_sums, 1e-10)

        # Context blending: smooth combined probabilities per-night
        unique_test_nights_cb = sorted(set(test_night_ids))
        for night in unique_test_nights_cb:
            mask_cb = test_night_ids == night
            indices_cb = np.where(mask_cb)[0]
            combined_proba[indices_cb] = context_blend_proba(combined_proba[indices_cb], alpha=0.2, lookback=3)

        # Raw predictions (no Viterbi)
        raw_preds = np.argmax(combined_proba, axis=1)
        raw_preds = np.array(_smooth_isolated(list(raw_preds)))
        all_preds_no_viterbi.extend(raw_preds)

        if use_viterbi:
            trans = learn_transition_matrix(y_train, train_night_ids)
            init_probs = learn_initial_probs(y_train, train_night_ids)
            trans_e, trans_m, trans_l = learn_time_varying_transitions(y_train, train_night_ids)
            log_init = np.log(np.clip(init_probs, 1e-10, 1.0))

            # Apply Viterbi per-night
            result = np.zeros(len(combined_proba), dtype=int)
            unique_test_nights = sorted(set(test_night_ids))
            for night in unique_test_nights:
                mask = test_night_ids == night
                indices = np.where(mask)[0]
                night_proba = combined_proba[indices].copy()
                # Boost awake emission
                night_proba[:, 0] *= 1.3
                night_proba[:, 2] *= 1.2
                row_sums_n = night_proba.sum(axis=1, keepdims=True)
                night_proba = night_proba / row_sums_n
                log_probs = np.log(np.clip(night_proba, 1e-10, 1.0))
                path = viterbi_decode_tv(log_probs, trans_e, trans_m, trans_l, log_init)
                result[indices] = path
            preds = result
        else:
            preds = raw_preds

        # Apply post-processing per-night
        if window_timestamps is not None:
            test_ts = window_timestamps[test_mask]
            pp_preds = np.array(preds, copy=True)
            unique_test_nights_pp = sorted(set(test_night_ids))
            for night in unique_test_nights_pp:
                mask_n = test_night_ids == night
                indices_n = np.where(mask_n)[0]
                night_preds = list(pp_preds[indices_n])
                night_ts = list(test_ts[indices_n])
                pp_night = apply_post_processing(night_preds, night_ts)
                pp_preds[indices_n] = pp_night
            preds = pp_preds

        acc = float(np.mean(preds == y_test) * 100)
        test_dates = [night_dates[n] for n in test_nights]
        fold_accs[f"fold{fold + 1} ({', '.join(test_dates)})"] = acc

        all_preds.extend(preds)
        all_true.extend(y_test)

        if verbose:
            acc_raw = float(np.mean(raw_preds == y_test) * 100)
            elapsed = time.time() - t0
            vit_str = f" (raw={acc_raw:.1f}%)" if use_viterbi else ""
            print(
                f"  [Fold {fold + 1}/{k}] {acc:.1f}%{vit_str} "
                f"({len(y_test)} windows, nights: {', '.join(test_dates)}) [{elapsed:.1f}s]"
            )

    all_preds = np.array(all_preds)
    all_preds_no_viterbi = np.array(all_preds_no_viterbi)
    all_true = np.array(all_true)
    overall_acc = float(np.mean(all_preds == all_true) * 100)
    overall_acc_raw = float(np.mean(all_preds_no_viterbi == all_true) * 100)
    return fold_accs, overall_acc, all_true, all_preds, overall_acc_raw


def print_results(overall_acc, all_true, all_preds, night_accs=None, raw_acc=None):
    """Print detailed results."""
    phase_names = ["awake", "light", "deep", "rem"]

    print(f"\n{'=' * 60}")
    if raw_acc is not None and abs(raw_acc - overall_acc) > 0.1:
        print(
            f"OVERALL ACCURACY: {overall_acc:.1f}%  (raw ML: {raw_acc:.1f}%, Viterbi: +{overall_acc - raw_acc:.1f}%)"
        )
    else:
        print(f"OVERALL ACCURACY: {overall_acc:.1f}%")
    print(f"{'=' * 60}")

    if night_accs:
        print(f"\nPer-night accuracy:")
        for date, acc in sorted(night_accs.items()):
            print(f"  {date}: {acc:.1f}%")
        accs = list(night_accs.values())
        print(
            f"\n  Mean: {np.mean(accs):.1f}%  Std: {np.std(accs):.1f}%  "
            f"Min: {np.min(accs):.1f}%  Max: {np.max(accs):.1f}%"
        )

    cm = confusion_matrix(all_true, all_preds, labels=[0, 1, 2, 3])
    print(f"\nConfusion Matrix (rows=true, cols=pred):")
    print(
        f"{'':>8} {'awake':>8} {'light':>8} {'deep':>8} {'rem':>8}  | {'total':>6} {'recall':>7}"
    )
    for i, name in enumerate(phase_names):
        row = cm[i]
        total = row.sum()
        recall = row[i] / total * 100 if total > 0 else 0
        print(
            f"{name:>8} {row[0]:>8d} {row[1]:>8d} {row[2]:>8d} {row[3]:>8d}  | {total:>6d} {recall:>6.1f}%"
        )

    print(f"\n{'':>8} {'precision':>10}")
    for i, name in enumerate(phase_names):
        col_sum = cm[:, i].sum()
        prec = cm[i, i] / col_sum * 100 if col_sum > 0 else 0
        print(f"{name:>8} {prec:>9.1f}%")

    print(f"\nLabel distribution:")
    for i, name in enumerate(phase_names):
        true_count = np.sum(all_true == i)
        pred_count = np.sum(all_preds == i)
        print(
            f"  {name}: true={true_count} pred={pred_count} "
            f"(true%={true_count / len(all_true) * 100:.1f}% pred%={pred_count / len(all_preds) * 100:.1f}%)"
        )

    print(f"\nTotal windows: {len(all_true)}")
    return overall_acc


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="LONO CV for sleep phase classification"
    )
    parser.add_argument(
        "--quick", action="store_true", help="Use 4-fold CV instead of full LONO"
    )
    parser.add_argument(
        "--no-viterbi", action="store_true", help="Disable Viterbi post-processing"
    )
    parser.add_argument(
        "--twostage", action="store_true", help="Use two-stage classifier (Wake vs Sleep + Light/Deep/REM)"
    )
    parser.add_argument(
        "--model-params",
        nargs=3,
        type=float,
        metavar=("ITER", "DEPTH", "LR"),
        help="max_iter max_depth learning_rate",
    )
    args = parser.parse_args()

    max_iter = 200
    max_depth = 3
    learning_rate = 0.05
    if args.model_params:
        max_iter = int(args.model_params[0])
        max_depth = int(args.model_params[1])
        learning_rate = args.model_params[2]

    use_viterbi = not args.no_viterbi

    print(f"Loading sensor database...")
    t0 = time.time()
    df = load_sensor_db()
    print(f"  Loaded {len(df)} records in {time.time() - t0:.1f}s")

    print(f"\nBuilding training data ({len(FEATURE_NAMES)} features)...")
    t0 = time.time()
    X, y, night_ids, night_dates, window_timestamps = build_training_data(df)
    print(
        f"  Built {len(y)} windows from {len(night_dates)} nights in {time.time() - t0:.1f}s"
    )

    if len(y) == 0:
        print("ERROR: No training data built!")
        return

    for i in range(4):
        name = INT_TO_PHASE[i]
        count = np.sum(y == i)
        print(f"  {name}: {count} ({count / len(y) * 100:.1f}%)")

    print(
        f"\nModel: HistGBT(max_iter={max_iter}, max_depth={max_depth}, lr={learning_rate})"
    )
    print(f"Viterbi: {'ON' if use_viterbi else 'OFF'}")

    if args.twostage and args.quick:
        print(f"\nRunning Two-Stage 4-fold CV...")
        night_accs, overall_acc, all_true, all_preds, raw_acc = run_twostage_kfold_cv(
            X, y, night_ids, night_dates, k=4, use_viterbi=use_viterbi,
            window_timestamps=window_timestamps)
    elif args.twostage:
        print(f"\nRunning Two-Stage LONO CV ({len(night_dates)} folds)...")
        night_accs, overall_acc, all_true, all_preds, raw_acc = run_twostage_cv(
            X, y, night_ids, night_dates, use_viterbi=use_viterbi,
            window_timestamps=window_timestamps)
    elif args.quick:
        print(f"\nRunning 4-fold CV...")
        night_accs, overall_acc, all_true, all_preds, raw_acc = run_kfold_cv(
            X,
            y,
            night_ids,
            night_dates,
            k=4,
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=learning_rate,
            use_viterbi=use_viterbi,
            window_timestamps=window_timestamps,
        )
    else:
        print(f"\nRunning Leave-One-Night-Out CV ({len(night_dates)} folds)...")
        night_accs, overall_acc, all_true, all_preds, raw_acc = run_lono_cv(
            X,
            y,
            night_ids,
            night_dates,
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=learning_rate,
            use_viterbi=use_viterbi,
            window_timestamps=window_timestamps,
        )

    print_results(
        overall_acc, all_true, all_preds, night_accs, raw_acc if use_viterbi else None
    )

    # Feature importance
    print(f"\nTop 20 features by importance (trained on all data):")
    model = HistGradientBoostingClassifier(
        max_iter=max_iter,
        max_depth=max_depth,
        learning_rate=learning_rate,
        min_samples_leaf=15,
        l2_regularization=0.1,
        max_bins=128,
        max_features=0.8,
        random_state=42,
    )
    weight_map = {0: 5.0, 1: 1.0, 2: 3.0, 3: 1.8}
    sample_weights = np.array([weight_map[label] for label in y])
    model.fit(X, y, sample_weight=sample_weights)

    from sklearn.inspection import permutation_importance

    perm = permutation_importance(model, X, y, n_repeats=5, random_state=42, n_jobs=-1)
    sorted_idx = perm.importances_mean.argsort()[::-1]
    for rank, idx in enumerate(sorted_idx[:20]):
        name = FEATURE_NAMES[idx]
        imp = perm.importances_mean[idx]
        std = perm.importances_std[idx]
        print(f"  {rank + 1:>2}. {name:<25} {imp:.4f} +/- {std:.4f}")


if __name__ == "__main__":
    main()
