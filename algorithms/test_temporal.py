"""Test impact of removing temporal features on daytime sleep classification.
Uses faster model settings to get comparative results quickly."""
import sys
import numpy as np
import time
import pickle
sys.path.insert(0, '.')

CACHE = '/tmp/algo5_training_cache.pkl'

# Try loading from cache first
try:
    with open(CACHE, 'rb') as f:
        cached = pickle.load(f)
    X, y, nids, ndates, ts, FEATURE_NAMES = cached
    print(f'Loaded from cache: {len(y)} windows, {len(FEATURE_NAMES)} features, {len(ndates)} nights', flush=True)
except Exception:
    print("Loading data (will cache)...", flush=True)
    from data.db_loader import load_from_db
    from algo5_ml.features import build_training_data, FEATURE_NAMES as FN
    df = load_from_db()
    X, y, nids, ndates, ts = build_training_data(df)
    FEATURE_NAMES = FN
    with open(CACHE, 'wb') as f:
        pickle.dump((X, y, nids, ndates, ts, FEATURE_NAMES), f)
    print(f'{len(y)} windows, {len(FEATURE_NAMES)} features, {len(ndates)} nights', flush=True)

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix

unique = sorted(set(nids))
fa = {n: i % 4 for i, n in enumerate(unique)}

# Find temporal feature indices
temporal_feats = ['circadian_sin', 'circadian_cos', 'hours_since_onset', 'fraction_of_night']
temporal_idx = {f: FEATURE_NAMES.index(f) for f in temporal_feats if f in FEATURE_NAMES}
print(f'Temporal features: {temporal_idx}', flush=True)

# Also find ultradian features
ultradian_feats = ['ultradian_sin', 'ultradian_cos']
ultradian_idx = {f: FEATURE_NAMES.index(f) for f in ultradian_feats if f in FEATURE_NAMES}
print(f'Ultradian features: {ultradian_idx}', flush=True)

# Find daytime sleep night IDs
daytime_dates = ['2026-03-24', '2026-03-30']
daytime_nids = [i for i, d in enumerate(ndates) if d in daytime_dates]
print(f'Daytime night IDs: {daytime_nids} = {[ndates[i] for i in daytime_nids]}', flush=True)

# Print per-night date map for debugging
print(f'Nights in each fold:', flush=True)
for fold in range(4):
    fold_nights = [n for n, f in fa.items() if f == fold]
    fold_dates = [ndates[n] for n in fold_nights]
    print(f'  fold {fold}: {fold_dates}', flush=True)

configs = [
    ('full_features', []),
    ('no_circadian', [temporal_idx[f] for f in ['circadian_sin', 'circadian_cos'] if f in temporal_idx]),
    ('no_frac_night', [temporal_idx['fraction_of_night']] if 'fraction_of_night' in temporal_idx else []),
    ('no_hrs_since', [temporal_idx['hours_since_onset']] if 'hours_since_onset' in temporal_idx else []),
    ('no_circ+frac', [temporal_idx[f] for f in ['circadian_sin', 'circadian_cos', 'fraction_of_night'] if f in temporal_idx]),
    ('no_temporal', list(temporal_idx.values())),
    ('no_temp+ultrad', list(temporal_idx.values()) + list(ultradian_idx.values())),
]

# Use faster model: fewer iterations, slightly higher learning rate
for name, zero_idx in configs:
    X_mod = X.copy()
    for idx in zero_idx:
        X_mod[:, idx] = 0.0

    all_preds = np.zeros(len(y), dtype=int)
    all_tested = np.zeros(len(y), dtype=bool)
    t0 = time.time()

    for fold in range(4):
        tn = [n for n, f in fa.items() if f != fold]
        te = [n for n, f in fa.items() if f == fold]
        tr_mask = np.isin(nids, tn)
        te_mask = np.isin(nids, te)

        # Faster: 100 iterations instead of 200, lr=0.1 instead of 0.05
        m = HistGradientBoostingClassifier(
            max_iter=100, max_depth=3, learning_rate=0.1,
            min_samples_leaf=15, l2_regularization=0.1,
            max_bins=128, max_features=0.8, random_state=42
        )
        wm = {0: 5.0, 1: 1.0, 2: 3.0, 3: 1.8}
        m.fit(X_mod[tr_mask], y[tr_mask],
              sample_weight=np.array([wm[l] for l in y[tr_mask]]))

        p = m.predict_proba(X_mod[te_mask]).copy()
        p[:, 0] *= 1.5
        p[:, 2] *= 1.2
        p /= p.sum(axis=1, keepdims=True)
        all_preds[te_mask] = np.argmax(p, axis=1)
        all_tested[te_mask] = True

    # Overall metrics
    acc = (all_preds[all_tested] == y[all_tested]).mean() * 100
    cm = confusion_matrix(y[all_tested], all_preds[all_tested], labels=[0, 1, 2, 3])
    rec = [cm[i, i] / max(cm[i].sum(), 1) * 100 for i in range(4)]

    # Daytime sleep metrics
    day_detail = ''
    day_acc = 0.0
    if daytime_nids:
        day_mask = np.isin(nids, daytime_nids) & all_tested
        n_day = day_mask.sum()
        if n_day > 0:
            day_acc = (all_preds[day_mask] == y[day_mask]).mean() * 100
            day_cm = confusion_matrix(y[day_mask], all_preds[day_mask], labels=[0, 1, 2, 3])
            day_rec = [day_cm[i, i] / max(day_cm[i].sum(), 1) * 100 for i in range(4)]
            day_detail = f' aw={day_rec[0]:.0f} li={day_rec[1]:.0f} de={day_rec[2]:.0f} re={day_rec[3]:.0f} ({n_day}w)'

    elapsed = time.time() - t0
    print(f'{name:20s}: acc={acc:.1f}% aw={rec[0]:.1f}% li={rec[1]:.1f}% de={rec[2]:.1f}% re={rec[3]:.1f}% '
          f'bal={np.mean(rec):.1f}% | daytime={day_acc:.1f}%{day_detail} [{elapsed:.0f}s]', flush=True)

print("\nDone!", flush=True)
