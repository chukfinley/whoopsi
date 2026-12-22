#!/usr/bin/env python3
"""Build the static web UI data from saved OOF/holdout predictions."""
from pathlib import Path
import json, numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCR = ROOT / '_scratch/sleep_v2'

feat = np.load(ROOT / 'algorithms/sleep_v3/features_clean.npz', allow_pickle=True)
y = feat['y'].astype(int); nid = feat['night_ids'].astype(int); ts = feat['timestamps'].astype(np.int64)
dates = [str(x) for x in feat['dates']]
fn = [str(x) for x in feat['feature_names']]

hgb = np.load(SCR / 'oof_hgb_ctx.npz')['proba']
seq = np.load(SCR / 'seq_oof.npz')['proba']
lgb = np.load(SCR / 'oof_lgb_ctx.npz')['proba']
oldp = np.load(ROOT / 'algokit/tuning/iter_ctx_oof.npz')['proba']
new = 0.6 * hgb + 0.4 * seq
# For the last 15 nights use the real forward-holdout model predictions, not OOF
hold15 = np.zeros(len(y), dtype=bool)
last15_idx = set(dates[-15:])
hold15 = np.isin(nid, [i for i, d in enumerate(dates) if d in last15_idx])
hts = feat['timestamps'][hold15]
hh = np.load(SCR / 'holdout_hgb_ctx.npz')['proba']
hs = np.load(SCR / 'seq_holdout.npz')['proba']
h_y = np.load(SCR / 'holdout_hgb_ctx.npz')['y'].astype(int)
h_nid = np.load(SCR / 'holdout_hgb_ctx.npz')['nid'].astype(int)
assert np.array_equal(h_y, y[hold15]), (h_y.shape, y[hold15].shape)
new[hold15] = 0.6 * hh + 0.4 * hs

def met(yy, pp):
    p = pp.argmax(1)
    rec = {s: round(float((p[yy == i] == i).mean()) * 100, 1) for i, s in enumerate(['awake','light','deep','rem'])}
    return {'acc': round(float((p == yy).mean()) * 100, 2), 'kappa': round(float(cohen_kappa_score(yy, p)), 4),
            'min_recall': round(float(min(rec.values())), 1), 'recall': rec,
            'confusion': confusion_matrix(yy, p, labels=[0,1,2,3]).tolist()}

def mapp(pp):
    return {'acc': round(float((pp == y).mean()) * 100, 2), 'kappa': round(float(cohen_kappa_score(y, pp)), 4)}

old_pred = oldp.argmax(1)
new_pred = new.argmax(1)

# per night
hr_frac_col = fn.index('hr_frac')
nights = []
for k, d in enumerate(dates):
    idx = np.where(nid == k)[0]
    order = np.argsort(ts[idx]); idx = idx[order]
    yk = y[idx]; nk = new_pred[idx]; ok = old_pred[idx]
    hold = bool(d in last15_idx)
    def nm(yy, pp):
        if len(set(yy.tolist())) < 2: return {'acc': round(float((pp==yy).mean()*100),1), 'kappa': None}
        return {'acc': round(float((pp==yy).mean()*100),1), 'kappa': round(float(cohen_kappa_score(yy, pp)),3)}
    nights.append({
        'date': d, 'n': int(len(idx)), 'holdout': hold,
        'acc': nm(yk, nk), 'old': nm(yk, ok),
        'hr_frac': round(float(np.nanmean(feat['X'][idx, hr_frac_col])), 2),
        'start': int(ts[idx][0]), 'epoch_s': 60,
        'truth': ''.join('WLDR'[v] for v in yk.tolist()),
        'new': ''.join('WLDR'[v] for v in nk.tolist()),
        'old_pred': ''.join('WLDR'[v] for v in ok.tolist()),
    })

# summary
summ = {
    'new_oof': met(y, new), 'hgb_oof': met(y, hgb), 'seq_oof': met(y, seq), 'lgb_oof': met(y, lgb),
    'old_oof': mapp(old_pred), 'hgb_hold': met(h_y, 0.6*hh+0.4*hs),
    'hgb_hold_gb': met(h_y, hh), 'seq_hold': met(h_y, hs),
    'nights': len(dates), 'windows': int(len(y)), 'holdout_dates': dates[-15:],
    'old_stage_names': ['awake','light','deep','rem'],
}
# confusion new OOF
summ['new_oof']['confusion'] = confusion_matrix(y, new_pred, labels=[0,1,2,3]).tolist()
summ['old_oof']['confusion'] = confusion_matrix(y, old_pred, labels=[0,1,2,3]).tolist()
out = {'summary': summ, 'nights': nights}
(HERE / 'data.json').write_text(json.dumps(out))
print('wrote', HERE / 'data.json', 'nights', len(nights))
