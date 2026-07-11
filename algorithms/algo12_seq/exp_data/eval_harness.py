"""Reusable eval harness for the algo12_seq data+model sweep.

Uses the EXACT project eval recipe from bakeoff.py:
  per-fold fit with sample weights -> predict_proba
  -> context_blend(alpha=0.2) -> Viterbi (transitions from train) -> post-proc.
GroupKFold by night (group = night_id). Same fold scheme for every comparison
(n_splits fixed; folds determined only by night_ids, so two datasets that share
nights produce comparable splits over their shared nights).

A model config is a dict:
  {"name", "kind": "hist"|"lgbm", "params": {...}, "weights": {0:..,1:..,2:..,3:..}}
weights may instead be "class_weight": "balanced" for the lgbm path.
"""
import sys, time
from pathlib import Path
import numpy as np
from collections import Counter

ALGO = Path(__file__).resolve().parent.parent
ROOT = ALGO.parent
sys.path.insert(0, str(ROOT))

from sklearn.model_selection import GroupKFold
from sklearn.metrics import confusion_matrix
from sklearn.ensemble import HistGradientBoostingClassifier

from eval_lono import viterbi_decode, learn_transition_matrix, context_blend_proba
from algo5_ml.engine import apply_post_processing

INT_TO_PHASE = {0: "awake", 1: "light", 2: "deep", 3: "rem"}
DEFAULT_WEIGHTS = {0: 5.0, 1: 1.0, 2: 3.0, 3: 1.8}


def load_npz(path):
    d = np.load(path, allow_pickle=True)
    return (d["X"], d["y"].astype(int), d["night_ids"].astype(int),
            d["timestamps"], list(d["feature_names"]))


def _sample_weights(ytr, weights):
    return np.array([weights[int(l)] for l in ytr], dtype=float)


def build_model(cfg, Xtr, ytr):
    kind = cfg["kind"]
    params = cfg.get("params", {})
    weights = cfg.get("weights", DEFAULT_WEIGHTS)
    if kind == "hist":
        m = HistGradientBoostingClassifier(random_state=42, **params)
        sw = _sample_weights(ytr, weights) if weights else None
        m.fit(Xtr, ytr, sample_weight=sw)
        return m
    if kind == "lgbm":
        import lightgbm as lgb
        cw = cfg.get("class_weight", None)
        m = lgb.LGBMClassifier(random_state=42, n_jobs=4, verbose=-1,
                               class_weight=cw, **params)
        sw = _sample_weights(ytr, weights) if (weights and cw is None) else None
        m.fit(Xtr, ytr, sample_weight=sw)
        return m
    if kind == "ensemble":
        # soft-vote over the listed sub-configs
        subs = [build_model(c, Xtr, ytr) for c in cfg["members"]]
        class Ens:
            def predict_proba(self, X):
                return np.mean([s.predict_proba(X) for s in subs], axis=0)
        return Ens()
    raise ValueError(kind)


def decode_night(proba, ts, log_trans, log_init):
    proba = context_blend_proba(proba, alpha=0.2, lookback=3)
    lp = np.log(np.clip(proba, 1e-10, 1.0))
    path = viterbi_decode(lp, log_trans, log_init)
    path = np.array(apply_post_processing(list(path), list(ts)))
    return path


def evaluate(cfg, X, y, night_ids, ts, splits):
    yt_all, yp_all = [], []
    for tr, te in splits:
        model = build_model(cfg, X[tr], y[tr])
        trans = learn_transition_matrix(y[tr], night_ids[tr])
        log_trans = np.log(np.clip(trans, 1e-10, 1.0))
        log_init = np.log(np.clip(np.bincount(y[tr], minlength=4) / len(tr), 1e-10, 1.0))
        for nid in sorted(set(night_ids[te])):
            idx = te[night_ids[te] == nid]
            idx = idx[np.argsort(ts[idx])]
            proba = model.predict_proba(X[idx])
            pred = decode_night(proba, ts[idx], log_trans, log_init)
            yt_all.extend(y[idx].tolist())
            yp_all.extend(pred.tolist())
    return np.array(yt_all), np.array(yp_all)


def score(yt, yp):
    acc = float((yt == yp).mean())
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2, 3])
    rec = {INT_TO_PHASE[i]: float(cm[i, i] / cm[i].sum()) if cm[i].sum() else 0.0
           for i in range(4)}
    return acc, rec, cm


def make_splits(X, y, night_ids, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(X, y, night_ids))


def run(cfg, path, n_splits=5, verbose=True):
    X, y, nid, ts, feat = load_npz(path)
    splits = make_splits(X, y, nid, n_splits)
    t0 = time.time()
    yt, yp = evaluate(cfg, X, y, nid, ts, splits)
    acc, rec, cm = score(yt, yp)
    minrec = min(rec.values())
    if verbose:
        print(f"[{cfg['name']}] data={Path(path).name} nights={len(set(nid.tolist()))} "
              f"win={len(y)}  [{time.time()-t0:.0f}s]")
        print(f"  acc={acc*100:.2f}%  min_rec={minrec*100:.1f}%  " +
              "  ".join(f"{k} {v*100:.1f}%" for k, v in rec.items()))
    return {"name": cfg["name"], "data": Path(path).name, "acc": acc,
            "recalls": rec, "min_rec": minrec, "cm": cm.tolist(),
            "nights": len(set(nid.tolist())), "windows": int(len(y))}
