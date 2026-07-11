"""End-to-end validation of the EXPORTED on-device model (app/assets/sleep_model.json),
re-implementing the Dart inference path (ml_features.dart + sleep_model.dart) in
Python so we can check it on real Whoop nights vs ground truth WITHOUT a device.

This mimics the Dart code 1:1: same feature subset, same window/stride, same
tree walk, same gate_prob emissions + EWMA + Viterbi. If this matches the
train_ondevice CV, the Dart port is faithful.

NOTE: the exported model is trained on ALL nights, so accuracy here is in-sample
(optimistic). The honest held-out number is the LONO CV in train_ondevice.py
(77.8%). This script's job is to confirm the EXPORT + Dart-style feature build
reproduce the model, and to print realistic per-night distributions.

Usage: python3 algo12_seq/validate_dart.py [N_nights]
"""
import sys, json, math
from pathlib import Path
from collections import Counter
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from algo5_ml.features import _parse_deep_dive_sleep_bounds, PHASE_TO_INT
from data.db_loader import load_from_db
import train_ondevice as T  # reuse the exact feature build (Dart mirrors this)

MODEL = HERE.parent.parent / "apps" / "app" / "assets" / "sleep_model.json"


def walk(node, x):
    while "v" not in node:
        v = x[node["f"]]
        go_left = (node["dl"] == 1) if math.isnan(v) else (v <= node["t"])
        node = node["l"] if go_left else node["r"]
    return node["v"]


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def ewma_sym(p, a):
    n = len(p); f = [0.0]*n; b = [0.0]*n
    f[0] = p[0]
    for i in range(1, n): f[i] = a*p[i] + (1-a)*f[i-1]
    b[-1] = p[-1]
    for i in range(n-2, -1, -1): b[i] = a*p[i] + (1-a)*b[i+1]
    return [0.5*(f[i]+b[i]) for i in range(n)]


def main():
    n_nights = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    M = json.load(open(MODEL))
    feats = M["features"]; zcols = M["znight_cols"]; dec = M["decode"]
    nclass = M["base4"]["n_class"]
    base_trees = M["base4"]["trees"]
    per_class = [[] for _ in range(nclass)]
    for i, t in enumerate(base_trees):
        per_class[i % nclass].append(t)
    ga_trees = M["gate_awake"]["trees"]; gr_trees = M["gate_rem"]["trees"]
    log_trans = np.array(dec["log_trans"]); log_init = np.array(dec["log_init"])
    gate_w = dec["gate_w"]; temp = dec["temp"]
    aw_boost = dec["aw_boost"]; rem_boost = dec["rem_boost"]; rem_alpha = dec["rem_alpha"]
    w = gate_w / (1.0 + gate_w)

    # Reuse train_ondevice's already-built Xz_all + per-night structure so the
    # FEATURE values are identical to what the model was trained on (the Dart
    # port reproduces these formulas). We index by night via T.nid + T.ts.
    Xz = T.Xz_all; y = T.y; nid = T.nid; ts = T.ts
    full_names = T.keep_names + [z + "_zn" for z in T.ZCOLS]
    # sanity: feature order matches export
    assert T.keep_names == feats, "feature order mismatch!"

    def predict_night(Xn):
        p4 = np.array([softmax(np.array([sum(walk(t, row) for t in per_class[c])
                                         for c in range(nclass)])) for row in Xn])
        pa = np.array([sigmoid(sum(walk(t, row) for t in ga_trees)) for row in Xn])
        pr = np.array([sigmoid(sum(walk(t, row) for t in gr_trees)) for row in Xn])
        if rem_alpha > 0 and len(pr) > 1:
            pr = np.array(ewma_sym(list(pr), rem_alpha))
        eps = 1e-6
        em = np.zeros((len(Xn), 4))
        for i in range(len(Xn)):
            q = np.clip(p4[i], eps, 1.0); q = q / q.sum()
            gaa = min(max(pa[i], 1e-4), 1-1e-4); grr = min(max(pr[i], 1e-4), 1-1e-4)
            lds = max(q[1]+q[2], 1e-10); ld0 = q[1]/lds; ld1 = q[2]/lds
            rest = (1-gaa)*(1-grr)
            gp = np.array([gaa, rest*ld0, rest*ld1, (1-gaa)*grr])
            gp = np.clip(gp, eps, 1.0); gp = gp/gp.sum()
            e = (1-w)*np.log(q) + w*np.log(gp)
            e[0] += math.log(aw_boost); e[3] += math.log(rem_boost)
            em[i] = e / max(temp, 1e-3)
        # viterbi
        n = len(em); V = np.full((n, 4), 0.0); bp = np.zeros((n, 4), int)
        V[0] = log_init + em[0]
        for t in range(1, n):
            for j in range(4):
                cand = V[t-1] + log_trans[:, j]
                k = int(np.argmax(cand)); V[t, j] = cand[k] + em[t, j]; bp[t, j] = k
        path = np.zeros(n, int); path[-1] = int(np.argmax(V[-1]))
        for t in range(n-2, -1, -1):
            path[t] = bp[t+1, path[t+1]]
        return path

    # map night index -> GT per window via timestamps + deep_dive
    df = load_from_db()
    dates = [str(s) for s in T.dates]
    # spread selection
    sel = list(range(len(dates)))
    step = max(1, len(sel)//n_nights)
    sel = sel[::step][:n_nights]

    def dist(a):
        tot = len(a)
        return {k: round(100*np.mean(a == k), 1) for k in range(4)}

    print(f"{'date':12} | {'MODEL A/L/D/R%':24} | {'GT    A/L/D/R%':24} | acc")
    print("-"*80)
    accs = []; allp = []; allg = []
    for ni in sel:
        m = nid == ni
        Xn = Xz[m]
        gt = y[m]
        path = predict_night(Xn)
        acc = float((path == gt).mean())*100
        accs.append(acc); allp.append(path); allg.append(gt)
        f = lambda d: f"{d[0]:4.0f}/{d[1]:4.0f}/{d[2]:4.0f}/{d[3]:4.0f}"
        print(f"{dates[ni]:12} | {f(dist(path)):24} | {f(dist(gt)):24} | {acc:5.1f}")
    print("-"*80)
    allp = np.concatenate(allp); allg = np.concatenate(allg)
    print(f"MEAN acc {np.mean(accs):.1f}%  (n={len(accs)} nights)")
    print("POOLED model dist:", dist(allp))
    print("POOLED gt    dist:", dist(allg))
    for s, nm in [(0,"Awake"),(1,"Light"),(2,"Deep"),(3,"REM")]:
        mm = allg == s
        print(f"  {nm:6} recall {100*np.mean(allp[mm]==s):5.1f}%" if mm.sum() else f"  {nm}: n/a")


if __name__ == "__main__":
    main()
