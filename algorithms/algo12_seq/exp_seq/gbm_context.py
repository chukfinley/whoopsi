"""GPU-free temporal alternative: LightGBM on features augmented with a wide
temporal context window (+/-K windows concatenated, per night, ts-ordered).

Honest GroupKFold(5) by night. Direct 4-class argmax + optional light Viterbi
smoothing. Compared to v2 cascade champion (75.5 / min 73.0).
"""
import sys, time, argparse, json
from pathlib import Path
import numpy as np
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


def build_context(X, nid, ts, K):
    """For each window, concat features of neighbours t-K..t+K (edge-padded
    within the same night). Output shape (N, F*(2K+1))."""
    N, F = X.shape
    out = np.zeros((N, F * (2 * K + 1)), dtype=np.float32)
    order = C.night_order(nid, ts)
    for n, idx in order.items():
        seq = X[idx]  # (T, F) ts-ordered
        T = len(seq)
        for off in range(-K, K + 1):
            src = np.clip(np.arange(T) + off, 0, T - 1)
            col = (off + K) * F
            out[idx, col:col + F] = seq[src]
    return out


def viterbi_smooth(proba, nid, ts, self_mult=1.6):
    """Light 4-state Viterbi over the per-window posteriors, per night."""
    order = C.night_order(nid, ts)
    # global transition matrix from training is unavailable here; use a generic
    # smoothing transition: high self, low off-diagonal. Learned from data dist.
    out = np.zeros(len(nid), dtype=int)
    # build transition from class co-occurrence on full set is fine (smoothing only)
    for n, idx in order.items():
        p = np.clip(proba[idx], 1e-8, 1.0)
        T = len(p)
        logp = np.log(p)
        # transition: favour staying
        tr = np.full((4, 4), (1 - 0.0) )
        base = np.array([0.07, 0.51, 0.21, 0.21])  # marginal
        trm = np.tile(base, (4, 1))
        for i in range(4):
            trm[i, i] *= self_mult
        trm = trm / trm.sum(1, keepdims=True)
        logtr = np.log(np.clip(trm, 1e-8, 1.0))
        V = np.zeros((T, 4)); bp = np.zeros((T, 4), int)
        V[0] = logp[0]
        for t in range(1, T):
            for j in range(4):
                cand = V[t - 1] + logtr[:, j]
                bp[t, j] = cand.argmax()
                V[t, j] = cand.max() + logp[t, j]
        path = np.zeros(T, int); path[-1] = V[-1].argmax()
        for t in range(T - 2, -1, -1):
            path[t] = bp[t + 1, path[t + 1]]
        out[idx] = path
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=4, help="context half-window")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--viterbi", action="store_true")
    ap.add_argument("--awake-w", type=float, default=6.0)
    ap.add_argument("--deep-w", type=float, default=3.0)
    ap.add_argument("--rem-w", type=float, default=2.0)
    ap.add_argument("--trees", type=int, default=600)
    ap.add_argument("--leaves", type=int, default=48)
    args = ap.parse_args()

    X, y, nid, ts, fn = C.load_raw()
    Xz, fnz = C.add_znight(X, nid, fn)
    C.print_dist(y, nid)
    print(f"raw feats={Xz.shape[1]}  K={args.K} -> context feats={Xz.shape[1]*(2*args.K+1)}",
          flush=True)
    Xc = build_context(Xz, nid, ts, args.K)

    w = {0: args.awake_w, 1: 1.0, 2: args.deep_w, 3: args.rem_w}
    t0 = time.time()
    proba = np.zeros((len(y), 4))
    for k, (tr, te) in enumerate(C.splits(Xc, y, nid, args.folds)):
        m = lgb.LGBMClassifier(n_estimators=args.trees, num_leaves=args.leaves, max_depth=7,
            learning_rate=0.05, min_child_samples=20, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.6, reg_lambda=0.3, random_state=42, n_jobs=4, verbose=-1)
        sw = np.array([w[l] for l in y[tr]])
        m.fit(Xc[tr], y[tr], sample_weight=sw)
        proba[te] = m.predict_proba(Xc[te])
        print(f"  fold {k+1}/{args.folds} [{time.time()-t0:.0f}s]", flush=True)

    res = {}
    yp_raw = proba.argmax(1)
    res["raw"] = C.report(f"GBM-ctx K={args.K} argmax", y, yp_raw)
    if args.viterbi:
        yp_v = viterbi_smooth(proba, nid, ts)
        res["viterbi"] = C.report(f"GBM-ctx K={args.K} +Viterbi", y, yp_v)

    np.savez_compressed(C.HERE / f"gbm_ctx_K{args.K}_proba.npz", proba=proba,
                        y=y, nid=nid, ts=ts)
    json.dump(res, open(C.HERE / f"gbm_ctx_K{args.K}_result.json", "w"), indent=2)
    print(f"\nsaved proba+result for K={args.K}")


if __name__ == "__main__":
    main()
