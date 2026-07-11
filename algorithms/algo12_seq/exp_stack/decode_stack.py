"""Decode the stacked meta-learner probabilities.

Two routes, both reuse the frozen v2 cascade machinery in exp_decode/search.py:
  (A) v2 cascade fed with meta-probs: p4:=pmeta, pa:=pmeta[:,0], pr:=pmeta[:,3]
      -> apply the v2 best_decode config AS-IS, and a coord-ascent re-tune.
  (B) meta argmax + light 4-state Viterbi smoothing.

Also reports the plain v2 baseline on oof_v2 for a same-harness reference.
"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exp_decode"))
import search as s  # frozen decode machinery

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INT = s.INT_TO_PHASE


def make_Pbase(pmeta, y, nid, ts, frac):
    night_order = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
                   for n in sorted(set(nid))]
    return dict(y=y, nid=nid, ts=ts, frac=frac,
                p4=pmeta, pa=pmeta[:, 0], pr=pmeta[:, 3],
                pos_prior=s.build_pos_prior(y, frac), li_ld=s.log_init_ld(y),
                night_order=night_order)


def viterbi4(log_em, log_trans, log_init):
    T, K = log_em.shape
    V = np.empty((T, K)); bp = np.empty((T, K), int)
    V[0] = log_init + log_em[0]
    for t in range(1, T):
        for j in range(K):
            c = V[t - 1] + log_trans[:, j]
            bp[t, j] = c.argmax()
            V[t, j] = c[bp[t, j]] + log_em[t, j]
    path = np.empty(T, int); path[-1] = V[-1].argmax()
    for t in range(T - 2, -1, -1):
        path[t] = bp[t + 1, path[t + 1]]
    return path


def trans4(y, nid, self_mult=1.0):
    c = np.ones((4, 4)) * 0.1
    for n in set(nid):
        seq = y[nid == n]
        for i in range(len(seq) - 1):
            c[seq[i], seq[i + 1]] += 1
    t = c / c.sum(1, keepdims=True)
    if self_mult != 1.0:
        for i in range(4):
            t[i, i] = min(0.985, t[i, i] * self_mult)
            row = t[i].copy(); row[i] = 0
            rs = row.sum()
            if rs > 0:
                t[i] = row / rs * (1 - t[i, i]); t[i, i] = min(0.985, t[i, i] * 1.0)
        t = t / t.sum(1, keepdims=True)
    return np.log(np.clip(t, 1e-10, 1.0))


def decode_argmax_viterbi(pmeta, y, nid, ts, self_mult, gains):
    li = np.log(np.clip(np.bincount(y, minlength=4) / len(y), 1e-10, 1.0))
    lt = trans4(y, nid, self_mult)
    g = np.array(gains)
    pred = np.zeros(len(y), int)
    for n in sorted(set(nid)):
        idx = np.where(nid == n)[0]; idx = idx[np.argsort(ts[idx])]
        em = pmeta[idx] * g
        em = em / np.maximum(em.sum(1, keepdims=True), 1e-10)
        pred[idx] = viterbi4(np.log(np.clip(em, 1e-10, 1.0)), lt, li)
    return pred


def report(y, yp, label):
    r, cm = s.recalls(y, yp)
    acc = (y == yp).mean()
    print(f"{label:42s} acc={acc*100:.2f}%  min={r.min()*100:.1f}%  | "
          + " ".join(f"{INT[i][0].upper()}{r[i]*100:.1f}" for i in range(4)))
    return r, acc


def main():
    d = np.load(ROOT / "dataset_aug.npz", allow_pickle=True)
    y, nid, ts, fn = d["y"], d["night_ids"], d["timestamps"], list(d["feature_names"])
    X = np.nan_to_num(d["X"], nan=0.0)
    frac = X[:, fn.index("fraction_of_night")]
    M = np.load(HERE / "meta_oof.npz")
    cfg_v2 = json.load(open(ROOT / "exp_decode" / "best_decode.json")); cfg_v2.pop("_meta", None)

    # ---- reference: plain v2 on oof_v2 (same harness) ----
    yv, nv, tv, fv, p4v, pav, prv = s.load("oof_v2.npz")
    Pv = dict(y=yv, nid=nv, ts=tv, frac=fv, p4=p4v, pa=pav, pr=prv,
              pos_prior=s.build_pos_prior(yv, fv), li_ld=s.log_init_ld(yv),
              night_order=[np.where(nv == n)[0][np.argsort(tv[np.where(nv == n)[0]])]
                           for n in sorted(set(nv))])
    (_, _, _, rv), ypv = s.evaluate(Pv, cfg_v2)
    report(yv, ypv, "v2 cascade (oof_v2, full-OOF cfg)")
    print()

    results = {}
    for nm, key in [("LR", "pmeta_lr"), ("LGB", "pmeta_lgb")]:
        pmeta = M[key]
        report(y, pmeta.argmax(1), f"[{nm}] meta argmax (raw)")
        # (A) v2 cascade fed with meta-probs, v2 cfg as-is
        Pb = make_Pbase(pmeta, y, nid, ts, frac)
        (_, _, _, rA), ypA = s.evaluate(Pb, cfg_v2)
        report(y, ypA, f"[{nm}] (A) v2-cascade(meta), v2 cfg")
        # (A') coord-ascent re-tune of the cascade on meta-probs
        cfg2 = s.coord_ascent(Pb, dict(s.DEFAULT), rounds=4)
        (_, _, _, rAt), ypAt = s.evaluate(Pb, cfg2)
        report(y, ypAt, f"[{nm}] (A') v2-cascade(meta), re-tuned")
        json.dump(cfg2, open(HERE / f"cfg_cascade_{nm}.json", "w"), indent=2)
        # (B) argmax + light viterbi, small gain sweep
        best = None
        for sm in [1.0, 1.3, 1.6, 2.0]:
            for gl in [1.0, 1.1, 1.2]:
                for gd in [1.0, 1.3]:
                    for ga in [3.0, 5.0]:
                        for gr in [1.5, 2.0]:
                            yp = decode_argmax_viterbi(pmeta, y, nid, ts, sm, [ga, gl, gd, gr])
                            r, _ = s.recalls(y, yp)
                            acc = (y == yp).mean()
                            obj = r.min() + (0.5 * acc if r.min() >= 0.70 else 0)
                            if best is None or obj > best[0]:
                                best = (obj, sm, [ga, gl, gd, gr], yp, r, acc)
        _, sm, gains, ypB, rB, accB = best
        report(y, ypB, f"[{nm}] (B) argmax+viterbi sm={sm} g={gains}")
        print()
        ra_arg, _ = s.recalls(y, pmeta.argmax(1))
        results[nm] = dict(
            argmax={INT[i]: float(ra_arg[i]) for i in range(4)},
            argmax_min=float(ra_arg.min()), argmax_acc=float((y == pmeta.argmax(1)).mean()),
            cascade_v2cfg={INT[i]: float(rA[i]) for i in range(4)},
            cascade_v2cfg_min=float(rA.min()), cascade_v2cfg_acc=float((y == ypA).mean()),
            cascade_retuned={INT[i]: float(rAt[i]) for i in range(4)},
            cascade_retuned_min=float(rAt.min()), cascade_retuned_acc=float((y == ypAt).mean()),
            viterbi={INT[i]: float(rB[i]) for i in range(4)},
            viterbi_min=float(rB.min()), viterbi_acc=float(accB),
            viterbi_cfg=dict(self_mult=sm, gains=gains),
        )
    results["v2_ref"] = {INT[i]: float(rv[i]) for i in range(4)}
    json.dump(results, open(HERE / "stack_decode_results.json", "w"), indent=2)
    print("saved stack_decode_results.json")


if __name__ == "__main__":
    main()
