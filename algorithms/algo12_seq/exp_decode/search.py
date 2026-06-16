"""Decode/gate hyperparameter search on cached OOF arrays (oof_v2.npz).

Anchor baseline = cascade.py on oof_v2.npz: A71.1/L71.0/D81.9/R70.8, acc 73.26%, min 70.8%.

Generalized cascade decode with many knobs:
  tau_a, tau_r              : gate thresholds (global)
  za, zr                    : per-night z-score ADD to gate prob before thresholding
                              (adaptive: thresh on  p + z*std_night... implemented as
                               compare z-scored gate prob to a z-threshold)
  adaptive_a, adaptive_r    : bool, use per-night z-scored gate instead of raw
  bridge_L                  : awake bridge (fill <=L non-awake run flanked by awake)
  rem_bridge_L              : same idea for REM
  prior_alpha               : positional-prior exponent on light/deep
  blend_alpha, blend_look   : context blend on light/deep posterior
  ld_self                   : light/deep Viterbi self-transition multiplier (hysteresis)
  deep_floor, rem_floor     : duration floors
  gain_l, gain_d            : per-class gain on light/deep posterior
  joint                     : if True, decide awake vs rem JOINTLY by argmax of
                              (pa - tau_a) vs (pr - tau_r) margins instead of sequential.

Everything OOF, night-grouped. NO retraining.
"""
import sys, json
from pathlib import Path
import numpy as np
from collections import Counter
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from sklearn.metrics import confusion_matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INT_TO_PHASE = {0: "awake", 1: "light", 2: "deep", 3: "rem"}


def load(cache="oof_v2.npz"):
    d = np.load(ROOT / "dataset_aug.npz", allow_pickle=True)
    X, y, nid, ts, fn = d["X"], d["y"], d["night_ids"], d["timestamps"], list(d["feature_names"])
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    frac = X[:, fn.index("fraction_of_night")]
    z = np.load(ROOT / cache)
    return y, nid, ts, frac, z["p4"], z["pa"], z["pr"]


# ── shared building blocks (mirror best.py / cascade.py) ──
def build_pos_prior(y, frac, nbins=10):
    base = np.bincount(y, minlength=4) / len(y)
    prior = np.ones((nbins, 4))
    b = np.clip((frac * nbins).astype(int), 0, nbins - 1)
    for k in range(nbins):
        m = b == k
        if m.sum() > 20:
            pk = np.bincount(y[m], minlength=4) / m.sum()
            prior[k] = pk / np.maximum(base, 1e-6)
    return prior


def trans_ld(y, nid, self_mult=1.4):
    c = np.ones((2, 2)) * 0.1
    remap = {1: 0, 2: 1}
    for n in set(nid):
        s = [remap[v] for v in y[nid == n] if v in remap]
        for i in range(len(s) - 1):
            c[s[i], s[i + 1]] += 1
    t = c / c.sum(1, keepdims=True)
    for i in range(2):
        t[i, i] = min(0.985, t[i, i] * self_mult)
        t[i, 1 - i] = 1 - t[i, i]
    return np.log(np.clip(t, 1e-10, 1.0))


def log_init_ld(y):
    init = np.bincount([{1: 0, 2: 1}[v] for v in y if v in (1, 2)], minlength=2).astype(float)
    return np.log(np.clip(init / init.sum(), 1e-10, 1.0))


def viterbi2(log_em, log_trans, log_init):
    """Vectorized 2-state Viterbi (only 2 states => unroll j-loop)."""
    T = log_em.shape[0]
    V = np.empty((T, 2)); bp = np.empty((T, 2), int)
    V[0] = log_init + log_em[0]
    t00, t10 = log_trans[0, 0], log_trans[1, 0]
    t01, t11 = log_trans[0, 1], log_trans[1, 1]
    for t in range(1, T):
        a, b = V[t - 1, 0], V[t - 1, 1]
        # to state 0
        c0a, c0b = a + t00, b + t10
        if c0a >= c0b:
            V[t, 0] = c0a + log_em[t, 0]; bp[t, 0] = 0
        else:
            V[t, 0] = c0b + log_em[t, 0]; bp[t, 0] = 1
        # to state 1
        c1a, c1b = a + t01, b + t11
        if c1a >= c1b:
            V[t, 1] = c1a + log_em[t, 1]; bp[t, 1] = 0
        else:
            V[t, 1] = c1b + log_em[t, 1]; bp[t, 1] = 1
    path = np.empty(T, int); path[-1] = 0 if V[-1, 0] >= V[-1, 1] else 1
    for t in range(T - 2, -1, -1):
        path[t] = bp[t + 1, path[t + 1]]
    return path


def context_blend(p, alpha, look):
    if alpha <= 0:
        return p
    p = p.copy()
    for i in range(1, len(p)):
        lo = max(0, i - look)
        p[i] = (1 - alpha) * p[i] + alpha * p[lo:i].mean(0)
    return p / np.maximum(p.sum(1, keepdims=True), 1e-10)


def floor_run(lab, val, mn):
    lab = list(lab); i = 0
    while i < len(lab):
        if lab[i] == val:
            j = i
            while j < len(lab) and lab[j] == val:
                j += 1
            if j - i < mn:
                bef = lab[i - 1] if i > 0 else (1 if val != 1 else 0)
                for k in range(i, j):
                    lab[k] = bef
            i = j
        else:
            i += 1
    return np.array(lab)


def bridge(seq, L, val):
    """Fill any non-val run of length <=L flanked by val on both sides."""
    if L <= 0:
        return seq
    seq = seq.copy(); i = 0
    while i < len(seq):
        if seq[i] != val:
            j = i
            while j < len(seq) and seq[j] != val:
                j += 1
            if (j - i) <= L and i > 0 and j < len(seq) and seq[i - 1] == val and seq[j] == val:
                seq[i:j] = val
            i = j
        else:
            i += 1
    return seq


def zscore_night(p, idx):
    sub = p[idx]
    mu, sd = sub.mean(), sub.std()
    if sd < 1e-6:
        return np.zeros_like(sub)
    return (sub - mu) / sd


def decode(P, cfg):
    """P = dict(y, nid, ts, frac, p4, pa, pr) + precomputed pos_prior, lt_ld, li_ld."""
    y, nid, frac = P["y"], P["nid"], P["frac"]
    p4, pa, pr, ts = P["p4"], P["pa"], P["pr"], P["ts"]
    pos_prior, lt_ld, li_ld = P["pos_prior"], P["lt_ld"], P["li_ld"]
    pred = np.zeros(len(y), int)
    g = np.array([1.0, cfg["gain_l"], cfg["gain_d"], 1.0])
    nbins = pos_prior.shape[0]
    for idx in P["night_order"]:
        m = len(idx)
        # gate scores (raw or per-night z-scored)
        if cfg["adaptive_a"]:
            sa = zscore_night(pa, idx); ta = cfg["za"]
        else:
            sa = pa[idx]; ta = cfg["tau_a"]
        if cfg["adaptive_r"]:
            sr = zscore_night(pr, idx); tr = cfg["zr"]
        else:
            sr = pr[idx]; tr = cfg["tau_r"]

        if cfg["joint"]:
            # joint margin decision: awake if margin_a largest & >0, etc.
            ma = sa - ta
            mr = sr - tr
            awake = (ma >= 0) & (ma >= mr)
            rem = (~awake) & (mr >= 0)
        else:
            awake = sa >= ta
            rem = (~awake) & (sr >= tr)

        out = np.full(m, -1)
        out[awake] = 0
        out[rem] = 3
        rest = out == -1
        if rest.any():
            ri = np.where(rest)[0]
            post = p4[idx[ri]][:, 1:3].copy()
            post = post / np.maximum(post.sum(1, keepdims=True), 1e-10)
            b = np.clip((frac[idx[ri]] * nbins).astype(int), 0, nbins - 1)
            pp = pos_prior[b][:, 1:3]
            post = post * (pp ** cfg["prior_alpha"])
            post = post * g[1:3]
            post = post / np.maximum(post.sum(1, keepdims=True), 1e-10)
            post = context_blend(post, cfg["blend_alpha"], cfg["blend_look"])
            path = viterbi2(np.log(np.clip(post, 1e-10, 1.0)), lt_ld, li_ld)
            for k, p in zip(ri, path):
                out[k] = 1 if p == 0 else 2
        # post-processing
        out = floor_run(out, 2, cfg["deep_floor"])
        out = floor_run(out, 3, cfg["rem_floor"])
        if cfg["rem_bridge_L"]:
            out = bridge(out, cfg["rem_bridge_L"], 3)
        if cfg["bridge_L"]:
            out = bridge(out, cfg["bridge_L"], 0)
        pred[idx] = out
    return pred


def recalls(yt, yp):
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2, 3])
    r = np.array([cm[i, i] / cm[i].sum() if cm[i].sum() else 0.0 for i in range(4)])
    return r, cm


def score(y, yp):
    r, _ = recalls(y, yp)
    acc = (y == yp).mean()
    mn = r.min()
    # objective: prioritize raising minimum recall, then overall accuracy,
    # with a hard reward shelf once min>=0.70.
    feasible = mn >= 0.70
    obj = mn + (0.5 * acc if feasible else 0.0)
    return obj, mn, acc, r


DEFAULT = dict(
    tau_a=0.40, tau_r=0.40, za=1.0, zr=1.0,
    adaptive_a=False, adaptive_r=False, joint=False,
    bridge_L=0, rem_bridge_L=0,
    prior_alpha=0.6, blend_alpha=0.2, blend_look=3,
    ld_self=1.4, deep_floor=4, rem_floor=3,
    gain_l=1.0, gain_d=1.0,
)


def prep(P, ld_self):
    P = dict(P)
    P["lt_ld"] = trans_ld(P["y"], P["nid"], ld_self)
    return P


def evaluate(Pbase, cfg):
    P = prep(Pbase, cfg["ld_self"])
    yp = decode(P, cfg)
    return score(P["y"], yp), yp


def random_search(Pbase, n=2500, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for it in range(n):
        cfg = dict(DEFAULT)
        cfg["tau_a"] = float(rng.uniform(0.30, 0.62))
        cfg["tau_r"] = float(rng.uniform(0.28, 0.58))
        cfg["adaptive_a"] = bool(rng.random() < 0.35)
        cfg["adaptive_r"] = bool(rng.random() < 0.35)
        cfg["joint"] = bool(rng.random() < 0.25)
        cfg["za"] = float(rng.uniform(0.2, 1.6))
        cfg["zr"] = float(rng.uniform(0.2, 1.6))
        cfg["bridge_L"] = int(rng.integers(0, 4))
        cfg["rem_bridge_L"] = int(rng.integers(0, 3))
        cfg["prior_alpha"] = float(rng.uniform(0.0, 1.2))
        cfg["blend_alpha"] = float(rng.uniform(0.0, 0.45))
        cfg["blend_look"] = int(rng.integers(1, 6))
        cfg["ld_self"] = float(rng.uniform(1.0, 2.2))
        cfg["deep_floor"] = int(rng.integers(2, 7))
        cfg["rem_floor"] = int(rng.integers(2, 6))
        cfg["gain_l"] = float(rng.uniform(0.8, 1.2))
        cfg["gain_d"] = float(rng.uniform(0.9, 1.5))
        (obj, mn, acc, r), _ = evaluate(Pbase, cfg)
        if best is None or obj > best[0]:
            best = (obj, mn, acc, r, cfg)
            print(f"[{it}] obj={obj:.4f} min={mn*100:.1f} acc={acc*100:.2f} "
                  f"A{r[0]*100:.0f} L{r[1]*100:.0f} D{r[2]*100:.0f} R{r[3]*100:.0f}",
                  flush=True)
    return best


CONT = {
    "tau_a": (0.30, 0.62, 0.01), "tau_r": (0.28, 0.58, 0.01),
    "za": (0.2, 1.6, 0.05), "zr": (0.2, 1.6, 0.05),
    "prior_alpha": (0.0, 1.2, 0.05), "blend_alpha": (0.0, 0.45, 0.02),
    "ld_self": (1.0, 2.2, 0.05), "gain_l": (0.8, 1.2, 0.02),
    "gain_d": (0.9, 1.5, 0.02),
}
DISC = {
    "bridge_L": [0, 1, 2, 3], "rem_bridge_L": [0, 1, 2],
    "blend_look": [1, 2, 3, 4, 5], "deep_floor": [2, 3, 4, 5, 6],
    "rem_floor": [2, 3, 4, 5],
}


def coord_ascent(Pbase, cfg, rounds=4):
    best_obj = evaluate(Pbase, cfg)[0][0]
    for rd in range(rounds):
        improved = False
        for k, (lo, hi, st) in CONT.items():
            vals = np.arange(lo, hi + 1e-9, st)
            for v in vals:
                c2 = dict(cfg); c2[k] = float(v)
                obj = evaluate(Pbase, c2)[0][0]
                if obj > best_obj + 1e-9:
                    best_obj = obj; cfg = c2; improved = True
        for k, vals in DISC.items():
            for v in vals:
                c2 = dict(cfg); c2[k] = v
                obj = evaluate(Pbase, c2)[0][0]
                if obj > best_obj + 1e-9:
                    best_obj = obj; cfg = c2; improved = True
        (obj, mn, acc, r), _ = evaluate(Pbase, cfg)
        print(f"  round {rd}: obj={obj:.4f} min={mn*100:.1f} acc={acc*100:.2f}", flush=True)
        if not improved:
            break
    return cfg


def report(Pbase, cfg, label):
    (obj, mn, acc, r), yp = evaluate(Pbase, cfg)
    _, cm = recalls(Pbase["y"], yp)
    print(f"\n=== {label}  acc={acc*100:.2f}%  MIN={mn*100:.1f}% ===")
    print("  " + "  ".join(f"{INT_TO_PHASE[i]} {r[i]*100:.1f}%" for i in range(4)))
    for i in range(4):
        print("   ", "  ".join(f"{cm[i, j]:5d}" for j in range(4)))
    return obj, mn, acc, r


def main():
    y, nid, ts, frac, p4, pa, pr = load()
    night_order = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
                   for n in sorted(set(nid))]
    Pbase = dict(y=y, nid=nid, ts=ts, frac=frac, p4=p4, pa=pa, pr=pr,
                 pos_prior=build_pos_prior(y, frac), li_ld=log_init_ld(y),
                 night_order=night_order)
    print(f"nights={len(set(nid))} dist={dict(Counter(y.tolist()))}")

    # anchor = cascade default
    anchor = dict(DEFAULT)
    report(Pbase, anchor, "ANCHOR (cascade default tau_a=tau_r=0.40)")

    print("\n--- random search ---", flush=True)
    bobj, bmn, bacc, br, bcfg = random_search(Pbase, n=2200, seed=1)
    print("\n--- coordinate ascent from best random ---", flush=True)
    bcfg = coord_ascent(Pbase, bcfg, rounds=5)
    report(Pbase, bcfg, "BEST (random+coord)")

    # also coord-ascent from the anchor to be safe
    print("\n--- coordinate ascent from anchor ---", flush=True)
    acfg = coord_ascent(Pbase, dict(DEFAULT), rounds=5)
    report(Pbase, acfg, "BEST-from-anchor")

    # pick the better of the two
    o1 = evaluate(Pbase, bcfg)[0][0]
    o2 = evaluate(Pbase, acfg)[0][0]
    final = bcfg if o1 >= o2 else acfg
    (obj, mn, acc, r), _ = report(Pbase, final, "FINAL CHOICE")
    out = dict(final)
    out["_meta"] = dict(cache="oof_v2.npz", min_recall=float(mn),
                        overall_acc=float(acc),
                        recall=dict(awake=float(r[0]), light=float(r[1]),
                                    deep=float(r[2]), rem=float(r[3])),
                        objective="min_recall + 0.5*acc if min>=0.70",
                        note="OOF threshold-tuned (mildly optimistic)")
    json.dump(out, open(HERE / "best_decode.json", "w"), indent=2)
    print(f"\nsaved -> {HERE/'best_decode.json'}")


if __name__ == "__main__":
    main()
