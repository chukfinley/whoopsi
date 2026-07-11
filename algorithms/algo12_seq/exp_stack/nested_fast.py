"""Fast honest nested-CV for the stack. Same protocol as exp_decode/nested_cv.py
but with a lean tuner (small random seed + 2 coord rounds over a reduced grid)
so it completes inside one background window. The decode itself is identical to
the v2 cascade; only the per-fold search budget is trimmed.

Run:  OMP_NUM_THREADS=4 python3 nested_fast.py <pmeta_lr|pmeta_lgb>
"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exp_decode"))
import search as s
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INT = s.INT_TO_PHASE

# trimmed coord-ascent grid (coarser steps, fewer params) for speed
CONT = {
    "tau_a": (0.32, 0.60, 0.02), "tau_r": (0.30, 0.56, 0.02),
    "ld_self": (1.0, 2.0, 0.1), "gain_d": (0.9, 1.4, 0.05),
    "prior_alpha": (0.0, 1.0, 0.1),
}
DISC = {"bridge_L": [0, 1, 2, 3], "rem_bridge_L": [0, 1, 2],
        "deep_floor": [2, 3, 4, 5], "rem_floor": [2, 3, 4]}


def coord_ascent_fast(P, cfg, rounds=2):
    best = s.evaluate(P, cfg)[0][0]
    for _ in range(rounds):
        improved = False
        for k, (lo, hi, st) in CONT.items():
            for v in np.arange(lo, hi + 1e-9, st):
                c2 = dict(cfg); c2[k] = float(v)
                o = s.evaluate(P, c2)[0][0]
                if o > best + 1e-9:
                    best, cfg, improved = o, c2, True
        for k, vals in DISC.items():
            for v in vals:
                c2 = dict(cfg); c2[k] = v
                o = s.evaluate(P, c2)[0][0]
                if o > best + 1e-9:
                    best, cfg, improved = o, c2, True
        if not improved:
            break
    return cfg


def make_P(pmeta, y, nid, ts, frac):
    night_order = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
                   for n in sorted(set(nid))]
    return dict(y=y, nid=nid, ts=ts, frac=frac, p4=pmeta, pa=pmeta[:, 0], pr=pmeta[:, 3],
                pos_prior=s.build_pos_prior(y, frac), li_ld=s.log_init_ld(y),
                night_order=night_order)


def subset_P(Pb, mask):
    nid = Pb["nid"][mask]; y = Pb["y"][mask]; ts = Pb["ts"][mask]
    frac = Pb["frac"][mask]; p4 = Pb["p4"][mask]; pa = Pb["pa"][mask]; pr = Pb["pr"][mask]
    night_order = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
                   for n in sorted(set(nid))]
    return dict(y=y, nid=nid, ts=ts, frac=frac, p4=p4, pa=pa, pr=pr,
                pos_prior=s.build_pos_prior(y, frac), li_ld=s.log_init_ld(y),
                night_order=night_order)


def tune(Ptr, seed):
    # tiny random seed (60) then coarse coord-ascent from best + from anchor
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(60):
        c = dict(s.DEFAULT)
        c["tau_a"] = float(rng.uniform(0.34, 0.58))
        c["tau_r"] = float(rng.uniform(0.32, 0.54))
        c["bridge_L"] = int(rng.integers(0, 4)); c["rem_bridge_L"] = int(rng.integers(0, 3))
        c["gain_d"] = float(rng.uniform(0.9, 1.4)); c["prior_alpha"] = float(rng.uniform(0, 1))
        c["ld_self"] = float(rng.uniform(1.0, 2.0))
        o = s.evaluate(Ptr, c)[0][0]
        if best is None or o > best[0]:
            best = (o, c)
    c1 = coord_ascent_fast(Ptr, best[1], rounds=2)
    c2 = coord_ascent_fast(Ptr, dict(s.DEFAULT), rounds=2)
    return c1 if s.evaluate(Ptr, c1)[0][0] >= s.evaluate(Ptr, c2)[0][0] else c2


def main():
    key = sys.argv[1] if len(sys.argv) > 1 else "pmeta_lr"
    d = np.load(ROOT / "dataset_aug.npz", allow_pickle=True)
    y, nid, ts, fn = d["y"], d["night_ids"], d["timestamps"], list(d["feature_names"])
    frac = np.nan_to_num(d["X"][:, fn.index("fraction_of_night")], nan=0.0)
    pmeta = np.load(HERE / "meta_oof.npz")[key]
    Pb = make_P(pmeta, y, nid, ts, frac)

    pred = np.full(len(y), -1, int)
    for k, (tr, te) in enumerate(GroupKFold(5).split(y, y, nid)):
        trm = np.zeros(len(y), bool); trm[tr] = True
        tem = np.zeros(len(y), bool); tem[te] = True
        cfg = tune(subset_P(Pb, trm), seed=k)
        Pte = s.prep(subset_P(Pb, tem), cfg["ld_self"])
        yp = s.decode(Pte, cfg)
        pred[te] = yp
        r, _ = s.recalls(Pte["y"], yp)
        print(f"fold {k}: min={r.min()*100:.1f} acc={(Pte['y']==yp).mean()*100:.2f} "
              f"A{r[0]*100:.0f} L{r[1]*100:.0f} D{r[2]*100:.0f} R{r[3]*100:.0f}", flush=True)

    r, _ = s.recalls(y, pred)
    acc = (y == pred).mean()
    print(f"\n=== NESTED-CV STACK ({key})  acc={acc*100:.2f}%  MIN={r.min()*100:.1f}% ===", flush=True)
    print("  " + "  ".join(f"{INT[i]} {r[i]*100:.1f}%" for i in range(4)), flush=True)
    json.dump(dict(key=key, overall_acc=float(acc), min_recall=float(r.min()),
                   recall={INT[i]: float(r[i]) for i in range(4)}),
              open(HERE / f"nested_fast_{key}.json", "w"), indent=2)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
