"""Fit + evaluate the duration-aware decoders on OOF arrays (full-OOF tuned).

Three decoders compared against the v2 cascade baseline:
  - viterbi4 : 4-state standard Viterbi, gate-blended emissions (geometric dwell)
  - hsmm     : 4-state HSMM with NB or empirical duration model

Params (emission temp, gate weight, prior alpha, duration weight, Dmax, dur mode)
are searched by coordinate ascent on the SAME objective as search.py
(min-recall, then +0.5*acc once min>=0.70). This is full-OOF tuned => mildly
optimistic; nested_cv.py quantifies the gap on the winner.

Run: OMP_NUM_THREADS=4 python3 run.py
"""
import sys, json, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hsmm as H

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load():
    d = np.load(ROOT / "dataset_aug.npz", allow_pickle=True)
    y, nid, ts = d["y"], d["night_ids"], d["timestamps"]
    fn = list(d["feature_names"])
    frac = np.nan_to_num(d["X"][:, fn.index("fraction_of_night")])
    z = np.load(ROOT / "oof_v2.npz")
    return y, nid, ts, frac, z["p4"], z["pa"], z["pr"]


def make_P(y, nid, ts, frac, p4, pa, pr):
    order = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
             for n in sorted(set(nid.tolist()))]
    return dict(y=y, nid=nid, ts=ts, frac=frac, p4=p4, pa=pa, pr=pr, order=order)


def fit_params(Ptr, Dmax, dur_mode):
    """Fit transition / init / pos-prior / duration from TRAIN windows only."""
    y, order, frac = Ptr["y"], Ptr["order"], Ptr["frac"]
    counts = H.fit_transition(y, order)
    return dict(
        log_trans_full=H.trans_full(counts),
        log_trans_nd=H.trans_nodiag(counts),
        log_init=H.fit_init(y, order),
        pos_prior=H.fit_pos_prior(y, frac),
        log_dur=H.fit_duration_logpmf(y, order, Dmax, mode=dur_mode),
        Dmax=Dmax,
    )


def decode_all(P, fp, cfg, decoder):
    pred = np.zeros(len(P["y"]), int)
    for idx in P["order"]:
        log_em = H.build_emissions(P["p4"][idx], P["pa"][idx], P["pr"][idx],
                                   cfg["gate_w"], cfg["temp"],
                                   cfg["adaptive_gate"], mode=cfg["em_mode"],
                                   aw_boost=cfg["aw_boost"],
                                   rem_boost=cfg["rem_boost"])
        log_em = H.apply_pos_prior(log_em, P["frac"][idx], fp["pos_prior"],
                                   cfg["prior_alpha"])
        if decoder == "viterbi4":
            path = H.viterbi4(log_em, fp["log_trans_full"], fp["log_init"])
        else:
            path = H.hsmm_decode(log_em, fp["log_trans_nd"], fp["log_init"],
                                 fp["log_dur"], fp["Dmax"], cfg["dur_w"])
        pred[idx] = path
    return pred


def evalc(P, cfg, decoder, dur_mode):
    fp = fit_params(P, cfg["Dmax"], dur_mode)
    yp = decode_all(P, fp, cfg, decoder)
    r, cm = H.recalls(P["y"], yp)
    acc = (P["y"] == yp).mean()
    return H.objective(r, acc), r, acc, yp, cm


DEFAULT = dict(gate_w=1.0, temp=1.0, prior_alpha=0.0, dur_w=1.0,
               Dmax=60, adaptive_gate=False, em_mode="gate_prob",
               aw_boost=1.0, rem_boost=1.0)

GRID = {
    "gate_w": [0.5, 1.0, 1.5, 2.0, 3.0, 5.0],
    "temp": [0.5, 0.7, 0.85, 1.0, 1.25, 1.5],
    "prior_alpha": [0.0, 0.25, 0.5, 0.75],
    "dur_w": [0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
    "Dmax": [30, 45, 60],
    "adaptive_gate": [False, True],
    "em_mode": ["blend", "gate_prob"],
    "aw_boost": [0.8, 1.0, 1.3, 1.6, 2.0, 2.5],
    "rem_boost": [0.8, 1.0, 1.3, 1.6, 2.0, 2.5],
}


def coord_ascent(P, decoder, dur_mode, cfg=None, rounds=4, verbose=True):
    cfg = dict(DEFAULT) if cfg is None else dict(cfg)
    best = evalc(P, cfg, decoder, dur_mode)[0]
    keys = list(GRID)
    if decoder == "viterbi4":
        keys = [k for k in keys if k not in ("dur_w", "Dmax")]
    for rd in range(rounds):
        improved = False
        for k in keys:
            for v in GRID[k]:
                c2 = dict(cfg); c2[k] = v
                o = evalc(P, c2, decoder, dur_mode)[0]
                if o > best + 1e-9:
                    best = o; cfg = c2; improved = True
        if verbose:
            o, r, acc, _, _ = evalc(P, cfg, decoder, dur_mode)
            print(f"  [{decoder}/{dur_mode}] round {rd}: obj={o:.4f} "
                  f"min={r.min()*100:.1f} acc={acc*100:.2f}", flush=True)
        if not improved:
            break
    return cfg


def report(P, cfg, decoder, dur_mode, label):
    o, r, acc, yp, cm = evalc(P, cfg, decoder, dur_mode)
    print(f"\n=== {label}  acc={acc*100:.2f}%  MIN={r.min()*100:.1f}% ===")
    print("  " + "  ".join(f"{H.INT_TO_PHASE[i]} {r[i]*100:.1f}%" for i in range(4)))
    for i in range(4):
        print("   ", "  ".join(f"{cm[i, j]:5d}" for j in range(4)))
    return o, r, acc, cfg


def main():
    y, nid, ts, frac, p4, pa, pr = load()
    P = make_P(y, nid, ts, frac, p4, pa, pr)
    print(f"nights={len(P['order'])} windows={len(y)} dist={np.bincount(y).tolist()}",
          flush=True)

    results = {}

    # baseline reference (v2 nested-CV honest numbers, for context)
    print("\n[REF] v2 cascade nested-CV honest: acc=75.5 min=73.0 "
          "(A73.0 L73.2 D84.0 R73.0)")

    for decoder, dur_mode in [("viterbi4", "nb"), ("hsmm", "nb"), ("hsmm", "hist")]:
        t0 = time.time()
        print(f"\n--- coord ascent: {decoder} / dur={dur_mode} ---", flush=True)
        cfg = coord_ascent(P, decoder, dur_mode, rounds=5)
        o, r, acc, cfg = report(P, cfg, decoder, dur_mode,
                                 f"BEST {decoder}/{dur_mode}")
        results[f"{decoder}_{dur_mode}"] = dict(
            cfg=cfg, obj=float(o), acc=float(acc),
            recall={H.INT_TO_PHASE[i]: float(r[i]) for i in range(4)},
            min_recall=float(r.min()))
        print(f"  ({time.time()-t0:.0f}s)")

    json.dump(results, open(HERE / "fulloof_results.json", "w"), indent=2)
    print(f"\nsaved -> {HERE/'fulloof_results.json'}")

    # pick winner by objective
    win = max(results, key=lambda k: results[k]["obj"])
    print(f"\nWINNER (full-OOF): {win}  obj={results[win]['obj']:.4f} "
          f"min={results[win]['min_recall']*100:.1f} acc={results[win]['acc']*100:.2f}")


if __name__ == "__main__":
    main()
