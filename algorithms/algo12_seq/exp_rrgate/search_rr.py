"""Run the decode search (exp_decode/search.py engine) on each RR-gate OOF.

For each variant:
  1. evaluate the v2 champion decode config (models/decode_v2.json) on the NEW OOF
  2. coord_ascent from the v2 config
  3. random_search + coord_ascent (fresh)
  4. keep the best by the search objective (min_recall + 0.5*acc if min>=0.70)

Reports per-class recall / overall / min-recall and DELTA vs the v2 baseline
(decode_v2.json on oof_v2.npz).
"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
SEQ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SEQ / "exp_decode"))
import search as S  # noqa: E402

HERE = Path(__file__).resolve().parent
V2CFG = json.load(open(SEQ / "models" / "decode_v2.json"))


def make_P(cache_path):
    d = np.load(SEQ / "dataset_aug.npz", allow_pickle=True)
    X = np.nan_to_num(d["X"].astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    y, nid, ts = d["y"], d["night_ids"], d["timestamps"]
    fn = list(d["feature_names"])
    frac = X[:, fn.index("fraction_of_night")]
    z = np.load(cache_path)
    no = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
          for n in sorted(set(nid))]
    return dict(y=y, nid=nid, ts=ts, frac=frac, p4=z["p4"], pa=z["pa"], pr=z["pr"],
                pos_prior=S.build_pos_prior(y, frac), li_ld=S.log_init_ld(y),
                night_order=no)


def evalcfg(P, cfg):
    (obj, mn, acc, r), _ = S.evaluate(P, cfg)
    return obj, mn, acc, r


def search_one(cache_path, seed=1):
    P = make_P(cache_path)
    # 1) v2 config as-is on new OOF
    o_v2 = evalcfg(P, V2CFG)
    # 2) coord ascent from v2 config
    cfg_cv2 = S.coord_ascent(P, dict(V2CFG), rounds=5)
    o_cv2 = evalcfg(P, cfg_cv2)
    # 3) random + coord
    best = S.random_search(P, n=1500, seed=seed)
    cfg_rc = S.coord_ascent(P, best[4], rounds=5)
    o_rc = evalcfg(P, cfg_rc)
    # pick best of the tuned configs by objective
    cands = [(o_cv2[0], cfg_cv2, o_cv2), (o_rc[0], cfg_rc, o_rc)]
    cands.sort(key=lambda t: t[0], reverse=True)
    _, best_cfg, best_o = cands[0]
    return dict(v2asis=o_v2, best=best_o, best_cfg=best_cfg)


def fmt(o):
    obj, mn, acc, r = o
    return dict(awake=round(r[0]*100, 1), light=round(r[1]*100, 1),
                deep=round(r[2]*100, 1), rem=round(r[3]*100, 1),
                overall=round(acc*100, 2), min_recall=round(mn*100, 1))


def main():
    variants = ["base", "rr_z", "rr_top", "rr_all"]
    # v2 true baseline (decode_v2 on oof_v2)
    Pv2 = make_P(SEQ / "oof_v2.npz")
    base_o = evalcfg(Pv2, V2CFG)
    out = {"v2_baseline": fmt(base_o)}
    print("V2 baseline (decode_v2 on oof_v2):", out["v2_baseline"], flush=True)
    for v in variants:
        cache = HERE / f"oof_{v}.npz"
        if not cache.exists():
            print(f"skip {v} (no cache)"); continue
        print(f"\n##### searching variant {v} #####", flush=True)
        res = search_one(cache)
        out[v] = {"v2cfg_on_oof": fmt(res["v2asis"]),
                  "best": fmt(res["best"]),
                  "best_cfg": res["best_cfg"]}
        bo = out[v]["best"]
        print(f">>> {v} BEST: {bo}  (v2 min={out['v2_baseline']['min_recall']})",
              flush=True)
    json.dump(out, open(HERE / "search_results.json", "w"), indent=2)
    print("\nsaved search_results.json")


if __name__ == "__main__":
    main()
