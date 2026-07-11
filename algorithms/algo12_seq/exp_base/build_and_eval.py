"""Assemble best base4 + gate OOFs (single best OR soft-vote ensembles), then
evaluate through the FROZEN v2 decode (models/decode_v2.json) and a coord-ascent
re-tune (exp_decode/search.py). Reports per-class recall, overall, min-recall vs
the v2 champion, plus gate AUC before/after.

Run: OMP_NUM_THREADS=4 python3 build_and_eval.py
"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # algorithms
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exp_decode"))
import common as C
import search as S
from sklearn.metrics import roc_auc_score

HERE = C.HERE
ROOT = C.ROOT
V2_CFG = json.load(open(ROOT / "models" / "decode_v2.json"))


def softvote(oof_npz, names):
    z = np.load(oof_npz)
    return np.mean([z[n] for n in names], axis=0)


def softvote4(names):
    z = np.load(HERE / "base4_oof.npz")
    p = np.mean([z[n].astype(np.float64) for n in names], axis=0)
    return p / np.maximum(p.sum(1, keepdims=True), 1e-10)


def eval_config(y, nid, ts, frac, p4, pa, pr, label):
    night_order = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
                   for n in sorted(set(nid))]
    Pbase = dict(y=y, nid=nid, ts=ts, frac=frac, p4=p4, pa=pa, pr=pr,
                 pos_prior=S.build_pos_prior(y, frac), li_ld=S.log_init_ld(y),
                 night_order=night_order)
    # (1) frozen v2 decode
    cfg_v2 = {k: v for k, v in V2_CFG.items() if not k.startswith("_")}
    (obj1, mn1, acc1, r1), _ = S.evaluate(Pbase, cfg_v2)
    # (2) coord-ascent re-tune from v2 anchor + default anchor, keep better
    c_a = S.coord_ascent(Pbase, dict(cfg_v2), rounds=6)
    c_b = S.coord_ascent(Pbase, dict(S.DEFAULT), rounds=6)
    o_a = S.evaluate(Pbase, c_a)[0][0]
    o_b = S.evaluate(Pbase, c_b)[0][0]
    cfg_rt = c_a if o_a >= o_b else c_b
    (obj2, mn2, acc2, r2), _ = S.evaluate(Pbase, cfg_rt)
    print(f"\n### {label}")
    print(f"  v2-decode (frozen): acc={acc1*100:.2f} min={mn1*100:.1f} "
          f"A{r1[0]*100:.1f} L{r1[1]*100:.1f} D{r1[2]*100:.1f} R{r1[3]*100:.1f}")
    print(f"  re-tuned decode:    acc={acc2*100:.2f} min={mn2*100:.1f} "
          f"A{r2[0]*100:.1f} L{r2[1]*100:.1f} D{r2[2]*100:.1f} R{r2[3]*100:.1f}")
    return dict(label=label,
                v2decode=dict(acc=float(acc1), min=float(mn1),
                              recall=[float(x) for x in r1]),
                retuned=dict(acc=float(acc2), min=float(mn2),
                             recall=[float(x) for x in r2], cfg=cfg_rt))


def main():
    X, y, nid, ts, fn = C.load()
    frac = X[:, fn.index("fraction_of_night")]

    gar = json.load(open(HERE / "gate_awake_results.json"))
    grr = json.load(open(HERE / "gate_rem_results.json"))
    b4r = json.load(open(HERE / "base4_results.json"))

    def topk(res, key, k):
        return [n for n, _ in sorted(res.items(),
                key=lambda kv: kv[1][key[0]] + kv[1][key[1]], reverse=True)[:k]]

    best_a = topk(gar, ("ovr", "vslight"), 1)[0]
    best_r = topk(grr, ("ovr", "vslight"), 1)[0]
    best_4 = topk(b4r, ("macro", "ld"), 1)[0]
    ens_a = topk(gar, ("ovr", "vslight"), 3)
    ens_r = topk(grr, ("ovr", "vslight"), 3)
    ens_4 = topk(b4r, ("macro", "ld"), 3)
    print(f"best awake gate: {best_a}  ens: {ens_a}")
    print(f"best rem   gate: {best_r}  ens: {ens_r}")
    print(f"best base4:      {best_4}  ens: {ens_4}")

    za = np.load(HERE / "gate_awake_oof.npz")
    zr = np.load(HERE / "gate_rem_oof.npz")

    # ---- gate AUC table (v2 vs best-single vs soft-vote-ensemble) ----
    v2 = np.load(ROOT / "oof_v2.npz")
    def auc_row(p, tgt):
        ovr, vl = C.gate_aucs(y, p, tgt)
        return round(ovr, 4), round(vl, 4)
    print("\n=== GATE AUC (ovr, vsLight) ===")
    print(f"  awake v2:        {auc_row(v2['pa'], 0)}")
    print(f"  awake best:      {auc_row(za[best_a], 0)}")
    pa_ens = softvote(HERE / 'gate_awake_oof.npz', ens_a)
    print(f"  awake ensemble:  {auc_row(pa_ens, 0)}  ({ens_a})")
    print(f"  rem   v2:        {auc_row(v2['pr'], 3)}")
    print(f"  rem   best:      {auc_row(zr[best_r], 3)}")
    pr_ens = softvote(HERE / 'gate_rem_oof.npz', ens_r)
    print(f"  rem   ensemble:  {auc_row(pr_ens, 3)}  ({ens_r})")

    # ---- candidate emission sets ----
    z4 = np.load(HERE / "base4_oof.npz")
    p4_best = z4[best_4].astype(np.float64)
    p4_best = p4_best / np.maximum(p4_best.sum(1, keepdims=True), 1e-10)
    p4_ens = softvote4(ens_4)

    out = {"gate_auc": {
        "awake": {"v2": auc_row(v2['pa'], 0), "best": auc_row(za[best_a], 0),
                  "ensemble": auc_row(pa_ens, 0)},
        "rem": {"v2": auc_row(v2['pr'], 3), "best": auc_row(zr[best_r], 3),
                "ensemble": auc_row(pr_ens, 3)}},
        "choices": {"awake": best_a, "rem": best_r, "base4": best_4,
                    "ens_a": ens_a, "ens_r": ens_r, "ens_4": ens_4},
        "evals": []}

    # config A: best singles
    out["evals"].append(eval_config(y, nid, ts, frac, p4_best, za[best_a],
                                    zr[best_r], "best-singles"))
    # config B: ensemble everything
    out["evals"].append(eval_config(y, nid, ts, frac, p4_ens, pa_ens, pr_ens,
                                    "ensemble-all"))
    # config C: ensemble gates + best base4 (gates are what cascade keys on)
    out["evals"].append(eval_config(y, nid, ts, frac, p4_best, pa_ens, pr_ens,
                                    "ens-gates+best-base4"))

    json.dump(out, open(HERE / "eval_summary.json", "w"), indent=2)
    # cache best emission set (decide later which by min-recall)
    np.savez_compressed(HERE / "oof_base_best.npz",
                        p4=p4_best.astype(np.float32),
                        pa=za[best_a].astype(np.float32),
                        pr=zr[best_r].astype(np.float32),
                        pa_ens=pa_ens.astype(np.float32),
                        pr_ens=pr_ens.astype(np.float32),
                        p4_ens=p4_ens.astype(np.float32))
    print("\nsaved eval_summary.json + oof_base_best.npz")


if __name__ == "__main__":
    main()
