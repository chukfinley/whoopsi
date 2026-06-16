"""Ablation: revert each winning knob back to the anchor value, one at a time,
and measure the drop. The knob whose reversion costs the most min-recall (and
accuracy) is the single biggest contributor.
"""
import json
from pathlib import Path
import numpy as np
import search as s

HERE = Path(__file__).resolve().parent


def main():
    y, nid, ts, frac, p4, pa, pr = s.load("oof_v2.npz")
    no = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
          for n in sorted(set(nid))]
    P = dict(y=y, nid=nid, ts=ts, frac=frac, p4=p4, pa=pa, pr=pr,
             pos_prior=s.build_pos_prior(y, frac), li_ld=s.log_init_ld(y),
             night_order=no)

    best = json.load(open(HERE / "best_decode.json"))
    best = {k: v for k, v in best.items() if not k.startswith("_")}
    full = dict(s.DEFAULT); full.update(best)

    (obj, mn, acc, r), _ = s.evaluate(P, full)
    print(f"BEST          min={mn*100:.1f} acc={acc*100:.2f}  "
          f"A{r[0]*100:.0f} L{r[1]*100:.0f} D{r[2]*100:.0f} R{r[3]*100:.0f}")
    print("revert-to-anchor ablations (cost = BEST minus reverted):")
    rows = []
    for k in best:
        if full[k] == s.DEFAULT[k]:
            continue
        c2 = dict(full); c2[k] = s.DEFAULT[k]
        (o2, m2, a2, r2), _ = s.evaluate(P, c2)
        rows.append((mn - m2, acc - a2, k, full[k], s.DEFAULT[k], m2, a2, r2))
    rows.sort(key=lambda x: -(x[0] + 0.3 * x[1]))
    for dmn, dacc, k, bv, av, m2, a2, r2 in rows:
        print(f"  revert {k:12s} {bv}->{av}:  min {m2*100:.1f} (Δ{-dmn*100:+.1f}) "
              f"acc {a2*100:.2f} (Δ{-dacc*100:+.2f})  "
              f"A{r2[0]*100:.0f} L{r2[1]*100:.0f} D{r2[2]*100:.0f} R{r2[3]*100:.0f}")


if __name__ == "__main__":
    main()
