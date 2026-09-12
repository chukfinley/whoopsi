"""Apples-to-apples: algo12_v3 vs Zepp's native library vs the trivial baseline.

Both are scored the same way — 4-stage agreement with Whoop's own hypnogram on the
nights both can see. algo12 numbers are out-of-fold (GroupKFold by night), read from
`oof_v2.npz` and decoded with the production v3 decoder, so no night scores itself.

    python3 algorithms/algo12_seq/compare_vs_zepp.py [--zepp data/zepp_out.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import decode_v3 as H  # noqa: E402
from build_decode_v3 import decode_all, ewma_sym, night_order  # noqa: E402

INT = {0: "awake", 1: "light", 2: "deep", 3: "rem"}


def kappa(conf: np.ndarray) -> float:
    n = conf.sum()
    if n == 0:
        return 0.0
    po = np.trace(conf) / n
    pe = (conf.sum(0) * conf.sum(1)).sum() / (n * n)
    return float((po - pe) / (1 - pe)) if pe < 1 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zepp", default="data/zepp_out.json")
    args = ap.parse_args()

    d = np.load(HERE / "dataset_aug.npz", allow_pickle=True)
    y, nid, ts, dates = d["y"], d["night_ids"], d["timestamps"], list(d["dates"])
    fn = list(d["feature_names"])
    frac = np.nan_to_num(d["X"][:, fn.index("fraction_of_night")])
    z = np.load(HERE / "oof_v2.npz")
    p4, pa, pr = z["p4"], z["pa"], z["pr"]

    cfg = json.load(open(HERE / "models" / "decode_v3.json"))
    fp = dict(np.load(HERE / "models" / "decode_v3.npz"))
    order = night_order(nid, ts)
    alpha = cfg.get("rem_smooth_alpha", 0.0)
    if alpha:
        pr = pr.copy()
        for idx in order:
            pr[idx] = ewma_sym(pr[idx], alpha)
    pred = decode_all(order, p4, pa, pr, frac, cfg, {k: fp[k] for k in fp})

    # per-night algo12 scores
    algo12 = {}
    for idx in order:
        night = dates[nid[idx][0]]
        conf = np.zeros((4, 4), int)
        for t, p in zip(y[idx], pred[idx]):
            conf[t, p] += 1
        algo12[night] = (np.trace(conf) / conf.sum() * 100, kappa(conf), int(conf.sum()), conf)

    zepp = {n["date"]: n for n in json.load(open(args.zepp))["nights"]}
    both = sorted(set(algo12) & set(zepp))
    print(f"nights scored by both: {len(both)}\n")

    conf_a = np.zeros((4, 4), int)
    for n in both:
        conf_a += algo12[n][3]
    # Whoop label mix on those nights = the "always light" baseline
    support = conf_a.sum(1)
    baseline = support.max() / support.sum() * 100

    def wavg(vals, weights):
        w = sum(weights)
        return sum(v * x for v, x in zip(vals, weights)) / w if w else 0.0

    z_acc = wavg([zepp[n]["accuracy_hr_stage"] for n in both],
                 [zepp[n]["scored_minutes_hr_stage"] for n in both])
    z_kap = wavg([zepp[n]["kappa_hr_stage"] for n in both],
                 [zepp[n]["scored_minutes_hr_stage"] for n in both])
    z_full = wavg([zepp[n]["accuracy"] for n in both],
                  [zepp[n]["scored_minutes"] for n in both])
    a_acc = wavg([algo12[n][0] for n in both], [algo12[n][2] for n in both])
    a_kap = wavg([algo12[n][1] for n in both], [algo12[n][2] for n in both])

    print(f"{'':28} {'acc':>7} {'kappa':>7}")
    print(f"{'always-light baseline':28} {baseline:7.1f} {0.0:7.2f}")
    print(f"{'Zepp full pipeline':28} {z_full:7.1f} {'-':>7}")
    print(f"{'Zepp window-locked stager':28} {z_acc:7.1f} {z_kap:7.2f}")
    print(f"{'algo12_v3 (OOF)':28} {a_acc:7.1f} {a_kap:7.2f}")

    rec = np.array([conf_a[i, i] / conf_a[i].sum() if conf_a[i].sum() else 0 for i in range(4)])
    print("\nalgo12 recall per stage: " + "  ".join(f"{INT[i]} {rec[i]*100:.1f}%" for i in range(4)))
    print("Whoop label mix:         " +
          "  ".join(f"{INT[i]} {support[i]/support.sum()*100:.1f}%" for i in range(4)))

    print("\nper night (algo12 / zepp window-locked):")
    for n in both:
        print(f"  {n}  {algo12[n][0]:5.1f}%  /  {zepp[n]['accuracy_hr_stage']:5.1f}%")


if __name__ == "__main__":
    main()
