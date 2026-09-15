"""Robustness check: is the winner a knife-edge, or a real basin?

A search this aggressive on a fixed set of out-of-fold predictions can land on
a spike that only exists because of where these 78 nights happen to fall. Two
tests:

  A. one-at-a-time: move each continuous parameter by +-5% and +-12% (entry
     bonuses by an absolute step) and see how far the objective drops.
  B. isotropic jitter: 200 random neighbours at 5% and 10% scale; report the
     median and the 10th percentile. A spike shows a median far below the
     centre; a basin keeps the median close.

It also refits the comparison on night-level splits: mean per-night kappa on
two halves of the nights, to see whether the gain is carried by a few nights.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

import research as R
import joint_lib as J
from harness import Config, decode_all, score, STAGES
from joint_02_refine import to_cfg

HERE = Path(__file__).resolve().parent


def perturb_axes(cfg: Config):
    out = []
    for k in J.SPACE:
        v = getattr(cfg, k)
        for f in (0.88, 0.95, 1.05, 1.12):
            nv = v * f if v != 0 else (f - 1.0) * 0.1
            out.append((f"{k}x{f}", replace(cfg, **{k: float(nv)})))
    for i, name in enumerate(STAGES):
        for f in (0.9, 1.1):
            ds = list(cfg.diag_scale)
            ds[i] = float(ds[i] * f)
            out.append((f"diag[{name}]x{f}", replace(cfg, diag_scale=tuple(ds))))
        for dlt in (-0.15, 0.15):
            eb = list(cfg.entry_bonus)
            eb[i] = float(eb[i] + dlt)
            out.append((f"entry[{name}]{dlt:+.2f}", replace(cfg, entry_bonus=tuple(eb))))
    return out


def night_kappa(cfg: Config) -> np.ndarray:
    d = R.data()
    lt, li, pp = R.decoder_arrays()
    pred = decode_all(d, cfg, lt, li, pp)
    ks = []
    for idx in d.order:
        y, p = d.y[idx], pred[idx]
        cm = np.zeros((4, 4))
        for a, b in zip(y, p):
            cm[a, b] += 1
        n = cm.sum()
        acc = float(np.trace(cm) / n)
        pe = float((cm.sum(0) * cm.sum(1)).sum()) / (n * n)
        ks.append((acc - pe) / (1 - pe) if abs(1 - pe) > 1e-12 else np.nan)
    return np.array(ks)


def main():
    f = HERE / (sys.argv[1] if len(sys.argv) > 1 else "joint_refined.json")
    cfg = to_cfg(json.loads(f.read_text())[0]["config"])
    base = R.baseline_config()
    r0 = R.evaluate(cfg)
    rb = R.evaluate(base)
    print("winner  :", J.fmt(r0))
    print("        ", J.cfg_brief(cfg))
    print("baseline:", J.fmt(rb))

    # A. one-at-a-time
    names, cfgs = zip(*perturb_axes(cfg))
    res = J.pmap(list(cfgs))
    drops = sorted(zip(names, [r["objective"] - r0["objective"] for r in res],
                       [r["min_recall"] for r in res]), key=lambda x: x[1])
    print("\nA. one-at-a-time, worst 12 (delta objective vs winner):")
    for n, dl, mr in drops[:12]:
        print(f"   {n:24s} {dl:+.4f}  min_rec={mr*100:.1f}")
    surv = sum(1 for _, dl, _ in drops if r0["objective"] + dl > rb["objective"])
    print(f"   {surv}/{len(drops)} single-axis perturbations still beat baseline "
          f"({rb['objective']:.4f})")

    # B. isotropic neighbourhood
    rng = np.random.default_rng(99)
    for sc in (0.05, 0.10):
        nb = [J.jitter(cfg, rng, sc) for _ in range(120)]
        rr = J.pmap(nb)
        objs = np.array([x["objective"] for x in rr])
        # Split the two failure modes apart: does the KAPPA gain survive the
        # perturbation, and separately, how often does the move fall through
        # the min_recall gate? A gate trip costs a flat 1.0 and hides
        # everything else.
        raw = np.array([x["kappa"] - 0.015 * x["structure_err"] for x in rr])
        mr = np.array([x["min_recall"] for x in rr])
        gate = (mr < 0.7246).mean()
        print(f"\nB. jitter scale {sc:.2f}: objective median={np.median(objs):.4f} "
              f"p10={np.percentile(objs, 10):.4f} beat_baseline={(objs > rb['objective']).mean()*100:.0f}%")
        print(f"   gate-free (kappa - struct): median={np.median(raw):.4f} "
              f"p10={np.percentile(raw, 10):.4f} p90={np.percentile(raw, 90):.4f} "
              f"| above baseline {(raw > rb['objective']).mean()*100:.0f}% "
              f"| trips min_recall gate {gate*100:.0f}% (min_rec p10={np.percentile(mr,10)*100:.1f})")

    # C. per-night
    kw, kb = night_kappa(cfg), night_kappa(base)
    dif = kw - kb
    print(f"\nC. per-night kappa: winner {np.mean(kw):.4f} vs baseline {np.mean(kb):.4f}; "
          f"improved on {int((dif > 0).sum())}/{len(dif)} nights, "
          f"median delta {np.median(dif):+.4f}")
    h = len(dif) // 2
    print(f"   split-half mean delta: {np.mean(dif[:h]):+.4f} / {np.mean(dif[h:]):+.4f}")
    print("   recall:", {k: round(v, 4) for k, v in r0["recall"].items()})
    print("   bouts pred:", {k: round(v, 2) for k, v in r0["bouts_pred"].items()})
    print("   bouts true:", {k: round(v, 2) for k, v in r0["bouts_truth"].items()})


if __name__ == "__main__":
    main()
