"""Enhanced comparison — the effect of feeding Whoop-derived stage probabilities
into Zepp's real algorithm, vs baseline vs algo12.

Modes (all scored vs Whoop deep-dive GT, honest: uses algo12 OUT-OF-FOLD probs):
  zepp_baseline : full pipeline, no probs   (Zepp's own staging from HR+activity)
  zepp_deep     : inject Whoop deep-prob into algo-record byte5 (deepProb)
  hybrid        : zepp_deep for deep/light + algo12 REM/Awake overlay
  algo12        : algo12 per-window argmax (reference; decoded champion = 76.9%)

Writes web/compare_data.json for the dashboard.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bridge"))
sys.path.insert(0, "/home/user/git/whoop/algorithms")
from zepp_native import ZeppNative, MODE_TO_STAGE                 # noqa
from algo_zepp.prep_zepp_v2 import prepare_night                 # noqa
from algo_zepp.prep_whoop_to_zepp import load_sensor_df          # noqa
from algo_zepp.run_zepp_hr_eval import deep_dive_dates           # noqa

A12 = Path("/home/user/git/whoop/algorithms/algo12_seq")
RENDER = ("awake", "light", "deep", "rem"); SIDX = {s: i for i, s in enumerate(RENDER)}
CLS = ["awake", "light", "deep", "rem"]
CHAR = {"awake": "W", "light": "L", "deep": "D", "rem": "R"}
DEEP_THR = 0.4
ACT_SCALE = 0.1


def load_oof():
    d = np.load(A12 / "dataset_aug.npz", allow_pickle=True)
    ts = d["timestamps"].astype(np.int64)
    p4 = np.load(A12 / "oof_v2.npz")["p4"]
    o = np.argsort(ts)
    return ts[o], p4[o]


def kappa(conf):
    n = conf.sum()
    if n == 0: return 0.0
    po = np.trace(conf) / n
    pe = (conf.sum(0) * conf.sum(1)).sum() / (n * n)
    return float((po - pe) / (1 - pe)) if pe < 1 else 0.0


def main():
    ts_all, p4_all = load_oof()
    z = ZeppNative(); df = load_sensor_df()
    days = pd.to_datetime(df["timestamp"], unit="s") + pd.Timedelta(hours=1)
    both = sorted(set(deep_dive_dates()) & set(days.dt.strftime("%Y-%m-%d")))

    def probs_for(tmid, bo=0):
        base = tmid + bo * 86400
        m = (ts_all >= base) & (ts_all < base + 1440 * 60)
        out = np.full((1440, 4), np.nan)
        for i, v in zip(((ts_all[m] - base) // 60).astype(int), p4_all[m]):
            if 0 <= i < 1440: out[i] = v
        return out

    modes = ["zepp_baseline", "zepp_deep", "hybrid", "algo12"]
    conf = {m: np.zeros((4, 4), int) for m in modes}
    nights_out = []

    for ds in both:
        try:
            nt = prepare_night(df, ds, with_probs=False, prestage=False)
        except Exception:
            nt = None
        if not nt: continue
        tmid = int(nt["target_midnight_ts"])
        P = probs_for(tmid); Pp = probs_for(tmid, -1)
        if np.isfinite(P[:, 2]).sum() < 150: continue
        gt = {int(k): v for k, v in nt["gt_minute"].items() if v in RENDER}
        if not gt: continue
        lo, hi = min(gt), max(gt)

        def build(inject_deep):
            ap = np.asarray(nt["algo_prev"], np.uint8).reshape(1440, 7).copy()
            at = np.asarray(nt["algo_target"], np.uint8).reshape(1440, 7).copy()
            for a in (ap, at):
                a[:, 0] = 0; a[:, 1] = np.clip(a[:, 1] * ACT_SCALE, 0, 255).astype(np.uint8)
            if inject_deep:
                for a, PP in ((at, P), (ap, Pp)):
                    dp = np.nan_to_num(PP[:, 2], nan=0.0)
                    a[:, 5] = np.where(dp >= DEEP_THR, 255, 0).astype(np.uint8)
            hr_t = bytes(int(x) if 0 <= int(x) < 256 else 254 for x in nt["hr_target"])
            hr_p = bytes(int(x) if 0 <= int(x) < 256 else 254 for x in nt["hr_prev"])
            p = nt["person"]
            out = z.sleep_full([{"person": (p["gender"], p["height"], p["weight"], p["age"], p["goal"]),
                                 "remflag": 1, "algo_prev": bytes(ap.reshape(-1)),
                                 "algo_target": bytes(at.reshape(-1)), "algo_next": b"",
                                 "hr_prev": hr_p, "hr_target": hr_t}])[0]
            tgt = out["modes"][-1440:] if out["count"] >= 1440 else out["modes"]
            return [MODE_TO_STAGE.get(int(c)) for c in tgt]

        base_h = build(False)
        deep_h = build(True)
        # hybrid overlay
        hyb = list(deep_h)
        for j in range(1440):
            a = P[j]
            if not np.isfinite(a[0]): continue
            if a[0] >= 0.5: hyb[j] = "awake"
            elif a[3] >= 0.5 and (j >= len(hyb) or hyb[j] != "deep"): hyb[j] = "rem"
        a12 = [CLS[int(np.nan_to_num(P[j]).argmax())] if np.isfinite(P[j, 0]) else None for j in range(1440)]

        pred = {"zepp_baseline": base_h, "zepp_deep": deep_h, "hybrid": hyb, "algo12": a12}
        night_rec = {"date": ds, "lo": lo, "hi": hi, "acc": {}, "hypno": {}}
        night_rec["hypno"]["gt"] = "".join(CHAR.get(gt.get(m), "-") for m in range(lo, hi + 1))
        for m in modes:
            ph = pred[m]; c = np.zeros((4, 4), int)
            for mm in gt:
                s = ph[mm] if 0 <= mm < len(ph) else None
                if s in RENDER: c[SIDX[gt[mm]], SIDX[s]] += 1
            conf[m] += c
            night_rec["acc"][m] = round(np.trace(c) / c.sum() * 100, 1) if c.sum() else 0.0
            night_rec["hypno"][m] = "".join(CHAR.get(ph[mm] if 0 <= mm < len(ph) else None, "-")
                                            for mm in range(lo, hi + 1))
        nights_out.append(night_rec)
        print(f"{ds}: " + " ".join(f"{m}={night_rec['acc'][m]}" for m in modes))

    def agg(c):
        tot = c.sum()
        pr = {s: {"recall": round(c[i, i] / c[i].sum(), 3) if c[i].sum() else 0.0,
                  "precision": round(c[i, i] / c[:, i].sum(), 3) if c[:, i].sum() else 0.0,
                  "support": int(c[i].sum())} for s, i in SIDX.items()}
        return {"acc": round(np.trace(c) / tot * 100, 1) if tot else 0.0,
                "kappa": round(kappa(c), 3), "scored_min": int(tot),
                "confusion": c.tolist(), "per_stage": pr}

    result = {"stages": list(RENDER), "modes": modes, "n_nights": len(nights_out),
              "deep_thr": DEEP_THR, "algo12_decoded": 76.9,
              "aggregate": {m: agg(conf[m]) for m in modes},
              "nights": nights_out}
    outp = ROOT / "web" / "compare_data.json"
    outp.write_text(json.dumps(result))
    print("\n=== AGGREGATE ===")
    for m in modes:
        a = result["aggregate"][m]
        print(f"{m:14s} acc={a['acc']}%  kappa={a['kappa']}  "
              f"recall={{{', '.join(s+':'+str(round(a['per_stage'][s]['recall']*100)) for s in RENDER)}}}")
    print(f"\nwrote {outp} ({len(nights_out)} nights)")


if __name__ == "__main__":
    main()
