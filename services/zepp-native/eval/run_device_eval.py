"""Generate web/compare_data.json — native Zepp output vs Whoop ground truth.

Runs BOTH native ops over every date that has both sensor data and a deep-dive
ground-truth hypnogram:
  - hr_stage : HeartRateClass::sleep_stage on the (known) sleep window
  - full     : DataProcess full pipeline (initData..processData..getData)
and scores each vs the Whoop GT hypnogram. Emits per-night accuracy/kappa,
compact per-minute hypnograms (for the UI), and an aggregate confusion matrix.

algo12 (76.9% 4-stage) is cited as the reference baseline.

Reuses the existing prep in algorithms/algo_zepp.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "bridge"))
sys.path.insert(0, "/home/user/git/whoop/algorithms")

from zepp_native import ZeppNative, MODE_TO_STAGE  # noqa: E402
from algo_zepp.prep_zepp_v2 import prepare_night  # noqa: E402
from algo_zepp.prep_whoop_to_zepp import load_sensor_df  # noqa: E402
from algo_zepp.run_zepp_hr_eval import build_local_hr, deep_dive_dates  # noqa: E402

RENDER = ("awake", "light", "deep", "rem")
SIDX = {s: i for i, s in enumerate(RENDER)}
CHAR = {"awake": "W", "light": "L", "deep": "D", "rem": "R"}
ALGO12_BASELINE = 76.9
FULL_ACT_SCALE = 0.1  # window-detection is activity-sensitive; low scale reliably fires


def kappa(conf: np.ndarray) -> float:
    n = conf.sum()
    if n == 0:
        return 0.0
    po = np.trace(conf) / n
    pe = (conf.sum(0) * conf.sum(1)).sum() / (n * n)
    return float((po - pe) / (1 - pe)) if pe < 1 else 0.0


def hypno_str(minute_map: dict[int, str], lo: int, hi: int) -> str:
    return "".join(CHAR.get(minute_map.get(m, None), "-") for m in range(lo, hi + 1))


def main():
    z = ZeppNative()
    print("harness info:", {k: v for k, v in z.info().items() if v})
    df = load_sensor_df()
    days = pd.to_datetime(df["timestamp"], unit="s") + pd.Timedelta(hours=1)
    both = sorted(set(deep_dive_dates()) & set(days.dt.strftime("%Y-%m-%d")))
    print(f"{len(both)} nights with sensor+GT")

    conf_hr = np.zeros((4, 4), int)
    conf_full = np.zeros((4, 4), int)
    nights_out = []

    for ds in both:
        try:
            nt = prepare_night(df, ds, with_probs=False, prestage=False)
        except Exception:
            nt = None
        if not nt:
            continue
        loc = build_local_hr(nt)
        if not loc:
            continue
        base, hr, act, start, stop = loc
        win = hr[start:stop + 1]
        if (stop - start) < 60 or ((win > 30) & (win < 221)).sum() < 0.4 * (stop - start + 1):
            continue
        gt = {int(k): v for k, v in nt["gt_minute"].items() if v in RENDER}
        if not gt:
            continue
        lo, hi = min(gt), max(gt)

        # --- hr_stage (windowed) ---
        codes = z.hr_stage([(hr.tolist(), act.tolist(), start, stop, 1)])[0]
        zep_hr = {base + i: MODE_TO_STAGE.get(int(c)) for i, c in enumerate(codes)}

        # --- full pipeline (midnight-indexed full days) ---
        ap = np.asarray(nt["algo_prev"], dtype=np.uint8).reshape(1440, 7).copy()
        at = np.asarray(nt["algo_target"], dtype=np.uint8).reshape(1440, 7).copy()
        for a in (ap, at):
            a[:, 0] = 0
            a[:, 1] = np.clip(a[:, 1] * FULL_ACT_SCALE, 0, 255).astype(np.uint8)
        hr_t = bytes(int(x) if 0 <= int(x) < 256 else 254 for x in nt["hr_target"])
        hr_p = bytes(int(x) if 0 <= int(x) < 256 else 254 for x in nt["hr_prev"])
        p = nt["person"]
        night = {"person": (p["gender"], p["height"], p["weight"], p["age"], p["goal"]),
                 "remflag": 1, "algo_prev": bytes(ap.reshape(-1)),
                 "algo_target": bytes(at.reshape(-1)), "algo_next": b"",
                 "hr_prev": hr_p, "hr_target": hr_t}
        out = z.sleep_full([night])[0]
        tgt = out["modes"][-1440:] if out["count"] >= 1440 else out["modes"]
        zep_full = {i: MODE_TO_STAGE.get(int(c)) for i, c in enumerate(tgt)}

        # --- score both ---
        def score(zep):
            c = np.zeros((4, 4), int)
            for m in gt:
                if zep.get(m) in RENDER:
                    c[SIDX[gt[m]], SIDX[zep[m]]] += 1
            return c
        c_hr = score(zep_hr)
        c_full = score(zep_full)
        conf_hr += c_hr
        conf_full += c_full
        acc_hr = round(np.trace(c_hr) / c_hr.sum() * 100, 1) if c_hr.sum() else 0.0
        acc_full = round(np.trace(c_full) / c_full.sum() * 100, 1) if c_full.sum() else 0.0

        nights_out.append({
            "date": ds, "lo": lo, "hi": hi,
            "acc_hr_stage": acc_hr, "kappa_hr_stage": round(kappa(c_hr), 3),
            "acc_full": acc_full, "kappa_full": round(kappa(c_full), 3),
            "overlap": int(c_hr.sum()),
            "hypno": {
                "gt": hypno_str(gt, lo, hi),
                "zepp_hr": hypno_str(zep_hr, lo, hi),
                "zepp_full": hypno_str(zep_full, lo, hi),
            },
        })
        print(f"{ds}: hr_stage {acc_hr}%  full {acc_full}%  overlap {int(c_hr.sum())}")

    def agg(conf):
        tot = conf.sum()
        pr = {}
        for s, i in SIDX.items():
            rs = conf[i, :].sum(); cs = conf[:, i].sum()
            pr[s] = {"recall": round(conf[i, i] / rs, 3) if rs else 0.0,
                     "precision": round(conf[i, i] / cs, 3) if cs else 0.0,
                     "support": int(rs)}
        return {"acc": round(np.trace(conf) / tot * 100, 1) if tot else 0.0,
                "kappa": round(kappa(conf), 3), "scored_min": int(tot),
                "confusion": conf.tolist(), "per_stage": pr}

    result = {
        "generated_by": "eval/run_eval.py",
        "stages": list(RENDER),
        "algo12_baseline": ALGO12_BASELINE,
        "n_nights": len(nights_out),
        "aggregate": {"hr_stage": agg(conf_hr), "full": agg(conf_full)},
        "nights": nights_out,
    }
    outp = _ROOT / "web" / os.environ.get("ZEPP_OUT", "compare_device.json")
    outp.parent.mkdir(exist_ok=True)
    outp.write_text(json.dumps(result))
    print(f"\nwrote {outp}  ({len(nights_out)} nights)")
    print(f"AGG hr_stage: {result['aggregate']['hr_stage']['acc']}%  "
          f"full: {result['aggregate']['full']['acc']}%  (algo12 ref {ALGO12_BASELINE}%)")


if __name__ == "__main__":
    main()
