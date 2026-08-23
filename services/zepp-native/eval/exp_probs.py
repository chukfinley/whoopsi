"""Measure the effect of feeding HRV-derived deep/REM probability bytes.

Compares, over nights with sensor+GT:
  baseline        : current input (probs = 0)
  +deepProb       : byte5 from HRV(RMSSD)+HR
  +deep+remProb   : byte5 + byte6 from HRV features
Runs the REAL Zepp full pipeline for each and scores vs Whoop GT.
"""
from __future__ import annotations
import sys, argparse
from collections import Counter
import numpy as np, pandas as pd

sys.path.insert(0, "/home/user/git/whoop/services/zepp-native/bridge")
sys.path.insert(0, "/home/user/git/whoop/algorithms")
from zepp_native import ZeppNative, MODE_TO_STAGE            # noqa
import whoop_probs as wp                                     # noqa
from algo_zepp.prep_zepp_v2 import prepare_night             # noqa
from algo_zepp.prep_whoop_to_zepp import load_sensor_df      # noqa
from algo_zepp.run_zepp_hr_eval import deep_dive_dates       # noqa

RENDER = ("awake", "light", "deep", "rem"); SIDX = {s: i for i, s in enumerate(RENDER)}
ACT_SCALE = 0.1


def hr_std_arr(hr, win=5):
    hr = np.where((hr > 30) & (hr < 200), hr, np.nan)
    s = pd.Series(hr).rolling(win, center=True, min_periods=2).std()
    return np.nan_to_num(s.to_numpy(), nan=0.0)


def build_night(nt, mode):
    ap = np.asarray(nt["algo_prev"], np.uint8).reshape(1440, 7).copy()
    at = np.asarray(nt["algo_target"], np.uint8).reshape(1440, 7).copy()
    for a in (ap, at):
        a[:, 0] = 0
        a[:, 1] = np.clip(a[:, 1] * ACT_SCALE, 0, 255).astype(np.uint8)
    if mode != "baseline":
        tmid = int(nt["target_midnight_ts"])
        for a, base in ((at, tmid), (ap, tmid - 86400)):
            hr = np.asarray([int(x) for x in (nt["hr_target"] if a is at else nt["hr_prev"])], float)
            rmssd = wp.per_minute_rmssd(base, 1440)
            dp = wp.deep_prob(hr, rmssd)
            a[:, 5] = dp
            if mode == "deep_rem":
                a[:, 6] = wp.rem_prob(hr, rmssd, hr_std_arr(hr))
    hr_t = bytes(int(x) if 0 <= int(x) < 256 else 254 for x in nt["hr_target"])
    hr_p = bytes(int(x) if 0 <= int(x) < 256 else 254 for x in nt["hr_prev"])
    p = nt["person"]
    return {"person": (p["gender"], p["height"], p["weight"], p["age"], p["goal"]),
            "remflag": 1, "algo_prev": bytes(ap.reshape(-1)),
            "algo_target": bytes(at.reshape(-1)), "algo_next": b"",
            "hr_prev": hr_p, "hr_target": hr_t}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=15)
    ap.add_argument("--modes", default="baseline,deep,deep_rem")
    args = ap.parse_args()
    z = ZeppNative(); df = load_sensor_df()
    days = pd.to_datetime(df["timestamp"], unit="s") + pd.Timedelta(hours=1)
    both = sorted(set(deep_dive_dates()) & set(days.dt.strftime("%Y-%m-%d")))[-args.limit:]
    modes = args.modes.split(",")
    nights = []
    for ds in both:
        try:
            nt = prepare_night(df, ds, with_probs=False, prestage=False)
        except Exception:
            nt = None
        if nt and {int(k) for k, v in nt["gt_minute"].items() if v in RENDER}:
            nights.append(nt)
    print(f"{len(nights)} nights")
    for mode in modes:
        conf = np.zeros((4, 4), int)
        for nt in nights:
            out = z.sleep_full([build_night(nt, mode)])[0]
            tgt = out["modes"][-1440:] if out["count"] >= 1440 else out["modes"]
            zep = {i: MODE_TO_STAGE.get(int(c)) for i, c in enumerate(tgt)}
            gt = {int(k): v for k, v in nt["gt_minute"].items() if v in RENDER}
            for m in gt:
                if zep.get(m) in RENDER:
                    conf[SIDX[gt[m]], SIDX[zep[m]]] += 1
        tot = conf.sum()
        acc = round(np.trace(conf) / tot * 100, 1) if tot else 0
        rec = {s: round(conf[i, i] / conf[i].sum() * 100) if conf[i].sum() else 0 for s, i in SIDX.items()}
        print(f"{mode:10s} acc={acc:5}%  recall={rec}  (n={int(tot)})")


if __name__ == "__main__":
    main()
