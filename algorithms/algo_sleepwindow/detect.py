"""Sleep-WINDOW detector — no staging, just onset + offset + duration.

Idea (from the user, 2026-07-13): don't classify sleep *phases*. Train ONE
model that only answers "when did sleep start / end" so it matches Whoop's
official sleep window as closely as possible. Then it can run on any donor's
raw sensor stream and emit onset/offset/duration.

Method:
  1. Slice each calendar night into 2-min epochs (noon->noon+ local windowing,
     no ground-truth leakage — same window we'd use in production).
  2. Per-epoch features: HR level + per-night z-score, HR delta, movement
     (accel std), gyro activity, HRV (RMSSD from RR), SpO2, circadian time.
  3. Binary classifier (HistGBT): asleep vs awake. LONO cross-validation.
  4. Post-process the per-epoch asleep probability into ONE main sleep bout:
     threshold -> bridge short gaps -> pick longest sustained run -> trim.
     -> onset / offset / duration.
  5. Optimize post-proc params to maximize nights whose onset AND wake land
     within tolerance of Whoop GT.

Baseline to beat (Dart heuristic, validate_sleep_window.py): 27/88 nights
correct (<=60min both edges); median edge err on correct nights ~8-10 min.
"""

import argparse
import glob
import json
import math
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "raw" / "whoop_unified.db"
DEEP_DIVE = ROOT.parent / "whoop_backup" / "deep_dive"
TZ = ZoneInfo("Europe/Berlin")

EPOCH_S = 120  # 2-min epochs
YEAR_MIN, YEAR_MAX = 1735689600, 1798761600  # sane timestamp band


# ---------------------------------------------------------------------------
# Ground truth: Whoop official sleep window per date
# ---------------------------------------------------------------------------
def gt_bounds(date_str):
    f = DEEP_DIVE / f"{date_str}.json"
    if not f.exists():
        return None
    try:
        data = json.load(open(f))
    except Exception:
        return None
    h = data.get("last_night", {}).get("header_section")
    if not h:
        return None
    dest = h.get("destination")
    if not dest:
        return None
    p = dest.get("parameters", {})
    s, e = p.get("start_time"), p.get("end_time")
    if not s or not e:
        return None
    try:
        st = datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
        en = datetime.fromisoformat(e.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None
    if en <= st:
        return None
    return st, en


def all_gt():
    out = {}
    for f in sorted(glob.glob(str(DEEP_DIVE / "*.json"))):
        date_str = Path(f).stem
        b = gt_bounds(date_str)
        if b:
            out[date_str] = b
    return out


# ---------------------------------------------------------------------------
# Load all sensor records once
# ---------------------------------------------------------------------------
def load_records(db_path=None, t_lo=YEAR_MIN, t_hi=YEAR_MAX):
    con = sqlite3.connect(str(db_path or DB))
    cur = con.cursor()
    cur.execute(
        """SELECT timestamp, heartRate, rrCount, rr1Ms, rr2Ms, rr3Ms,
                  accelX, accelY, accelZ, gyro, spo2Percent, skin_temp
           FROM sensor_records
           WHERE timestamp BETWEEN ? AND ?
           ORDER BY timestamp""",
        (t_lo, t_hi),
    )
    ts, hr, rc, r1, r2, r3, ax, ay, az, gy, spo, tmp = [], [], [], [], [], [], [], [], [], [], [], []
    for row in cur:
        t, h, n, a1, a2, a3, x, y, z, g, s, k = row
        if not h or h <= 30 or h > 220:
            continue

        def fv(v, lim):
            try:
                v = float(v)
            except Exception:
                return 0.0
            return v if math.isfinite(v) and abs(v) < lim else 0.0

        ts.append(t)
        hr.append(float(h))
        rc.append(n or 0)
        r1.append(fv(a1, 5000))
        r2.append(fv(a2, 5000))
        r3.append(fv(a3, 5000))
        ax.append(fv(x, 32))
        ay.append(fv(y, 32))
        az.append(fv(z, 32))
        gy.append(fv(g, 1e6))
        spo.append(fv(s, 101))
        tmp.append(fv(k, 60))
    con.close()
    return {
        "ts": np.array(ts, dtype=np.int64),
        "hr": np.array(hr),
        "rc": np.array(rc),
        "r1": np.array(r1), "r2": np.array(r2), "r3": np.array(r3),
        "ax": np.array(ax), "ay": np.array(ay), "az": np.array(az),
        "gy": np.array(gy), "spo": np.array(spo), "tmp": np.array(tmp),
    }


# ---------------------------------------------------------------------------
# Build per-night epoch feature matrices
# ---------------------------------------------------------------------------
def night_window(date_str):
    """Production windowing: noon(D-1) .. noon+3h(D), local time -> epoch secs.
    The night labeled for date D is the sleep ending on the morning of D."""
    d = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=TZ)
    start = (d - timedelta(days=1)).replace(hour=12, minute=0, second=0, microsecond=0)
    end = d.replace(hour=15, minute=0, second=0, microsecond=0)
    return start.timestamp(), end.timestamp()


def build_night(date_str, R):
    w0, w1 = night_window(date_str)
    ts = R["ts"]
    lo = np.searchsorted(ts, w0)
    hi = np.searchsorted(ts, w1)
    if hi - lo < 60:  # need at least ~2h of data
        return None
    sl = slice(lo, hi)
    t = ts[sl]
    hr = R["hr"][sl]
    rc = R["rc"][sl]
    r1, r2, r3 = R["r1"][sl], R["r2"][sl], R["r3"][sl]
    ax, ay, az = R["ax"][sl], R["ay"][sl], R["az"][sl]
    gy = R["gy"][sl]
    spo = R["spo"][sl]
    tmp = R["tmp"][sl]
    mov = np.sqrt(ax * ax + ay * ay + az * az) - 1.0

    n_ep = int((w1 - w0) // EPOCH_S)
    ep_idx = ((t - w0) // EPOCH_S).astype(int)
    ep_idx = np.clip(ep_idx, 0, n_ep - 1)

    feats = []
    ep_ts = []  # epoch center epoch-seconds
    valid = []
    for e in range(n_ep):
        m = ep_idx == e
        cnt = int(m.sum())
        cts = w0 + e * EPOCH_S + EPOCH_S / 2
        ep_ts.append(cts)
        if cnt < 3:
            feats.append(None)
            valid.append(False)
            continue
        ehr = hr[m]
        emov = mov[m]
        egy = gy[m]
        espo = spo[m]
        etmp = tmp[m]
        # HRV RMSSD from available RR intervals in this epoch
        rrs = []
        for arr, nn in ((r1, rc), (r2, rc), (r3, rc)):
            vals = arr[m]
            rrs.append(vals[vals > 250])  # plausible RR ms
        rr_all = np.concatenate(rrs) if rrs else np.array([])
        if rr_all.size >= 3:
            diffs = np.diff(np.sort(rr_all))  # crude; RR ordering unknown per-epoch
            rmssd = float(np.sqrt(np.mean(diffs * diffs))) if diffs.size else 0.0
            rr_mean = float(np.mean(rr_all))
        else:
            rmssd = 0.0
            rr_mean = 0.0
        lt = datetime.fromtimestamp(cts, TZ)
        hod = lt.hour + lt.minute / 60.0
        ang = 2 * math.pi * hod / 24.0
        feats.append({
            "hr_mean": float(np.mean(ehr)),
            "hr_min": float(np.min(ehr)),
            "hr_std": float(np.std(ehr)),
            "mov_mean": float(np.mean(np.abs(emov))),
            "mov_std": float(np.std(emov)),
            "mov_max": float(np.max(np.abs(emov))),
            "gy_mean": float(np.mean(np.abs(egy))),
            "gy_std": float(np.std(egy)),
            "spo": float(np.mean(espo[espo > 0])) if np.any(espo > 0) else 0.0,
            "tmp": float(np.mean(etmp[etmp > 0])) if np.any(etmp > 0) else 0.0,
            "rmssd": rmssd,
            "rr_mean": rr_mean,
            "hod_sin": math.sin(ang),
            "hod_cos": math.cos(ang),
            "cnt": cnt,
        })
        valid.append(True)

    ep_ts = np.array(ep_ts)
    valid = np.array(valid)
    if valid.sum() < 30:
        return None

    # Per-night normalization + context features
    hr_vals = np.array([f["hr_mean"] for f in feats if f])
    hr_med = np.median(hr_vals)
    hr_p10 = np.percentile(hr_vals, 10)
    hr_p90 = np.percentile(hr_vals, 90)
    hr_rng = max(hr_p90 - hr_p10, 1.0)

    X = []
    for e in range(n_ep):
        f = feats[e]
        if f is None:
            X.append(None)
            continue
        f["hr_z"] = (f["hr_mean"] - hr_med) / hr_rng
        f["hr_below_med"] = 1.0 if f["hr_mean"] < hr_med else 0.0
        X.append(f)

    # Rolling context (± windows) on hr_z and mov
    def roll(key, half):
        vals = np.array([X[e][key] if X[e] else np.nan for e in range(n_ep)])
        out = np.full(n_ep, np.nan)
        for e in range(n_ep):
            a = max(0, e - half)
            b = min(n_ep, e + half + 1)
            seg = vals[a:b]
            seg = seg[~np.isnan(seg)]
            if seg.size:
                out[e] = np.mean(seg)
        return out

    hrz_roll = roll("hr_z", 5)      # ±10 min
    mov_roll = roll("mov_std", 5)
    hrz_roll_lg = roll("hr_z", 15)  # ±30 min
    for e in range(n_ep):
        if X[e]:
            X[e]["hr_z_roll"] = float(hrz_roll[e]) if not math.isnan(hrz_roll[e]) else 0.0
            X[e]["mov_roll"] = float(mov_roll[e]) if not math.isnan(mov_roll[e]) else 0.0
            X[e]["hr_z_roll_lg"] = float(hrz_roll_lg[e]) if not math.isnan(hrz_roll_lg[e]) else 0.0

    return {"date": date_str, "ep_ts": ep_ts, "valid": valid, "feats": X, "w": (w0, w1)}


FEAT_KEYS = [
    "hr_mean", "hr_min", "hr_std", "hr_z", "hr_below_med", "hr_z_roll",
    "hr_z_roll_lg", "mov_mean", "mov_std", "mov_max", "mov_roll",
    "gy_mean", "gy_std", "spo", "tmp", "rmssd", "rr_mean",
    "hod_sin", "hod_cos",
]


def night_matrix(night):
    rows, idxs = [], []
    for e, f in enumerate(night["feats"]):
        if f is None:
            continue
        rows.append([f.get(k, 0.0) for k in FEAT_KEYS])
        idxs.append(e)
    return np.array(rows), np.array(idxs)


def night_labels(night, gt):
    st, en = gt
    y = []
    for e in range(len(night["feats"])):
        if night["feats"][e] is None:
            continue
        cts = night["ep_ts"][e]
        y.append(1 if st <= cts <= en else 0)
    return np.array(y)


# ---------------------------------------------------------------------------
# Post-processing: probability -> single main sleep bout -> onset/offset
# ---------------------------------------------------------------------------
def extract_window(night, idxs, prob, thr=0.5, bridge=10, min_run=45, pad_trim=0.5):
    """Return (onset_ts, offset_ts) epoch-secs, or None.
    bridge: max awake gap (epochs) to bridge inside a bout.
    min_run: min bout length in epochs (~min_run*2 min)."""
    n = len(night["feats"])
    p = np.zeros(n)
    p[:] = -1
    for k, e in enumerate(idxs):
        p[e] = prob[k]
    asleep = p >= thr

    # Bridge short awake gaps
    runs = []
    e = 0
    while e < n:
        if asleep[e]:
            j = e
            while j < n:
                if asleep[j]:
                    j += 1
                else:
                    # look ahead: bridge gap if short and sleep resumes
                    k = j
                    while k < n and not asleep[k]:
                        k += 1
                    if k - j <= bridge and k < n:
                        j = k
                    else:
                        break
            runs.append((e, j))
            e = j
        else:
            e += 1
    if not runs:
        return None
    # score runs: length (epochs of asleep) weighted by circadian night prior
    best = None
    best_score = -1
    for (a, b) in runs:
        length = b - a
        if length < min_run:
            continue
        # circadian prior: fraction of run in 22:00-10:00
        night_frac = 0.0
        for e in range(a, b):
            lt = datetime.fromtimestamp(night["ep_ts"][e], TZ)
            h = lt.hour
            if h >= 22 or h < 10:
                night_frac += 1
        night_frac /= max(length, 1)
        score = length * (0.5 + night_frac)
        if score > best_score:
            best_score = score
            best = (a, b)
    if best is None:
        return None
    a, b = best
    return night["ep_ts"][a], night["ep_ts"][b - 1]


# ---------------------------------------------------------------------------
# Training + LONO eval
# ---------------------------------------------------------------------------
def run(args):
    from sklearn.ensemble import HistGradientBoostingClassifier

    print("Loading records...")
    R = load_records()
    print(f"  {len(R['ts']):,} records")
    gts = all_gt()
    print(f"  {len(gts)} GT windows")

    print("Building nights...")
    nights = {}
    for date_str in gts:
        nb = build_night(date_str, R)
        if nb is None:
            continue
        X, idxs = night_matrix(nb)
        if len(X) < 30:
            continue
        y = night_labels(nb, gts[date_str])
        if y.sum() < 20 or (len(y) - y.sum()) < 10:  # need both classes
            continue
        nights[date_str] = {"nb": nb, "X": X, "idxs": idxs, "y": y}
    dates = sorted(nights)
    print(f"  {len(dates)} trainable nights")

    # LONO — compute out-of-fold probabilities once, cache to disk.
    tol = args.tol
    cache = ROOT / "algo_sleepwindow" / "oof_probs.npz"
    oof = {}
    if args.use_cache and cache.exists():
        z = np.load(cache, allow_pickle=True)
        oof = {k: z[k] for k in z.files}
        print(f"  loaded cached OOF probs for {len(oof)} nights")
    else:
        for i, test_date in enumerate(dates):
            Xtr = np.vstack([nights[d]["X"] for d in dates if d != test_date])
            ytr = np.concatenate([nights[d]["y"] for d in dates if d != test_date])
            clf = HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, max_depth=5,
                l2_regularization=1.0, random_state=0,
            )
            clf.fit(Xtr, ytr)
            te = nights[test_date]
            oof[test_date] = clf.predict_proba(te["X"])[:, 1]
        np.savez(cache, **oof)
        print(f"  cached OOF probs -> {cache}")

    # Optional param sweep on cached probs (cheap)
    if args.sweep:
        sweep(dates, nights, gts, oof, tol)
        return

    results = []
    for test_date in dates:
        te = nights[test_date]
        win = extract_window(
            te["nb"], te["idxs"], oof[test_date],
            thr=args.thr, bridge=args.bridge, min_run=args.min_run,
        )
        gt = gts[test_date]
        results.append((test_date, win[0] if win else None,
                        win[1] if win else None, gt))

    # Report
    print(f"\n{'date':12} {'GTon':>6} {'GToff':>6} {'DEon':>6} {'DEoff':>6} "
          f"{'onErr':>6} {'offErr':>6}  verdict")
    print("-" * 78)
    ok = 0
    on_errs, off_errs = [], []
    detected = 0
    for date_str, on, off, gt in results:
        gon = datetime.fromtimestamp(gt[0], TZ).strftime("%H:%M")
        goff = datetime.fromtimestamp(gt[1], TZ).strftime("%H:%M")
        if on is None:
            print(f"{date_str:12} {gon:>6} {goff:>6} {'--':>6} {'--':>6} "
                  f"{'--':>6} {'--':>6}  MISS")
            continue
        detected += 1
        on_err = (on - gt[0]) / 60.0
        off_err = (off - gt[1]) / 60.0
        on_errs.append(abs(on_err))
        off_errs.append(abs(off_err))
        deon = datetime.fromtimestamp(on, TZ).strftime("%H:%M")
        deoff = datetime.fromtimestamp(off, TZ).strftime("%H:%M")
        good = abs(on_err) <= tol and abs(off_err) <= tol
        if good:
            ok += 1
        print(f"{date_str:12} {gon:>6} {goff:>6} {deon:>6} {deoff:>6} "
              f"{on_err:>+6.0f} {off_err:>+6.0f}  {'ok' if good else 'NONSENSE'}")

    n = len(results)
    print("-" * 78)
    print(f"nights evaluated       = {n}")
    print(f"detected               = {detected}")
    print(f"correct (<= {tol}min both) = {ok}  ({100*ok/max(n,1):.0f}% of all, "
          f"{100*ok/max(detected,1):.0f}% of detected)")
    if on_errs:
        print(f"median |onset err|     = {np.median(on_errs):.0f} min")
        print(f"median |wake err|      = {np.median(off_errs):.0f} min")
        # duration accuracy
        dur_errs = []
        for date_str, on, off, gt in results:
            if on is None:
                continue
            dd = ((off - on) - (gt[1] - gt[0])) / 60.0
            dur_errs.append(dd)
        print(f"median dur err         = {np.median(np.abs(dur_errs)):.0f} min "
              f"(bias {np.mean(dur_errs):+.0f})")


def build_cache():
    """Dump per-night epoch feature dicts + labels + ep_ts to a pickle so
    idea-variant agents can load instantly without scanning SQLite."""
    import pickle
    R = load_records()
    gts = all_gt()
    out = {}
    for date_str in gts:
        nb = build_night(date_str, R)
        if nb is None:
            continue
        y_full = []  # label per epoch index (None where invalid)
        st, en = gts[date_str]
        for e in range(len(nb["feats"])):
            if nb["feats"][e] is None:
                y_full.append(None)
            else:
                y_full.append(1 if st <= nb["ep_ts"][e] <= en else 0)
        out[date_str] = {
            "ep_ts": nb["ep_ts"],
            "feats": nb["feats"],
            "y": y_full,
            "gt": gts[date_str],
            "w": nb["w"],
        }
    p = ROOT / "algo_sleepwindow" / "night_cache.pkl"
    with open(p, "wb") as fh:
        pickle.dump(out, fh)
    print(f"cached {len(out)} nights -> {p}")


def score_params(dates, nights, gts, oof, thr, bridge, min_run, tol):
    ok = on_e, off_e = 0, []
    ok = 0
    on_e, off_e, dur_e = [], [], []
    det = 0
    for d in dates:
        te = nights[d]
        win = extract_window(te["nb"], te["idxs"], oof[d],
                             thr=thr, bridge=bridge, min_run=min_run)
        gt = gts[d]
        if win is None:
            continue
        det += 1
        oe = abs(win[0] - gt[0]) / 60.0
        fe = abs(win[1] - gt[1]) / 60.0
        on_e.append(oe)
        off_e.append(fe)
        dur_e.append(abs((win[1] - win[0]) - (gt[1] - gt[0])) / 60.0)
        if oe <= tol and fe <= tol:
            ok += 1
    return ok, det, on_e, off_e, dur_e


def sweep(dates, nights, gts, oof, tol):
    best = None
    print(f"\nSweeping post-proc params (tol=±{tol}min)...")
    for thr in (0.35, 0.4, 0.45, 0.5, 0.55, 0.6):
        for bridge in (10, 15, 20, 30, 45):
            for min_run in (30, 45, 60, 90):
                ok, det, on_e, off_e, _ = score_params(
                    dates, nights, gts, oof, thr, bridge, min_run, tol)
                if best is None or ok > best[0]:
                    best = (ok, det, thr, bridge, min_run,
                            np.median(on_e), np.median(off_e))
    ok, det, thr, bridge, min_run, mon, moff = best
    n = len(dates)
    print(f"\nBEST: thr={thr} bridge={bridge} min_run={min_run}")
    print(f"  correct (<=±{tol}min both) = {ok}/{n}  ({100*ok/n:.0f}%)")
    print(f"  detected = {det}")
    print(f"  median onset err = {mon:.0f} min | median wake err = {moff:.0f} min")
    # also report at ±60
    ok60, _, _, _, _ = score_params(dates, nights, gts, oof, thr, bridge, min_run, 60)
    print(f"  correct (<=±60min both) = {ok60}/{n}  ({100*ok60/n:.0f}%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=int, default=30, help="tolerance minutes")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--bridge", type=int, default=10)
    ap.add_argument("--min_run", type=int, default=45)
    ap.add_argument("--use-cache", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    run(ap.parse_args())
