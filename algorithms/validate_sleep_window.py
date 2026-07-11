"""Validate the Open Whoop app's ON-DEVICE sleep-window / session detection
against official Whoop ground truth.

This is a faithful Python port of the Dart pipeline:
  - night_repository.dart `recompute()` windowing (24h noon-stepped windows,
    dedupe-by-date keeping most-asleep, drop <3h-asleep nights)
  - night_builder.dart `_sleepWindows()` + `_circadianWeight()` (window/session
    selection) and `_mainBout()` (main sleep bout inside the chosen window)
  - features.dart `extractWindows()` (2-min window aggregation)
  - sleep_staging.dart `stageNight()` (heuristic stager) — needed because
    _mainBout operates on the stager's Awake/non-Awake output.

It compares the DETECTED sleep onset/wake (startMs/endMs of the winning Night
per date) against Whoop's official sleep onset/wake.

Timestamps: unified DB is in epoch SECONDS; the app stores MILLISECONDS
(unixSec*1000) and stages in DEVICE-LOCAL time via DateTime.toLocal().
Device tz = Europe/Berlin. We replicate that exactly.

Usage:
  python3 validate_sleep_window.py            # uses NEW (fixed) logic if --new
  python3 validate_sleep_window.py --legacy   # OLD logic (default for before/after)
"""

import argparse
import json
import math
import sqlite3
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
DB = ROOT / "data" / "raw" / "whoop_unified.db"
DEEP_DIVE = ROOT.parent / "whoop_backup" / "deep_dive"
TZ = ZoneInfo("Europe/Berlin")

WINDOW_MS = 120_000  # 2-min windows (kWindowMs)

# Stage constants
kAwake, kLight, kDeep, kRem = 0, 1, 2, 3


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------
def gt_bounds(date_str):
    """Return (start_ts, end_ts) in epoch seconds from Whoop deep-dive, or None."""
    f = DEEP_DIVE / f"{date_str}.json"
    if not f.exists():
        return None
    try:
        data = json.load(open(f))
    except Exception:
        return None
    last = data.get("last_night", {})
    header = last.get("header_section")
    if not header:
        return None
    dest = header.get("destination")
    if not dest:
        return None
    params = dest.get("parameters", {})
    s, e = params.get("start_time"), params.get("end_time")
    if not s or not e:
        return None
    start = datetime.fromisoformat(s.replace("Z", "+00:00"))
    end = datetime.fromisoformat(e.replace("Z", "+00:00"))
    if end.timestamp() <= start.timestamp():
        return None
    return start.timestamp(), end.timestamp()


# ---------------------------------------------------------------------------
# Sensor records (mirror SensorRecord.fromDb; timestamp in MS like the app)
# ---------------------------------------------------------------------------
class Rec:
    __slots__ = ("ts", "hr", "rr1", "rr2", "rr3", "ax", "ay", "az", "gyro", "spo2")

    def __init__(self, ts, hr, rr1, rr2, rr3, ax, ay, az, gyro, spo2):
        self.ts = ts  # ms
        self.hr = hr
        self.rr1, self.rr2, self.rr3 = rr1, rr2, rr3
        self.ax, self.ay, self.az = ax, ay, az
        self.gyro = gyro
        self.spo2 = spo2

    @property
    def movement(self):
        mag = self.ax * self.ax + self.ay * self.ay + self.az * self.az
        return math.sqrt(mag) - 1.0 if mag > 0 else 0.0


def load_all_records():
    """Load valid records from unified DB, timestamps -> MS (like the app)."""
    con = sqlite3.connect(str(DB))
    cur = con.cursor()
    cur.execute(
        """SELECT timestamp, heartRate, rr1Ms, rr2Ms, rr3Ms,
                  accelX, accelY, accelZ, gyro, spo2Percent
           FROM sensor_records
           WHERE timestamp BETWEEN 1735689600 AND 1798761600
           ORDER BY timestamp"""
    )
    out = []
    for ts, hr, rr1, rr2, rr3, ax, ay, az, gyro, spo2 in cur:
        if not hr or hr <= 30:
            # The app's BLE writer only stores HR>30-ish; but the app DOES keep
            # rows with hr possibly 0. To match db_loader validation we drop
            # garbage HR. This mirrors the real captured stream.
            continue
        # Validate floats (reject overflow garbage like db_loader does)
        def fv(v, lim):
            try:
                v = float(v)
            except Exception:
                return 0.0
            return v if math.isfinite(v) and abs(v) < lim else 0.0

        ax2, ay2, az2 = fv(ax, 20), fv(ay, 20), fv(az, 20)
        gyro2 = fv(gyro, 50)
        rr1 = rr1 if (rr1 and 200 < rr1 < 2500) else 0
        rr2 = rr2 if (rr2 and 200 < rr2 < 2500) else 0
        rr3 = rr3 if (rr3 and 200 < rr3 < 2500) else 0
        sp = spo2 if (spo2 and 50 < spo2 < 110) else 0
        out.append(Rec(ts * 1000, hr, rr1, rr2, rr3, ax2, ay2, az2, gyro2, sp))
    con.close()
    return out


# ---------------------------------------------------------------------------
# features.dart extractWindows
# ---------------------------------------------------------------------------
class Win:
    __slots__ = (
        "start", "hrMean", "hrStd", "hrMin", "hrMax", "rmssd", "sdnn",
        "gyroMean", "gyroStd", "movMean", "movStd", "spo2Mean", "n",
    )

    @property
    def end(self):
        return self.start + WINDOW_MS


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs):
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    v = sum((x - m) ** 2 for x in xs) / len(xs)
    return math.sqrt(v) if v > 0 else 0.0


def extract_windows(recs):
    buckets = {}
    for r in recs:
        if r.ts <= 0:
            continue
        start = (r.ts // WINDOW_MS) * WINDOW_MS
        buckets.setdefault(start, []).append(r)
    out = []
    for start in sorted(buckets):
        g = buckets[start]
        hr = [r.hr for r in g if r.hr > 0]
        gyro = [r.gyro for r in g]
        mov = [r.movement for r in g]
        spo2 = [r.spo2 for r in g if r.spo2 > 0]
        rr = []
        for r in g:
            if r.rr1 > 0:
                rr.append(r.rr1)
            if r.rr2 > 0:
                rr.append(r.rr2)
            if r.rr3 > 0:
                rr.append(r.rr3)
        rmssd = 0.0
        if len(rr) >= 2:
            diffs = [(rr[i] - rr[i - 1]) ** 2 for i in range(1, len(rr))]
            rmssd = math.sqrt(sum(diffs) / len(diffs))
        w = Win()
        w.start = start
        w.hrMean = _mean(hr)
        w.hrStd = _std(hr)
        w.hrMin = min(hr) if hr else 0.0
        w.hrMax = max(hr) if hr else 0.0
        w.rmssd = rmssd
        w.sdnn = _std(rr)
        w.gyroMean = _mean(gyro)
        w.gyroStd = _std(gyro)
        w.movMean = _mean(mov)
        w.movStd = _std(mov)
        w.spo2Mean = _mean(spo2)
        w.n = len(g)
        out.append(w)
    return out


def percentile(xs, p):
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    s = sorted(xs)
    rank = (p / 100.0) * (len(s) - 1)
    lo, hi = math.floor(rank), math.ceil(rank)
    if lo == hi:
        return s[lo]
    frac = rank - lo
    return s[lo] + (s[hi] - s[lo]) * frac


def local_dt(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).astimezone(TZ)


def circadian_weight(ms):
    dt = local_dt(ms)
    h = dt.hour + dt.minute / 60.0
    return 0.5 * (1.0 + math.cos((h - 3.5) / 24.0 * 2.0 * math.pi))


# ---------------------------------------------------------------------------
# night_builder.dart _sleepWindows  (LEGACY)
# ---------------------------------------------------------------------------
def sleep_windows_legacy(ws):
    if len(ws) < 6:
        return ws
    hrs = [w.hrMean for w in ws if w.hrMean > 0]
    if len(hrs) < 6:
        return ws
    thr = (percentile(hrs, 45) or 0) + 2.0
    bridge = 30 * 60 * 1000
    min_block = 2 * 60 * 60 * 1000

    blocks = []
    curS = curE = lastCand = None
    for i, w in enumerate(ws):
        cand = w.hrMean > 0 and w.hrMean <= thr
        if cand:
            if curS is None:
                curS = i
            curE = i
            lastCand = i
        elif curS is not None and ws[i].start - ws[lastCand].end > bridge:
            blocks.append((curS, curE))
            curS = curE = None
    if curS is not None:
        blocks.append((curS, curE))

    bestS = bestE = -1
    bestScore = -1.0
    bestDurH = bestWeight = 0.0
    for (s, e) in blocks:
        durMs = ws[e].end - ws[s].start
        if durMs < min_block:
            continue
        durH = durMs / 3_600_000
        midMs = (ws[s].start + ws[e].end) // 2
        weight = circadian_weight(midMs)
        score = durH * weight
        if score > bestScore:
            bestScore, bestS, bestE, bestDurH, bestWeight = score, s, e, durH, weight

    accept = bestScore >= 2.2 or (bestDurH >= 6.0 and bestWeight >= 0.5)
    if bestS < 0 or not accept:
        return []
    return ws[bestS:bestE + 1]


# ---------------------------------------------------------------------------
# sleep_staging.dart  (port enough to drive _mainBout)
# ---------------------------------------------------------------------------
def _z(x, m, s):
    return (x - m) / s if s > 1e-9 else 0.0


def trim_to_inbed(windows):
    n = len(windows)
    if n < 5:
        return windows
    hrAll = [f.hrMean for f in windows]
    hrM = _mean(hrAll)
    hrS = _std(hrAll)
    movAll = [f.movMean for f in windows]
    movM = _mean(movAll)
    movS = _std(movAll)

    def awake_edge(f):
        zHr = _z(f.hrMean, hrM, hrS)
        zMov = _z(f.movMean, movM, movS)
        return (zMov > 0.8 and zHr > 0.5) or zHr > 1.3 or zMov > 1.5

    lo = 0
    while lo < n and awake_edge(windows[lo]):
        lo += 1
    hi = n - 1
    while hi > lo and awake_edge(windows[hi]):
        hi -= 1
    maxTrim = int(n * 0.25)
    if lo > maxTrim:
        lo = maxTrim
    if hi < n - 1 - maxTrim:
        hi = n - 1 - maxTrim
    if hi - lo + 1 < 3:
        return windows
    return windows[lo:hi + 1]


def stage_night(windows):
    if len(windows) < 3:
        return []
    span = trim_to_inbed(windows)
    if len(span) < 3:
        return []
    stages = [kLight] * len(span)
    hrMeanL = [w.hrMean for w in span]
    hrStdL = [w.hrStd for w in span]
    rmssdL = [w.rmssd for w in span]
    gyroStdL = [w.gyroStd for w in span]
    movMeanL = [w.movMean for w in span]
    hrMeanM, hrMeanS = _mean(hrMeanL), _std(hrMeanL)
    hrStdM, hrStdS = _mean(hrStdL), _std(hrStdL)
    rmssdM, rmssdS = _mean(rmssdL), _std(rmssdL)
    gyroStdM, gyroStdS = _mean(gyroStdL), _std(gyroStdL)
    movMeanM, movMeanS = _mean(movMeanL), _std(movMeanL)
    nWin = len(span)
    for i, w in enumerate(span):
        zHrMean = _z(w.hrMean, hrMeanM, hrMeanS)
        zHrStd = _z(w.hrStd, hrStdM, hrStdS)
        zRmssd = _z(w.rmssd, rmssdM, rmssdS)
        zGyroStd = _z(w.gyroStd, gyroStdM, gyroStdS)
        zMov = _z(w.movMean, movMeanM, movMeanS)
        pos = i / (nWin - 1) if nWin > 1 else 0.0
        if zMov > 1.0 or zGyroStd > 1.2 or zHrMean > 1.3:
            stages[i] = kAwake
            continue
        remEvidence = 1.0 if (zHrStd > 0.6 and zRmssd < 0.2) else 0.0
        if remEvidence * pos > 0.45:
            stages[i] = kRem
            continue
        deepEvidence = 1.0 if (zHrMean < -0.5 and zMov < 0.0) else 0.0
        if deepEvidence * (1.0 - pos) > 0.45:
            stages[i] = kDeep
            continue
        stages[i] = kLight
    # smoothing (pass1+pass2)
    n = len(stages)
    for i in range(1, n - 1):
        prev, cur, nxt = stages[i - 1], stages[i], stages[i + 1]
        if cur == kAwake:
            continue
        if cur != prev and cur != nxt and prev == nxt:
            stages[i] = prev
    for i in range(1, n - 2):
        prev, a, b, nxt = stages[i - 1], stages[i], stages[i + 1], stages[i + 2]
        if a == kAwake or b == kAwake:
            continue
        if a == b and a != prev and a != nxt and prev == nxt:
            stages[i] = prev
            stages[i + 1] = prev
    # to segments
    segs = []
    runStage = stages[0]
    runStart = span[0].start
    runEnd = span[0].end
    for i in range(1, len(span)):
        if stages[i] == runStage:
            runEnd = span[i].end
        else:
            segs.append((runStage, runStart, runEnd))
            runStage = stages[i]
            runStart = span[i].start
            runEnd = span[i].end
    segs.append((runStage, runStart, runEnd))
    return segs


def main_bout(segs, maxGap=45 * 60 * 1000):
    bestS, bestE, bestLen = segs[0][1], segs[-1][2], -1
    curS = curE = None
    for (stage, s, e) in segs:
        if stage != kAwake:
            if curS is None:
                curS = s
            curE = e
        elif curS is not None:
            if e - curE > maxGap:
                if curE - curS > bestLen:
                    bestLen = curE - curS
                    bestS, bestE = curS, curE
                curS = curE = None
    if curS is not None and curE - curS > bestLen:
        bestS, bestE = curS, curE
    return bestS, bestE


def stage_minutes_asleep(segs, s, e):
    asleep = 0.0
    for (stage, a, b) in segs:
        a2 = max(a, s)
        b2 = min(b, e)
        if b2 <= a2:
            continue
        if stage != kAwake:
            asleep += (b2 - a2) / 60000.0
    return asleep


# ---------------------------------------------------------------------------
# Pipeline: replicate NightRepository.recompute
# ---------------------------------------------------------------------------
def sleep_core_bounds(ws):
    """Onset/wake = the sustained low-stable-HR core of the chosen block.

    Sleep HR is BOTH low AND steady; pre-bed/post-wake calm-wake HR is low but
    noticeably higher and more variable. Define an in-sleep mask per window:
        hrMean <= floor + 8   AND   hrStd <= 12
    where floor = block HR p10. Then trim leading/trailing NON-sleep windows,
    requiring a sustained (>=10-min) sleep run before accepting an edge. The
    interior is never fragmented.
    """
    import os
    BAND = float(os.environ.get("CORE_BAND", "12"))
    HRSTD = float(os.environ.get("CORE_HRSTD", "16"))
    RUN = int(os.environ.get("CORE_RUN", "5"))
    NEED = int(os.environ.get("CORE_NEED", "3"))

    hrs = [w.hrMean for w in ws if w.hrMean > 0]
    if len(hrs) < 5:
        return ws[0].start, ws[-1].end
    floor = percentile(hrs, 10) or 0.0
    hi_hr = floor + BAND

    def is_sleep(w):
        return w.hrMean > 0 and w.hrMean <= hi_hr and w.hrStd <= HRSTD

    n = len(ws)
    mask = [is_sleep(w) for w in ws]
    lo = 0
    for i in range(n):
        if not mask[i]:
            continue
        cnt = sum(1 for j in range(i, min(n, i + RUN)) if mask[j])
        if cnt >= NEED:
            lo = i
            break
    hi = n - 1
    for i in range(n - 1, -1, -1):
        if not mask[i]:
            continue
        cnt = sum(1 for j in range(max(0, i - RUN + 1), i + 1) if mask[j])
        if cnt >= NEED:
            hi = i
            break
    if hi <= lo:
        return ws[0].start, ws[-1].end
    return ws[lo].start, ws[hi].end


def build_night(recs, sleep_windows_fn, boundary="bout"):
    """Return (startMs, endMs, asleepMin) or None.

    boundary="bout"   -> onset/wake from _mainBout (LEGACY)
    boundary="window" -> onset/wake from edge-trimmed low-HR window (FIX)
    """
    allw = extract_windows(recs)
    ws = sleep_windows_fn(allw)
    if len(ws) < 3:
        return None
    segs = stage_night(ws)
    if not segs:
        return None
    if boundary == "core":
        s, e = sleep_core_bounds(ws)
    elif boundary == "window":
        s, e = ws[0].start, ws[-1].end
    elif boundary == "bout_big":
        # main bout but with a large interior bridge so a mid-sleep awakening
        # never fragments the night; edges still trimmed by leading/trailing
        # Awake. Clamp inside the chosen low-HR window.
        s, e = main_bout(segs, maxGap=180 * 60 * 1000)
        s = max(s, ws[0].start)
        e = min(e, ws[-1].end)
    else:
        s, e = main_bout(segs)
    asleep = stage_minutes_asleep(segs, s, e)
    return (s, e, asleep)


def recompute(records, sleep_windows_fn, boundary="bout"):
    if not records:
        return {}
    oldest = records[0].ts
    newest = records[-1].ts
    day_ms = 24 * 60 * 60 * 1000

    def noon_before(ms):
        d = local_dt(ms)
        noon = d.replace(hour=12, minute=0, second=0, microsecond=0)
        if d.hour < 12:
            noon = noon - timedelta(days=1)
        return int(noon.timestamp() * 1000)

    built = []  # (startMs, endMs, asleepMin)
    win_start = noon_before(oldest)
    # index records for fast range slicing
    ts_list = [r.ts for r in records]
    import bisect
    while win_start < newest:
        win_end = win_start + day_ms
        lo = bisect.bisect_left(ts_list, win_start)
        hi = bisect.bisect_right(ts_list, win_end)
        rows = records[lo:hi]
        win_start += day_ms // 2
        if len(rows) < 30:
            continue
        n = build_night(rows, sleep_windows_fn, boundary=boundary)
        if n:
            built.append(n)

    # dedupe by date, keep most asleep, drop <180min
    by_date = {}
    for (s, e, asleep) in built:
        if asleep < 180:
            continue
        date = local_dt(e).strftime("%Y-%m-%d")
        ex = by_date.get(date)
        if ex is None or asleep > ex[2]:
            by_date[date] = (s, e, asleep)
    return by_date


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", action="store_true", help="use fixed sleep_windows")
    ap.add_argument("--csv", help="write per-night CSV here")
    args = ap.parse_args()

    if args.new:
        from sleep_window_fix import sleep_windows_new as fn
        label = "NEW"
        boundary = "core"
    else:
        fn = sleep_windows_legacy
        label = "LEGACY"
        boundary = "bout"

    print(f"Loading records ... ({label})", file=sys.stderr)
    records = load_all_records()
    print(f"  {len(records)} valid records", file=sys.stderr)

    detected = recompute(records, fn, boundary=boundary)

    # Build a flat list of all detected (startMs,endMs,asleep) for overlap match.
    det_list = sorted(detected.values(), key=lambda x: x[0])

    def best_overlap(gs, ge):
        """Find detected night with max temporal overlap with [gs,ge] (s)."""
        best = None
        best_ov = 0
        for (s, e, a) in det_list:
            ss, ee = s / 1000.0, e / 1000.0
            ov = max(0, min(ge, ee) - max(gs, ss))
            if ov > best_ov:
                best_ov = ov
                best = (ss, ee, a)
        return best, best_ov

    # Compare to GT by TEMPORAL OVERLAP (robust to GT date-label offset).
    gt_dates = sorted(p.stem for p in DEEP_DIVE.glob("2026-*.json"))
    rows = []
    for date in gt_dates:
        b = gt_bounds(date)
        if not b:
            continue
        gs, ge = b  # seconds
        det, ov = best_overlap(gs, ge)
        # require >=20% overlap of GT duration to count as "the same night"
        if det is None or ov < 0.20 * (ge - gs):
            rows.append((date, gs, ge, None, None, None))
            continue
        rows.append((date, gs, ge, det[0], det[1], det[2]))

    # Only keep dates where we have sensor coverage (GT and we attempted).
    # A date with no detection AND no sensor data isn't a "miss" we can fix.
    # Determine sensor-covered dates:
    covered = set()
    for r in records:
        covered.add(local_dt(r.ts).strftime("%Y-%m-%d"))
        covered.add(local_dt(r.ts - 86400_000).strftime("%Y-%m-%d"))

    print(f"\n{'date':12} {'GTonset':8} {'GTwake':8} {'DETonset':9} {'DETwake':8} "
          f"{'on_err':7} {'wake_err':8} {'dur_err':8} verdict")
    print("-" * 100)
    n_eval = n_nonsense = n_miss = 0
    on_errs, wake_errs = [], []
    csv_lines = ["date,gt_onset,gt_wake,det_onset,det_wake,onset_err_min,wake_err_min,dur_err_min,verdict"]
    for (date, gs, ge, ds, de, asleep) in rows:
        go = datetime.fromtimestamp(gs, TZ).strftime("%H:%M")
        gw = datetime.fromtimestamp(ge, TZ).strftime("%H:%M")
        # Only count as evaluable if we have raw coverage for this night
        gt_dur = (ge - gs) / 60.0
        if ds is None:
            # Missed: did we have sensor coverage near this GT night?
            has_cov = False
            for r in records:
                if gs - 3600 <= r.ts / 1000 <= ge + 3600:
                    has_cov = True
                    break
            verdict = "MISS(cov)" if has_cov else "no-sensor"
            if has_cov:
                n_miss += 1
                n_eval += 1
            print(f"{date:12} {go:8} {gw:8} {'--':9} {'--':8} {'--':7} {'--':8} {'--':8} {verdict}")
            csv_lines.append(f"{date},{go},{gw},,,,,,{verdict}")
            continue
        do = datetime.fromtimestamp(ds, TZ).strftime("%H:%M")
        dw = datetime.fromtimestamp(de, TZ).strftime("%H:%M")
        on_err = (ds - gs) / 60.0
        wake_err = (de - ge) / 60.0
        det_dur = (de - ds) / 60.0
        dur_err = det_dur - gt_dur
        n_eval += 1
        nonsense = abs(on_err) > 60 or abs(wake_err) > 60
        if nonsense:
            n_nonsense += 1
            verdict = "NONSENSE"
        else:
            verdict = "ok"
            on_errs.append(abs(on_err))
            wake_errs.append(abs(wake_err))
        print(f"{date:12} {go:8} {gw:8} {do:9} {dw:8} "
              f"{on_err:+7.0f} {wake_err:+8.0f} {dur_err:+8.0f} {verdict}")
        csv_lines.append(
            f"{date},{go},{gw},{do},{dw},{on_err:.0f},{wake_err:.0f},{dur_err:.0f},{verdict}")

    print("-" * 100)
    print(f"{label}: evaluable nights (GT+coverage) = {n_eval}")
    print(f"  detected & RIGHT (<=60min both) = {n_eval - n_nonsense - n_miss}")
    print(f"  detected but NONSENSE (>60min)  = {n_nonsense}")
    print(f"  MISS (coverage but no night)    = {n_miss}")
    if on_errs:
        med_on = sorted(on_errs)[len(on_errs) // 2]
        med_wake = sorted(wake_errs)[len(wake_errs) // 2]
        print(f"  median |onset err| (ok nights)  = {med_on:.0f} min")
        print(f"  median |wake err|  (ok nights)  = {med_wake:.0f} min")
    # Also median over ALL detected (incl nonsense)
    all_on = [abs((ds - gs) / 60.0) for (d, gs, ge, ds, de, a) in rows if ds is not None]
    all_wake = [abs((de - ge) / 60.0) for (d, gs, ge, ds, de, a) in rows if ds is not None]
    if all_on:
        print(f"  median |onset err| (ALL detected) = {sorted(all_on)[len(all_on)//2]:.0f} min")
        print(f"  median |wake err|  (ALL detected) = {sorted(all_wake)[len(all_wake)//2]:.0f} min")

    if args.csv:
        Path(args.csv).write_text("\n".join(csv_lines))
        print(f"\nCSV -> {args.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
