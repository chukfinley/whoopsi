"""Diagnose specific nonsense nights: dump the candidate low-HR blocks
the legacy _sleepWindows enumerates, their circadian weights/scores, and how
_mainBout then clips. Pinpoints WHY the wrong window is chosen."""
import sys
from datetime import datetime
import validate_sleep_window as V

V.TZ  # noqa

def fmt(ms):
    return datetime.fromtimestamp(ms / 1000, V.TZ).strftime("%m-%d %H:%M")

def diagnose(date, records):
    import bisect
    # find the noon window(s) covering this date's GT
    b = V.gt_bounds(date)
    if not b:
        print(f"{date}: no GT"); return
    gs, ge = b
    print(f"\n=== {date}  GT {datetime.fromtimestamp(gs,V.TZ):%H:%M} -> "
          f"{datetime.fromtimestamp(ge,V.TZ):%H:%M} ({(ge-gs)/3600:.1f}h) ===")
    ts_list = [r.ts for r in records]
    day_ms = 24*60*60*1000
    # window anchored at noon before GT onset
    gs_ms = int(gs*1000)
    for off in (0,):
        d = V.local_dt(gs_ms)
        noon = d.replace(hour=12, minute=0, second=0, microsecond=0)
        if d.hour < 12:
            noon = noon - __import__("datetime").timedelta(days=1)
        win_start = int(noon.timestamp()*1000)
        win_end = win_start + day_ms
        lo = bisect.bisect_left(ts_list, win_start)
        hi = bisect.bisect_right(ts_list, win_end)
        rows = records[lo:hi]
        if len(rows) < 30:
            print(f"  window {fmt(win_start)} : only {len(rows)} rows"); continue
        ws = V.extract_windows(rows)
        # replicate block enumeration
        hrs = [w.hrMean for w in ws if w.hrMean > 0]
        thr = (V.percentile(hrs, 45) or 0) + 2.0
        bridge = 30*60*1000
        blocks=[]; curS=curE=lastCand=None
        for i,w in enumerate(ws):
            cand = w.hrMean>0 and w.hrMean<=thr
            if cand:
                if curS is None: curS=i
                curE=i; lastCand=i
            elif curS is not None and ws[i].start-ws[lastCand].end>bridge:
                blocks.append((curS,curE)); curS=curE=None
        if curS is not None: blocks.append((curS,curE))
        print(f"  HR thr(p45+2)={thr:.0f}; {len(blocks)} low-HR blocks:")
        for (s,e) in blocks:
            durH=(ws[e].end-ws[s].start)/3.6e6
            mid=(ws[s].start+ws[e].end)//2
            wt=V.circadian_weight(mid)
            if durH < 0.5: continue
            print(f"    {fmt(ws[s].start)}->{fmt(ws[e].end)} dur={durH:4.1f}h "
                  f"wt={wt:.2f} score={durH*wt:5.2f}")
        # what legacy picks
        sw = V.sleep_windows_legacy(ws)
        if not sw:
            print("    -> sleep_windows REJECTED (no night)"); continue
        segs = V.stage_night(sw)
        s,e = V.main_bout(segs)
        print(f"    PICKED window {fmt(sw[0].start)}->{fmt(sw[-1].end)}; "
              f"mainBout {fmt(s)}->{fmt(e)} ({(e-s)/3.6e6:.1f}h)")

if __name__=="__main__":
    records = V.load_all_records()
    for d in sys.argv[1:]:
        diagnose(d, records)
