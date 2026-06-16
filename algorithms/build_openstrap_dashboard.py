#!/usr/bin/env python3
"""Comparison dashboard: OpenStrap heuristic vs Whoop truth vs algo12_seq vs algo5_ml.

For each night with Whoop deep-dive ground truth + sensor coverage, render four
stacked hypnograms (Whoop truth / OpenStrap / algo12_seq / algo5_ml) on a shared
time axis, plus per-night per-class recall. Also a daily RR-based HRV/recovery/
strain/stress table — OpenStrap's headline capability our ML algos don't use.

    python3 build_openstrap_dashboard.py            # -> openstrap_compare.html
    python3 build_openstrap_dashboard.py --serve    # build + serve on :8090
"""
import sys, json, argparse, http.server, socketserver, functools
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone, timedelta
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data.db_loader import load_from_db
from algo5_ml.features import _parse_deep_dive_sleep_bounds, WINDOW_SEC
from algo5_ml.engine import MLScoringEngine
from algo5_ml.features import build_training_data
sys.path.insert(0, str(HERE / "algo12_seq"))  # predict.py imports build_aug/hybrid as top-level
from algo12_seq.predict import HybridModel
from algo12_seq.predict_v2 import CascadeModelV2
from algo12_seq.predict_v3 import CascadeModelV3
from algo_openstrap import (build_minutes, calc_sleep, time_domain_hrv,
                            freq_domain_hrv, baevsky_si, calc_recovery,
                            calc_strain, calc_stress)
from common.preprocessing import compute_rhr

BERLIN = timezone(timedelta(hours=1))
PHASES = ["awake", "light", "deep", "rem"]
INT2P = {0: "awake", 1: "light", 2: "deep", 3: "rem"}
COLORS = {"awake": "#e0506e", "light": "#4a90d9", "deep": "#1b3a6b", "rem": "#9b6dd6", "none": "#222"}
RES = 30  # timeline bin seconds


# ───────────────────────── timeline builders ─────────────────────────
def grid(start, end):
    return list(range(int(start), int(end), RES))


def tl_from_steps(steps, start, end):
    """steps: list of {ts,phase} step-function. -> label per RES bin."""
    g = grid(start, end)
    out = []
    if not steps:
        return ["none"] * len(g)
    ts = [s["ts"] for s in steps]
    ph = [s["phase"] for s in steps]
    j = 0
    for t in g:
        while j + 1 < len(ts) and ts[j + 1] <= t:
            j += 1
        out.append(ph[j] if ts[0] <= t else "none")
    return out


def tl_from_gt(sec_gt, start, end):
    g = grid(start, end)
    return [sec_gt.get(t, sec_gt.get(t - t % 1, "none")) for t in
            (min(sec_gt.keys(), key=lambda k: abs(k - t)) if sec_gt else 0 for t in g)] if False else \
           [_gt_at(sec_gt, t) for t in g]


def _gt_at(sec_gt, t):
    for d in range(RES):
        if t + d in sec_gt:
            return sec_gt[t + d]
        if t - d in sec_gt:
            return sec_gt[t - d]
    return "none"


def tl_from_windows(tss, ints, start, end):
    steps = [{"ts": int(t), "phase": INT2P.get(int(p), "light")} for t, p in zip(tss, ints)]
    return tl_from_steps(steps, start, end)


def mix_label(a12, a5):
    """Mix of algo12 (production hybrid) + algo5 (base). algo12 leads; graft
    algo5's one strength — REM recall (80% vs 74%) — where algo12 only sees light."""
    if a12 == a5:
        return a12
    if a12 == "none":
        return a5
    if a5 == "none":
        return a12
    if a5 == "rem" and a12 == "light":
        return "rem"
    return a12


def tl_mix(tl12, tl5):
    return [mix_label(a, b) for a, b in zip(tl12, tl5)]


def recalls(truth, pred):
    """Per-class recall + overall agreement, over bins where truth is a real stage."""
    cm = Counter()
    for a, b in zip(truth, pred):
        if a == "none":
            continue
        cm[(a, b)] += 1
    rec = {}
    for p in PHASES:
        tot = sum(v for (a, _), v in cm.items() if a == p)
        hit = cm.get((p, p), 0)
        rec[p] = hit / tot if tot else None
    total = sum(cm.values())
    agree = sum(v for (a, b), v in cm.items() if a == b) / total if total else 0
    return rec, agree


# ───────────────────────── render ─────────────────────────
def svg_strip(tl, width=1100, h=26):
    n = len(tl)
    if n == 0:
        return ""
    bw = width / n
    rects = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and tl[j + 1] == tl[i]:
            j += 1
        x = i * bw
        w = (j - i + 1) * bw
        rects.append(f'<rect x="{x:.1f}" y="0" width="{w:.2f}" height="{h}" fill="{COLORS.get(tl[i], "#222")}"/>')
        i = j + 1
    return f'<svg width="{width}" height="{h}" style="display:block;border-radius:3px">{"".join(rects)}</svg>'


def fmt_recall(rec, agree):
    parts = [f'<b>{agree:.0%}</b>']
    for p in PHASES:
        v = rec[p]
        parts.append(f'<span style="color:{COLORS[p]}">{p[0].upper()}:{("%.0f%%"%(v*100)) if v is not None else "—"}</span>')
    return " · ".join(parts)


def build(nights, daily_rows, out_path):
    css = """
    body{background:#0d1117;color:#c9d1d9;font:14px/1.5 system-ui,sans-serif;margin:0;padding:24px}
    h1{font-size:22px;margin:0 0 4px}.sub{color:#8b949e;margin-bottom:20px}
    .card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:14px 16px;margin-bottom:14px}
    .date{font-weight:700;font-size:15px;margin-bottom:10px}
    .row{display:grid;grid-template-columns:120px 1fr;gap:10px;align-items:center;margin:5px 0}
    .lbl{font-size:12px;text-align:right;color:#8b949e}.lbl b{color:#c9d1d9}
    .rc{font-size:11px;color:#8b949e;margin:1px 0 8px 130px}
    .legend{margin:10px 0 20px;font-size:12px}.legend span{padding:2px 8px;border-radius:3px;margin-right:6px;color:#fff}
    table{border-collapse:collapse;width:100%;font-size:12px;margin-top:6px}
    th,td{border:1px solid #30363d;padding:4px 8px;text-align:right}th{background:#21262d}td:first-child,th:first-child{text-align:left}
    .win{color:#3fb950;font-weight:700}.lose{color:#f85149}
    h2{font-size:17px;margin:26px 0 6px;border-top:1px solid #30363d;padding-top:18px}
    """
    leg = "".join(f'<span style="background:{COLORS[p]}">{p}</span>' for p in PHASES)

    # summary recall table
    algos = ["Whoop truth", "algo12_v3", "algo12_v2", "algo5_ml"]
    agg = {a: {"agree": [], **{p: [] for p in PHASES}} for a in algos[1:]}
    for nt in nights:
        for a in algos[1:]:
            r = nt["rec"][a]
            agg[a]["agree"].append(r[1])
            for p in PHASES:
                if r[0][p] is not None:
                    agg[a][p].append(r[0][p])
    sumrows = ""
    best_overall = max(algos[1:], key=lambda a: np.mean(agg[a]["agree"]) if agg[a]["agree"] else 0)
    for a in algos[1:]:
        ov = np.mean(agg[a]["agree"]) if agg[a]["agree"] else 0
        cells = "".join(f"<td>{(np.mean(agg[a][p])*100):.0f}%</td>" if agg[a][p] else "<td>—</td>" for p in PHASES)
        cls = ' class="win"' if a == best_overall else ""
        sumrows += f'<tr><td{cls}>{a}</td><td{cls}>{ov*100:.1f}%</td>{cells}</tr>'

    # per-night cards
    cards = ""
    for nt in nights:
        rows = ""
        for a in algos:
            strip = svg_strip(nt["tl"][a])
            if a == "Whoop truth":
                rows += f'<div class="row"><div class="lbl"><b>{a}</b></div>{strip}</div>'
            else:
                rows += f'<div class="row"><div class="lbl">{a}</div>{strip}</div>'
                rows += f'<div class="rc">{fmt_recall(*nt["rec"][a])}</div>'
        cards += f'<div class="card"><div class="date">{nt["date"]} · {nt["onset"]}→{nt["wake"]} · {nt["dur"]:.0f} min sensor</div>{rows}</div>'

    # daily RR table
    drows = ""
    for d in daily_rows:
        drows += (f'<tr><td>{d["date"]}</td><td>{d["rmssd"] or "—"}</td><td>{d["sdnn"] or "—"}</td>'
                  f'<td>{d["lf_hf"] or "—"}</td><td>{d["resp"] or "—"}</td><td>{d["si"] or "—"}</td>'
                  f'<td>{d["recovery"] if d["recovery"] is not None else "—"}</td>'
                  f'<td>{d["stress"] if d["stress"] is not None else "—"}</td>'
                  f'<td>{d["strain"] if d["strain"] is not None else "—"}</td><td>{d["nbeats"]}</td></tr>')

    html = f"""<!doctype html><html><head><meta charset=utf-8><title>Whoop truth vs algo12 vs algo5</title>
<style>{css}</style></head><body>
<h1>Whoop truth vs algo12_v3 vs algo12_v2 vs algo5_ml</h1>
<div class=sub>Sleep staging on shared time axis. algo12_v3 = NEW champion: 4-state Viterbi over gate-driven emissions (HSMM search winner)
+ per-night REM-gate smoothing — OOF 76.9 acc / min-recall 73.5 / REM 77.0 (v2: 75.5 / 73.4 / 73.4). algo5_ml = base. RR daily metrics below.</div>
<div class=legend>{leg}</div>
<h2>Summary — mean per-class recall vs Whoop ({len(nights)} nights)</h2>
<table><tr><th>algorithm</th><th>overall</th><th>awake</th><th>light</th><th>deep</th><th>rem</th></tr>{sumrows}</table>
<h2>Per-night hypnograms</h2>
{cards}
<h2>Daily RR-based metrics (HRV · beat-to-beat RR our staging algos ignore)</h2>
<table><tr><th>date</th><th>RMSSD</th><th>SDNN</th><th>LF/HF</th><th>resp</th><th>Baevsky SI</th>
<th>Recovery</th><th>Stress</th><th>Strain</th><th>#beats</th></tr>{drows}</table>
<div class=sub style=margin-top:18px>Recovery=Plews lnRMSSD z (needs ≥5 baseline nights). Strain=Banister TRIMP 0..21. Stress=Baevsky SI z.</div>
</body></html>"""
    out_path.write_text(html)
    return out_path


# ───────────────────────── main ─────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--nights", type=int, default=14)
    args = ap.parse_args()

    print("Loading sensor DB...")
    df = load_from_db()
    df = df[df["timestamp"].between(1700000000, 1780000000)]

    print("Training algo5_ml (in-sample)...")
    X, y, nid, ndates, wts = build_training_data(df)
    a5 = MLScoringEngine()
    a5.train_phase_model(X, y, nid)

    print("Loading algo12_seq hybrid model...")
    a12v2 = CascadeModelV2()
    a12v3 = CascadeModelV3()

    dd = HERE.parent / "whoop_backup" / "deep_dive"
    all_dates = sorted(f.stem for f in dd.glob("2026-*.json"))

    # collect baselines for RR metrics (chronological RMSSD / SI history)
    rmssd_hist, si_hist = [], []
    daily_rows = []
    nights = []

    print(f"Processing nights (target {args.nights} with full coverage)...")
    for ds in all_dates:
        try:
            sec_gt, start_ts, end_ts = _parse_deep_dive_sleep_bounds(ds)
        except Exception:
            sec_gt, start_ts, end_ts = None, None, None
        if not sec_gt or start_ts is None:
            continue
        night = df[df["timestamp"].between(start_ts - 1800, end_ts + 1800)]
        if len(night) < 800:
            continue
        rhr = compute_rhr(night)

        # RR-based daily metrics (always, for the daily table)
        rr = night["rr1_ms"].dropna().tolist()
        td = time_domain_hrv(rr); fd = freq_domain_hrv(rr); si = baevsky_si(rr)
        rec = calc_recovery(td["rmssd"], list(rmssd_hist))
        strs = calc_stress(rr, list(si_hist))
        max_hr = max(180.0, float(night["hr"].max()) if len(night) else 180.0)
        strn = calc_strain(build_minutes(night), rhr, max_hr)
        daily_rows.append(dict(date=ds, rmssd=td["rmssd"], sdnn=td["sdnn"], lf_hf=fd["lf_hf"],
                               resp=fd["resp_rate"], si=si["si"], recovery=rec["score"],
                               stress=strs["score"], strain=strn["score"], nbeats=td["n_beats"]))
        if td["rmssd"]:
            rmssd_hist.append(td["rmssd"])
        if si["si"]:
            si_hist.append(si["si"])

        # hypnograms (only for the most recent N nights to keep page light)
        if len(nights) < args.nights and len([d for d in all_dates if d >= ds]) <= args.nights + 6:
            # algo12
            t3, p3 = a12v3.predict(night, start_ts, end_ts)
            tl_v3 = tl_from_windows(t3, p3, start_ts, end_ts)
            # algo5
            ph5 = a5.predict_phases(night, rhr, start_ts, end_ts)
            steps5 = [{"ts": int(start_ts + i * WINDOW_SEC), "phase": p["phase"]} for i, p in enumerate(ph5)]
            tl_5 = tl_from_steps(steps5, start_ts, end_ts)
            # truth
            tl_gt = [_gt_at(sec_gt, t) for t in grid(start_ts, end_ts)]

            def loc(ts):
                return datetime.fromtimestamp(ts, BERLIN).strftime("%H:%M")
            t2, p2 = a12v2.predict(night, start_ts, end_ts)
            tl_v2 = tl_from_windows(t2, p2, start_ts, end_ts)
            nights.append(dict(
                date=ds, onset=loc(start_ts), wake=loc(end_ts), dur=len(night) / 30.0,
                tl={"Whoop truth": tl_gt, "algo12_v3": tl_v3, "algo12_v2": tl_v2, "algo5_ml": tl_5},
                rec={"algo12_v3": recalls(tl_gt, tl_v3), "algo12_v2": recalls(tl_gt, tl_v2),
                     "algo5_ml": recalls(tl_gt, tl_5)},
            ))
            print(f"  {ds}: v3={nights[-1]['rec']['algo12_v3'][1]:.0%} "
                  f"v2={nights[-1]['rec']['algo12_v2'][1]:.0%} "
                  f"algo5={nights[-1]['rec']['algo5_ml'][1]:.0%}")

    nights.reverse()
    daily_rows = daily_rows[-30:][::-1]
    out = build(nights, daily_rows, HERE / "openstrap_compare.html")
    print(f"\nWrote {out}  ({len(nights)} hypnogram nights, {len(daily_rows)} daily rows)")

    if args.serve:
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(HERE))
        with socketserver.TCPServer(("", args.port), handler) as httpd:
            print(f"Serving http://localhost:{args.port}/openstrap_compare.html  (Ctrl-C to stop)")
            httpd.serve_forever()


if __name__ == "__main__":
    main()
