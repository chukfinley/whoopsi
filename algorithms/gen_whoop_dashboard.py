"""Whoop-app-quality dashboard.

Per-day card:
  - Circular score gauges: Recovery (green/yellow/red), Sleep (blue), Strain (blue)
  - Vitals strip: HRV / RHR / Resp Rate / Sleep Total
  - Hypnogram for main sleep session (phase color bars)
  - Sleep sessions WHOOP GT vs OURS comparison
  - 24h day strip with detected sleep windows

Pipeline per date:
  1. Sleep/wake gate → P(asleep) per 2-min window
  2. Cluster contiguous asleep windows → sleep sessions
  3. Phase classifier on sleep sessions → hypnogram
  4. algo5 full_analysis → recovery/sleep/strain scores
  5. Whoop GT pulled from deep_dive/ + activities/

Usage:
    python3 gen_whoop_dashboard.py --date 2026-05-26
    python3 gen_whoop_dashboard.py --date all --days 14
"""
import argparse
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from algo5_ml.engine import MLScoringEngine
from algo5_ml.sleep_gate import SleepGate, load_sleep_windows
from common.preprocessing import compute_rhr
from data.db_loader import load_from_db

try:
    from zoneinfo import ZoneInfo
    TZ = ZoneInfo("Europe/Berlin")
except Exception:
    TZ = timezone(timedelta(hours=2))   # CEST fallback
GATE_THRESH = 0.5
MIN_SLEEP_RUN_MIN = 10


def cluster_sleep_sessions(gate_preds, threshold=GATE_THRESH, min_minutes=MIN_SLEEP_RUN_MIN,
                            backext_thresh=0.30, backext_max_min=90,
                            forwext_thresh=0.30, forwext_max_min=30):
    """Cluster contiguous asleep windows; back-extend onset & forward-extend wake.

    Back-extension: from each session start, walk backward while P(asleep) >= backext_thresh
    (up to backext_max_min minutes) to capture quiet pre-sleep "lying still" period.
    Likewise forward-extend the wake side.
    """
    if not gate_preds:
        return []
    states = [(ts, p >= threshold, p) for ts, p in gate_preds]
    # Fill 1-window gap
    for i in range(1, len(states) - 1):
        if not states[i][1] and states[i-1][1] and states[i+1][1]:
            states[i] = (states[i][0], True, states[i][2])

    sessions = []
    in_sleep = False
    run_start_idx = None
    run_probs = []
    for i, (ts, asleep, p) in enumerate(states):
        if asleep and not in_sleep:
            in_sleep = True; run_start_idx = i; run_probs = [p]
        elif asleep:
            run_probs.append(p)
        elif in_sleep:
            # Close session at index i
            sessions.append({"start_idx": run_start_idx, "end_idx": i,
                            "mean_prob": float(np.mean(run_probs))})
            in_sleep = False
    if in_sleep:
        sessions.append({"start_idx": run_start_idx, "end_idx": len(states),
                        "mean_prob": float(np.mean(run_probs))})

    # Back/forward extension
    out = []
    for s in sessions:
        si = s["start_idx"]; ei = s["end_idx"]
        # walk back
        new_si = si
        for j in range(si - 1, max(-1, si - backext_max_min // 2), -1):
            if j < 0: break
            if states[j][2] >= backext_thresh:
                new_si = j
            else:
                break
        # walk forward
        new_ei = ei
        for j in range(ei, min(len(states), ei + forwext_max_min // 2)):
            if states[j][2] >= forwext_thresh:
                new_ei = j + 1
            else:
                break
        start_ts = states[new_si][0]
        end_ts = states[new_ei - 1][0] + 120 if new_ei <= len(states) else states[-1][0] + 120
        out.append({
            "start_ts": start_ts,
            "end_ts": end_ts,
            "duration_min": (end_ts - start_ts) / 60,
            "mean_prob": s["mean_prob"],
        })
    return [s for s in out if s["duration_min"] >= min_minutes]


PHASE_FROM_SCRUBBER = {
    "AWAKE": "awake",
    "LIGHT_SLEEP": "light",
    "SWS_SLEEP": "deep",
    "REM_SLEEP": "rem",
}


def _parse_12h(t: str, day_date) -> int:
    """Parse '1:02 AM' → minutes-of-day local (0-1439, wraps allowed)."""
    m = re.match(r'(\d{1,2}):(\d{2})\s*([AP]M)', t)
    if not m:
        return None
    h = int(m.group(1)) % 12
    if m.group(3) == "PM":
        h += 12
    return h * 60 + int(m.group(2))


def load_whoop_gt(date_str: str, day_date) -> dict:
    """Pull Recovery/Sleep/Strain scores + minutely 4-phase hypnogram from deep_dive."""
    fn = Path("whoop_backup/deep_dive") / f"{date_str}.json"
    if not fn.exists():
        fn = Path("../whoop_backup/deep_dive") / f"{date_str}.json"
        if not fn.exists():
            return {"scores": {}, "phases": []}
    text = fn.read_text()
    out = {"scores": {}, "phases": []}

    # Scores — keyed by id field
    id_map = {"SLEEP_SCORE_GAUGE": "sleep", "RECOVERY_SCORE_GAUGE": "recovery", "STRAIN_SCORE_GAUGE": "strain"}
    for m in re.finditer(r'"id"\s*:\s*"([A-Z_]+_SCORE_GAUGE)"[^}]{0,300}?"score_display"\s*:\s*"([^"]+)"', text):
        key = id_map.get(m.group(1))
        if not key or key in out["scores"]:
            continue
        try:
            out["scores"][key] = float(m.group(2))
        except Exception:
            pass

    # Hypnogram — only entries with phase scrubber_style
    pat = re.compile(r'"secondary_contextual_display"\s*:\s*"(\d{1,2}:\d{2}\s*[AP]M)"[^}]*?"scrubber_style"\s*:\s*"([A-Z_]+)"')
    phase_entries = []
    seen_ts = set()
    for t_str, scrub in pat.findall(text):
        if scrub not in PHASE_FROM_SCRUBBER:
            continue
        mod = _parse_12h(t_str, day_date)
        if mod is None:
            continue
        if (mod, scrub) in seen_ts:
            continue
        seen_ts.add((mod, scrub))
        phase_entries.append({"min": mod, "phase": PHASE_FROM_SCRUBBER[scrub]})
    # Sort by min; resolve midnight wrap (entries < 12:00 after entries > 12:00 = next day)
    if phase_entries:
        # First entry minute
        sorted_minutes = sorted(set(p["min"] for p in phase_entries))
        # If we have both 22:00 and 02:00 → wrap. Add 24h to the early ones.
        if sorted_minutes and sorted_minutes[-1] - sorted_minutes[0] > 720:  # >12h span
            # Find gap > 6h
            gap_start = None
            for i in range(1, len(sorted_minutes)):
                if sorted_minutes[i] - sorted_minutes[i-1] > 360:
                    gap_start = sorted_minutes[i]
                    break
            if gap_start is not None:
                for p in phase_entries:
                    if p["min"] < gap_start - 6*60:
                        p["min"] += 24*60
        phase_entries.sort(key=lambda x: x["min"])

    out["phases"] = phase_entries
    return out


def analyze_day(df, day, engine, gate, gt_windows):
    day_df = df[df["date"] == day].copy()
    if len(day_df) < 1000:
        return None

    rhr_day = compute_rhr(day_df)
    day_start = datetime.combine(day, datetime.min.time()).replace(tzinfo=TZ).timestamp()
    day_end = day_start + 24 * 3600

    # Sleep/wake gate
    gate_preds = gate.predict_day(day_df, rhr_day, day_start, day_end)
    sessions = cluster_sleep_sessions(gate_preds)

    # Phase classify each session
    for s in sessions:
        phases = engine.predict_phases(day_df, rhr_day, s["start_ts"], s["end_ts"])
        # Cap Deep at 25% — if over, demote excess to Light (keep highest-Deep-likelihood ones)
        deep_count = sum(1 for p in phases if p["phase"] == "deep")
        deep_cap = int(len(phases) * 0.25)
        if deep_count > deep_cap:
            # Find Deep entries; keep first deep_cap, rest → light
            n_demote = deep_count - deep_cap
            for p in phases[::-1]:  # demote later-night Deep first (more likely false)
                if n_demote <= 0: break
                if p["phase"] == "deep":
                    p["phase"] = "light"; n_demote -= 1
        s["phases"] = [{"t": p["time"], "phase": p["phase"]} for p in phases]
        cnt = Counter(p["phase"] for p in phases)
        n = max(len(phases), 1)
        s["light_min"] = cnt["light"] * 2
        s["deep_min"] = cnt["deep"] * 2
        s["rem_min"] = cnt["rem"] * 2
        s["awake_min"] = cnt["awake"] * 2
        s["efficiency"] = round((1 - cnt["awake"]/n) * 100, 1)

    # Full ML analysis (scores)
    try:
        full = engine.full_analysis(df, day)
    except Exception as e:
        print(f"    full_analysis failed: {e}")
        full = {}

    # Whoop GT scores + hypnogram
    gt = load_whoop_gt(day.isoformat(), day)
    gt_scores = gt["scores"]
    gt_phases = gt["phases"]

    # GT sleep windows
    gt_sess = []
    for s, e in gt_windows.get(day.isoformat(), []):
        gt_sess.append({
            "start_ts": s, "end_ts": e,
            "duration_min": (e - s)/60,
            "type": "sleep" if (e - s) > 7200 else "nap",
        })

    # Day-level vitals
    hr_v = day_df["hr"][day_df["hr"] > 30].values
    hr_med = float(np.median(hr_v)) if len(hr_v) else 0
    hr_p10 = float(np.percentile(hr_v, 10)) if len(hr_v) > 10 else 0

    timeline = [{"ts": ts, "p_sleep": round(p, 3)} for ts, p in gate_preds]

    return {
        "date": day.isoformat(),
        "weekday": day.strftime("%a").upper(),
        "rhr": full.get("rhr_bpm", round(rhr_day, 1)),
        "hrv": full.get("hrv_ms", 0),
        "resp": full.get("resp_rate", 14.0),
        "recovery": full.get("recovery", 50),
        "sleep_score": full.get("sleep_score", 50),
        "strain": full.get("strain", 0),
        "stress_avg": full.get("stress_avg", 0),
        "stress_high_pct": full.get("stress_high_pct", 0),
        "vo2max": full.get("vo2max", 0),
        "gt_recovery": gt_scores.get("recovery"),
        "gt_sleep": gt_scores.get("sleep"),
        "gt_strain": gt_scores.get("strain"),
        "hr_median": round(hr_med, 1),
        "hr_p10": round(hr_p10, 1),
        "n_records": len(day_df),
        "detected_sessions": sessions,
        "gt_sessions": gt_sess,
        "gt_phases": gt_phases,
        "timeline": timeline,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="all")
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--out", default="whoop_dashboard.html")
    args = ap.parse_args()

    print("Loading sensor data...")
    df = load_from_db()
    df["date"] = pd.to_datetime(df["timestamp"], unit="s", utc=True).dt.tz_convert("Europe/Berlin").dt.date

    gt = load_sleep_windows()
    engine = MLScoringEngine(); engine.load()
    gate = SleepGate().load()
    if gate.model is None:
        sys.exit("Sleep gate not trained — run: python3 -m algo5_ml.sleep_gate")

    if args.date == "all":
        today = datetime.now(TZ).date()
        counts = df.groupby("date").size().to_dict()
        all_dates = sorted(d for d in df["date"].unique() if d <= today and counts.get(d, 0) >= 5000)
        cutoff = all_dates[-args.days]
        dates = [d for d in all_dates if d >= cutoff]
    else:
        dates = [datetime.strptime(args.date, "%Y-%m-%d").date()]

    print(f"Analyzing {len(dates)} dates...")
    days = []
    for d in dates:
        print(f"  {d}...")
        result = analyze_day(df, d, engine, gate, gt)
        if result:
            days.append(result)

    Path(args.out).write_text(render_html(days))
    print(f"\nDashboard → {args.out}")


# ─────────────────────────────────────────────────────────────────────────────
# HTML render
# ─────────────────────────────────────────────────────────────────────────────

def render_html(days: list) -> str:
    return TEMPLATE.replace("__DATA__", json.dumps(days, default=str))


TEMPLATE = r"""<!DOCTYPE html><html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>RECOVERY · SLEEP · STRAIN</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700;800&family=Bricolage+Grotesque:opsz,wght@12..96,200..800&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#050507; --bg2:#0a0a0d; --card:#101013; --card2:#16161a; --border:#1f1f24;
  --text:#f5f5f7; --dim:#7a7a85; --dim2:#4a4a52;
  --rec-hi:#16ec06; --rec-mid:#f5c542; --rec-lo:#ff3742;
  --sleep:#0093e7; --sleep-glow:#0093e766;
  --strain:#0094ff;
  --awake:#ff7043; --light:#42a5f5; --deep:#1a237e; --rem:#ab47bc;
  --gt:#16ec06; --ours:#ffaa00;
}
*{margin:0;padding:0;box-sizing:border-box;-webkit-font-smoothing:antialiased}
html,body{background:var(--bg);color:var(--text);font-family:'Manrope',sans-serif;min-height:100vh;font-feature-settings:'cv11','ss01','ss02'}
body::before{content:"";position:fixed;inset:0;pointer-events:none;z-index:1;
  background:radial-gradient(circle at 20% 0%,rgba(0,147,231,0.06),transparent 50%),
             radial-gradient(circle at 80% 100%,rgba(22,236,6,0.04),transparent 50%);}
.app{max-width:1280px;margin:0 auto;padding:24px 20px 80px;position:relative;z-index:2}

/* Header */
.head{display:flex;align-items:baseline;justify-content:space-between;padding:24px 0 32px;border-bottom:1px solid var(--border);margin-bottom:24px}
.head h1{font-family:'Bricolage Grotesque',serif;font-weight:300;font-size:32px;letter-spacing:-1px;line-height:1}
.head h1 b{font-weight:700;background:linear-gradient(135deg,#fff 30%,#7a7a85);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
.head .meta{font-family:'JetBrains Mono',monospace;font-size:11px;color:var(--dim);letter-spacing:1px;text-transform:uppercase}

/* Nav */
.nav{display:flex;gap:6px;overflow-x:auto;padding-bottom:20px;margin-bottom:24px;scrollbar-width:thin;scrollbar-color:#2a2a30 transparent}
.nav::-webkit-scrollbar{height:6px}.nav::-webkit-scrollbar-thumb{background:#2a2a30;border-radius:3px}
.nb{flex-shrink:0;background:var(--card);border:1px solid var(--border);border-radius:10px;padding:10px 16px;cursor:pointer;color:var(--dim);font-family:'JetBrains Mono',monospace;font-size:11px;font-weight:500;letter-spacing:0.5px;transition:all .2s;display:flex;flex-direction:column;align-items:center;gap:2px;min-width:74px}
.nb:hover{color:var(--text);border-color:#2c2c33;transform:translateY(-1px)}
.nb.active{background:linear-gradient(145deg,#1a1a20,#101013);border-color:#3a3a45;color:var(--text);box-shadow:0 8px 24px -8px rgba(0,147,231,0.4),inset 0 1px 0 rgba(255,255,255,0.06)}
.nb .dow{font-size:9px;color:var(--dim);font-weight:600}
.nb.active .dow{color:var(--sleep)}

/* Day card */
.day{display:none;animation:slideIn .4s cubic-bezier(.2,.8,.2,1)}
.day.active{display:block}
@keyframes slideIn{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}

.day-title{display:flex;align-items:baseline;gap:16px;margin-bottom:24px}
.day-title h2{font-family:'Bricolage Grotesque',serif;font-weight:200;font-size:48px;letter-spacing:-2px;line-height:.9}
.day-title h2 b{font-weight:600}
.day-title .sub{font-family:'JetBrains Mono',monospace;font-size:11px;color:var(--dim);letter-spacing:1px;text-transform:uppercase}

/* Gauges grid */
.gauges{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-bottom:14px}
.gauge-card{background:linear-gradient(180deg,var(--card),var(--bg2));border:1px solid var(--border);border-radius:20px;padding:24px;position:relative;overflow:hidden;transition:transform .3s}
.gauge-card:hover{transform:translateY(-2px)}
.gauge-card::before{content:"";position:absolute;inset:0;background:radial-gradient(circle at 80% 20%,var(--accent-glow),transparent 60%);opacity:.4;pointer-events:none}
.gauge-card .label{font-family:'JetBrains Mono',monospace;font-size:10px;color:var(--dim);letter-spacing:2px;text-transform:uppercase;margin-bottom:20px;position:relative}
.gauge-card.rec{--accent-glow:rgba(22,236,6,0.15)}
.gauge-card.slp{--accent-glow:rgba(0,147,231,0.18)}
.gauge-card.str{--accent-glow:rgba(0,148,255,0.18)}

.gauge-wrap{display:flex;align-items:center;gap:24px;position:relative}
.gauge{width:140px;height:140px;flex-shrink:0;position:relative}
.gauge svg{transform:rotate(-90deg);overflow:visible}
.gauge .arc-bg{fill:none;stroke:#1e1e23;stroke-width:6;stroke-linecap:round}
.gauge .arc{fill:none;stroke-width:6;stroke-linecap:round;stroke-dasharray:0 360;transition:stroke-dasharray 1.2s cubic-bezier(.3,.7,.3,1);filter:drop-shadow(0 0 8px currentColor)}
.gauge .gv{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:2px}
.gauge .gv .v{font-family:'Bricolage Grotesque',serif;font-weight:700;font-size:44px;line-height:.95;letter-spacing:-2px;color:var(--accent)}
.gauge .gv .u{font-family:'JetBrains Mono',monospace;font-size:9px;color:var(--dim);letter-spacing:1.5px;text-transform:uppercase;font-weight:600}

.gauge-card.rec .arc{stroke:var(--accent)}
.gauge-card.slp .arc{stroke:var(--sleep)}
.gauge-card.slp .gv .v{color:var(--sleep)}
.gauge-card.str .arc{stroke:var(--strain)}
.gauge-card.str .gv .v{color:var(--strain)}

.gauge-info{flex:1;min-width:0}
.gauge-info .compare{font-family:'JetBrains Mono',monospace;font-size:10px;color:var(--dim);letter-spacing:0.5px;display:flex;flex-direction:column;gap:8px}
.gauge-info .compare-row{display:flex;align-items:center;justify-content:space-between;padding:6px 10px;background:#0d0d10;border-radius:8px}
.gauge-info .compare-row .l{font-weight:600;font-size:9px;letter-spacing:1px}
.gauge-info .compare-row.gt .l{color:var(--gt)}
.gauge-info .compare-row.ours .l{color:var(--ours)}
.gauge-info .compare-row .v{font-weight:700;font-size:13px;color:var(--text)}
.gauge-info .compare-row .diff{font-size:9px;padding:2px 6px;border-radius:4px;background:#1a1a1f;color:var(--dim);font-weight:500}
.gauge-info .compare-row .diff.good{color:var(--rec-hi);background:rgba(22,236,6,0.08)}
.gauge-info .compare-row .diff.bad{color:var(--rec-lo);background:rgba(255,55,66,0.08)}

/* Vitals strip */
.vitals{display:grid;grid-template-columns:repeat(5,1fr);gap:14px;margin-bottom:14px}
.vital{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:18px 20px;position:relative;overflow:hidden}
.vital::after{content:"";position:absolute;left:0;top:0;bottom:0;width:2px;background:var(--accent,var(--sleep))}
.vital .v{font-family:'Bricolage Grotesque',serif;font-weight:600;font-size:30px;letter-spacing:-1px;line-height:1;margin-top:6px}
.vital .v small{font-family:'Manrope',sans-serif;font-weight:500;font-size:14px;color:var(--dim);margin-left:3px}
.vital .l{font-family:'JetBrains Mono',monospace;font-size:9px;color:var(--dim);letter-spacing:1.5px;text-transform:uppercase;font-weight:600}
.vital .hint{font-family:'JetBrains Mono',monospace;font-size:9px;color:var(--dim2);margin-top:8px;letter-spacing:0.5px}

/* Hypnogram */
.hypno-card{background:var(--card);border:1px solid var(--border);border-radius:18px;padding:24px;margin-bottom:14px;position:relative;overflow:hidden}
.section-h{display:flex;align-items:center;justify-content:space-between;margin-bottom:18px}
.section-h h3{font-family:'JetBrains Mono',monospace;font-size:11px;letter-spacing:2px;text-transform:uppercase;color:var(--dim);font-weight:600}
.section-h .tags{display:flex;gap:6px}
.tag{font-family:'JetBrains Mono',monospace;font-size:9px;font-weight:600;color:var(--dim);background:#0d0d10;border:1px solid var(--border);padding:4px 10px;border-radius:50px;letter-spacing:0.5px}
.tag.gt{color:var(--gt);border-color:rgba(22,236,6,0.3)}
.tag.ours{color:var(--ours);border-color:rgba(255,170,0,0.3)}

.hypno-wrap{display:flex;flex-direction:column;gap:8px}
.hypno-row{display:flex;align-items:center;gap:14px}
.hypno-row .src{font-family:'JetBrains Mono',monospace;font-size:9px;font-weight:700;color:var(--dim);letter-spacing:1px;width:46px;text-align:right}
.hypno-row .src.gt{color:var(--gt)}
.hypno-row .src.ours{color:var(--ours)}
.hypno{flex:1;height:60px;background:#0a0a0d;border-radius:10px;position:relative;overflow:hidden;border:1px solid var(--border)}
.hypno canvas{display:block;width:100%;height:100%}
.hypno-axis{display:flex;justify-content:space-between;font-family:'JetBrains Mono',monospace;font-size:9px;color:var(--dim2);padding:8px 0 0 60px;font-weight:500;letter-spacing:0.5px}

.phase-legend{display:flex;gap:14px;margin-top:14px;padding-top:14px;border-top:1px solid var(--border);font-family:'JetBrains Mono',monospace;font-size:10px;color:var(--dim);font-weight:500}
.phase-legend .pl{display:flex;align-items:center;gap:6px;letter-spacing:0.5px}
.phase-legend .pl::before{content:"";width:10px;height:10px;border-radius:3px}
.phase-legend .pl.awake::before{background:var(--awake)}
.phase-legend .pl.light::before{background:var(--light)}
.phase-legend .pl.deep::before{background:var(--deep)}
.phase-legend .pl.rem::before{background:var(--rem)}

/* Sessions */
.sessions{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:14px}
.sess-card{background:var(--card);border:1px solid var(--border);border-radius:18px;padding:24px;position:relative;overflow:hidden}
.sess-card.gt{border-left:3px solid var(--gt)}
.sess-card.ours{border-left:3px solid var(--ours)}
.sess-card h3{font-family:'JetBrains Mono',monospace;font-size:10px;letter-spacing:2px;text-transform:uppercase;color:var(--dim);font-weight:600;margin-bottom:16px;display:flex;align-items:center;gap:8px}
.sess-card.gt h3::before{content:"";width:8px;height:8px;border-radius:50%;background:var(--gt);box-shadow:0 0 8px var(--gt)}
.sess-card.ours h3::before{content:"";width:8px;height:8px;border-radius:50%;background:var(--ours);box-shadow:0 0 8px var(--ours)}
.sess-list{display:flex;flex-direction:column;gap:8px}
.sess{background:#0a0a0d;border:1px solid var(--border);border-radius:12px;padding:14px 16px;display:flex;align-items:center;justify-content:space-between;transition:transform .2s}
.sess:hover{transform:translateX(2px)}
.sess .time{font-family:'JetBrains Mono',monospace;font-size:13px;font-weight:600;letter-spacing:0.5px;color:var(--text)}
.sess .dur{font-family:'Bricolage Grotesque',serif;font-weight:600;font-size:16px;color:var(--text);letter-spacing:-0.5px}
.sess .type{font-family:'JetBrains Mono',monospace;font-size:8px;font-weight:700;letter-spacing:1px;text-transform:uppercase;padding:3px 8px;border-radius:4px;background:#16161a;color:var(--dim)}
.sess .type.nap{background:rgba(0,147,231,0.1);color:var(--sleep)}
.sess .type.sleep{background:rgba(171,71,188,0.1);color:var(--rem)}
.sess .badge{font-family:'JetBrains Mono',monospace;font-size:9px;font-weight:600;padding:3px 8px;border-radius:4px;letter-spacing:0.5px}
.sess .badge.match{background:rgba(22,236,6,0.1);color:var(--rec-hi)}
.sess .badge.fp{background:rgba(245,197,66,0.1);color:var(--rec-mid)}
.sess .badge.miss{background:rgba(255,55,66,0.1);color:var(--rec-lo)}
.sess .meta{font-family:'JetBrains Mono',monospace;font-size:9px;color:var(--dim);letter-spacing:0.5px;text-align:right}
.empty{padding:20px;text-align:center;color:var(--dim2);font-family:'JetBrains Mono',monospace;font-size:11px;letter-spacing:1px}

/* Day strip */
.day-strip-card{background:var(--card);border:1px solid var(--border);border-radius:18px;padding:24px}
.daystrip{position:relative;height:72px;background:#0a0a0d;border-radius:10px;overflow:hidden;border:1px solid var(--border);margin-bottom:8px}
.daystrip canvas{display:block;width:100%;height:100%}
.daystrip-axis{display:flex;justify-content:space-between;font-family:'JetBrains Mono',monospace;font-size:9px;color:var(--dim2);padding:0 4px;font-weight:500;letter-spacing:0.5px}

/* Summary footer */
.summary{margin-top:24px;padding:18px 20px;background:linear-gradient(135deg,var(--card),var(--bg2));border:1px solid var(--border);border-radius:14px;font-family:'JetBrains Mono',monospace;font-size:11px;color:var(--dim);letter-spacing:0.5px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px}
.summary b{color:var(--text);font-weight:700}

@media(max-width:900px){
  .gauges{grid-template-columns:1fr}
  .vitals{grid-template-columns:repeat(2,1fr)}
  .sessions{grid-template-columns:1fr}
  .day-title h2{font-size:36px}
}
</style></head>
<body>
<div class="app">

<div class="head">
  <h1>RECOVERY · SLEEP · <b>STRAIN</b></h1>
  <div class="meta">REVERSE-ENGINEERED · WHOOP vs OURS</div>
</div>

<div class="nav" id="nav"></div>
<div id="content"></div>

<div class="summary" id="globalSummary"></div>

</div>

<script>
const DAYS = __DATA__;

const PHASE_COLOR = {awake:'#ff7043', light:'#42a5f5', deep:'#1a237e', rem:'#ab47bc', unknown:'#333'};

function fmt(ts){const d=new Date(ts*1000);return String(d.getUTCHours()+2).padStart(2,'0').slice(-2)+':'+String(d.getUTCMinutes()).padStart(2,'0');}
// Use local timezone offset properly
function fmtLocal(ts){
  const d=new Date(ts*1000);
  // Display in CEST (UTC+2)
  const h = (d.getUTCHours()+2)%24;
  return String(h).padStart(2,'0')+':'+String(d.getUTCMinutes()).padStart(2,'0');
}
function fmtDur(m){const h=Math.floor(m/60); const r=Math.round(m%60); return h?h+'h '+r+'m':r+'m';}
function recColor(v){if(v>=67)return 'var(--rec-hi)';if(v>=34)return 'var(--rec-mid)';return 'var(--rec-lo)';}
function recColorRaw(v){if(v>=67)return '#16ec06';if(v>=34)return '#f5c542';return '#ff3742';}

function arcLen(percent){const r=64;const c=2*Math.PI*r;return (percent/100)*c+' '+c;}

function renderGauge(card, val, max, accent){
  const svg = card.querySelector('svg');
  if(!svg) return;
  const arc = svg.querySelector('.arc');
  const pct = Math.max(0, Math.min(100, (val/max)*100));
  if(accent) card.style.setProperty('--accent', accent);
  // Animate
  requestAnimationFrame(()=>{
    setTimeout(()=>{
      arc.style.strokeDasharray = arcLen(pct);
    }, 100);
  });
}

function renderHypno(canvas, phases, dayStart){
  if(!canvas) return;
  const dpr = window.devicePixelRatio||1;
  const W = canvas.offsetWidth*dpr, H = canvas.offsetHeight*dpr;
  canvas.width=W; canvas.height=H;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle='#0a0a0d'; ctx.fillRect(0,0,W,H);
  if(!phases.length) return;
  // Parse first/last time to determine session window
  const first = phases[0].t.split(':').map(Number);
  const last = phases[phases.length-1].t.split(':').map(Number);
  const sessStart = first[0]*60+first[1];
  let sessEnd = last[0]*60+last[1]+2; // +2min per window
  if(sessEnd<=sessStart) sessEnd += 24*60; // crossed midnight
  const span = sessEnd - sessStart;
  // Draw 2-min bars
  for(let i=0;i<phases.length;i++){
    const p = phases[i];
    const t = p.t.split(':').map(Number);
    let m = t[0]*60+t[1];
    if(m<sessStart) m += 24*60;
    const x = ((m - sessStart)/span)*W;
    const w = (2/span)*W;
    const color = PHASE_COLOR[p.phase]||'#333';
    // Phase heights for vertical hypnogram look
    const phaseY = {awake:0.1, rem:0.3, light:0.5, deep:0.75};
    const yTop = (phaseY[p.phase]||0.5)*H;
    const yBot = H;
    // Bar from baseline to phase level
    ctx.fillStyle = color;
    ctx.fillRect(x, yTop, Math.max(w,1), yBot-yTop);
    // Highlight stripe at top
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.4;
    ctx.fillRect(x, yTop, Math.max(w,1), 2*dpr);
    ctx.globalAlpha = 1;
  }
}

function renderGTHypnoFromPhases(canvas, gtPhases){
  if(!canvas) return;
  const dpr = window.devicePixelRatio||1;
  const W = canvas.offsetWidth*dpr, H = canvas.offsetHeight*dpr;
  canvas.width=W; canvas.height=H;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle='#0a0a0d'; ctx.fillRect(0,0,W,H);
  if(!gtPhases.length){
    ctx.fillStyle='#4a4a52'; ctx.font=`${10*dpr}px JetBrains Mono`; ctx.textAlign='center';
    ctx.fillText('NO WHOOP HYPNOGRAM FOR THIS DAY', W/2, H/2);
    return;
  }
  // gtPhases: [{min: minutes-of-day, phase: 'awake'|'light'|'deep'|'rem'}]
  const startMin = gtPhases[0].min;
  const endMin = gtPhases[gtPhases.length-1].min + 1;
  const span = Math.max(endMin - startMin, 1);
  const phaseY = {awake:0.1, rem:0.3, light:0.5, deep:0.75};
  for(let i=0; i<gtPhases.length; i++){
    const p = gtPhases[i];
    const x = ((p.min - startMin)/span)*W;
    // Width = gap to next entry, or 1 min
    const nextMin = i+1 < gtPhases.length ? gtPhases[i+1].min : p.min+1;
    const w = Math.max(((nextMin - p.min)/span)*W, 1*dpr);
    const color = PHASE_COLOR[p.phase]||'#333';
    const yTop = (phaseY[p.phase]||0.5)*H;
    ctx.fillStyle = color;
    ctx.fillRect(x, yTop, w, H-yTop);
    ctx.globalAlpha = 0.5;
    ctx.fillRect(x, yTop, w, 2*dpr);
    ctx.globalAlpha = 1;
  }
}

function renderDayStrip(canvas, day){
  if(!canvas) return;
  const dpr = window.devicePixelRatio||1;
  const W = canvas.offsetWidth*dpr, H = canvas.offsetHeight*dpr;
  canvas.width=W; canvas.height=H;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle='#0a0a0d'; ctx.fillRect(0,0,W,H);
  if(!day.timeline.length) return;
  const dayStart = Math.floor(day.timeline[0].ts/86400)*86400;
  // Hour grid
  ctx.strokeStyle='#1f1f24'; ctx.lineWidth=1*dpr;
  for(let h=0;h<=24;h++){
    const x=(h/24)*W;
    ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,H);ctx.stroke();
  }
  // Lane heights
  const laneH = H/2;
  // Top lane: GT sessions (green blocks)
  for(const s of day.gt_sessions){
    const x=((s.start_ts-dayStart)/86400)*W;
    const x2=((s.end_ts-dayStart)/86400)*W;
    // Gradient
    const grad = ctx.createLinearGradient(x, 0, x2, 0);
    grad.addColorStop(0, '#16ec06aa');
    grad.addColorStop(1, '#16ec0666');
    ctx.fillStyle = grad;
    ctx.fillRect(x, 6, Math.max(x2-x,2), laneH-12);
    // Top edge glow
    ctx.fillStyle = '#16ec06';
    ctx.fillRect(x, 6, Math.max(x2-x,2), 1.5*dpr);
  }
  // Bottom lane: heat map P(sleep)
  for(const t of day.timeline){
    const x=((t.ts-dayStart)/86400)*W;
    const w=(120/86400)*W;
    const p = t.p_sleep;
    // Amber gradient for our predictions
    const alpha = Math.pow(p, 1.4);
    ctx.fillStyle = `rgba(255, 170, 0, ${alpha})`;
    ctx.fillRect(x, laneH+6, Math.max(w,1*dpr), laneH-12);
  }
  // Labels
  ctx.fillStyle = '#7a7a85';
  ctx.font = `${9*dpr}px JetBrains Mono`;
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  ctx.fillText('WHOOP', 6*dpr, laneH/2);
  ctx.fillText('OURS · P(sleep)', 6*dpr, laneH+laneH/2);
}

function diffBadge(ours, gt){
  if(gt===null||gt===undefined||!isFinite(gt)) return '';
  const d = ours - gt;
  const cls = Math.abs(d)<=5?'good':'bad';
  const sign = d>=0?'+':'';
  return `<span class="diff ${cls}">${sign}${d.toFixed(1)}</span>`;
}

function gaugeHtml(label, val, max, accent, glow, ours, gt, unit){
  const r=64; const cx=70; const cy=70;
  return `<div class="gauge-card ${label.toLowerCase().slice(0,3)}">
    <div class="label">${label}</div>
    <div class="gauge-wrap">
      <div class="gauge">
        <svg width="140" height="140" viewBox="0 0 140 140">
          <circle class="arc-bg" cx="${cx}" cy="${cy}" r="${r}"></circle>
          <circle class="arc" cx="${cx}" cy="${cy}" r="${r}" stroke-dasharray="0 360"></circle>
        </svg>
        <div class="gv"><div class="v">${val}</div><div class="u">${unit||'%'}</div></div>
      </div>
      <div class="gauge-info">
        <div class="compare">
          <div class="compare-row gt"><span class="l">WHOOP</span><span>${gt!==null&&gt!==undefined?'<b class="v">'+gt+'</b>':'<span class="diff">n/a</span>'}</span></div>
          <div class="compare-row ours"><span class="l">OURS</span><span><b class="v">${val}</b>${diffBadge(val, gt)}</span></div>
        </div>
      </div>
    </div>
  </div>`;
}

function classifyMatch(s, gtList){
  let best=null, bestO=0;
  for(const g of gtList){
    const o = Math.max(0, Math.min(s.end_ts, g.end_ts)-Math.max(s.start_ts, g.start_ts));
    if(o>bestO){bestO=o;best=g;}
  }
  if(best){
    const cov = bestO/(s.end_ts-s.start_ts);
    if(cov>0.5) return 'match';
  }
  return 'fp';
}

function checkGtMatch(g, sList){
  for(const s of sList){
    const o = Math.max(0, Math.min(s.end_ts, g.end_ts)-Math.max(s.start_ts, g.start_ts));
    if(o/(g.end_ts-g.start_ts)>0.5) return true;
  }
  return false;
}

function renderDay(day, isActive){
  const div = document.createElement('div');
  div.className = 'day' + (isActive?' active':'');
  div.id = 'day-'+day.date;

  // Pick main sleep for hypnogram (longest detected session)
  let mainSess = null;
  if(day.detected_sessions.length){
    mainSess = day.detected_sessions.reduce((a,b)=>a.duration_min>b.duration_min?a:b);
  }

  const recAccent = recColorRaw(day.recovery);
  const matched = day.gt_sessions.filter(g=>checkGtMatch(g, day.detected_sessions)).length;

  div.innerHTML = `
    <div class="day-title">
      <h2>${day.weekday}<br><b>${day.date.slice(5)}</b></h2>
      <div class="sub">${day.n_records.toLocaleString()} samples · HR median ${day.hr_median} · low ${day.hr_p10}</div>
    </div>

    <div class="gauges">
      ${gaugeHtml('RECOVERY', day.recovery, 100, recAccent, recAccent+'40', day.recovery, day.gt_recovery, '%')}
      ${gaugeHtml('SLEEP', day.sleep_score, 100, '#0093e7', '#0093e740', day.sleep_score, day.gt_sleep, '%')}
      ${gaugeHtml('STRAIN', day.strain, 21, '#0094ff', '#0094ff40', day.strain, day.gt_strain, '')}
    </div>

    <div class="vitals">
      <div class="vital" style="--accent:#ff6b9d"><div class="l">HRV</div><div class="v">${day.hrv}<small>ms</small></div><div class="hint">RMSSD · SWS</div></div>
      <div class="vital" style="--accent:#16ec06"><div class="l">RHR</div><div class="v">${day.rhr}<small>bpm</small></div><div class="hint">SLEEP MEDIAN</div></div>
      <div class="vital" style="--accent:#42a5f5"><div class="l">RESP RATE</div><div class="v">${day.resp}<small>rpm</small></div><div class="hint">RR SPECTRUM</div></div>
      <div class="vital" style="--accent:#ab47bc"><div class="l">STRESS</div><div class="v">${day.stress_avg.toFixed(1)}</div><div class="hint">HF ${day.stress_high_pct}%</div></div>
      <div class="vital" style="--accent:#f5c542"><div class="l">VO2 MAX</div><div class="v">${day.vo2max}</div><div class="hint">EST</div></div>
    </div>

    <div class="hypno-card">
      <div class="section-h"><h3>HYPNOGRAM · MAIN SLEEP</h3>
        <div class="tags">
          ${mainSess?`<span class="tag">${fmtLocal(mainSess.start_ts)} → ${fmtLocal(mainSess.end_ts)}</span>`:''}
          ${mainSess?`<span class="tag">${fmtDur(mainSess.duration_min)}</span>`:''}
          ${mainSess?`<span class="tag" style="color:var(--rec-hi)">EFF ${mainSess.efficiency}%</span>`:''}
        </div>
      </div>
      <div class="hypno-wrap">
        <div class="hypno-row"><span class="src ours">OURS</span><div class="hypno"><canvas id="hyp-ours-${day.date}"></canvas></div></div>
        <div class="hypno-row"><span class="src gt">WHOOP</span><div class="hypno"><canvas id="hyp-gt-${day.date}"></canvas></div></div>
      </div>
      <div class="hypno-axis"><span>onset</span><span>+25%</span><span>+50%</span><span>+75%</span><span>wake</span></div>
      <div class="phase-legend">
        <span class="pl awake">AWAKE</span><span class="pl rem">REM</span><span class="pl light">LIGHT</span><span class="pl deep">DEEP</span>
      </div>
    </div>

    <div class="sessions">
      <div class="sess-card gt">
        <h3>WHOOP · GROUND TRUTH</h3>
        <div class="sess-list">
          ${day.gt_sessions.map(s=>{
            const m = checkGtMatch(s, day.detected_sessions);
            return `<div class="sess">
              <span class="time">${fmtLocal(s.start_ts)} → ${fmtLocal(s.end_ts)}</span>
              <span class="dur">${fmtDur(s.duration_min)}</span>
              <span class="type ${s.type}">${s.type==='sleep'?'MAIN':'NAP'}</span>
              <span class="badge ${m?'match':'miss'}">${m?'DETECTED':'MISSED'}</span>
            </div>`;
          }).join('') || '<div class="empty">No sleep recorded</div>'}
        </div>
      </div>

      <div class="sess-card ours">
        <h3>OURS · DETECTED</h3>
        <div class="sess-list">
          ${day.detected_sessions.map(s=>{
            const cls = classifyMatch(s, day.gt_sessions);
            return `<div class="sess">
              <span class="time">${fmtLocal(s.start_ts)} → ${fmtLocal(s.end_ts)}</span>
              <span class="dur">${fmtDur(s.duration_min)}</span>
              <span class="meta">L${Math.round(s.light_min)}m · D${Math.round(s.deep_min)}m · R${Math.round(s.rem_min)}m · A${Math.round(s.awake_min)}m</span>
              <span class="badge ${cls}">${cls==='match'?'MATCH':'NEW'}</span>
            </div>`;
          }).join('') || '<div class="empty">No sleep detected</div>'}
        </div>
      </div>
    </div>

    <div class="day-strip-card">
      <div class="section-h"><h3>24H OVERVIEW · 00:00 → 24:00</h3>
        <div class="tags">
          <span class="tag gt">WHOOP ${day.gt_sessions.length}</span>
          <span class="tag ours">OURS ${day.detected_sessions.length}</span>
          <span class="tag" style="color:var(--rec-hi)">${matched}/${day.gt_sessions.length} matched</span>
        </div>
      </div>
      <div class="daystrip"><canvas id="strip-${day.date}"></canvas></div>
      <div class="daystrip-axis">
        ${[0,3,6,9,12,15,18,21,24].map(h=>`<span>${String(h).padStart(2,'0')}</span>`).join('')}
      </div>
    </div>
  `;
  document.getElementById('content').appendChild(div);

  // Defer canvas + gauge animations
  setTimeout(()=>{
    const cards = div.querySelectorAll('.gauge-card');
    if(cards[0]) renderGauge(cards[0], day.recovery, 100, recAccent);
    if(cards[1]) renderGauge(cards[1], day.sleep_score, 100, '#0093e7');
    if(cards[2]) renderGauge(cards[2], day.strain, 21, '#0094ff');

    if(mainSess){
      renderHypno(div.querySelector(`#hyp-ours-${day.date}`), mainSess.phases, mainSess.start_ts);
    }
    renderGTHypnoFromPhases(div.querySelector(`#hyp-gt-${day.date}`), day.gt_phases);
    renderDayStrip(div.querySelector(`#strip-${day.date}`), day);
  }, 80);
}

// Build nav
const nav = document.getElementById('nav');
DAYS.forEach((d,i)=>{
  const b = document.createElement('button');
  b.className = 'nb' + (i===DAYS.length-1?' active':'');
  b.innerHTML = `<span class="dow">${d.weekday}</span><span>${d.date.slice(5)}</span>`;
  b.onclick = ()=>{
    document.querySelectorAll('.nb').forEach(x=>x.classList.remove('active'));
    document.querySelectorAll('.day').forEach(x=>x.classList.remove('active'));
    b.classList.add('active');
    const dayEl = document.getElementById('day-'+d.date);
    dayEl.classList.add('active');
    // Redraw canvases / re-animate gauges
    const mainSess = d.detected_sessions.length ? d.detected_sessions.reduce((a,b)=>a.duration_min>b.duration_min?a:b) : null;
    if(mainSess) renderHypno(dayEl.querySelector(`#hyp-ours-${d.date}`), mainSess.phases, mainSess.start_ts);
    renderGTHypnoFromPhases(dayEl.querySelector(`#hyp-gt-${d.date}`), d.gt_phases);
    renderDayStrip(dayEl.querySelector(`#strip-${d.date}`), d);
    const cards = dayEl.querySelectorAll('.gauge-card');
    if(cards[0]) renderGauge(cards[0], d.recovery, 100, recColorRaw(d.recovery));
    if(cards[1]) renderGauge(cards[1], d.sleep_score, 100, '#0093e7');
    if(cards[2]) renderGauge(cards[2], d.strain, 21, '#0094ff');
  };
  nav.appendChild(b);
});

DAYS.forEach((d,i)=>renderDay(d, i===DAYS.length-1));

// Global summary
const totalGt = DAYS.reduce((a,d)=>a+d.gt_sessions.length, 0);
const totalDet = DAYS.reduce((a,d)=>a+d.detected_sessions.length, 0);
const totalMatched = DAYS.reduce((a,d)=>a+d.gt_sessions.filter(g=>checkGtMatch(g, d.detected_sessions)).length, 0);
const recMaes = DAYS.filter(d=>d.gt_recovery!==null&&d.gt_recovery!==undefined).map(d=>Math.abs(d.recovery-d.gt_recovery));
const slpMaes = DAYS.filter(d=>d.gt_sleep!==null&&d.gt_sleep!==undefined).map(d=>Math.abs(d.sleep_score-d.gt_sleep));
const strnMaes = DAYS.filter(d=>d.gt_strain!==null&&d.gt_strain!==undefined).map(d=>Math.abs(d.strain-d.gt_strain));
const mean = a=>a.length?(a.reduce((x,y)=>x+y,0)/a.length).toFixed(2):'n/a';
document.getElementById('globalSummary').innerHTML = `
  <div><b>${DAYS.length}</b> DAYS · <b>${totalMatched}/${totalGt}</b> SLEEP MATCHED · <b>${totalDet}</b> DETECTED</div>
  <div>RECOVERY MAE <b>${mean(recMaes)}</b> · SLEEP MAE <b>${mean(slpMaes)}</b> · STRAIN MAE <b>${mean(strnMaes)}</b></div>
`;
</script>
</body></html>
"""


if __name__ == "__main__":
    main()
