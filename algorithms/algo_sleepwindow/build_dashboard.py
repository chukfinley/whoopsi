"""Generate a self-contained HTML dashboard for the 30-idea sleep-window sweep."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
JOURNAL = Path("/home/user/.claude/projects/-home-user-git-whoop/"
               "5b7e6bc2-2fdd-441f-8782-3301aa736023/subagents/workflows/"
               "wf_3107b02c-112/journal.jsonl")
OUT = ROOT / "dashboard.html"

BASE30, BASE60, N = 46, 59, 77

# id -> (title, category)  category in {feature, model, decoder}
IDEAS = {
    1: ("HR dynamics++ (1./2. Ableitung, lange Baselines)", "feature"),
    2: ("Skin-Temp Trend (Anstieg/Slope/Rise)", "feature"),
    3: ("SpO2-Stabilität", "feature"),
    4: ("Echtes HRV-Set (RMSSD z, pNN, CoV)", "feature"),
    5: ("Respirations-Stabilität (hr_std-Varianz, LF-Oszillation)", "feature"),
    6: ("Actigraphy Bewegungs-Bouts", "feature"),
    7: ("Gyro-fokussiert", "feature"),
    8: ("Stillstands-Läufe (längste ruhige Strecke)", "feature"),
    9: ("Reiche Circadian-Features", "feature"),
    10: ("HR-Perzentil-Kontext (nähe Nacht-Minimum)", "feature"),
    11: ("Temp×HR Interaktions-Kreuzterme", "feature"),
    12: ("Qualitäts-/Coverage-gewichtet", "feature"),
    13: ("LogReg (linear, standardisiert)", "model"),
    14: ("RandomForest (300 Bäume)", "model"),
    15: ("GBT tief getunt (depth/iter/lr-Grid)", "model"),
    16: ("Wach-gewichtete Kanten (sample_weight)", "model"),
    17: ("Kalibrierte Wahrscheinlichkeiten (isoton)", "model"),
    18: ("Split-Ensemble (HR-Modell + Movement-Modell)", "model"),
    19: ("ExtraTrees (400 Bäume)", "model"),
    20: ("Flaches MLP (64,32)", "model"),
    21: ("Many-leaf GBT (63 leaves)", "model"),
    22: ("HMM/Viterbi 2-State Decoder", "decoder"),
    23: ("Hysterese-Kanten (Schmitt-Trigger)", "decoder"),
    24: ("Otsu Per-Nacht-Threshold", "decoder"),
    25: ("Kanten-Refinement 30s (schärfster Übergang)", "decoder"),
    26: ("Gap-Merge Naps", "decoder"),
    27: ("Circadian-Suche (Onset 19-04h Fenster)", "decoder"),
    28: ("Kanten-Klassifikatoren (Onset/Offset argmax)", "decoder"),
    29: ("Nap-Ausreißer aus Training raus", "model"),
    30: ("Direkte Regression Onset/Offset", "decoder"),
}
# ideas whose gain survived honest scrutiny (real signal, not sweep-luck)
VERIFIED = {5, 10}
CHAMPION = 5

CAT_LABEL = {"feature": "Feature", "model": "Modell", "decoder": "Decoder"}
CAT_COLOR = {"feature": "#4ade80", "model": "#60a5fa", "decoder": "#c084fc"}


def load():
    res = {}
    for line in open(JOURNAL):
        try:
            o = json.loads(line)
        except Exception:
            continue
        if o.get("type") == "result":
            r = o.get("result") or o.get("value") or {}
            if isinstance(r, dict) and "idea_id" in r:
                res[r["idea_id"]] = r
    return res


def status_of(i, r):
    if r is None or not r.get("ran") or (r.get("n") or 0) == 0:
        return "starved"
    c30 = r.get("correct30") or 0
    if i == CHAMPION:
        return "champion"
    if i in VERIFIED and c30 > BASE30:
        return "win"
    if c30 > BASE30:
        return "marginal"   # beats by number but flagged operating-point
    if c30 == BASE30:
        return "neutral"
    return "worse"


STATUS_META = {
    "champion": ("CHAMPION", "#f59e0b"),
    "win": ("Echter Gewinn", "#22c55e"),
    "marginal": ("Grenzwertig (Sweep)", "#84cc16"),
    "neutral": ("Kein Effekt", "#64748b"),
    "worse": ("Schlechter", "#ef4444"),
    "starved": ("Verhungert (CPU)", "#475569"),
}


def bar(pct, color, w=100):
    return (f'<div class="bar"><div class="fill" style="width:{pct*w/100:.0f}%;'
            f'background:{color}"></div></div>')


def main():
    res = load()
    rows = []
    for i in sorted(IDEAS):
        title, cat = IDEAS[i]
        r = res.get(i)
        st = status_of(i, r)
        c30 = (r.get("correct30") if r else None)
        c60 = (r.get("correct60") if r else None)
        onE = (r.get("median_onset_err") if r else None)
        wkE = (r.get("median_wake_err") if r else None)
        nf = (r.get("n_features") if r else None)
        note = (r.get("notes") if r else None) or ""
        rows.append(dict(i=i, title=title, cat=cat, st=st, c30=c30, c60=c60,
                         onE=onE, wkE=wkE, nf=nf, note=note))
    # sort: champion, then by c30 desc, starved last
    order = {"champion": 0, "win": 1, "marginal": 2, "neutral": 3, "worse": 4, "starved": 5}
    rows.sort(key=lambda x: (order[x["st"]], -(x["c30"] or -1)))

    n_ran = sum(1 for x in rows if x["st"] != "starved")
    n_win = sum(1 for x in rows if x["st"] in ("champion", "win"))

    cards = []
    for x in rows:
        lbl, col = STATUS_META[x["st"]]
        c30 = x["c30"]
        p30 = (100 * c30 / N) if c30 is not None else 0
        p60 = (100 * x["c60"] / N) if x["c60"] is not None else 0
        catcol = CAT_COLOR[x["cat"]]
        metrics = ""
        if c30 is not None:
            delta = c30 - BASE30
            dtxt = f'<span class="delta" style="color:{"#22c55e" if delta>0 else "#ef4444" if delta<0 else "#64748b"}">{"+" if delta>0 else ""}{delta}</span>'
            metrics = f"""
            <div class="mrow"><span class="mlabel">@±30min</span>
              {bar(p30, col)}<span class="mval">{c30}/{N} · {p30:.0f}% {dtxt}</span></div>
            <div class="mrow"><span class="mlabel">@±60min</span>
              {bar(p60, col)}<span class="mval">{x['c60']}/{N} · {p60:.0f}%</span></div>
            <div class="errs">Onset-Fehler <b>{x['onE']}</b> min · Wake <b>{x['wkE']}</b> min · {x['nf']} Feat.</div>
            """
        else:
            metrics = '<div class="errs starved-note">Kein Ergebnis — unter 30-fach CPU-Last verhungert (kein Fail der Idee)</div>'
        cards.append(f"""
        <div class="card {x['st']}">
          <div class="chead">
            <span class="idnum">#{x['i']}</span>
            <span class="cat" style="background:{catcol}22;color:{catcol};border-color:{catcol}55">{CAT_LABEL[x['cat']]}</span>
            <span class="badge" style="background:{col}22;color:{col};border-color:{col}66">{lbl}</span>
          </div>
          <div class="ctitle">{x['title']}</div>
          {metrics}
          <div class="note">{x['note']}</div>
        </div>""")

    html = f"""<!doctype html><html lang="de"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sleep-Window Detector — 30 Ideen</title>
<style>
:root{{color-scheme:dark}}
*{{box-sizing:border-box}}
body{{margin:0;background:#0b0f17;color:#e5e7eb;font:15px/1.5 -apple-system,Segoe UI,Roboto,sans-serif}}
.wrap{{max-width:1200px;margin:0 auto;padding:28px 20px 60px}}
h1{{font-size:26px;margin:0 0 4px}}
.sub{{color:#94a3b8;margin:0 0 24px}}
.hero{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:14px;margin-bottom:10px}}
.tile{{background:#131a26;border:1px solid #1f2937;border-radius:14px;padding:16px 18px}}
.tile .big{{font-size:30px;font-weight:700;letter-spacing:-.5px}}
.tile .cap{{color:#94a3b8;font-size:13px;margin-top:2px}}
.tile.champ{{border-color:#f59e0b66;background:linear-gradient(160deg,#1c1710,#131a26)}}
.tile.champ .big{{color:#f59e0b}}
.pipe{{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:22px 0 8px;color:#94a3b8;font-size:13px}}
.pipe b{{color:#e5e7eb}}
.step{{background:#131a26;border:1px solid #1f2937;border-radius:8px;padding:6px 10px}}
.arrow{{color:#475569}}
h2{{font-size:16px;color:#cbd5e1;margin:26px 0 12px;border-bottom:1px solid #1f2937;padding-bottom:8px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:14px}}
.card{{background:#131a26;border:1px solid #1f2937;border-radius:14px;padding:14px 16px;position:relative}}
.card.champion{{border-color:#f59e0b88;box-shadow:0 0 0 1px #f59e0b33,0 8px 30px -12px #f59e0b55}}
.card.win{{border-color:#22c55e55}}
.card.starved{{opacity:.62}}
.chead{{display:flex;align-items:center;gap:8px;margin-bottom:8px;flex-wrap:wrap}}
.idnum{{font-weight:700;color:#64748b;font-size:13px}}
.cat,.badge{{font-size:11px;padding:2px 8px;border-radius:999px;border:1px solid;font-weight:600}}
.badge{{margin-left:auto}}
.ctitle{{font-weight:600;font-size:14.5px;margin-bottom:10px;min-height:38px}}
.mrow{{display:flex;align-items:center;gap:8px;margin:5px 0}}
.mlabel{{width:64px;color:#94a3b8;font-size:12px;flex:none}}
.bar{{flex:1;height:8px;background:#0b0f17;border-radius:6px;overflow:hidden}}
.fill{{height:100%;border-radius:6px}}
.mval{{width:118px;text-align:right;font-size:12.5px;font-variant-numeric:tabular-nums;flex:none}}
.delta{{font-weight:700;margin-left:4px}}
.errs{{color:#94a3b8;font-size:12.5px;margin-top:8px}}
.errs b{{color:#e5e7eb}}
.starved-note{{color:#64748b;font-style:italic}}
.note{{color:#7d8aa0;font-size:11.5px;margin-top:9px;border-top:1px solid #1f293755;padding-top:8px;max-height:78px;overflow:auto}}
.legend{{display:flex;gap:14px;flex-wrap:wrap;color:#94a3b8;font-size:12.5px;margin:6px 0 2px}}
.legend span{{display:inline-flex;align-items:center;gap:5px}}
.dot{{width:10px;height:10px;border-radius:3px;display:inline-block}}
footer{{color:#475569;font-size:12px;margin-top:30px;text-align:center}}
</style></head><body><div class="wrap">
<h1>🛌 Sleep-Window Detector — 30-Ideen-Sweep</h1>
<p class="sub">Nur Schlaf-Start / -Ende / Dauer (kein Staging), gegen Whoops offizielles Fenster · LONO über {N} Nächte · 2026-07-13</p>

<div class="hero">
  <div class="tile champ"><div class="big">70%</div><div class="cap">Champion @±30&nbsp;min<br>{54}/{N} Nächte</div></div>
  <div class="tile champ"><div class="big">81%</div><div class="cap">Champion @±60&nbsp;min<br>{62}/{N} Nächte</div></div>
  <div class="tile"><div class="big">8&nbsp;min</div><div class="cap">Median Onset-Fehler<br>(Wake 9.4 min)</div></div>
  <div class="tile"><div class="big">31% → 81%</div><div class="cap">vs. alte Heuristik<br>@±60 min</div></div>
  <div class="tile"><div class="big">{n_ran}/30</div><div class="cap">Ideen mit Ergebnis<br>{n_win} echte Gewinne</div></div>
</div>

<div class="pipe">
  <span class="step">Rohdaten 2-min-Epochen</span><span class="arrow">→</span>
  <span class="step">Features (HR·HRV·Movement·<b>Respiration</b>·Circadian)</span><span class="arrow">→</span>
  <span class="step">HistGBT Schlaf/Wach</span><span class="arrow">→</span>
  <span class="step">längster Bout</span><span class="arrow">→</span>
  <span class="step"><b>Onset · Ende · Dauer</b></span>
</div>

<div class="legend">
  <span><i class="dot" style="background:{CAT_COLOR['feature']}"></i>Feature-Idee</span>
  <span><i class="dot" style="background:{CAT_COLOR['model']}"></i>Modell-Idee</span>
  <span><i class="dot" style="background:{CAT_COLOR['decoder']}"></i>Decoder-Idee</span>
  <span style="margin-left:12px">Baseline: <b style="color:#e5e7eb">{BASE30}/{N} @30</b>, {BASE60}/{N} @60 · Δ = Nächte über Baseline</span>
</div>

<h2>Alle 30 Ideen — nach Ergebnis sortiert</h2>
<div class="grid">
{''.join(cards)}
</div>

<footer>algo_sleepwindow · 30 parallele Agents · night_cache.pkl / lib.py Harness · Champion = predict.py (models/window_model.joblib)</footer>
</div></body></html>"""
    OUT.write_text(html)
    print(f"wrote {OUT}  ({len(html)} bytes)")


if __name__ == "__main__":
    main()
