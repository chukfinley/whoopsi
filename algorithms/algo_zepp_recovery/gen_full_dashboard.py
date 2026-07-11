#!/usr/bin/env python3
"""ONE combined dashboard for the whole Zepp-on-Whoop project.

Section A — Sleep staging (the loss): Zepp HR stager on Whoop = 52.7% vs algo12 76.9%.
Section B — Recovery (the win): deep-locked RMSSD fix, recovery 0.01 -> 0.48.

Reuses the recovery panels from gen_compare_dashboard.py, adds sleep panels.
  python3 algo_zepp_recovery/gen_full_dashboard.py  ->  algorithms/zepp_full_dashboard.html
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import gen_compare_dashboard as g  # same dir; reuse panels + style + helpers

HERE = os.path.dirname(os.path.abspath(__file__))
ALGO = os.path.dirname(HERE)
OUT = os.path.join(ALGO, "zepp_full_dashboard.html")
SLEEP_RES = os.path.join(HERE, "..", "algo_zepp", "zepp_hr_eval_results.json")

STAGES = ["Awake", "Light", "Deep", "REM"]


def panel_sleep_confusion(d):
    cm = np.array(d["confusion"], float)
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cmn, cmap="magma", vmin=0, vmax=1)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(STAGES); ax.set_yticklabels(STAGES)
    ax.set_xlabel("Zepp predicted"); ax.set_ylabel("Whoop ground truth")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cmn[i,j]*100:.0f}%", ha="center", va="center",
                    color="#fff" if cmn[i, j] < 0.6 else "#000", fontsize=9)
    ax.set_title("Sleep confusion (row-normalised)\nDeep 0.2% & Awake 0% recall")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    return g.fig_to_b64(fig)


def panel_sleep_recall(d):
    ps = d["per_stage"]
    rec = [ps[s.lower()]["recall"] * 100 for s in STAGES]
    pre = [ps[s.lower()]["precision"] * 100 for s in STAGES]
    x = np.arange(4); w = 0.38
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.bar(x - w / 2, rec, w, color=g.NEW_C, label="recall")
    ax.bar(x + w / 2, pre, w, color=g.OLD_C, label="precision")
    for xi, v in zip(x - w / 2, rec):
        ax.text(xi, v + 1, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(STAGES)
    ax.set_ylabel("%"); ax.set_ylim(0, 100)
    ax.set_title("Per-stage recall / precision (Zepp on Whoop)")
    ax.legend(fontsize=8.5)
    return g.fig_to_b64(fig)


def panel_sleep_acc(d):
    zepp = d["overall_acc"]
    algo12 = (d.get("algo12_baseline") or 76.9)
    if isinstance(algo12, dict):
        algo12 = algo12.get("acc", 76.9)
    base = 48.9  # all-Light majority
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    bars = ax.bar(["all-Light\nbaseline", "Zepp HR\nstager", "our algo12\n(champion)"],
                  [base, zepp, algo12], color=["#484f58", g.OLD_C, g.NEW_C])
    for b, v in zip(bars, [base, zepp, algo12]):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center",
                fontsize=9)
    ax.set_ylabel("4-stage accuracy"); ax.set_ylim(0, 90)
    ax.set_title("Sleep staging: Zepp loses to our algo12")
    return g.fig_to_b64(fig)


def main():
    m1, feat, res = g.load()
    sleep = json.load(open(SLEEP_RES))
    prod = res.get("rmssd_production_results.json", {})
    rv = prod.get("rmssd_vs_whoop_hrv", {}).get("production", {})
    rec = prod.get("recovery_vs_whoop", {})

    P = {
        "s_acc": panel_sleep_acc(sleep),
        "s_conf": panel_sleep_confusion(sleep),
        "s_recall": panel_sleep_recall(sleep),
        "r_hist": g.panel_rmssd_hist(m1),
        "r_scatter": g.panel_rmssd_scatter(m1),
        "r_recovery": g.panel_recovery(feat, res),
        "r_bars": g.panel_bars(res),
    }

    def img(k, alt):
        return (f'<img src="data:image/png;base64,{P[k]}" alt="{alt}"/>'
                if P.get(k) else f"<p><i>{alt}: n/a</i></p>")

    rec_new = rec.get("production_hrv_rhr", {}).get("pearson", 0)
    rec_ceil = rec.get("formula_ceiling_whoop_inputs", {}).get("pearson", 0)

    html = f"""<!doctype html><html><head><meta charset=utf-8>
<title>Zepp-on-Whoop — Full Dashboard</title><style>
body{{background:{g.PLT_BG};color:{g.FG};font:15px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;
max-width:1040px;margin:0 auto;padding:24px}}
h1{{font-size:25px;margin:0 0 4px}} h2{{font-size:19px;margin:34px 0 4px}}
h3{{font-size:16px;color:#8b949e;margin:22px 0 8px;border-bottom:1px solid #30363d;padding-bottom:6px}}
img{{max-width:100%;border:1px solid #30363d;border-radius:8px;margin:6px 0}}
.k{{display:inline-block;background:#161b22;border:1px solid #30363d;border-radius:8px;
padding:10px 16px;margin:4px 8px 4px 0}} .k b{{font-size:22px}} .k .g{{color:{g.NEW_C}}}
.k s{{color:{g.OLD_C};text-decoration:none}} .sub{{color:#8b949e;font-size:13px}}
.loss{{border-left:3px solid {g.OLD_C};padding-left:14px}}
.win{{border-left:3px solid {g.NEW_C};padding-left:14px}}
.banner{{background:#161b22;border:1px solid #f0883e;border-radius:8px;padding:12px 16px;margin:14px 0}}
.grid{{display:flex;flex-wrap:wrap;gap:10px;align-items:flex-start}}
.grid img{{flex:1 1 360px}}
table{{border-collapse:collapse;margin:8px 0;font-size:14px}} td,th{{border:1px solid #30363d;
padding:6px 12px;text-align:right}} th:first-child,td:first-child{{text-align:left}}
.new{{color:{g.NEW_C}}} .old{{color:{g.OLD_C}}} .gt{{color:{g.GT_C}}}
</style></head><body>

<h1>Zepp/Amazfit-Algorithmen auf Whoop-Daten</h1>
<p class=sub>RE 2026-06-25 &middot; libdataProcess.so (Sleep) + libreadiness.so (Recovery), on-phone extrahiert,
auf Whoop-Sensoren portiert &amp; validiert.</p>

<div class=banner>🛑 <b>Projekt geparkt</b> — Fazit: auf Whoop-Sensoren bleibt's schlechter als nötig.
Eine echte Amazfit-Uhr (mit GPS) liefert das alles direkt &amp; besser. Details: CLAUDE.md.</div>

<div class=k><span class=sub>Sleep-Staging (Zepp/Whoop)</span><br><b class=old>52.7%</b> <span class=sub>vs algo12 76.9%</span></div>
<div class=k><span class=sub>RMSSD vs Whoop-HRV</span><br><s>0.54</s> &rarr; <b class=g>{rv.get('pearson',0):.2f}</b></div>
<div class=k><span class=sub>Recovery vs Whoop</span><br><s>0.01</s> &rarr; <b class=g>{rec_new:.2f}</b> <span class=sub>(Decke {rec_ceil:.2f})</span></div>

<h2 class=loss>A &middot; Sleep-Staging — die Niederlage</h2>
<p>Zepps HR-Stager (`HeartRateClass::sleep_stage`, komplett on-phone bewiesen) rechnet Deep/Light/REM
aus HR — aber auf Whoop-Sensoren nur 52.7% (κ0.196), kaum über der all-Light-Baseline (48.9%).
Awake nie erkannt (0% recall), Deep feuert kaum (0.2%) — Whoops Gyro-Skala ≠ Zepps Accelerometer.
Schlägt unser algo12 (76.9%) nicht. <b>Sackgasse.</b></p>
<div class=grid>{img('s_acc','Sleep accuracy')}{img('s_conf','Confusion')}</div>
{img('s_recall','Per-stage recall/precision')}

<h2 class=win>B &middot; Recovery — der Gewinn</h2>
<p>Zepps Recovery-Formel (weakest-link-Fusion HRV+RHR) extrahiert &amp; portiert. Schlüssel war der
<b>RMSSD-Fix</b>: statt Ganznacht nur Tiefschlaf (SWS-locked) + Zepp-Filter → unser HRV trifft Whoops
Skala und korreliert r=0.70. Damit hebt sich die Recovery-Korrelation von ~0 auf {rec_new:.2f}.</p>

<h3>B1 &middot; RMSSD-Skala gefixt (122ms heiß → {rv.get('median_pred',0):.0f}ms)</h3>
{img('r_hist','RMSSD Histogramm')}
<h3>B2 &middot; RMSSD-Korrelation 0.54 → {rv.get('pearson',0):.2f}</h3>
{img('r_scatter','RMSSD Scatter')}
<h3>B3 &middot; Recovery 0.01 → {rec_new:.2f} (Decke {rec_ceil:.2f})</h3>
{img('r_recovery','Recovery Scatter')}
<h3>B4 &middot; Zusammenfassung</h3>
{img('r_bars','Pearson bars')}

<h2>Was noch fehlt (für „irgendwann")</h2>
<table>
<tr><th>Lücke</th><th>Stand</th></tr>
<tr><td>Recovery {rec_new:.2f} → Decke {rec_ceil:.2f}</td><td>RHR-Rauschen + rolling-baseline, n nur ~{rv.get('n','?')} Nächte</td></tr>
<tr><td>Formel-Decke {rec_ceil:.2f} → 1.0</td><td>Whoop nutzt zusätzlich skin-temp / Atmung / SpO2</td></tr>
<tr><td>Body-Battery (phy/ment)</td><td>nicht portiert — Binary-LUT-Dump nötig</td></tr>
<tr><td>Sleep-Staging auf Whoop</td><td>52.7% — Sensor-Skala-Mismatch, Sackgasse</td></tr>
</table>
<p class=sub>n≈{rv.get('n','?')} Nächte (Recovery) / {sleep.get('n_nights','?')} Nächte, {sleep.get('scored_minutes','?')} min (Sleep).
Single subject, RR 2026-01-28…05-27. Generiert aus zepp_hr_eval_results.json + rmssd_production_results.json + features.csv.</p>
</body></html>"""
    open(OUT, "w").write(html)
    print(f"wrote {OUT}")
    print(f"  sleep {sleep['overall_acc']}%  | RMSSD r={rv.get('pearson')} | recovery r={rec_new:.3f}")


if __name__ == "__main__":
    main()
