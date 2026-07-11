#!/usr/bin/env python3
"""Old-vs-New comparison dashboard for the Zepp recovery / RMSSD work.

Shows the difference the deep-locked RMSSD fix made:
  - RMSSD distribution: whole-night (hot, ~122ms) vs deep-locked (~85ms) vs Whoop HRV
  - RMSSD scatter vs Whoop HRV: old (r~0.54) vs new (r~0.70)
  - Recovery scatter: new Zepp recovery vs Whoop recovery (r~0.48), old/ceiling annotated
  - Summary metric bars (Pearson r before/after + ceilings)

Self-contained: renders matplotlib figs to base64 PNG, embeds in one HTML.
  python3 algo_zepp_recovery/gen_compare_dashboard.py
  -> algorithms/zepp_recovery_compare.html
"""
import base64
import io
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ALGO = os.path.dirname(HERE)
OUT = os.path.join(ALGO, "zepp_recovery_compare.html")

PLT_BG = "#0d1117"
FG = "#e6edf3"
OLD_C = "#e0843c"   # orange = old/hot
NEW_C = "#3fb950"   # green = new/fixed
GT_C = "#58a6ff"    # blue = Whoop truth
plt.rcParams.update({
    "figure.facecolor": PLT_BG, "axes.facecolor": PLT_BG,
    "savefig.facecolor": PLT_BG, "text.color": FG, "axes.labelcolor": FG,
    "xtick.color": FG, "ytick.color": FG, "axes.edgecolor": "#30363d",
    "axes.titlecolor": FG, "font.size": 11, "legend.framealpha": 0.2,
})


def pearson(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan"), int(m.sum())
    return float(np.corrcoef(a[m], b[m])[0, 1]), int(m.sum())


def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def load():
    m1 = pd.read_csv(os.path.join(HERE, "rmssd_m1_sws_features.csv"))
    m1 = m1.dropna(subset=["rmssd_full_sleep", "rmssd_deep_all", "whoop_hrv_ms"])
    feat_p = os.path.join(HERE, "features.csv")
    feat = pd.read_csv(feat_p) if os.path.exists(feat_p) else None
    res = {}
    for fn in ("rmssd_production_results.json", "results.json"):
        p = os.path.join(HERE, fn)
        if os.path.exists(p):
            res[fn] = json.load(open(p))
    return m1, feat, res


def panel_rmssd_hist(m1):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    bins = np.linspace(30, 220, 40)
    ax.hist(m1.rmssd_full_sleep, bins=bins, alpha=0.55, color=OLD_C,
            label=f"OLD whole-night  (med {m1.rmssd_full_sleep.median():.0f} ms)")
    ax.hist(m1.rmssd_deep_all, bins=bins, alpha=0.6, color=NEW_C,
            label=f"NEW deep-locked  (med {m1.rmssd_deep_all.median():.0f} ms)")
    ax.axvline(m1.whoop_hrv_ms.median(), color=GT_C, lw=2, ls="--",
               label=f"Whoop HRV  (med {m1.whoop_hrv_ms.median():.0f} ms)")
    ax.set_xlabel("nightly RMSSD (ms)"); ax.set_ylabel("nights")
    ax.set_title("RMSSD scale fix: whole-night ran ~1.4× hot")
    ax.legend(fontsize=8.5)
    return fig_to_b64(fig)


def panel_rmssd_scatter(m1):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8), sharex=True, sharey=True)
    lim = [30, 230]
    for ax, col, c, lab in (
        (axes[0], "rmssd_full_sleep", OLD_C, "OLD whole-night"),
        (axes[1], "rmssd_deep_all", NEW_C, "NEW deep-locked"),
    ):
        r, n = pearson(m1[col], m1.whoop_hrv_ms)
        ax.plot(lim, lim, color="#484f58", lw=1, ls=":")
        ax.scatter(m1.whoop_hrv_ms, m1[col], s=22, alpha=0.7, color=c,
                   edgecolor="none")
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("Whoop HRV (ms)")
        ax.set_title(f"{lab}\nr={r:.2f}  n={n}")
    axes[0].set_ylabel("our RMSSD (ms)")
    fig.suptitle("Our RMSSD vs Whoop HRV — deep-locking lifts r 0.54 → 0.70", y=1.04)
    return fig_to_b64(fig)


def panel_recovery(feat, res):
    if feat is None or "zepp_hrv_rhr" not in feat or "recovery_score" not in feat:
        return None
    g = feat.dropna(subset=["zepp_hrv_rhr", "recovery_score"])
    r_new, n = pearson(g.zepp_hrv_rhr, g.recovery_score)
    r_ceil = None
    if "zepp_whoopin_hrv_rhr" in g:
        r_ceil, _ = pearson(g.zepp_whoopin_hrv_rhr, g.recovery_score)
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    lim = [0, 100]
    ax.plot(lim, lim, color="#484f58", lw=1, ls=":")
    ax.scatter(g.recovery_score, g.zepp_hrv_rhr, s=30, alpha=0.75, color=NEW_C,
               edgecolor="none", label=f"NEW sensor recovery  r={r_new:.2f}")
    if "zepp_whoopin_hrv_rhr" in g and r_ceil is not None:
        ax.scatter(g.recovery_score, g.zepp_whoopin_hrv_rhr, s=24, alpha=0.5,
                   color=GT_C, edgecolor="none",
                   label=f"formula ceiling (Whoop inputs)  r={r_ceil:.2f}")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Whoop recovery"); ax.set_ylabel("Zepp recovery (ported)")
    ax.set_title(f"Recovery vs Whoop  (n={n})\nOLD whole-night r≈0.01")
    ax.legend(fontsize=8.5, loc="upper left")
    return fig_to_b64(fig)


def panel_bars(res):
    prod = res.get("rmssd_production_results.json", {})
    rv = prod.get("rmssd_vs_whoop_hrv", {})
    rec = prod.get("recovery_vs_whoop", {})
    rmssd_old = 0.54  # whole-night baseline (m3 ladder / m1 full_sleep)
    rmssd_new = rv.get("production", {}).get("pearson", float("nan"))
    rec_old = 0.01
    rec_new = rec.get("production_hrv_rhr", {}).get("pearson", float("nan"))
    rec_ceil = rec.get("formula_ceiling_whoop_inputs", {}).get("pearson", float("nan"))
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    groups = ["RMSSD vs\nWhoop HRV", "Recovery vs\nWhoop"]
    x = np.arange(len(groups)); w = 0.26
    ax.bar(x - w, [rmssd_old, rec_old], w, color=OLD_C, label="OLD whole-night")
    ax.bar(x, [rmssd_new, rec_new], w, color=NEW_C, label="NEW deep-locked")
    ax.bar(x + w, [float("nan"), rec_ceil], w, color=GT_C, label="formula ceiling")
    for xi, (o, n_) in enumerate(zip([rmssd_old, rec_old], [rmssd_new, rec_new])):
        ax.text(xi - w, o + 0.02, f"{o:.2f}", ha="center", fontsize=8.5)
        ax.text(xi, n_ + 0.02, f"{n_:.2f}", ha="center", fontsize=8.5, color=NEW_C)
    ax.text(1 + w, rec_ceil + 0.02, f"{rec_ceil:.2f}", ha="center", fontsize=8.5,
            color=GT_C)
    ax.set_xticks(x); ax.set_xticklabels(groups)
    ax.set_ylabel("Pearson r"); ax.set_ylim(0, 0.85)
    ax.set_title("Before vs after the deep-locked RMSSD fix")
    ax.legend(fontsize=8.5)
    return fig_to_b64(fig)


def main():
    m1, feat, res = load()
    imgs = {
        "hist": panel_rmssd_hist(m1),
        "scatter": panel_rmssd_scatter(m1),
        "bars": panel_bars(res),
        "recovery": panel_recovery(feat, res),
    }
    prod = res.get("rmssd_production_results.json", {})
    rv = prod.get("rmssd_vs_whoop_hrv", {}).get("production", {})
    rec = prod.get("recovery_vs_whoop", {})

    def img(k, alt):
        return (f'<img src="data:image/png;base64,{imgs[k]}" alt="{alt}"/>'
                if imgs.get(k) else f"<p><i>{alt}: data unavailable</i></p>")

    html = f"""<!doctype html><html><head><meta charset=utf-8>
<title>Zepp Recovery — Old vs New</title><style>
body{{background:{PLT_BG};color:{FG};font:15px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;
max-width:1000px;margin:0 auto;padding:24px}}
h1{{font-size:24px;margin:0 0 4px}} h2{{font-size:17px;color:#8b949e;margin:28px 0 10px;
border-bottom:1px solid #30363d;padding-bottom:6px}}
img{{max-width:100%;border:1px solid #30363d;border-radius:8px;margin:6px 0}}
.k{{display:inline-block;background:#161b22;border:1px solid #30363d;border-radius:8px;
padding:10px 16px;margin:4px 8px 4px 0}} .k b{{font-size:22px;color:{NEW_C}}}
.k s{{color:{OLD_C};text-decoration:none}} .sub{{color:#8b949e;font-size:13px}}
table{{border-collapse:collapse;margin:8px 0;font-size:14px}} td,th{{border:1px solid #30363d;
padding:6px 12px;text-align:right}} th:first-child,td:first-child{{text-align:left}}
.new{{color:{NEW_C}}} .old{{color:{OLD_C}}} .gt{{color:{GT_C}}}
</style></head><body>
<h1>Zepp Recovery — vor vs nach dem RMSSD-Fix</h1>
<p class=sub>Deep-locked RMSSD (nur Tiefschlaf + Zepp-Filter) statt Ganznacht.
Produktion nutzt unseren algo12-Stager (Deep-Recall 86.8% OOF).</p>

<div class=k><span class=sub>RMSSD vs Whoop-HRV</span><br><s>0.54</s> &rarr; <b>{rv.get('pearson',0):.2f}</b></div>
<div class=k><span class=sub>RMSSD-Median</span><br><s>122ms heiß</s> &rarr; <b>{rv.get('median_pred',0):.0f}ms</b><span class=sub> (Whoop 91)</span></div>
<div class=k><span class=sub>Recovery vs Whoop</span><br><s>0.01</s> &rarr; <b>{rec.get('production_hrv_rhr',{}).get('pearson',0):.2f}</b><span class=sub> (Decke {rec.get('formula_ceiling_whoop_inputs',{}).get('pearson',0):.2f})</span></div>

<h2>1 &middot; RMSSD-Skala gefixt</h2>
<p>Ganznacht-RMSSD lief ~1.4× heiß, weil REM/Light/Arousals die HRV aufblähen.
Deep-locking bringt den Median auf Whoop-Skala.</p>
{img('hist','RMSSD Histogramm alt vs neu vs Whoop')}

<h2>2 &middot; RMSSD-Korrelation: 0.54 &rarr; 0.70</h2>
<p>Das SWS-Fenster fixt nicht nur die Skala, sondern auch die Nacht-zu-Nacht-Korrelation.</p>
{img('scatter','RMSSD Scatter vs Whoop HRV alt vs neu')}

<h2>3 &middot; Recovery: 0.01 &rarr; {rec.get('production_hrv_rhr',{}).get('pearson',0):.2f}</h2>
<p>Mit gefixtem HRV korreliert die portierte Zepp-Recovery-Formel mit Whoops Recovery.
<span class=gt>Decke</span> = dieselbe Formel mit Whoops eigenen HRV/RHR-Werten.</p>
{img('recovery','Recovery Scatter neu vs Whoop')}

<h2>4 &middot; Zusammenfassung</h2>
{img('bars','Pearson r vorher/nachher')}

<h2>Was noch fehlt</h2>
<table>
<tr><th>Lücke</th><th>von</th><th>nach</th></tr>
<tr><td>Recovery-Korrelation</td><td class=new>{rec.get('production_hrv_rhr',{}).get('pearson',0):.2f}</td><td class=gt>{rec.get('formula_ceiling_whoop_inputs',{}).get('pearson',0):.2f} (Decke)</td></tr>
<tr><td>Formel-Decke &rarr; perfekt</td><td class=gt>{rec.get('formula_ceiling_whoop_inputs',{}).get('pearson',0):.2f}</td><td>1.0 — Whoop nutzt skin-temp/Atmung/SpO2</td></tr>
<tr><td>Body-Battery-Subscores</td><td>nicht portiert</td><td>Binary-LUT-Dump nötig</td></tr>
</table>
<p class=sub>n = {rv.get('n','?')} Nächte (single subject, RR 2026-01-28…05-27).
Recovery-r bei diesem n verrauscht. Generiert aus rmssd_production_results.json + features.csv.</p>
</body></html>"""
    open(OUT, "w").write(html)
    print(f"wrote {OUT}")
    print(f"  RMSSD vs Whoop HRV: r={rv.get('pearson')}, median={rv.get('median_pred')}ms")
    print(f"  Recovery vs Whoop:  r={rec.get('production_hrv_rhr',{}).get('pearson')}")


if __name__ == "__main__":
    main()
