#!/usr/bin/env python3
"""algo_pysr — Symbolic regression for Whoop Recovery / Sleep / Strain scores.

Uses PySR (SymbolicRegression.jl backend) to discover closed-form formulas
mapping Whoop's published contributors to the published 0-100 (or 0-21) scores.

Inputs are pulled directly from the deep_dive JSON contributor tiles, which
already contain Whoop's own primary signals (HRV, RHR, resp rate, sleep
performance, hours-vs-needed, consistency, efficiency, stress, HR zone times,
steps). We let PySR find the formula. If PySR's MAE is comparable to or beats
algo4_calibrated (MAE 2.76 on Recovery), the formula is likely close to
Whoop's actual logic.

Outputs:
  algo_pysr/equations_recovery.json
  algo_pysr/equations_sleep.json
  algo_pysr/equations_strain.json
  algo_pysr/REPORT.md

Run from algorithms/ dir with the .venv python.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
ROOT = THIS.parent.parent
DD = ROOT / "whoop_backup" / "deep_dive"


# ----------------------------- data extraction ----------------------------- #

def _pf(s):  # parse float-like
    if s is None:
        return None
    s = str(s).replace("%", "").replace(",", "").strip()
    if s in ("--", ""):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _phm(s):  # parse 'H:MM' to minutes
    if s is None or s in ("--", ""):
        return None
    m = re.match(r"(\d+):(\d+)", str(s))
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))
    return None


def load_deep_dive_features():
    """Walk every deep_dive/*.json and pull out scores + contributors."""
    rows = []
    for fp in sorted(DD.glob("*.json")):
        try:
            d = json.load(fp.open())
        except Exception:
            continue
        row = {"date": fp.stem}

        # Recovery
        try:
            rec = d["recovery"]
            row["recovery_score"] = _pf(rec["sections"][0]["items"][0]["content"].get("score_display"))
            mets = rec["sections"][1]["items"][0]["content"]["metrics"]
            row["hrv"] = _pf(mets[0].get("status"))
            row["hrv_baseline"] = _pf(mets[0].get("status_subtitle"))
            row["rhr"] = _pf(mets[1].get("status"))
            row["rhr_baseline"] = _pf(mets[1].get("status_subtitle"))
            row["resp_rate"] = _pf(mets[2].get("status"))
            row["resp_baseline"] = _pf(mets[2].get("status_subtitle"))
            row["sleep_perf"] = _pf(mets[3].get("status"))
        except Exception:
            pass

        # Sleep
        try:
            sl = d["sleep"]
            row["sleep_score"] = _pf(sl["sections"][0]["items"][0]["content"].get("score_display"))
            mets = sl["sections"][1]["items"][0]["content"]["metrics"]
            row["hours_vs_needed"] = _pf(mets[0].get("status"))
            row["consistency"] = _pf(mets[1].get("status"))
            row["efficiency"] = _pf(mets[2].get("status"))
            row["stress_pct"] = _pf(mets[3].get("status"))
        except Exception:
            pass

        # Strain
        try:
            st = d["strain"]
            row["strain"] = _pf(st["sections"][0]["items"][0]["content"].get("score_display"))
            mets = st["sections"][1]["items"][0]["content"]["metrics"]
            row["zone13_min"] = _phm(mets[0].get("status"))
            row["zone45_min"] = _phm(mets[1].get("status"))
            row["strength_min"] = _phm(mets[2].get("status"))
            row["steps"] = _pf(mets[3].get("status"))
        except Exception:
            pass

        rows.append(row)

    return pd.DataFrame(rows)


# ------------------------------ PySR runners ------------------------------ #

def _make_regressor(niters=40, maxsize=20, seed=0):
    from pysr import PySRRegressor

    return PySRRegressor(
        niterations=niters,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["log", "exp", "sqrt"],
        maxsize=maxsize,
        populations=15,
        population_size=33,
        elementwise_loss="L1DistLoss()",   # MAE-style
        model_selection="best",
        progress=False,
        deterministic=True,
        parallelism="serial",
        random_state=seed,
        verbosity=0,
        temp_equation_file=True,
    )


def fit_target(df, feature_cols, target_col, label, niters=40, maxsize=20, max_rows=200):
    sub = df[feature_cols + [target_col]].dropna()
    if len(sub) > max_rows:
        sub = sub.sample(n=max_rows, random_state=42).reset_index(drop=True)
    print(f"\n=== Fitting {label}  (n={len(sub)}, features={feature_cols}) ===")

    X = sub[feature_cols].astype(float).values
    y = sub[target_col].astype(float).values

    reg = _make_regressor(niters=niters, maxsize=maxsize)
    reg.fit(X, y, variable_names=feature_cols)

    eqs = reg.equations_.copy()
    # Compute MAE on full sample for each equation
    rows = []
    for i, row in eqs.iterrows():
        try:
            pred = reg.predict(X, index=i)
            mae = float(np.mean(np.abs(pred - y)))
        except Exception:
            mae = float("nan")
        rows.append({
            "complexity": int(row["complexity"]),
            "loss": float(row["loss"]),
            "mae": round(mae, 3),
            "equation": str(row["equation"]),
        })
    rows.sort(key=lambda r: r["mae"])
    top5 = rows[:5]
    print(f"  Top equations for {label}:")
    for r in top5:
        print(f"    cx={r['complexity']:>2}  MAE={r['mae']:>6.3f}  {r['equation']}")
    return {"target": target_col, "n": len(sub), "features": feature_cols, "top": top5, "all": rows}


# --------------------------------- main --------------------------------- #

def main():
    print("Loading deep_dive features...")
    df = load_deep_dive_features()
    df.to_csv(THIS / "features.csv", index=False)
    print(f"  Total rows: {len(df)}")

    # Engineered features that may help PySR
    df["hrv_ratio"] = df["hrv"] / df["hrv_baseline"]
    df["rhr_ratio"] = df["rhr"] / df["rhr_baseline"]
    df["rhr_diff"] = df["rhr_baseline"] - df["rhr"]
    df["hrv_diff"] = df["hrv"] - df["hrv_baseline"]

    results = {}

    # ---- Recovery ----
    rec_features = ["hrv", "rhr", "resp_rate", "sleep_perf", "hrv_baseline", "rhr_baseline"]
    results["recovery"] = fit_target(df, rec_features, "recovery_score", "RECOVERY",
                                     niters=40, maxsize=22)
    (THIS / "equations_recovery.json").write_text(json.dumps(results["recovery"], indent=2))

    # ---- Sleep ----
    sl_features = ["hours_vs_needed", "consistency", "efficiency", "stress_pct"]
    results["sleep"] = fit_target(df, sl_features, "sleep_score", "SLEEP",
                                  niters=40, maxsize=20)
    (THIS / "equations_sleep.json").write_text(json.dumps(results["sleep"], indent=2))

    # ---- Strain ----
    # Strain tile only carries time-in-zone + steps; use them.
    st_features = ["zone13_min", "zone45_min", "strength_min", "steps"]
    results["strain"] = fit_target(df, st_features, "strain", "STRAIN",
                                   niters=40, maxsize=22)
    (THIS / "equations_strain.json").write_text(json.dumps(results["strain"], indent=2))

    # Write report
    write_report(results)
    print("\nDone. See algo_pysr/REPORT.md")


def write_report(results):
    BASELINE = {
        "recovery_score": ("algo4_calibrated", 2.76),
        "sleep_score": ("algo4_calibrated", 1.99),  # from engine.py docstring
        "strain": ("algo4_calibrated v2", None),
    }
    lines = []
    lines.append("# algo_pysr — Symbolic Regression Results\n")
    lines.append("PySR (SymbolicRegression.jl) was used to discover closed-form formulas")
    lines.append("for Whoop's published Recovery, Sleep, and day-Strain scores. Inputs are")
    lines.append("the contributor metrics that Whoop itself shows in the deep-dive tiles.\n")
    lines.append(f"Data source: `whoop_backup/deep_dive/*.json`  (n≈259 days)\n")

    for label, key, target in [
        ("Recovery", "recovery", "recovery_score"),
        ("Sleep",    "sleep",    "sleep_score"),
        ("Strain",   "strain",   "strain"),
    ]:
        r = results[key]
        lines.append(f"## {label}")
        lines.append(f"- Rows used: {r['n']}")
        lines.append(f"- Features: `{r['features']}`")
        baseline = BASELINE.get(target)
        if baseline and baseline[1] is not None:
            lines.append(f"- Baseline ({baseline[0]}) MAE: **{baseline[1]}**")
        lines.append("")
        lines.append("| Complexity | MAE | Equation |")
        lines.append("|---:|---:|---|")
        for row in r["top"]:
            lines.append(f"| {row['complexity']} | {row['mae']} | `{row['equation']}` |")
        lines.append("")
        best = r["top"][0]
        lines.append(f"**Best equation (cx={best['complexity']}, MAE={best['mae']}):**\n")
        lines.append(f"```\n{target} ≈ {best['equation']}\n```")
        if baseline and baseline[1] is not None:
            delta = best["mae"] - baseline[1]
            mark = "BEATS baseline" if delta < 0 else "worse than baseline"
            lines.append(f"\nVs `{baseline[0]}` (MAE {baseline[1]}): "
                         f"Δ = {delta:+.2f}  → {mark}.\n")
        else:
            lines.append("")
        lines.append("")

    lines.append("## Interpretation Notes\n")
    lines.append("- For **Recovery**, expect a roughly weighted combination of `hrv` (positive),")
    lines.append("  `rhr` (negative), `resp_rate` (slight negative), `sleep_perf` (positive).")
    lines.append("  If PySR converges on something like `a*hrv - b*rhr + c*sleep_perf + d`")
    lines.append("  that's the linearised form of Whoop's calibrated formula.")
    lines.append("- For **Sleep**, the four contributors are essentially Whoop's own component scores;")
    lines.append("  the formula is expected to be close to a weighted mean (MAE near 0).")
    lines.append("- For **Strain**, since it's published as a 0-21 log-scaled load, expect a")
    lines.append("  `log(...)` term over weighted zone times.\n")

    (THIS / "REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
