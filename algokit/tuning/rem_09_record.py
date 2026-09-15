"""REM fragmentation, step 9: record the distinct configs worth keeping.

Three points on the same frontier, all inside the min_recall gate:
  * best objective  -- 0.6731, but REM structure barely moves
  * compromise      -- structure_err 0.176 for 0.0048 of objective
  * best structure  -- structure_err 0.131, REM 6.0 bouts/night: the config
                       that actually confirms the stated hypothesis, at a
                       kappa cost the objective does not want to pay.
"""
import json
from pathlib import Path

import research as R
import rem_hsmm_fix
from harness import Config

rem_hsmm_fix.apply()

HYP = ("REM bouts are too long and too few: the model emits 4.0 REM bouts per "
       "night with median length 24 windows, where Whoop truth has 7.3 bouts of "
       "median length 10. Shortening the REM self-transition (diag_scale[3]<1) "
       "and easing REM entry (entry_bonus[3]>0) should raise REM recall and kappa.")


def cfg_from(d):
    d = dict(d)
    d["diag_scale"] = tuple(d["diag_scale"])
    d["entry_bonus"] = tuple(d["entry_bonus"])
    return Config(**d)


A = json.loads(Path("rem_08_regime_A_kappa.json").read_text())
B = json.loads(Path("rem_08_regime_B_structure.json").read_text())

comp = cfg_from(A["best_structure"]["config"])
struct = cfg_from(B["best_structure"]["config"])

NOTE_COMP = (
    "COMPROMISE on the same frontier as the best-objective row: gives up "
    "0.0048 of objective (0.6683 vs 0.6731) to cut structure_err from 0.255 "
    "to 0.176 and lift REM from 4.05 to 4.50 bouts/night (median length 22 -> "
    "17). Use this if the hypnogram has to LOOK right, not only score right.")

NOTE_STRUCT = (
    "BEST BOUT STRUCTURE found anywhere inside the min_recall gate: "
    "structure_err 0.131 (baseline 0.264) with REM at 6.04 bouts/night and "
    "median length 13, against truth 7.32 and 10. This is the config that "
    "actually confirms the hypothesis, and it still beats the shipped baseline "
    "on objective (0.6602 vs 0.6584). Note the mechanism: REM is fragmented by "
    "entry_bonus[rem]=+2.5 with a LONGER REM diagonal (diag_scale[rem]=2.9), "
    "the opposite of the predicted lever, plus a cold emission (temp 0.64) and "
    "a weak gate (gate_w 1.26). Restarting the annealer from here it walks "
    "straight back to 4.0 REM bouts and obj 0.6705: the structure term "
    "(weight 0.015) is too cheap to hold the fragmented solution against kappa.")

for cfg, note in [(comp, NOTE_COMP), (struct, NOTE_STRUCT)]:
    r = R.evaluate(cfg)
    R.record("rem_fragmentation", HYP, cfg, r, notes=note)
    print("recorded obj=%.4f kap=%.4f minrec=%.1f serr=%.3f remB=%.2f remLen=%.0f"
          % (r["objective"], r["kappa"], r["min_recall"] * 100,
             r["structure_err"], r["bouts_pred"]["rem"],
             r["median_len_pred"]["rem"]))

print("\n--- rem_fragmentation rows on the leaderboard ---")
rows = [r for r in json.loads(Path("leaderboard.json").read_text())
        if r["experiment"] == "rem_fragmentation"]
rows.sort(key=lambda r: -r["result"]["objective"])
for r in rows:
    q = r["result"]
    print("obj=%.4f kap=%.4f minrec=%.1f serr=%.3f remB=%.2f remLen=%.0f | %s"
          % (q["objective"], q["kappa"], q["min_recall"] * 100,
             q["structure_err"], q["bouts_pred"]["rem"],
             q["median_len_pred"]["rem"], r["notes"][:56]))
