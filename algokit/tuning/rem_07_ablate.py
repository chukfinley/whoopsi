"""REM fragmentation, step 7: ablate the winner, then record to the leaderboard.

The question the hypothesis asks is not just "is it better" but "was it the
REM lever". So take the best config and revert one lever group at a time to
its baseline value: the size of the objective drop is that lever's real
contribution. Then record the configs worth keeping.
"""
from dataclasses import replace, asdict
import glob
import json
from pathlib import Path

import research as R
import rem_hsmm_fix
from harness import Config

rem_hsmm_fix.apply()
BASE = R.baseline_config()
BASE_OBJ = 0.6583871158417144


def cfg_from(d):
    d = dict(d)
    d["diag_scale"] = tuple(d["diag_scale"])
    d["entry_bonus"] = tuple(d["entry_bonus"])
    return Config(**d)


def fmt(r):
    return (f"obj={r['objective']:.4f} acc={r['acc']*100:.2f} kap={r['kappa']:.4f} "
            f"minrec={r['min_recall']*100:.1f} serr={r['structure_err']:.3f} "
            f"B={r['bouts_pred']['awake']:.1f}/{r['bouts_pred']['light']:.1f}/"
            f"{r['bouts_pred']['deep']:.1f}/{r['bouts_pred']['rem']:.1f} "
            f"remLen={r['median_len_pred']['rem']:.0f}")


# ---- collect every candidate the annealing runs produced ---------------------
cands = {}
for f in sorted(glob.glob("rem_06_seed*.json")):
    p = json.loads(Path(f).read_text())
    for kind in ("best_objective", "best_kappa", "best_structure",
                 "closest_rem_bouts"):
        if kind in p:
            cands[f"{p['tag']}:{kind}"] = cfg_from(p[kind]["config"])

print(f"candidates: {len(cands)}")
scored = {k: (c, R.evaluate(c)) for k, c in cands.items()}
for k, (c, r) in sorted(scored.items(), key=lambda kv: -kv[1][1]["objective"]):
    print(f"  {k:<36} {fmt(r)}")

GATE = 0.740 - 0.015
inside = {k: v for k, v in scored.items() if v[1]["min_recall"] >= GATE}
best_key, (best_cfg, best_res) = max(inside.items(),
                                     key=lambda kv: kv[1][1]["objective"])
kap_key, (kap_cfg, kap_res) = max(inside.items(),
                                  key=lambda kv: kv[1][1]["kappa"])
str_key, (str_cfg, str_res) = min(inside.items(),
                                  key=lambda kv: kv[1][1]["structure_err"])

print(f"\nBEST OBJECTIVE  [{best_key}] {fmt(best_res)}")
print(f"BEST KAPPA      [{kap_key}] {fmt(kap_res)}")
print(f"BEST STRUCTURE  [{str_key}] {fmt(str_res)}")
print(f"\nwinner cfg: {best_cfg}")

# ---- ablation ----------------------------------------------------------------
print("\n--- ablation: revert one lever group of the winner to baseline ---")
print(f"{'winner (nothing reverted)':<34} {fmt(best_res)}")
groups = {
    "rem_boost -> base": dict(rem_boost=BASE.rem_boost),
    "rem_smooth_alpha -> base": dict(rem_smooth_alpha=BASE.rem_smooth_alpha),
    "diag_scale[rem] -> 1.0": dict(
        diag_scale=tuple(list(best_cfg.diag_scale[:3]) + [1.0])),
    "entry_bonus[rem] -> 0.0": dict(
        entry_bonus=tuple(list(best_cfg.entry_bonus[:3]) + [0.0])),
    "ALL rem levers -> base": dict(
        rem_boost=BASE.rem_boost, rem_smooth_alpha=BASE.rem_smooth_alpha,
        diag_scale=tuple(list(best_cfg.diag_scale[:3]) + [1.0]),
        entry_bonus=tuple(list(best_cfg.entry_bonus[:3]) + [0.0])),
    "diag_scale[awake] -> 1.0": dict(
        diag_scale=tuple([1.0] + list(best_cfg.diag_scale[1:]))),
    "diag_scale[light] -> 1.0": dict(
        diag_scale=tuple([best_cfg.diag_scale[0], 1.0] + list(best_cfg.diag_scale[2:]))),
    "diag_scale[deep] -> 1.0": dict(
        diag_scale=tuple(list(best_cfg.diag_scale[:2]) + [1.0, best_cfg.diag_scale[3]])),
    "ALL diag_scale -> 1.0": dict(diag_scale=(1.0, 1.0, 1.0, 1.0)),
    "ALL entry_bonus -> 0.0": dict(entry_bonus=(0.0, 0.0, 0.0, 0.0)),
    "gate_w -> base 4.0": dict(gate_w=BASE.gate_w),
    "aw_boost -> base 3.5": dict(aw_boost=BASE.aw_boost),
    "temp -> base 1.0": dict(temp=BASE.temp),
}
for name, kw in groups.items():
    r = R.evaluate(replace(best_cfg, **kw))
    print(f"{name:<34} {fmt(r)}  d={r['objective']-best_res['objective']:+.4f}")

# ---- record ------------------------------------------------------------------
HYP = ("REM bouts are too long and too few (4.0/night, median 24 windows, vs "
       "7.3 and 10 in Whoop truth); shortening the REM self-transition and "
       "easing REM entry should raise REM recall and kappa.")

R.record("rem_fragmentation", HYP, best_cfg, best_res, notes=(
    "BEST OVERALL. Found by coordinate descent from the shipped baseline then "
    "joint annealing over all 12 decoder levers. The REM-only levers are worth "
    "<0.001 objective on their own (diag_scale[rem] alone peaks at 0.6586, "
    "entry_bonus[rem] never beats baseline). The gain comes from shortening "
    "EVERY stage's self-transition at once while lowering gate_w, which buys "
    "kappa without tripping the min_recall gate. The decoder is globally too "
    "sticky; REM is only the most visible symptom."))

if kap_key != best_key:
    R.record("rem_fragmentation", HYP, kap_cfg, kap_res, notes=(
        "BEST KAPPA inside the min_recall gate (distinct from best-objective: "
        "it trades bout structure for raw agreement)."))
if str_key not in (best_key, kap_key):
    R.record("rem_fragmentation", HYP, str_cfg, str_res, notes=(
        "BEST BOUT STRUCTURE inside the min_recall gate: lowest structure_err, "
        "i.e. the hypnogram whose bout counts look most like Whoop's. Kept as "
        "the distinct structure-first option; it does not win on objective."))

Path("rem_07_winner.json").write_text(json.dumps(
    {"best_objective": {"config": asdict(best_cfg), "result": best_res},
     "best_kappa": {"config": asdict(kap_cfg), "result": kap_res},
     "best_structure": {"config": asdict(str_cfg), "result": str_res}},
    indent=1, default=str))
print("\nrecorded to leaderboard.json")
