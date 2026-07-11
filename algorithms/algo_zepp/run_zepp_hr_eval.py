"""Evaluate the REAL Zepp HR stager (HeartRateClass::sleep_stage) on Whoop nights.

Pipeline:
  prepare_night() -> per-minute target-day HR (254=missing) + activity + GT hypnogram + window
  -> build a local HR/activity vector spanning the GT/sleep window (prev-day tail + target day,
     indexed by minute-relative-to-target-midnight) -> binary -> qemu aarch64 zepp_hr_cli
     (runs sleep_stage with REM-detection ON) -> per-minute stages -> align to GT -> score.

Outputs aggregate 4-stage accuracy, Cohen's kappa, per-stage precision/recall, confusion matrix,
per-night table; saves results JSON/CSV. Compares to algo12 baseline (76.9%).

Bridge: x86_64 Python cannot dlopen the arm64 lib, so we shell out to a qemu-aarch64 CLI.
"""
from __future__ import annotations
import sys, os, json, struct, subprocess, tempfile
from pathlib import Path
from collections import Counter
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from algo_zepp.prep_zepp_v2 import prepare_night, HR_MISSING  # noqa
from algo_zepp.prep_whoop_to_zepp import load_sensor_df       # noqa

ARM = Path("/tmp/fitiv/server/zepp_re/recompile/arm")
CLI = ARM / "zepp_hr_cli"
QEMU = Path("/tmp/claude-1000/-home-user-git-whoop/d48979a4-1200-492f-b4c9-f9dedf103cfc/"
            "scratchpad/qemu_local/extracted/usr/bin/qemu-aarch64-static")
SYSROOT = "/usr/aarch64-linux-gnu"

MODE_TO_STAGE = {5: "deep", 4: "light", 8: "rem", 7: "awake"}
RENDER = ("awake", "light", "deep", "rem")
SIDX = {"awake": 0, "light": 1, "deep": 2, "rem": 3}
ACT_SCALE = 800.0  # same as prep_zepp_v2: gyro -> 0..255 activity byte


def deep_dive_dates():
    d = HERE.parent.parent / "whoop_backup" / "deep_dive"
    return sorted(p.stem for p in d.glob("*.json"))


def build_local_hr(night):
    """Combined HR (and activity byte) indexed by minute-relative-to-target-midnight.

    Returns base (abs minute of local index 0), hr[L] doubles, act[L] u8, start, stop
    where [start,stop] is the sleep window in LOCAL indices. abs_min = base + local_idx.
    """
    hr_t = np.asarray(night["hr_target"], dtype=float)      # 1440, 254=missing
    hr_p = np.asarray(night["hr_prev"], dtype=float)        # 1440
    algo_t = np.asarray(night["algo_target"], dtype=np.uint8).reshape(1440, 7)
    algo_p = np.asarray(night["algo_prev"], dtype=np.uint8).reshape(1440, 7)
    act_t = algo_t[:, 1]   # activity byte
    act_p = algo_p[:, 1]

    onset = night["onset_min_target"]
    off = night["off_min_target"]
    gt_keys = [int(k) for k in night["gt_minute"].keys()]
    lo = min([onset] + gt_keys)
    hi = max([off] + gt_keys)
    lo = max(lo, -1440)        # we only have prev+target
    hi = min(hi, 1439)
    base = lo
    L = hi - lo + 1
    if L < 30:
        return None

    def hr_at(m):
        if 0 <= m < 1440:
            return hr_t[m]
        if -1440 <= m < 0:
            return hr_p[1440 + m]
        return HR_MISSING

    def act_at(m):
        if 0 <= m < 1440:
            return int(act_t[m])
        if -1440 <= m < 0:
            return int(act_p[1440 + m])
        return 35

    hr = np.array([hr_at(base + i) for i in range(L)], dtype=float)
    act = np.array([act_at(base + i) for i in range(L)], dtype=np.uint8)
    start = onset - base
    stop = off - base
    start = max(0, min(L - 1, start))
    stop = max(0, min(L - 1, stop))
    return base, hr, act, start, stop


def run_cli(nights_payload):
    """nights_payload: list of (hr[np f64], act[np u8], start, stop, remflag). Returns list of stage arrays."""
    fin = tempfile.NamedTemporaryFile(delete=False, suffix=".bin")
    fout = tempfile.NamedTemporaryFile(delete=False, suffix=".bin")
    fin.write(struct.pack("<i", len(nights_payload)))
    for hr, act, start, stop, rem in nights_payload:
        n = len(hr)
        fin.write(struct.pack("<iiii", n, start, stop, rem))
        fin.write(hr.astype("<f8").tobytes())
        fin.write(act.astype(np.uint8).tobytes())
    fin.close(); fout.close()
    env = dict(os.environ, LD_LIBRARY_PATH=str(ARM))
    subprocess.run([str(QEMU), "-L", SYSROOT, "-E", f"LD_LIBRARY_PATH={ARM}",
                    str(CLI), fin.name, fout.name], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out = []
    with open(fout.name, "rb") as f:
        (N,) = struct.unpack("<i", f.read(4))
        for _ in range(N):
            (n,) = struct.unpack("<i", f.read(4))
            out.append(np.frombuffer(f.read(n), dtype=np.uint8).copy())
    os.unlink(fin.name); os.unlink(fout.name)
    return out


def cohens_kappa(conf):
    n = conf.sum()
    if n == 0:
        return 0.0
    po = np.trace(conf) / n
    pe = (conf.sum(0) * conf.sum(1)).sum() / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 0.0


def main():
    rem_flag = 0 if "--norem" in sys.argv else 1
    limit = None
    for a in sys.argv:
        if a.startswith("--limit="):
            limit = int(a.split("=")[1])

    print("loading sensor df ...")
    df = load_sensor_df()
    dates = deep_dive_dates()
    if limit:
        dates = dates[:limit]

    nights, payload = [], []
    print(f"preparing nights ({len(dates)} candidate dates) ...")
    for ds in dates:
        try:
            nt = prepare_night(df, ds, with_probs=False, prestage=False)
        except Exception:
            nt = None
        if not nt:
            continue
        loc = build_local_hr(nt)
        if not loc:
            continue
        base, hr, act, start, stop = loc
        # need enough valid HR in window
        win = hr[start:stop + 1]
        valid = ((win > 30) & (win < 221)).sum()
        if (stop - start) < 60 or valid < 0.4 * (stop - start + 1):
            continue
        if "--flatact" in sys.argv:
            act = np.zeros_like(act)
        nt["_base"], nt["_start"], nt["_stop"] = base, start, stop
        nights.append(nt)
        payload.append((hr, act, start, stop, rem_flag))

    print(f"running Zepp sleep_stage on {len(nights)} nights via qemu (rem={rem_flag}) ...")
    stage_arrs = run_cli(payload)

    conf = np.zeros((4, 4), dtype=int)
    per_night = []
    for nt, stages in zip(nights, stage_arrs):
        base = nt["_base"]
        gt = {int(k): v for k, v in nt["gt_minute"].items() if v in RENDER}
        zep = {}
        for i, code in enumerate(stages):
            st = MODE_TO_STAGE.get(int(code))
            if st in RENDER:
                zep[base + i] = st
        common = [m for m in gt if m in zep]
        c = np.zeros((4, 4), dtype=int)
        for m in common:
            c[SIDX[gt[m]], SIDX[zep[m]]] += 1
        acc = round(np.trace(c) / c.sum() * 100, 1) if c.sum() else 0.0
        conf += c
        gz = Counter(zep.values())
        gg = Counter(gt.values())
        per_night.append({
            "date": nt["date"], "overlap": len(common), "acc": acc,
            "kappa": round(cohens_kappa(c), 3),
            "gt": {s: gg.get(s, 0) for s in RENDER},
            "zepp": {s: gz.get(s, 0) for s in RENDER},
        })

    tot = conf.sum()
    overall = round(np.trace(conf) / tot * 100, 1) if tot else 0.0
    kappa = round(cohens_kappa(conf), 3)
    # per-stage precision/recall
    pr = {}
    for s, i in SIDX.items():
        tp = conf[i, i]
        rec = tp / conf[i, :].sum() if conf[i, :].sum() else 0.0
        prec = tp / conf[:, i].sum() if conf[:, i].sum() else 0.0
        pr[s] = {"recall": round(rec, 3), "precision": round(prec, 3),
                 "support": int(conf[i, :].sum())}

    print("\n==== PER NIGHT ====")
    print(f"{'date':12s} {'overlap':7s} {'acc':6s} {'kappa':6s}  GT(D/L/R/A) -> Zepp(D/L/R/A)")
    for r in sorted(per_night, key=lambda x: x["date"]):
        g, z = r["gt"], r["zepp"]
        print(f"{r['date']:12s} {r['overlap']:7d} {r['acc']:5.1f}% {r['kappa']:+.2f}  "
              f"GT({g['deep']}/{g['light']}/{g['rem']}/{g['awake']}) -> "
              f"Z({z['deep']}/{z['light']}/{z['rem']}/{z['awake']})")

    print(f"\n==== AGGREGATE (n={len(nights)} nights, {int(tot)} scored minutes) ====")
    print(f"Overall 4-stage accuracy: {overall}%   Cohen's kappa: {kappa}")
    print("Per-stage (recall / precision / support):")
    for s in RENDER:
        print(f"  {s:6s}  R={pr[s]['recall']*100:5.1f}%  P={pr[s]['precision']*100:5.1f}%  n={pr[s]['support']}")
    print("Confusion (rows=Whoop GT, cols=Zepp):")
    print("            " + "".join(f"{s:>8s}" for s in RENDER))
    for i, s in enumerate(RENDER):
        print(f"  {s:8s}" + "".join(f"{conf[i,j]:8d}" for j in range(4)))
    maj = round(conf.sum(1).max() / tot * 100, 1) if tot else 0.0  # GT majority class (all-Light)
    print(f"\nBaseline comparison: algo12 = 76.9% 4-stage (CLAUDE.md, 78 nights).")
    print(f"Majority-class (all-Light, GT) baseline on these minutes: {maj}%")

    results = {
        "n_nights": len(nights), "scored_minutes": int(tot),
        "overall_acc": overall, "kappa": kappa, "rem_flag": rem_flag,
        "per_stage": pr, "confusion": conf.tolist(), "stages": list(RENDER),
        "algo12_baseline": 76.9, "per_night": per_night,
    }
    outp = HERE / "zepp_hr_eval_results.json"
    outp.write_text(json.dumps(results, indent=2))
    # CSV
    import csv
    with open(HERE / "zepp_hr_eval_per_night.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "overlap", "acc", "kappa",
                    "gt_deep", "gt_light", "gt_rem", "gt_awake",
                    "z_deep", "z_light", "z_rem", "z_awake"])
        for r in sorted(per_night, key=lambda x: x["date"]):
            g, z = r["gt"], r["zepp"]
            w.writerow([r["date"], r["overlap"], r["acc"], r["kappa"],
                        g["deep"], g["light"], g["rem"], g["awake"],
                        z["deep"], z["light"], z["rem"], z["awake"]])
    print(f"\nsaved -> {outp}")
    print(f"saved -> {HERE / 'zepp_hr_eval_per_night.csv'}")
    return results


if __name__ == "__main__":
    main()
