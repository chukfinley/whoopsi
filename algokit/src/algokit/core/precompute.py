"""Compute everything once, write it as flat JSON, and let the UI just read.

The web UI must not calculate. It loads a day file and draws it. Every number
it shows — hypnograms, agreements, daily scores, the summary table — is
produced here and written to `.cache/web/`.

Layout:
    .cache/web/index.json        days, algorithms, summary table
    .cache/web/day/<date>.json   one day: truth + every algorithm + HR trace

Stages travel as a compact string (W/L/D/R, one character per epoch) because a
night is ~600 epochs and a JSON array of quoted words is ten times the size for
no benefit.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np

from . import evaluate, io, registry
from .cache import CACHE_DIR
from .metrics import compare_sleep_wake, compare_stages
from .types import STAGES, Hypnogram, Profile

WEB_DIR = CACHE_DIR / "web"
STAGE_CHAR = {"wake": "W", "light": "L", "deep": "D", "rem": "R"}
CHAR_STAGE = {v: k for k, v in STAGE_CHAR.items()}


def encode(h: Hypnogram) -> dict:
    return {
        "start_ts": int(h.start_ts),
        "epoch_s": int(h.epoch_s),
        "stages": "".join(STAGE_CHAR.get(s, "W") for s in h.stages),
        "durations": {k: round(v, 1) for k, v in h.durations_min().items()},
        "tst_min": round(h.total_sleep_min(), 1),
        "efficiency": round(h.efficiency(), 1),
    }


def _agreement(pred: Hypnogram, truth: Hypnogram) -> dict:
    a = compare_stages(pred, truth)
    sw = compare_sleep_wake(pred, truth)
    return {
        "accuracy": round(a.accuracy, 4),
        "kappa": round(a.kappa, 4) if a.kappa == a.kappa else None,
        "sleep_wake": round(sw.accuracy, 4),
        "epochs": a.n_epochs,
        "recall": {k: (round(v, 4) if v == v else None) for k, v in a.recall.items()},
    }


def jsonable(o):
    """Replace NaN/Infinity with null, recursively.

    `json.dumps` happily writes bare `NaN`, which every browser rejects as
    invalid JSON — the page then fails to load with a parse error rather than
    a missing number. Sanitise once, at the boundary.
    """
    if isinstance(o, float):
        return None if (o != o or o in (float("inf"), float("-inf"))) else o
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return jsonable(o.item())
    return o


def _clean(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if v is None:
            continue
        if isinstance(v, float):
            if v != v:
                continue
            v = round(v, 3)
        out[k] = v
    return out


def build(profile: Profile | None = None, min_records: int = 20000,
          limit: int | None = None, progress=print) -> dict:
    profile = profile or Profile()
    truth = io.load_ground_truth()
    days = [d for d in io.available_days(min_records=min_records) if d in truth]
    if limit:
        days = days[-limit:]
    if not days:
        raise RuntimeError("no days with both sensor data and ground truth")

    names = registry.names()
    progress(f"precomputing {len(days)} days x {len(names)} algorithms")

    # Run each algorithm once over the whole span; they are stateful and need
    # chronological order, so this cannot be done per day.
    runs = {}
    for name in names:
        progress(f"  running {name} …")
        algo = registry.get(name)
        runs[name] = evaluate.run(algo, days, profile, truth)

    WEB_DIR.mkdir(parents=True, exist_ok=True)
    (WEB_DIR / "day").mkdir(exist_ok=True)

    day_index = []
    for d in days:
        gt = truth[d]
        payload: dict = {"date": d.isoformat(), "algorithms": {}}

        if gt.hypnogram:
            payload["truth"] = encode(gt.hypnogram)
        payload["truth_scores"] = _clean(gt.as_dict())
        if gt.stage_min:
            payload["truth_stage_min"] = {k: round(v, 1) for k, v in gt.stage_min.items()}

        row = {"date": d.isoformat(), "has_truth": bool(gt.hypnogram), "algorithms": {}}
        for name in names:
            res = runs[name]
            entry: dict = {}
            hyp = res.hypnograms.get(d)
            if hyp is not None:
                entry.update(encode(hyp))
                if gt.hypnogram:
                    entry["agreement"] = _agreement(hyp, gt.hypnogram)
            score = next((s for s in res.scores if s.day == d), None)
            if score is not None:
                entry["scores"] = _clean(score.as_dict())
            if entry:
                payload["algorithms"][name] = entry
                row["algorithms"][name] = {
                    "accuracy": entry.get("agreement", {}).get("accuracy"),
                    "tst_min": entry.get("tst_min"),
                }
        # a thinned heart-rate trace for context, straight from the night window
        hr = _hr_trace(d, profile)
        if hr:
            payload["hr"] = hr
        (WEB_DIR / "day" / f"{d.isoformat()}.json").write_text(
            json.dumps(jsonable(payload), allow_nan=False))
        day_index.append(row)

    summary = []
    for name in names:
        res = runs[name]
        sa = res.stage_agreement()
        sw = res.sleep_wake_agreement()
        n, mae, bias = res.tst_agreement()
        algo = registry.get(name)
        summary.append(_clean({
            "name": name,
            "version": algo.version,
            "source": algo.source,
            "nights": len(res.hypnograms),
            "accuracy": sa.accuracy if sa else None,
            "kappa": sa.kappa if sa else None,
            "sleep_wake": sw.accuracy if sw else None,
            "tst_mae": mae if n else None,
            "tst_bias": bias if n else None,
            "recall": {k: (round(v, 4) if v == v else None)
                       for k, v in sa.recall.items()} if sa else None,
            "daily": [{"metric": g.metric, "n": g.n, "mae": round(g.mae, 3),
                       "bias": round(g.bias, 3), "r": round(g.r, 3) if g.r == g.r else None}
                      for g in res.daily_agreement()],
        }))

    index = {
        "generated_for_days": len(days),
        "first": days[0].isoformat(),
        "last": days[-1].isoformat(),
        "algorithms": names,
        "stage_order": list(STAGES),
        "summary": summary,
        "days": day_index,
    }
    (WEB_DIR / "index.json").write_text(json.dumps(jsonable(index), allow_nan=False))
    progress(f"wrote {WEB_DIR}")
    return index


def _hr_trace(d: date, profile: Profile, max_points: int = 900) -> list:
    try:
        _, night = evaluate.build_inputs(d, profile)
    except Exception:
        return []
    if night is None or night.samples.empty:
        return []
    df = night.samples.df
    step = max(1, len(df) // max_points)
    sub = df.iloc[::step]
    out = []
    for t, v in zip(sub["ts"].to_numpy(), sub["hr"].to_numpy()):
        out.append([int(t), None if v != v else round(float(v), 1)])
    return out
