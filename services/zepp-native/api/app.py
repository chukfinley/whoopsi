"""zepp-native HTTP API.

Wraps the native Zepp algorithms (run under qemu via the bridge) as a small
FastAPI service, and serves the comparison web UI. Self-contained: needs only
the fetched assets/ (qemu + sysroot + vendor .so) and the harness binary.

Run:
    uvicorn api.app:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

_ROOT = Path(__file__).resolve().parent.parent  # services/zepp-native
sys.path.insert(0, str(_ROOT / "bridge"))
from zepp_native import ZeppNative, MODE_TO_STAGE  # noqa: E402
import zepp_recovery as zr  # noqa: E402

app = FastAPI(title="zepp-native", version="1.0",
              description="Run Zepp's ORIGINAL sleep/recovery algorithms on raw band data via emulation.")
_z = ZeppNative()
_WEB = _ROOT / "web"


# ---- models ---------------------------------------------------------------
class SleepRequest(BaseModel):
    hr: list[float] = Field(..., description="per-minute heart rate, bpm (254=missing)")
    activity: list[int] | None = Field(None, description="per-minute activity 0..255 (default 0)")
    onset_min: int = Field(0, description="sleep-window start index into hr[]")
    offset_min: int | None = Field(None, description="sleep-window end index (default len-1)")
    rem: bool = Field(True, description="enable REM detection")
    method: str = Field("hr_stage", description="hr_stage | full")


class SleepSegment(BaseModel):
    start: int
    stop: int
    stage: str


class SleepResponse(BaseModel):
    method: str
    stages: list[str]          # per-minute label over hr[]
    segments: list[SleepSegment]
    summary: dict


# ---- helpers --------------------------------------------------------------
def _segments_from_perminute(stages: list[str]) -> list[SleepSegment]:
    segs: list[SleepSegment] = []
    if not stages:
        return segs
    cur = stages[0]
    start = 0
    for i in range(1, len(stages) + 1):
        if i == len(stages) or stages[i] != cur:
            segs.append(SleepSegment(start=start, stop=i - 1, stage=cur))
            if i < len(stages):
                cur = stages[i]; start = i
    return segs


def _summary(stages: list[str]) -> dict:
    from collections import Counter
    c = Counter(s for s in stages if s in ("deep", "light", "rem", "awake"))
    total = sum(c.values())
    return {"minutes": dict(c), "total_sleep_min": total}


# ---- endpoints ------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/algos")
def algos():
    """Which native algorithm symbols resolved for the fetched .so set."""
    try:
        return _z.info()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"harness/qemu error: {e}")


@app.post("/sleep", response_model=SleepResponse)
def sleep(req: SleepRequest):
    n = len(req.hr)
    if n < 30:
        raise HTTPException(400, "need >=30 minutes of hr")
    act = req.activity or [0] * n
    if len(act) != n:
        raise HTTPException(400, "activity length must match hr length")
    off = req.offset_min if req.offset_min is not None else n - 1
    rem = 1 if req.rem else 0

    if req.method == "hr_stage":
        codes = _z.hr_stage([(req.hr, act, req.onset_min, off, rem)])[0]
        stages = [MODE_TO_STAGE.get(int(c), "none") for c in codes]
    elif req.method == "full":
        # build midnight-aligned single-day algo arrays from the request window
        algo = bytearray(n * 7)
        for i in range(n):
            algo[i * 7 + 0] = 0                       # sportMode SLIENT
            algo[i * 7 + 1] = min(255, max(0, act[i]))
        hr_bytes = bytes(int(x) if 0 <= int(x) < 256 else 254 for x in req.hr)
        night = {"person": (1, 175, 70, 30, 8000), "remflag": rem,
                 "algo_prev": b"", "algo_target": bytes(algo), "algo_next": b"",
                 "hr_prev": b"", "hr_target": hr_bytes}
        out = _z.sleep_full([night])[0]
        stages = [MODE_TO_STAGE.get(int(c), "none") for c in out["modes"][:n]]
    else:
        raise HTTPException(400, "method must be hr_stage or full")

    return SleepResponse(
        method=req.method,
        stages=stages,
        segments=_segments_from_perminute(stages),
        summary=_summary(stages),
    )


class RecoveryRequest(BaseModel):
    today_rmssd: float | None = Field(None, description="tonight's RMSSD, ms (deep-locked)")
    history_rmssd: list[float] = Field(default_factory=list, description="prior nightly RMSSD, oldest..newest")
    today_rhr: float | None = Field(None, description="tonight's resting HR, bpm")
    history_rhr: list[float] = Field(default_factory=list)
    last_hrv_score: float | None = None
    last_rhr_score: float | None = None
    age: int = 28
    # optional sleep subscore
    duration_h: float | None = None
    start_hour: float | None = None
    waso_minutes: float | None = None
    waso_count: int | None = None


@app.post("/recovery")
def recovery(req: RecoveryRequest):
    """Zepp readiness/recovery — faithful port of libreadiness.so (weakest-link
    fusion of HRV + RHR [+ sleep] subscores). Reproduces Whoop recovery at
    r~=0.70 when fed matched HRV/RHR. Native libreadiness op is a future extension."""
    hrv = zr.hrv_subscore(req.today_rmssd, req.history_rmssd, req.last_hrv_score, age=req.age)
    rhr = zr.rhr_subscore(req.today_rhr, req.history_rhr, req.last_rhr_score)
    sleep = None
    if None not in (req.duration_h, req.start_hour, req.waso_minutes, req.waso_count):
        sleep = zr.sleep_subscore(req.duration_h, req.start_hour, req.waso_minutes,
                                  req.waso_count, age=req.age)
    rec = zr.fuse([None, None, rhr, hrv, None, None, None]) if sleep is None \
        else zr.fuse([sleep, None, rhr, hrv, None, None, None])
    return {"recovery": rec, "subscores": {"hrv": hrv, "rhr": rhr, "sleep": sleep},
            "note": "ported libreadiness formula; native lib op = future extension"}


@app.get("/compare-data")
def compare_data():
    """Pre-generated comparison dataset (native Zepp vs Whoop GT vs algo12)."""
    p = _WEB / "compare_data.json"
    if not p.exists():
        raise HTTPException(404, "run eval/run_eval.py to generate compare_data.json")
    return JSONResponse(json.loads(p.read_text()))


@app.get("/")
def index():
    p = _WEB / "index.html"
    if not p.exists():
        return JSONResponse({"service": "zepp-native", "see": "/docs"})
    return FileResponse(p)


# static assets (if any) under web/
if (_WEB).exists():
    app.mount("/web", StaticFiles(directory=str(_WEB)), name="web")
