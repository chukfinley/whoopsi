"""ctypes binding for the reverse-engineered Zepp/Amazfit sleep-staging library
(`libzeppsleep.so`), with a documented MOCK fallback so the whole pipeline is
testable end-to-end before the recompiled .so lands.

Authoritative input/output spec: /tmp/fitiv/ZEPP_INPUT_SPEC.md
(also summarized in algo_zepp/README — see prep_whoop_to_zepp for the encoder).

──────────────────────────────────────────────────────────────────────────────
SWAPPING IN THE REAL libzeppsleep.so
──────────────────────────────────────────────────────────────────────────────
There is ONE line to change. Set the module-level constant

    SO_PATH = "/abs/path/to/libzeppsleep.so"

(or export the env var  ZEPP_SO_PATH=/abs/path/to/libzeppsleep.so).

If that file exists and exposes `zepp_run_sleep` with the ABI below, the binding
loads it and `run_sleep(...)` returns REAL Zepp stages. Otherwise it silently
falls back to the MOCK and every segment/output is flagged `mock=True`.

Planned C ABI (coordinate with the recompile agent — when it emits a header,
adapt `_bind_real()` to match; only that one function changes):

    typedef struct { int start, stop, mode; } ZeppStage;
    int zepp_run_sleep(const uint8_t* hr1440,
                       const uint8_t* activity1440,
                       int gender, int height, int weight, int age,
                       ZeppStage* out, int max_out);
    // returns number of segments written into `out`, or <0 on error.

If the real lib instead mirrors the JNI entry points
(initData/initHRData/processData/getData), implement that call sequence inside
`_bind_real()` / `_RealZepp.run` — the public `run_sleep()` signature here does
not change, so prep + dashboard are untouched.
"""

from __future__ import annotations

import os
import ctypes
from pathlib import Path
from dataclasses import dataclass


# ── ONE-LINE SWAP POINT ───────────────────────────────────────────────────────
# Point this at the recompiled native library. Env var overrides the constant.
SO_PATH = os.environ.get("ZEPP_SO_PATH", "/tmp/fitiv/libzeppsleep.so")
# ──────────────────────────────────────────────────────────────────────────────

HR_MISSING = 254          # NO_HR_VALUE per spec
HR_VALID_LO = 30          # exclusive-ish; valid is 30..220 (spec: 29 < bpm < 221)
HR_VALID_HI = 220

# mode int → canonical stage string (spec §5; trust THIS, not the MODE_* names)
MODE_TO_STAGE = {
    5: "deep",
    4: "light",
    8: "rem",
    7: "awake",
    9: "awake",      # user-edited awake
    3: "nonwear",
    128: "skip",     # SLEEP_BLANK section separator
}

# Stages we render in the hypnogram (nonwear/skip dropped to "missing")
RENDER_STAGES = ("awake", "light", "deep", "rem")


@dataclass
class PersonInfo:
    gender: int = 1      # 1 = male (Mifit convention)
    height: int = 178    # cm
    weight: int = 75     # kg (float cast to int natively)
    age: int = 30
    goal: int = 8000     # daily step goal

    def as_tuple(self):
        return (self.gender, self.height, self.weight, self.age, self.goal)


class ZeppStageStruct(ctypes.Structure):
    _fields_ = [("start", ctypes.c_int),
                ("stop", ctypes.c_int),
                ("mode", ctypes.c_int)]


# ─────────────────────────────────────────────────────────────────────────────
# REAL binding
# ─────────────────────────────────────────────────────────────────────────────

class _RealZepp:
    """Wraps the native libzeppsleep.so via the planned flat ABI."""

    MAX_OUT = 4096

    def __init__(self, so_path: str):
        self.lib = ctypes.CDLL(so_path)
        fn = self.lib.zepp_run_sleep
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),   # hr1440
            ctypes.POINTER(ctypes.c_uint8),   # activity1440
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # gender,height,weight,age
            ctypes.POINTER(ZeppStageStruct),  # out
            ctypes.c_int,                     # max_out
        ]
        self._fn = fn
        self.so_path = so_path

    def run(self, hr1440, activity1440, person: PersonInfo):
        hr_buf = (ctypes.c_uint8 * 1440)(*[int(v) & 0xFF for v in hr1440])
        act_buf = (ctypes.c_uint8 * 1440)(*[int(v) & 0xFF for v in activity1440])
        out = (ZeppStageStruct * self.MAX_OUT)()
        n = self._fn(hr_buf, act_buf,
                     person.gender, person.height, person.weight, person.age,
                     out, self.MAX_OUT)
        if n < 0:
            raise RuntimeError(f"zepp_run_sleep returned error {n}")
        segs = []
        for i in range(n):
            s = out[i]
            segs.append({"start": int(s.start), "stop": int(s.stop),
                         "mode": int(s.mode), "mock": False})
        return segs


def _try_load_real():
    p = Path(SO_PATH)
    if not p.exists():
        return None
    try:
        return _RealZepp(str(p))
    except (OSError, AttributeError) as e:
        # Library present but wrong/incomplete ABI — fall back to mock, but be loud.
        print(f"[zepp_ctypes] WARNING: found {SO_PATH} but could not bind "
              f"zepp_run_sleep ({e}); using MOCK.")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# MOCK staging
# ─────────────────────────────────────────────────────────────────────────────
#
# A deliberately simple, deterministic stand-in so the prep + dashboard pipeline
# can be validated before the real .so exists. It is NOT meant to be accurate —
# it just produces a plausible, well-formed hypnogram from the same HR+activity
# buffers the real lib consumes, so wiring, encoding and rendering are exercised.
#
# Heuristic (minute resolution, on the same 1440-long buffers):
#   1. A minute is "in-bed/asleep candidate" when HR is valid and activity low.
#   2. Within the sleep window, depth follows HR relative to the night's own
#      HR floor:  HR near floor + very still  → DEEP
#                 HR mid + still              → LIGHT
#                 HR elevated/irregular + low motion → REM
#                 high activity or HR spike   → AWAKE
#   3. A coarse ~90-min ultradian bias nudges early-night toward DEEP and
#      late-night toward REM (matches real sleep architecture loosely).
#   4. Output is run-length-encoded into {start,stop,mode} segments, mode codes
#      per the Zepp spec (5=DEEP,4=LIGHT,8=REM,7=AWAKE,3=NONWEAR).
#
# Every segment is flagged mock=True so the dashboard can label it.

def _mock_run(hr1440, activity1440, person: PersonInfo):
    import numpy as np

    hr = np.asarray(hr1440, dtype=float)
    act = np.asarray(activity1440, dtype=float)
    valid = (hr > HR_VALID_LO) & (hr <= HR_VALID_HI)

    n = 1440
    stages = np.full(n, -1, dtype=int)  # -1 = no data / not staged

    if valid.sum() < 30:
        # not enough signal → all nonwear
        return [{"start": 0, "stop": n - 1, "mode": 3, "mock": True}]

    hr_valid = hr[valid]
    hr_floor = float(np.percentile(hr_valid, 10))
    hr_median = float(np.median(hr_valid))
    hr_p90 = float(np.percentile(hr_valid, 90))

    # Smooth activity over a 5-min window to find quiet stretches.
    k = 5
    act_smooth = np.convolve(np.where(valid, act, 0.0),
                             np.ones(k) / k, mode="same")
    # Quiet threshold = the night's own median activity (adapts to the encoding
    # scale). Floored so a totally-still night doesn't drive it to ~0.
    act_quiet_thr = max(40.0, float(np.median(act[valid])))

    # Identify the main sleep window: longest run of (valid & quiet).
    asleep = valid & (act_smooth < act_quiet_thr * 1.5)
    # find longest True run
    best_lo, best_hi, cur_lo = 0, 0, None
    for i in range(n):
        if asleep[i]:
            if cur_lo is None:
                cur_lo = i
        else:
            if cur_lo is not None:
                if i - cur_lo > best_hi - best_lo:
                    best_lo, best_hi = cur_lo, i
                cur_lo = None
    if cur_lo is not None and n - cur_lo > best_hi - best_lo:
        best_lo, best_hi = cur_lo, n

    if best_hi <= best_lo:
        return [{"start": 0, "stop": n - 1, "mode": 3, "mock": True}]

    win_len = max(best_hi - best_lo, 1)
    # rolling 5-min HR std for irregularity (REM marker)
    hr_filled = np.where(valid, hr, hr_median)
    hr_std = np.array([
        float(np.std(hr_filled[max(0, i - 2):i + 3]))
        for i in range(n)
    ])

    for i in range(best_lo, best_hi):
        if not valid[i]:
            stages[i] = 7  # treat HR-missing inside window as awake/disturbance
            continue
        a = act[i]
        h = hr[i]
        irregular = hr_std[i] > 4.0
        cycle_pos = (i - best_lo) / win_len  # 0..1 through the night
        rem_bias = cycle_pos          # REM more likely late
        deep_bias = 1.0 - cycle_pos   # deep more likely early

        if a > act_quiet_thr * 2.2 or h > hr_p90 + 6:
            stages[i] = 7  # awake — clear motion or HR spike
        elif h <= hr_floor + 4.0 and a < act_quiet_thr * 1.2 and deep_bias > 0.20:
            stages[i] = 5  # deep — HR near nightly floor, still, early-biased
        elif (irregular or h > hr_median + 1) and a < act_quiet_thr * 1.6 and rem_bias > 0.25:
            stages[i] = 8  # rem — irregular/elevated HR, low motion, late-biased
        else:
            stages[i] = 4  # light

    # Mark everything outside the window with valid HR but motion as awake,
    # and no-HR as nonwear.
    for i in range(n):
        if stages[i] == -1:
            stages[i] = 4 if valid[i] and act[i] < act_quiet_thr else (7 if valid[i] else 3)

    # Run-length encode into segments
    segs = []
    run_start = 0
    for i in range(1, n + 1):
        if i == n or stages[i] != stages[run_start]:
            segs.append({"start": run_start, "stop": i - 1,
                         "mode": int(stages[run_start]), "mock": True})
            run_start = i
    return segs


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

_REAL = _try_load_real()
USING_MOCK = _REAL is None
BACKEND = "MOCK" if USING_MOCK else f"REAL ({SO_PATH})"


def run_sleep(hr1440, activity1440, person: PersonInfo | None = None):
    """Run the Zepp sleep stager.

    Args:
        hr1440: length-1440 sequence of uint8 HR (254 = missing), minute index
                0 = local midnight.
        activity1440: length-1440 sequence of uint8 accel-activity 0..255.
        person: PersonInfo (gender/height/weight/age/goal). Defaults applied.

    Returns:
        (segments, using_mock): segments is a list of
        {start, stop, mode, mock} dicts (inclusive minute indices, Zepp mode
        codes). using_mock is True when the MOCK backend produced them.
    """
    if person is None:
        person = PersonInfo()
    assert len(hr1440) == 1440, f"hr1440 must be 1440 long, got {len(hr1440)}"
    assert len(activity1440) == 1440, f"activity1440 must be 1440 long, got {len(activity1440)}"

    if _REAL is not None:
        return _REAL.run(hr1440, activity1440, person), False
    return _mock_run(hr1440, activity1440, person), True


def segments_to_minute_stages(segments):
    """Expand segment list → length-1440 list of stage strings (or None).

    nonwear/skip/missing become None so the dashboard renders gaps.
    """
    out = [None] * 1440
    for s in segments:
        stage = MODE_TO_STAGE.get(s["mode"])
        if stage in RENDER_STAGES:
            for m in range(max(0, s["start"]), min(1439, s["stop"]) + 1):
                out[m] = stage
    return out


if __name__ == "__main__":
    # Smoke test
    import numpy as np
    hr = np.full(1440, HR_MISSING)
    act = np.zeros(1440)
    # fake a night 23:00 (1380) .. 07:00 (420 next day, wraps) — keep it simple in-day
    hr[60:420] = 55 + (np.sin(np.linspace(0, 6, 360)) * 6).astype(int)
    act[60:420] = 3
    segs, mock = run_sleep(list(hr), list(act))
    print(f"backend={BACKEND} mock={mock} segments={len(segs)}")
    from collections import Counter
    mins = segments_to_minute_stages(segs)
    print(Counter(m for m in mins if m))
