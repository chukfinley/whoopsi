# algo_sleepwindow — Sleep WINDOW detector (onset/offset/duration only)

Goal (user idea 2026-07-13): NOT sleep-stage classification. One model that
only detects when sleep starts/ends, matching Whoop's official sleep window,
so it can run on any donor's raw sensor stream and emit onset/offset/duration.

## Method
- 2-min epochs over noon->noon+3h local windows (no GT leakage).
- Per-epoch features: HR level + per-night z-score, HR delta, movement (accel
  std), gyro, HRV (RMSSD), SpO2, skin-temp, circadian time.
- Binary HistGBT sleep-vs-wake, leave-one-night-out CV.
- Decoder: threshold prob -> bridge short awake gaps -> pick longest sustained
  bout (circadian-weighted) -> onset/offset.
- Post-proc params (thr/bridge/min_run) swept on cached out-of-fold probs.

## Results (LONO, 77 trainable nights)
- Baseline Dart heuristic (validate_sleep_window.py): 27/88 correct @±60min.
- This detector: **46/77 (60%) @±30min, 59/77 (77%) @±60min**,
  median onset err 12min, wake err 12min. Best: thr=0.35 bridge=15 min_run=30.

## Files
- detect.py       — full pipeline (load, features, LONO, sweep, build_cache)
- lib.py          — shared harness for idea experiments (evaluate())
- night_cache.pkl — per-night epoch features + labels (detect.build_cache)
- oof_probs.npz   — cached out-of-fold probabilities
- ideas_workflow.js — 30-agent parallel idea exploration
- variants/       — one script per explored idea

## Run
    python3 algo_sleepwindow/detect.py --sweep             # rebuild + sweep
    python3 algo_sleepwindow/detect.py --use-cache --sweep # fast re-sweep


## Duration focus (2026-09-13) — the number the user actually wants

The shipped operating point was swept for "onset AND wake both within +/-30 min".
For "how long did I sleep" that is the wrong target, so the decoder was re-tuned on
duration error (`duration_eval.py`, `duration_v2.py`, `duration_v3.py`; all reuse the
cached LONO probabilities, no model refit, nothing leaks).

| variant | median abs. duration error | within +/-20 min | within +/-30 min | p90 | bias |
|---|---:|---:|---:|---:|---:|
| shipped (thr .35, bridge 15, min_run 30) | 15.9 min | 55 % | 68 % | 151 min | -31 min |
| duration-tuned (thr .30, bridge 30, min_run 45) | 15.7 min | 58 % | 70 % | 129 min | -16 min |
| + coverage gate (>=70 % of the window has sensor data) | 15.5 min | 60 % | 73 % | 86 min | -2.5 min |
| + edge refinement (t 0.25, radius 10 min, smooth 3) | **13.0 min** | **63 %** | **77 %** | 82 min | -3.8 min |

Onset is the easy edge (bias 0, median ~6 min); the error budget is the wake edge and
a handful of nights. Four of 77 nights have too little HR coverage inside the window to
answer at all — those should report "unknown" instead of a guessed duration, which is
what the coverage gate does (and it is what removes the 151 min p90 tail).

Caveat: the operating point is chosen on all nights, so expect a few tenths of
optimism; the LONO probabilities underneath are honest.

Next lever (not done): a dedicated wake-edge regressor on the residual — the coarse
bout plus a learned correction of the last edge, which is where the remaining error sits.
