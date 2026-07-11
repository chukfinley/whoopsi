# SleepECG on our data — three-way comparison

`run_compare.py` builds a dashboard with three sleep-stage tracks on our Whoop hub data,
all scored against Whoop's own per-second labels:

1. **Whoop** — ground-truth hypnogram
2. **Ours** — reverse-engineered Whoop algorithm (algo5_ml: 116 features + Viterbi)
3. **SleepECG** — open pretrained MESA GRU model ([cbrnr/sleepecg](https://github.com/cbrnr/sleepecg))
   fed our **beat-to-beat RR intervals with zero retraining** → Wake/REM/NREM + a sleep/wake ribbon

```bash
python3 sleepecg_compare/run_compare.py   # -> sleepecg_dashboard.html
```
Needs `tensorflow-cpu` + `sleepecg` (`pip install sleepecg tensorflow-cpu`).

## Does SleepECG fit our data? — **Yes.**
The RR reconstruction: each record's `rr1Ms` is filled into a continuous, wall-clock-anchored
beat train (~55 bpm, ~20–37k beats/night), handed to SleepECG as `heartbeat_times`. The pretrained
MESA models read it directly — **no retraining, no ECG needed**.

### Result (7 nights, May 2026, vs Whoop labels — crisp SVG, fixed time-alignment)
| Method | 4-class | Sleep/Wake | 3-class (Wake/REM/NREM) |
|---|---|---|---|
| Ours (algo5_ml) | 62% | **91%** | 73% |
| SleepECG (open, no retrain) | — | 72% | 66% |
| **Merged** (our Wake+Light/Deep + SleepECG REM) | **63%** | — | **74%** |

> Earlier this README/dashboard showed "ours = 53%" — that was a **time-alignment bug** in the
> comparison harness (HH:MM mapped through the wrong timezone), NOT the algorithm. Fixed: our model's
> `datetime.fromtimestamp` (system-local, naive) is now inverted the same way, round-trips exactly.
> "Ours" here is algo5_ml on a 30-s grid; the production champion is **algo12_v3 at 76.9% LONO**.


### Takeaways
- **SleepECG reads our RR stream straight away and lands ~66% on Wake/REM/NREM** — competitive with,
  and on several nights better than, our purpose-built model. Confirms our beat-to-beat RR is gold
  ([[project_rr_intervals_unlock]]) and that an HRV model is the right family (unlike the actigraphy
  apps, which failed — see `../saa_replica/`).
- **Our algo is more robust on sleep/wake** (89% vs 72%); SleepECG sleep/wake collapses on 2 nights
  (2026-05-19: 32%, 2026-05-24: 48%) — likely beat-train gaps / wake-segment artifacts.
- **Shared weakness:** REM is under-detected; HRV-only models tend to fold REM into NREM.
- **Merge result:** Wake+Light/Deep from ours + REM from SleepECG = +1 pt 4-class on average (marginal),
  but a big win on REM-heavy nights (2026-05-20: 53%→68%). Real upside = **fine-tune SleepECG's Keras GRU
  on our deep-dive ground truth** rather than the off-the-shelf MESA model.
