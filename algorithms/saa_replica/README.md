# Sleep as Android — algorithm replica on Whoop hub data

`run_saa.py` re-implements Urbandroid's decompiled sleep-stage algorithm
(spec: [`../competitor_analysis/saa_sleepstage.md`](../competitor_analysis/saa_sleepstage.md))
and runs it on our captured Whoop sensor DB, scoring against Whoop's own per-second labels.

```bash
python3 saa_replica/run_saa.py                     # auto: 8 recent nights
python3 saa_replica/run_saa.py --dates 2026-05-20  # specific night(s)
python3 saa_replica/run_saa.py --checks 1          # SaA smart-wake sensitivity
# -> saa_replica/saa_dashboard.html
```

## What it computes
- **SaA accel actigraphy** — faithful: HighActivity normalization (§1) → online V8 Deep/Light
  rule (§2a) → 15-min deep-merge + REM injection (§4) → smart-wake = first online LIGHT in the
  30-min window before the alarm (§5).
- **SaA gyro actigraphy** — same algorithm fed our gyro channel instead of accel.
- **HR/HRV-only stager** — a hand-written rule (deep=low+stable HR, REM=elevated+variable,
  awake=high+spiky) to test whether the heart-rate stream alone is enough.
- **always-Light baseline** for context.

## Result (8 nights, May 2026)

| Method | Mean acc vs Whoop |
|---|---|
| SaA accel actigraphy | ~27% (29% at best sensitivity) |
| SaA gyro actigraphy | ~23% |
| HR/HRV-only heuristic | ~36% |
| **always-Light baseline** | **~50%** |
| our learned algo12 (HR+HRV+gyro ML) | ~77% |

**Conclusion.** Sleep as Android's algorithm does **not** transfer to Whoop wrist data:
its actigraphy assumes a movement-rich signal (phone on mattress / wrist with frequent
micro-movements) and on the still wrist it labels almost everything DEEP, scoring below the
trivial baseline at every sensitivity setting. A naive HR rule is also below baseline.
The hub's **data** (HR + HRV + gyro) is information-rich enough — our ML model already reaches
~77% — but a hand-written actigraphy/HR heuristic is not. The data suffices; the simple
algorithm does not.

> Data convention gotcha: the Whoop hub accelerometer rests near **0** (dynamic accel, not
> gravity-referenced), so movement = raw `‖accel‖`, NOT `|‖accel‖−1|` as the legacy loader assumes.
