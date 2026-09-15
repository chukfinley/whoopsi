# What limits sleep staging on this band

Measured 2026-09-14/15. Everything here is a measurement, not an estimate, and
the scripts are in `algokit/tuning/`. Written down because most of it is
negative knowledge — the expensive kind, and the kind that gets re-discovered
if nobody records it.

## The short version

`algo12` reaches **77.75%** four-stage agreement against Whoop's own hypnogram
(kappa 0.683, 81 days). Four independent attempts to push past that all failed,
and they failed for the same reason: **42.8% of REM windows are, in the current
feature space, indistinguishable from light sleep**. Same heart rate, same
variability, same movement — and Whoop calls one REM and the other light.

That is a property of the sensor data, not of the model.

## Baselines any claim has to clear

Inside Whoop's own sleep window the data is 6.9% wake, 50.9% light, 21.2% deep,
21.0% REM. So:

* "always asleep" already scores **91.2%** sleep/wake accuracy
* "always light" already scores **50.9%** four-stage accuracy

Never report four-stage accuracy without kappa. A model that quietly collapses
onto light looks excellent on accuracy alone, and several tuning runs during
this work did exactly that.

## What was tried, and what it was worth

| attempt | result |
|---|---|
| Decoder search, ~25,000 configurations, 5 parallel workers | Champion is Pareto-optimal: of 5,760 configurations under a hard no-regression constraint, **zero** qualified |
| More data (learning curve, 12 repeats per point) | Curve flattens; 30 vs 60 nights separated by only 1.0 sigma |
| 20x model capacity on the same data | **Worse.** Train 98.7%, test 75.2% — memorisation, not capacity shortage |
| Respiration features from beat-to-beat RR | **+0.03pp.** Dropping any of them individually made the model *better* |
| Explicit-duration HSMM instead of Viterbi | **-0.0001** against plain Viterbi at matched emissions and equal tuning |

## Why the features cap out

Nearest-neighbour analysis over 6,000 windows, neighbours drawn from *other*
nights only (same-night neighbours leak through temporal correlation):

| true stage | neighbours sharing its label | neighbourhood majority correct |
|---|---|---|
| light | 67.0% | 83.0% |
| deep | 67.9% | 76.6% |
| **REM** | 50.5% | **52.2%** |
| **wake** | 12.0% | **4.1%** |
| overall | 59.9% | **69.7%** |

An oracle that saw only these features and answered with the neighbourhood
majority would score about **70%**. Where REM windows' neighbours actually
live: **42.8% light, 50.5% REM**.

`algo12` reaches 77.75%, well above that 70%, because the Viterbi decoder
exploits *temporal* structure the per-window view cannot see. Those seven points
come from sequence, not from single windows.

## The respiration lead, and why it died

REM and NREM differ physiologically in breathing regularity, and the database
holds real beat-to-beat RR (~15-20k beats a night). Respiratory features built
from it separate REM from light at Cohen's **d = 0.42** (`breath_cv`) against
**d = 0.06** for the best existing feature — seven times better.

Added to the model this was worth **+0.03pp**, and leave-one-out showed removing
any of the five made it *better*. The information was already reachable through
combinations of existing features (`breath_irreg`, `rr_cv`, `lf_hf`). A single
feature at d=0.42 still means heavy overlap; impressive relative separation is
not the same as decisive separation.

## The two bugs that mattered more than the tuning

**The clock.** The sensor table stores local wall-clock seconds, not UTC epochs,
and Whoop's payloads quote local wall clock too. Attaching a real timezone
shifts every night by one or two hours depending on daylight saving, and it
looks exactly like a broken detector. Fixing it moved the heart-rate separation
between sleep and wake from ~10 bpm to 15-19 bpm.

**The epoch.** `algo12`'s windows are `WINDOW_SEC=120` wide but step
`STRIDE_SEC=60`, so a prediction lands every 60 seconds. Binning at 120 puts
each consecutive pair in one slot and discards half the timeline:

| | binned at 120s | binned at 60s |
|---|---|---|
| algo12 | 75.47% / kappa 0.650 / wake 81% | **77.21% / 0.675 / wake 88%** |
| algo12_tuned | 75.60% / kappa 0.653 / wake 81% | **77.75% / 0.683 / wake 89%** |

This single fix beat the entire decoder search. Wake gains most, exactly as the
bout lengths predict — see below.

## Bout lengths, and where resolution actually matters

Whoop's own bouts over 76 nights:

| stage | count | median | under 2 min | share of stage time in bouts under 4 min |
|---|---|---|---|---|
| wake | 1010 | **1 min** | 51% | **25.9%** |
| REM | 616 | 9 min | 9% | 3.1% |
| light | 1594 | 8 min | 5% | 2.8% |
| deep | 597 | 11 min | 1% | 1.7% |

So finer time resolution helps **wake**, not REM. REM bouts are nine minutes
long in truth — they were never too short to resolve. The REM problem is that
the model *merges adjacent bouts* (median 24 against a truth of 10), which is a
decoder property and was largely fixed by retuning.

## Structure and agreement are in conflict

REM can be forced to Whoop's bout length — `Dmax=20` on the HSMM produces the
best structure seen anywhere (error 0.131 against 0.264) — but kappa falls to
0.6326, because the per-window posteriors do not know *where* the extra bouts
belong, so they land in the wrong places.

The shipped `algo12_tuned` takes the free half of this trade: identical
agreement to baseline with the structure error halved.

## What is actually left

Raw PPG. Whoop computes on the optical waveform at over 100 Hz; this pipeline
sees derived heart rate every two seconds. The short REM transitions are
averaged away before any model sees them.

Bytes 25-32 of the 0x2F history packet are **all zero** — there is no waveform
there, contrary to earlier notes. The live BLE characteristics during sync are
unchecked and are the remaining place to look.

Also unresolved: **wake is the worst stage by a distance** (neighbourhood
majority correct 4.1%), and it is only 6.9% of the data. Raising wake recall
from 34% to 60% would be worth roughly +1.8pp overall and would visibly improve
the hypnogram, since Whoop's short wake ticks are exactly these bouts.
