# algokit

A clean room for wearable scoring algorithms.

The older `algorithms/` tree grew one flat folder per experiment, with data
loading, feature building, model code and evaluation copied between them. This
package is the opposite: **one shared core, one package per algorithm, one
interface.** An algorithm never opens a database and never sees the ground
truth.

```
algokit/
  src/algokit/
    core/                 shared, algorithm-agnostic
      types.py            Samples, DayInput, NightInput, Hypnogram, DailyScores
      base.py             DailyScoreAlgorithm / SleepStageAlgorithm
      registry.py         name -> algorithm
      baseline.py         EWMA baselines + z-scores
      metrics.py          MAE/r, 4-stage accuracy/kappa, sleep-wake agreement
      whoop_truth.py      Whoop's own numbers out of the deep-dive payloads
      io.py               the only place that touches disk
      evaluate.py         run an algorithm over real days, score it
    algos/
      algo12/             adapter for the project's champion stager
      algo12_variants/    variants of it, including the ones that did not work
      sleepwindow/        adapter for algo_sleepwindow — the default window provider
      hrv_stager/         stager built on measured stage separation
      openstrap/          OpenStrap's fusion + per-night HR quantiles
      geniemax/           published sports-science formula stack
      actigraphy/         Cole-Kripke / Sadeh / Webster, movement only
  tests/
```

## Where things stand

Measured through this evaluator against Whoop's own epoch-level hypnogram,
78 nights:

| algorithm | 4-stage | kappa | sleep/wake | min stage recall |
|---|---|---|---|---|
| **algo12** | **75.5%** | **0.650** | 87.9% | 70% (light) |
| algo12_ens | 75.8% | 0.644 | 89.8% | 55% (wake) |
| algo12_edges | 75.4% | 0.649 | 87.7% | 70% (light) |
| hrv_stager | 53.6% | 0.297 | 85.1% | 21% (rem) |
| sadeh | 34.8% | -0.010 | 63.8% | 0% |
| geniemax | 31.6% | 0.048 | 70.4% | 6% (deep) |
| cole_kripke | 26.6% | 0.000 | 45.7% | 0% |
| openstrap | 18.8% | 0.042 | 25.3% | 0% |

algo12 is the answer and neither variant improves it. Judge by kappa and by the
weakest stage, not by accuracy: the dataset is 9% wake and 49% light, so
"always asleep" already scores 91.2% sleep/wake and "always light" scores 49.4%
four-stage.

The ported third-party algorithms sit at kappa ~0. They stage on "deep = heart
rate at the floor" plus motion, and on this band deep sleep is *not* the
low-heart-rate part of the night and motion does not separate sleep stages at
all.

## The contract

Two kinds of algorithm, and an algorithm may be both:

```python
class DailyScoreAlgorithm:
    def score_day(self, day: DayInput) -> DailyScores: ...

class SleepStageAlgorithm:
    def stage_night(self, night: NightInput) -> Hypnogram: ...
```

`DayInput`/`NightInput` carry canonical `Samples` (ts, hr, movement, gyro,
spo2, skin_temp plus beat-to-beat RR) and a `Profile`. Anything an algorithm
reports is optional — the evaluator scores only the fields that are present, so
a movement-only scorer is not punished for having no opinion on HRV.

Stateful algorithms (baselines, CTL/ATL) are fed days in chronological order
and expose `reset()`.

## Adding an algorithm

1. `mkdir src/algokit/algos/<name>`
2. Write the math in small modules, one concern per file.
3. In `algorithm.py`, subclass one or both base classes and decorate with
   `@register`. Set `name`, `version`, `source`, `license`.
4. Add it to the import list in `algos/__init__.py`.

Keep published constants verbatim and put anything you had to invent into an
explicit parameter object, so it is obvious what is sourced and what is fitted.

## Usage

```bash
PYTHONPATH=src python3 -m algokit.cli list          # registered algorithms
PYTHONPATH=src python3 -m algokit.cli days          # data coverage
PYTHONPATH=src python3 -m algokit.cli eval geniemax --age 30
PYTHONPATH=src python3 -m algokit.cli new my_algo --kind stages   # scaffold
PYTHONPATH=src python3 -m algokit.cli precompute --age 30         # build the UI data
PYTHONPATH=src python3 -m algokit.cli serve                       # http://127.0.0.1:8777
PYTHONPATH=src python3 -m algokit.cli cache                       # inspect / --clear
```

## The UI computes nothing

`precompute` runs every algorithm over every usable day once and writes flat
JSON to `.cache/web/`: an index with the summary table, and one file per day
holding the reconstructed Whoop hypnogram, each algorithm's hypnogram, their
agreements, the daily scores and a thinned heart-rate trace. The server is a
static file server. Clicking a day is a disk read.

Re-run `precompute` after changing an algorithm — the UI shows what was last
computed, nothing more.

The page itself is day-centric: pick a date, and every algorithm is stacked
under Whoop's own hypnogram on a shared time axis, so the differences are
visible directly rather than inferred from a table. Arrow keys step through
days; the Summary tab holds the across-all-days leaderboard.

## Caching

Three things were slow enough to matter and are now cached in
`.cache/` (gitignored), keyed by the size and mtime of the inputs:

* ground truth — parsing 289 deep-dive payloads took seconds *per call*
* sample windows — every night was a fresh scan of a 1.3 GB sqlite file
* the UI payloads themselves

`algokit cache --clear` empties it; a stale entry cannot survive an input
change because the key includes the input fingerprint.

## Ground truth

`core/whoop_truth.py` pulls Whoop's own scores out of the deep-dive payloads,
and — the useful part — reconstructs an **epoch-level hypnogram** from the
sleep plot. Each stage is its own plot whose segments are contiguous runs; every
point carries a normalised x and a clock time, so a linear fit converts x to
wall clock (residual well under a minute). Rasterising the segments reproduces
Whoop's own stage minutes to about 1-2 minutes per stage across 278 nights,
which is how the extractor is validated.

That gives per-epoch truth, not just nightly totals, so staging can be scored
with accuracy and kappa instead of duration error alone.

## The clock

The sensor table stores **local wall-clock seconds**, not true UTC epochs: a row
written at 23:10 Berlin carries the epoch of 23:10 UTC. Whoop's payloads quote
local wall clock as well. The whole toolkit therefore works in one axis — local
wall clock counted as if it were UTC — and formats only at the edge.

Attaching a real timezone here silently shifts every night by one or two hours
depending on daylight saving, which looks exactly like a broken algorithm.

## What the stages actually look like

Measured over 34k epochs of 76 nights against Whoop's own hypnogram, because
every intuition here turned out to be wrong:

* **Deep sleep is not the low-heart-rate part of the night.** Deep sits
  slightly above the night's mean (hr_z +0.21), light sits below it (-0.30).
* **Beat-to-beat variability inside the epoch is the strongest signal.**
  Cohen's d for per-epoch RMSSD: deep/light 1.28, deep/rem 1.08.
* **Motion does not separate sleep stages at all** (d 0.01-0.03). It separates
  sleep from wake, weakly (0.37).
* **Whoop's resting HR is the mean HR over the sleep window** (MAE 1.0 bpm vs
  Whoop's own figure), and **Whoop's HRV is RMSSD over deep sleep only**
  (whole-night RMSSD overshoots by +21 ms).

Baselines any claim has to clear: inside Whoop's own window "always asleep"
scores 91.2% sleep/wake, and "always light" scores 49.4% four-stage.

## What the data is actually like

Worth knowing before trusting a threshold:

* The accelerometer is noisy and its scale drifts. Per-epoch motion stays around
  0.28 g even in deep sleep, so **absolute motion thresholds do not transfer**.
  Gates must be quantiles of the night itself, and movement-only staging is a
  floor, not a solution. This matches what the wider project already found.
* Malformed packets leak garbage floats near 1e38. `io.load_samples` drops
  anything outside a plausible range.
* Heart rate is sparse in places — whole minutes can be missing — so epoch
  features have to tolerate gaps rather than assume a regular series.
