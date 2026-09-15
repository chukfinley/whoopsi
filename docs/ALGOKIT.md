# algokit — the clean algorithm toolkit

`algokit/` replaces the pattern in `algorithms/`, where every experiment got its
own flat folder with a private copy of data loading, feature building and
evaluation. Here there is one shared core and one package per algorithm.

Full documentation lives in `algokit/README.md`; this page exists so the
top-level docs map points somewhere.

## Why it exists

Adding an algorithm to `algorithms/` meant copying a neighbouring folder, which
is how the same bug ended up fixed in three places and unfixed in nine. In
`algokit` an algorithm is a folder plus a class implementing one of two
interfaces, registered by name. It never opens a database and never sees the
ground truth.

## What is in it

| Package | What it is |
|---|---|
| `core/` | types, base classes, registry, EWMA baselines, metrics, disk layer, runner |
| `algos/geniemax/` | published sports-science formulas (satayutata/geniemax-core, MIT) |
| `algos/actigraphy/` | Cole-Kripke 1992, Sadeh 1994, Webster 1982 rescoring |
| `algos/openstrap/` | OpenStrap's actigraphy+HR fusion, per-night HR-quantile staging |
| `web/` | local web UI: agreement tables, per-stage recall, hypnogram comparison |

## Two findings worth carrying over

**Epoch-level ground truth exists.** The deep-dive payloads contain the sleep
plot as one plot per stage, each a set of segments whose points carry a
normalised x plus a clock time. Fitting x to wall clock and rasterising the
segments reproduces Whoop's own stage totals to 0.9-1.9 min per stage over 278
nights. That means staging can be scored with accuracy and kappa, not only
duration error. See `algokit/src/algokit/core/whoop_truth.py`.

**The sensor clock is local wall time, not UTC.** A row written at 23:10 Berlin
carries the epoch of 23:10 UTC, and Whoop's payloads quote local wall clock as
well. Attaching a real timezone shifts every night by one or two hours
depending on daylight saving and looks exactly like a broken algorithm. The
toolkit uses one axis throughout and formats only at the edge.

Also worth remembering: `algorithms/data/whoop_ground_truth/all_days.json` is
stale (ends 2026-01-30). Reading the deep-dive payloads directly raises the
usable overlap with sensor data from 3 days to 81.

## Three findings that change how staging should be built

Measured against Whoop's own hypnogram over 76 nights, not assumed:

1. **Whoop's resting HR is the mean HR across the sleep window** (MAE 1.0 bpm,
   r 0.95). A 5th-percentile floor is ~10 bpm too low, and every HR-relative
   threshold inherits that error.
2. **Whoop's HRV is RMSSD over deep sleep only.** Whole-night RMSSD overshoots
   by +21 ms; restricted to deep the bias is -1.4 ms.
3. **Deep sleep is not the low-HR part of the night** (deep hr_z +0.21, light
   -0.30), per-epoch beat-to-beat variability is the strongest stage signal
   (d 1.28 deep/light), and **motion does not separate sleep stages at all**
   (d 0.01-0.03).

Consequence: ported algorithms that stage on "deep = HR at the floor" plus
motion land at kappa ~0 on this data. `algos/hrv_stager/` uses the measured
separations and reaches kappa 0.264 / 52.1% four-stage, with 75% deep recall.

## Usage

```bash
cd algokit
PYTHONPATH=src python3 -m algokit.cli list
PYTHONPATH=src python3 -m algokit.cli eval geniemax
PYTHONPATH=src python3 -m algokit.cli serve        # http://127.0.0.1:8777
PYTHONPATH=src python3 -m pytest tests/ -q
```
