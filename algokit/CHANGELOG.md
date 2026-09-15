# algokit changelog

## 0.1.0 — new toolkit

Why: `algorithms/` had grown one flat folder per experiment, each with its own
copy of loading, feature building and evaluation. Adding an algorithm meant
copying a neighbour. This package separates the shared parts from the
algorithm-specific ones so a new algorithm is a folder and a class.

### Added
- `core/` — canonical types (`Samples`, `DayInput`, `NightInput`, `Hypnogram`,
  `DailyScores`), the two algorithm base classes, a name registry, EWMA
  baselines, agreement metrics, a thin disk layer and an evaluation runner.
- `core/whoop_truth.py` — extracts Whoop's own scores from the deep-dive
  payloads **and reconstructs an epoch-level hypnogram** from the sleep plot.
  Validated against Whoop's own stage totals over 278 nights: MAE 0.9-1.9 min
  per stage. This replaces duration-only ground truth, so staging can now be
  scored with accuracy and kappa.
- `algos/geniemax/` — port of satayutata/geniemax-core's published formulas
  (HRV, Tanaka/Karvonen/Uth, Banister TRIMP + CTL/ATL/TSB, normal-CDF recovery,
  Keytel energy, fitness age, quiet-bout sleep).
- `algos/actigraphy/` — Cole-Kripke 1992, Sadeh 1994, Webster 1982 rescoring.
  Movement only, sleep/wake only: the honest floor for any staging claim.
- `algos/openstrap/` — OpenStrap's actigraphy+HR-dip fusion for sleep/wake,
  per-night HR-quantile staging, log-normal z-score recovery and stress.
- `core/cache.py` + `core/precompute.py` — everything the UI shows is computed
  once by `algokit precompute` and written as flat JSON; ground truth and
  sample windows are cached on disk keyed by input fingerprint.
- `web/` — local web UI (stdlib HTTP, no CDN, **no computation**): pick a day
  and every algorithm's hypnogram is stacked under Whoop's own on a shared time
  axis, with stage minutes, daily scores and an all-days summary tab.
- `algokit new <name>` — scaffolds an algorithm package and registers it.
- `tests/` — golden vectors for the published formulas, core contract tests.

### Fixed along the way
- **Clock.** The sensor table stores local wall-clock seconds, not UTC epochs,
  and Whoop's payloads quote local wall clock too. Attaching a real timezone
  shifted every night by one or two hours depending on daylight saving, which
  looked exactly like a broken detector. The toolkit now uses one axis
  throughout and formats only at the edge. Fixing this alone moved the
  heart-rate separation between sleep and wake from ~10 bpm to ~15-19 bpm.
- **Stale ground truth.** `all_days.json` stops at 2026-01-30 while the sensor
  data is dense from 2026-01 to 2026-06, leaving 3 usable days. Reading the
  deep-dive payloads directly brings that to 81 (76 with epoch-level truth).
- **Garbage packets.** Malformed frames leak floats near 1e38 into the
  accelerometer columns; these are now dropped rather than averaged in.
- **Unbounded in-process cache.** The first version of the sample memo was a
  plain dict, so it grew with the dataset — roughly 28k rows per night held
  forever. On a machine already busy with other work that is how a long run
  gets killed. It is an LRU capped at 6 windows now; the disk cache behind it
  makes a miss cheap.
- **Shared base predictions for algo12 variants.** Each variant re-ran algo12's
  forward pass, which dominates a whole-dataset run. The base pass is cached
  under `base_version` (which variants must not override), so a variant now
  costs its post-processing and nothing else: in a full precompute the two
  variants went from minutes each to effectively free.
- **Performance.** `build_epochs` masked the full sample array once per epoch
  (O(epochs x samples)). Grouped in one pass instead: a window detection went
  from seconds to 66 ms, which is what makes parameter sweeps practical.

### Measured on this dataset (76 nights, 34k epochs, vs Whoop's own hypnogram)

These were measured, not assumed, and they overturn the obvious intuitions:

- **Whoop's "resting heart rate" is the mean heart rate across the sleep
  window**, not a low percentile. Against Whoop's own number: mean gives
  MAE 1.00 bpm (r 0.95); the 5th percentile gives MAE 9.8 bpm. Every
  HR-relative threshold built on a percentile floor starts ~10 bpm too low.
- **Whoop's HRV is RMSSD computed over deep sleep only.** Whole-night RMSSD
  overshoots by +21 ms (ratio 0.77); restricted to Whoop's deep epochs the bias
  is -1.4 ms and the ratio is 0.995. Selecting the lowest-HR epochs as a proxy
  for deep does *not* reproduce it (MAE 34-38), so deep is not simply "low HR".
- **Deep sleep does not have the lowest heart rate here.** Deep sits at
  hr_z +0.21, light at -0.30. Any rule shaped as "deep = heart rate at the
  floor" scores deep near zero — GenieMax's reconstructed staging got 5.5%
  deep recall for exactly this reason.
- **Per-epoch beat-to-beat variability is the strongest stage signal.**
  Separation (Cohen's d) for rmssd_z: deep/light 1.28, deep/rem 1.08. HR level
  is secondary (0.62), and motion separates sleep stages **not at all**
  (d 0.01-0.03), only sleep from wake (0.37).
- **Baselines worth beating:** inside Whoop's own window, "always asleep"
  scores 91.2% sleep/wake accuracy and "always light" scores 49.4% 4-stage.
  Any headline number below those means nothing.

### Results

| algorithm | 4-stage | kappa | sleep/wake | deep recall |
|---|---|---|---|---|
| hrv_stager | 52.1% | 0.264 | 86.5% | 75% |
| sadeh | 35.9% | -0.013 | 63.0% | 0% |
| geniemax | 34.0% | 0.052 | 74.0% | 5% |
| cole_kripke | 25.8% | -0.008 | 43.1% | 0% |
| openstrap | 18.7% | 0.039 | 25.3% | 1% |

The ported algorithms sit at chance (kappa around 0) because they lean on
motion and on "deep = low HR". `hrv_stager` uses the measured separations
instead and is the first to show real agreement. It is still short of the
project's algo12 (76.9%), and its weak point is REM recall (20%).

### algo12 wired in, and two variants that did not work

`algos/algo12/` adapts the project's champion stager, and
`algos/sleepwindow/` adapts `algo_sleepwindow` and is now the **default window
provider for every algorithm**. That second part was the real fix: each stager
had been handed a window from a quiet-bout detector with 90 min onset MAE,
while `algo_sleepwindow` lands at -2 min median error with 92% inside +-30 min.
algo12 measured through this evaluator, on the epoch-level Whoop hypnogram:

| | 4-stage | kappa | sleep/wake | wake | light | deep | rem |
|---|---|---|---|---|---|---|---|
| algo12 | 75.47% | **0.650** | 87.9% | 81% | 70% | 83% | 77% |
| algo12_edges | 75.36% | 0.649 | 87.7% | 82% | 70% | 83% | 77% |
| algo12_ens | 75.76% | 0.644 | 89.8% | **55%** | 74% | 86% | 79% |

Both variants are kept, registered and labelled, because the negative result is
worth more than the code:

- **`algo12_edges` (trim the trailing edge).** Motivated by a real measurement
  — the last 45 minutes carry 30.0% error against 24.5% overall — but trimming
  them changes nothing (-0.11pp). The error there is not a run of sleep labels
  spilling past wake-up; it is spread through the tail.
- **`algo12_ens` (hrv_stager fills short wake islands).** Gains 0.29pp of
  accuracy and loses kappa, because it buys light/deep/rem by destroying wake
  recall (81% -> 55%). Against this project's own min-recall criterion that is
  70% -> 55%, clearly worse. A reminder that accuracy alone is the wrong
  scoreboard on a 9%-wake dataset.

**Retraining algo12 was measured and rejected.** algo12 already z-scores rmssd
per night (it is in its `ZCOLS`), which is exactly the feature this toolkit
measured as the strongest stage separator — so there was nothing to add there.
And its resting-HR definition (lowest 5-minute mean) differs from Whoop's (mean
HR across the sleep window) by a near-constant 7.0 bpm, standard deviation
1.5 bpm across nights: a constant offset a tree ensemble absorbs during
training. The corrected definition matters for **daily scores**, not staging —
it moves resting HR from 6.37 to 1.30 bpm MAE against Whoop's own figure.

### Decoder research (algokit/tuning)

The visible complaint was that the hypnogram looks wrong: REM arrives as a few
long blocks where Whoop has several short ones. Measured over 78 nights:

| stage | bouts/night (Whoop) | algo12 | median length (Whoop) | algo12 |
|---|---|---|---|---|
| rem | 7.3 | 4.0 | 10 | 24 |
| light | 17.4 | 11.5 | 9 | 12 |
| deep | 7.5 | 5.6 | 12 | 15 |
| awake | 8.4 | 8.4 | 3 | 5 |

Run length is a property of the decoder, not of the features, so `tuning/`
scores decoder configurations against the cached out-of-fold probabilities
(`oof_v2.npz`) — 38,450 windows, no retraining, 0.11 s per configuration after
the batched Viterbi below. The harness reproduces the shipped champion exactly
(77.28% / kappa 0.6623), which is what makes the rest trustworthy.

**Findings, from roughly 15,000 configurations across five parallel workers:**

- **The champion is Pareto-optimal.** Of 5,760 configurations tested under a
  hard constraint that no stage recall may fall below baseline, **zero**
  qualified. Every change trades one stage against another.
- **`em_mode` is the one real lever.** The shipped `gate_prob` mixes the gate
  posterior in at `gate_w/(1+gate_w)`, which saturates and leaves `gate_w`
  nearly dead. `blend` adds the gate log-likelihood instead, making it genuinely
  adjustable — but only once `aw_boost` is refit from 3.5 to ~8, because blend
  starves the awake channel. Three workers found this independently.
- **The kappa-optimal trade is the wrong one for this failure.** It gains
  +2.42pp light and +0.87pp accuracy by giving up **2.07pp of REM** — the stage
  whose errors are visible. Accuracy rewards it because the data is 49% light
  and 20% REM. A scoreboard that is not aligned with the complaint will
  cheerfully optimise away from it.
- **The explicit-duration HSMM does not help.** Against plain Viterbi at
  identical emissions and equal tuning it scores -0.0001. `dur_w` turned out to
  be a segment-count penalty rather than a sharpness control — since `log_dur`
  is wholly negative, raising it makes bouts *longer* (median REM 33 at
  `dur_w=5`). Only `Dmax` shortens them, and it is a hard cap, not a model:
  `Dmax=20` gives the best structure seen anywhere (0.187 against 0.264) at a
  cost of kappa (0.6326).
- **Structure and agreement are in genuine conflict here.** REM can be forced to
  Whoop's bout length, but the per-window posteriors do not know *where* the
  short REM bouts belong, so the extra bouts land in the wrong places and
  agreement falls. The missing information is at the window level, not in the
  decoder.
- **`prior_alpha` was not left at 0.0 by oversight.** Enabling the positional
  prior is worth +0.0006 and harmful above 0.1, because `fraction_of_night` is
  already a feature — position was being priced in twice.

### What ships: `algos/algo12_variants/tuned.py`

Two defensible configurations came out of the search, on the same frontier and
optimising different things. Both keep the shipped models untouched and change
only the decode step.

| | accuracy | kappa | REM recall | structure err | REM bouts/night |
|---|---|---|---|---|---|
| baseline | 77.28% | 0.6623 | 77.1% | 0.264 | 4.0 (median 24) |
| A, agreement-first | 78.00% | 0.6715 | 77.7% | 0.274 | 4.6 (median 22) |
| **B, structure-first** | 77.30% | 0.6622 | 75.9% | **0.131** | **6.0 (median 13)** |
| *Whoop truth* | | | | | *7.3 (median 10)* |

**B ships**, written to `tuning/best_config.json`. It holds the baseline's
agreement exactly — accuracy 77.30 against 77.28, kappa 0.6622 against 0.6623 —
and halves the structure error, because the complaint that started this was that
the hypnogram *looks* wrong, not that the percentage was low. Per-stage: deep
bouts land at 7.6 against a truth of 7.5 (was 5.6), light at 16.2 against 17.4
(was 11.5), REM at 6.0 against 7.3 (was 4.0). The cost is awake: recall -1.6pp
and bouts over-fragmented at 10.7 against 8.4.

Measured end to end against the epoch-level Whoop hypnogram on 81 days — a
different evaluation from the out-of-fold one the search used — it holds:
75.60% and kappa 0.653 against algo12's 75.47% and 0.650, with deep recall
83% to 85%.

A is recorded on the leaderboard as `rem_protected` and is one file edit away
(`tuning/best_config.json`) for anyone who would rather have the +0.72pp of
accuracy and leave the picture alone.

### algo12_ctx — context over the posterior sequence

The decoder search concluded the shipped decoder was Pareto-optimal, which was
true *within its family*. A top-k analysis then showed the family itself was the
limit: the 4-class posterior already holds the true label in its top two for
**95.7%** of windows, and **82% of argmax errors have the truth ranked second**.
Plain argmax scores 76.57% and the shipped Viterbi lifts that to 77.28% — it
converts under a point of roughly nineteen available.

A Viterbi with a fixed transition matrix cannot do better, because all it knows
is which stage tends to follow which. It never sees what the surrounding
*evidence* looks like. So `algos/algo12_variants/context.py` replaces the decode
step with a model that reads each window's posteriors together with its
neighbours' within +-8 windows.

End to end against the epoch-level Whoop hypnogram, 81 days:

| | accuracy | kappa | wake | light | deep | rem | weakest |
|---|---|---|---|---|---|---|---|
| algo12 | 77.21% | 0.675 | 88% | 71% | 86% | 78% | 71% |
| algo12_tuned | 77.75% | 0.683 | 89% | 71% | 89% | 78% | 71% |
| **algo12_ctx** | **80.50%** | **0.714** | 89% | **80%** | 84% | 74% | **74%** |

**+3.29pp and kappa +0.039, and the weakest stage improves as well** — the only
change in this work that does not pay for one stage with another.

**Quote 79.47%, not 80.50%.** The end-to-end figure is measured on nights the
base model was trained on, where its posteriors are both sharper and more
correct because it memorised them. Measured directly, serving the stacker
sharper posteriors than it was fitted on costs it most of its gain:

| served at | accuracy | kappa |
|---|---|---|
| as trained | 79.47% | 0.6860 |
| sharpened T=0.8 | 78.56% | 0.6766 |
| sharpened T=0.6 | 77.61% | 0.6660 |
| sharpened T=0.45 | 77.22% | 0.6590 |

On a genuinely unseen night the posteriors are sharper *without* being more
correct, which is the damaging half of that. The out-of-fold 79.47% is the
honest number; the same caveat applies to every end-to-end row in this file,
but it bites hardest here because this model consumes the base model's
confidence directly.

Wake needed explicit help: at 6.9% prevalence a model minimising average loss
drops its recall to 50.7%. A 3x sample weight plus a threshold on the model's
own wake probability holds it at ~73% out of fold while keeping most of the
gain.

**Minimum run length.** The context model classifies each window on its own, so
nothing constrains its output sequence — and its bouts come out too *short*,
which is the opposite of the Viterbi it replaced. Median REM bout of 4 windows
against a truth of 10, where the shipped Viterbi gave 24. Absorbing runs below a
per-stage minimum into the longer neighbour fixes it:

| | accuracy | kappa | weakest |
|---|---|---|---|
| context alone | 79.47% | 0.6860 | 72.1% |
| + wake threshold 0.34 + min run | **79.85%** | **0.6915** | **72.4%** |

Verified rather than assumed: re-selecting the configuration on four folds and
scoring the fifth gives 0.6916 against the fixed config's 0.6915, and a
night-level bootstrap puts the kappa gain at +0.0054 with a 95% interval of
[+0.0035, +0.0074]. End to end the bout structure lands at wake 4 / light 8 /
deep 10 / REM 12 minutes against a truth of 3 / 9 / 12 / 10 — the closest
structural match in this work.

**Iterative refinement does not work.** Feeding the context model's own output
back as a second round degrades monotonically (kappa 0.6860, 0.6811, 0.6587
over three rounds) under nested night-grouped CV, so it is self-confirmation
rather than a leak artefact. A Viterbi over the context posteriors scores
higher on accuracy (80.73%) but collapses wake recall to 59.9%; no
configuration in that family holds the weakest stage.

**Raw features help the stacker, but only a curated slice.** The stacker sees
only the base model's *opinions* — four posteriors and two gate probabilities.
Appending a selected set of the original measurements at the current window
(movement, gyro, HRV, SpO2, heart rate: 57 of 125 columns) is worth **+0.0109
kappa** averaged over seeds, with the weakest stage unchanged. Appending all 125
is *worse* (0.6906 against 0.6947) and costs 4.7pp of wake recall — overfitting
on 78 nights.

Movement is the largest single contributor, which only looks like a
contradiction. The wider project found accelerometer movement to be a dead end
*for the base model*; because the base model cannot use it, it disappears in the
compression from 125 features to 4 posteriors, and the stacker is the first
thing to see it. Giving the raw channels their own context window does not help
(0.6880 against 0.6870) — the posteriors already carry the temporal context. The
per-night z-scored family is the worst addition of all, being correlated copies
of something already normalised.

End to end with all of this in place:

| | accuracy | kappa | wake | light | deep | rem |
|---|---|---|---|---|---|---|
| algo12 | 77.21% | 0.675 | 88% | 71% | 86% | 78% |
| **algo12_ctx** | **82.42%** | **0.742** | 89% | 82% | 86% | 78% |

Every stage at or above the starting point, which nothing else in this work
managed. Bout structure lands at wake 3 / light 8 / deep 10 / REM 11 minutes
against a truth of 3 / 9 / 12 / 10. The same optimism caveat applies as
everywhere else here — out of fold this configuration measures about 80.15%.

**A note on what counts as a result.** The seed spread of the evaluation on 78
nights is +-0.002 kappa, which is the same size as most single-family effects.
Several comparisons made earlier in this work were single runs and should be
read with that in mind; the raw-feature numbers above are means over seeds.

**The +-8 context window is already the right shape.** Thirty window shapes
tested: wider, narrower, asymmetric, sparse multi-scale, and dense cores with
outriggers. The best candidate looked like +0.46pp, but re-scoring both shapes
at three seeds put the kappa gain at +0.0024 against a seed spread of 0.0022 —
inside the noise, while its 4.5pp loss on the weakest stage was consistent.

Behind that sits a monotonic trade-off that is *not* noise: every shape reaching
past +-8 improves light, deep and REM, and pays for all of it in wake alone
(recall 73.1 -> 70.3 -> 68.6 -> 67.7 -> 66.7 as reach grows). Ranked by kappa
the results are ranked by reach; ranked by weakest stage they are ranked in
reverse. Raising the wake weight to buy it back trades kappa one-for-one.

So the usable information lives within about +-8 minutes and is saturated
there. Cycle-scale offsets (45-120 min) carry no signal — they only supply a
stage prior that smooths the hypnogram, which flatters the three slow stages and
erases the short arousals that make wake hard. The window must be two-sided:
past-only scores 0.6506 and future-only 0.6432 against 0.6860.

**Sharpness augmentation buys robustness for 0.5pp.** Training the stacker on
posteriors at randomly varying temperature makes it nearly invariant to the
train/serve skew: 78.94 / 78.93 / 79.05 at T = 1.0 / 0.6 / 0.4, where plain
training falls 79.43 / 77.60 / 77.40. Worth taking when the model will run on
nights the base model has never seen — i.e. for anyone other than the owner of
this dataset. Not currently shipped, since every measurement here reflects the
plain variant.

Two caveats worth stating. The stacker is fitted on out-of-fold posteriors —
the right choice, since in-fold posteriors would teach it to trust a confidence
the base model only has on nights it memorised — but in production the
posteriors come from a model trained on all 78 nights and are therefore sharper
than what it was fitted on. And the base models saw the nights this is measured
on, so all three rows above are optimistic by the same amount; the comparison
between them is fair, the absolute values are not.

This also corrects an earlier conclusion in this file. The nearest-neighbour
analysis suggested REM and light were not separable in the feature space. They
are — just not from a single window. Context resolves them.

### The epoch bug, and what it was hiding

`algo12`'s windows are `WINDOW_SEC=120` wide but step `STRIDE_SEC=60`, so they
overlap and a prediction lands every 60 seconds. The adapter binned them at 120,
which put each consecutive pair in the same slot and discarded half the
timeline. Every end-to-end number measured before this fix carried that
handicap.

| | before | after |
|---|---|---|
| algo12 | 75.47% / kappa 0.650 / wake 81% | **77.21% / 0.675 / wake 88%** |
| algo12_tuned | 75.60% / kappa 0.653 / wake 81% | **77.75% / 0.683 / wake 89%** |

Wake gains the most, which is what the bout-length measurement predicted: half
of Whoop's wake bouts last a single minute, and 25.9% of all wake time sits in
bouts shorter than four minutes. At a 120 s epoch those are unrepresentable.

This single fix is worth more than the entire decoder search, and it was damage
rather than discovery — the honest baseline was always 77.2%, not 75.5%. The
lesson is that the end-to-end path deserved a resolution check before any of
its numbers were trusted.

### Fixed during the research

- **Batched Viterbi** (`tuning/fast.py`). The per-night loop ran the same
  4-state recursion 78 times in Python. Nights are independent, so padding them
  into one array and advancing all of them per time step is 10x faster —
  390 ms to 38 ms, verified bit-identical against the reference rather than
  assumed.
- **`diag_scale` and `entry_bonus` were inert under `use_hsmm`.** The shaped
  transition matrix was built and then discarded in favour of a freshly fitted
  one. Any HSMM result using those fields was really a default run.

### Known
- Absolute motion thresholds do not transfer on this band — per-epoch motion
  stays around 0.28 g even in deep sleep. Gates must be quantiles of the night
  itself. This matches the wider project's earlier finding that accelerometer
  movement features are a dead end here.
- GenieMax's strain `tau` and its staging thresholds are not published
  upstream; they live in explicit parameter objects and still need fitting.
