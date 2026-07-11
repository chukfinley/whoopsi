# Open Whoop App — Change Log

Running log of on-device behaviour changes and **why**. Newest first.

---

## 2026-06-19 — Sleep staging: ML now covers the WHOLE night on sparse/clustered data

**Why:** On the device's real captured data a night is only ~5 records/min and
**clustered** into short bursts (30–50 s of samples, then multi-minute gaps).
`ml_features.dart` skipped any 60 s-stride window with too few samples (the
`minSamples` / `hrV.length < 3` gates), so the ML model only labelled the dense
~40 min of a ~400 min night. That tripped the `<50% coverage → heuristic
fallback` guard in `night_builder.dart`, and the night got staged by the OLD
heuristic (≈99% Light, 0 Deep). Dense, freshly-synced data covered fully and
stayed accurate — the bug only bit on sparse data.

Reproduced in Python (`algorithms/algo12_seq/sparse_repro.py`): on a clustered
~6.5 rec/min night the old gating emitted **115 / 458** stride windows = **25%
coverage** → fallback; the sparsest real night (0.6 rec/min) emitted **10 / 566**
= **1.8%**.

**Fix (only `lib/engine/ml_features.dart`):** stop dropping sparse windows. The
build loop now emits a feature row for **every** 60 s-stride window across the
in-bed span. Windows that clear the sample gate (`>= minSamples` recs and `>= 3`
HR samples) are computed **exactly as before — byte-identical to Python**, no
formula change. Windows that don't are **imputed**: a 3-sample synthetic chunk at
the window midpoint carrying the last well-sampled `hr_mean` forward (seeded from
the night-median HR before the first good window), with zero movement / gyro /
accel and no RR. That synthetic chunk is fed through the *same* `_windowFeatures`,
so the imputed row lands on the trained empty-array defaults (HRV unavailable,
movement 0) — **no train/serve skew** — while temporal / sequence / rolling /
cumulative features stay correct (they derive from the timestamp + prev/history,
not from the sample count). New helper `_syntheticChunk`.

**Validation (no device; real exported nights run through the REAL Dart code via
`algorithms/algo12_seq/dart_runner.dart`, which imports `ml_features.dart`):**
| night | rec/min | OLD coverage | NEW coverage | NEW A/L/D/R | NEW 4-stage acc |
|---|---:|---:|---:|---|---:|
| 2026-04-05 (dense) | 24.5 | ~100% | 100% | 5/63/15/17 | 87.3% |
| 2026-05-17 (dense) | 24.5 | 97.8% | 100% | 5/60/17/19 | 85.9% |
| 2026-04-17 (dense) | 24.6 | ~100% | 100% | 1/55/27/17 | 85.9% |
| 2026-02-04 (sparse/clustered) | 6.5 | **25%** → fallback | **100%** | 3/61/29/7 | **71.2%** |

Dense distributions + accuracy unchanged (no regression); the sparse night now
gets full-span ML staging with realistic Deep (29%) + REM (7%) instead of the
all-Light heuristic fallback. The `night_builder` <50%-coverage guard is kept as
a safety net but normal nights now clear it.

Scripts: `algorithms/algo12_seq/sparse_repro.py` (before/after coverage),
`algorithms/algo12_seq/dart_runner.dart` (end-to-end Dart inference + GT scoring).

---

## 2026-06-19 — Sleep staging: replace broken heuristic with the real algo12 ML model on-device

**Why:** The hand-tuned threshold stager (`sleep_staging.dart`) collapsed on real
Whoop data — it output ~99% Light, ~0% Deep, ~1% REM (verified on-device:
6h34 Light / 0 Deep / 2 m REM for a 6h36 night). A real night is ~20% Deep /
~22% REM. Diagnosed (Python harness `algorithms/algo12_seq/dart_diag.py`
replicating the Dart logic 1:1): the Deep/REM gates are conjunctive
(`zHrMean<-0.5 AND zMov<0 AND ev*(1-pos)>0.45`, etc.) and almost never fire, and
they lean on accelerometer movement — which the Python work proved is a dead end
(AUC ~0.5). Result: the heuristic scored **36.8%** 4-stage accuracy on 12 GT
nights, *below* the 50.9% all-Light baseline, with pooled Deep 4.7% / REM 1.2%.

**Fix:** Ported the real `algo12` model on-device — a LightGBM gradient-boosted
ensemble + 4-state Viterbi decode (the `decode_v3` `gate_prob` path), restricted
to the **101 features reproducible in pure Dart** (no scipy Welch PSD / sample
entropy / PPG / skin-temp). New files:
- `lib/engine/ml_features.dart` — faithful Dart port of `extract_window_features`
  + the overlapping-window loop (120 s window, 60 s stride, ½-downsample at ~1 Hz,
  per-night HR stats, resting-HR, rolling/sequence/cumulative history features)
  and the 13 per-night z-scored columns.
- `lib/engine/sleep_model.dart` — loads `assets/sleep_model.json` (the exported
  trees + decode params), evaluates base4 (softmax) + awake/rem gates, builds
  gate-driven emissions, EWMA-smooths the REM gate, runs Viterbi → hypnogram.
- `assets/sleep_model.json` (7 MB) — exported by
  `algorithms/algo12_seq/export_ondevice.py` (1600 base trees + 2×300 gate trees).

`NightBuilder.build` now stages via `SleepModel.instance` (loaded once in
`NightRepository.recompute`) and only falls back to the old heuristic if the
asset is missing/unparseable. Zepp stays disabled. The existing HR-based
sleep-bout isolation (`_sleepWindows` / `_mainBout`) is unchanged.

**Result (honest, held-out — Python mirror of the exact Dart path vs Whoop GT):**

| | OLD heuristic | NEW ML | Whoop GT |
|---|---:|---:|---:|
| 4-stage acc (12 GT nights) | 36.8% | **79.7%** | — |
| pooled Deep % | 4.7% | **18.8%** | 20.9% |
| pooled REM % | 1.2% | **19.1%** | 22.2% |
| pooled Awake % | 28.3% | 2.5% | 6.3% |
| full 78-night LONO acc | — | **77.8%** | — (baseline 50.9%) |

Deep & REM now materially present and tracking Whoop. Per-stage LONO recall:
Awake 31.5% (the known hard class — still-but-awake looks like Light), Light
88.2%, Deep 79.2%, REM 66.3%. `flutter analyze` 0 errors;
`flutter build apk --release` OK (56 MB).

**Next step (documented, not done):** Awake recall is the remaining gap; lifting
it needs more labeled awake windows / richer respiration signal, not tuning. The
ONNX route (sklearn-onnx / onnxruntime) was unnecessary — the LightGBM tree dump
+ pure-Dart tree-walk is exact and dependency-free.

## 2026-06-19 — UI audit: kill fabricated data, fix dead taps, drop dead code

**Why:** Hard requirement — the app must show ONLY real `Night` data (missing
values render "Keine Daten" / "Wird kalibriert" like Google Health, never a
made-up number), and every tappable element must reach a real destination with
no crashes on fresh/short data.

### (a) Fabricated-data instances found + fixed
- **Heute-tab hero ring showed `0%` when recovery was null** (`today_screen.dart`).
  A null recovery rendered a literal "0%" in the ring centre — a fake score.
  → Now renders `—` (caption already said "Wird kalibriert"). Ring arc was
  already empty for null; only the centre text was fabricated.
- **Energy screen invented "Aufgeladen/Verbraucht" %** (`energy_screen.dart`).
  On the first night (no previous night to diff) it synthesised
  `charged = energy*0.4` and `drained = (100-energy)*0.2` and showed them as
  real stats. → Now the charged/drained tiles use the real night-over-night
  delta and are shown **only when a previous night exists** (`chg != null`);
  otherwise omitted entirely.
- **Bio-age screen hard-coded a chronological age of 30** (`bio_age_screen.dart`).
  It displayed an absolute "biologisches Alter" anchored to `age = 30.0` and a
  caption "chronologisch 30" — a fabricated birthdate the app does not have.
  → Reframed to **"Alterstendenz"**: shows the relative deviation in years vs.
  the user's own baseline (`±X J.`, "X Jahre jünger/älter als deine Baseline"),
  computed purely from real HRV/RHR/Schlaf deltas. No fabricated absolute age.
  Bento card + note text updated to match.
- Confirmed NOT fabricated (kept): strain→kcal ("Geschätzte Energie", honestly
  labelled estimate derived from the real strain value, shown only when data
  exists); stress 0–3 scaling (derived from real 0–100 stress); all
  Schlaf/Ruhepuls/HRV/SpO₂/Hauttemperatur values trace to real `Night` fields;
  Schritte/Trainingstage hard-show "Keine Daten" (strap genuinely can't measure
  them); hypnogram + legend read real segments/`StageMinutes`; metric-detail
  sparklines plot real history with null bars rendered as gaps.

### (b) Dead / no-op taps found + wired
- **Onboarding card "Schließen" button was `onTap: () {}`** (`today_screen.dart`).
  → `_HeuteTab` made stateful; the button now actually dismisses the card.
- **"Schritte" + "Trainingstage" bento cards tapped through to unrelated
  screens** (`onOpen('rhr')` / `onOpen('strain')`). There is no steps/activity
  detail screen. → Made **inert** (no `onTap`) instead of navigating to a
  misleading destination — matches "no data → no dead tap".
- Verified every other `onOpen(key)` the UI emits resolves to a real screen:
  `recovery|strain|energy|stress|bio|sleep` handled explicitly in
  `router.dart`; `rhr|sdnn|spo2|temp` fall through to `MetricDetailScreen`
  which has real label/data mappings for each. The T/W/M/3M/J period tabs and
  the calendar circle pass `null` callbacks → rendered visibly disabled (GH
  parity), so they are inert, not dead taps. ‹ › day-nav, back, bottom-nav
  (Heute/Gesundheit), and the status-strip battery→DeviceScreen all wired.

### (c) Dead-code removal (scope: lib/ui, lib/widgets)
Removed the entire unreachable old "bevel" design subtree (not imported by
`main.dart`/`router.dart`, replaced by `TodayScreen`/`GHSleepScreen` + `gh/`
widgets), which also carried hard-coded UI ("ME" avatar, "All metrics within
normal range", an always-shown RR field):
- screens: `home_screen.dart`, `sleep_screen.dart`
- widgets: `ui/widgets/{bevel_cards,hero_header,bottom_nav,score_ring,hypnogram,
  bar_chart,glossy_ring}.dart` (emptied + removed `lib/ui/widgets/`)
- widgets: `widgets/{activity_rings,calendar_heatmap,gradient_scaffold,hr_chart,
  metric_card,score_gauge,sleep_bar,trend_bar_chart,glass_card}.dart`
  (`lib/widgets/` now holds only the live `gh/` set).
- Removed unused `_SyncButton` from `router.dart`.

### (d) Robustness
Verified every live screen guards null `Night` fields (all `!` assertions sit
behind a `== null ?` check), empty `segments` → sleep empty state, short/empty
history → charts/baselines fall back to "Keine Daten"/omitted sections.

### Result
`flutter analyze`: **0 errors** (19 → 14 issues; every remaining issue is in
out-of-scope `lib/{data,engine,models,services}` — all `lib/ui`, `lib/widgets`,
`router.dart` issues cleared). `flutter build apk --release`: **success**
(`app-release.apk`, 53.7 MB, package `open_whoop`).

---

## 2026-06-19 — UI: dark Google Health detail screens + completed Gesundheit grid

**What:** Finished the dark Google-Health redesign by porting every detail
screen off the old light "bevel" theme onto the `GHt` dark tokens + `gh/`
widgets, and filled out the Gesundheit bento grid so all real Night data is
visible (with honest "Keine Daten" empty states for what we can't measure).

- **New shared dark detail widgets** in `lib/widgets/gh/gh_common.dart`:
  - `GHHeroValue` — big light-weight value + caption + round accent icon badge
    (the "Keine Daten" / duration / "Wird kalibriert" hero treatment).
  - `GHSection` — section heading + body paragraph (+ optional child).
  - `GHStatTile` / `GHStatRow` — dark 2/3-up stat tiles.
  - `GHMiniBars` (+ `GHBar`) — minimal dark history bar chart; null bars render
    as gaps (no data).
  - `GHNote` — info pill for honest data-gap explanations.
  - `ghDayLabel(night, isLatest)` — "Heute" / "DD.MM.YYYY" day-nav label.
- **New value→accent helpers** on `GHt`: `recoveryColor`, `strainColor`,
  `stressColor` (dark palette).
- **Re-themed detail screens** (all now use `GHDetailScaffold`: dark app bar,
  T/W/M/3M/J tabs, Heute + ‹ › day-nav, dark tiles; German copy; real Night data
  with "Keine Daten" empty states):
  - `recovery_screen.dart` (Tagesform-Index — "Wird kalibriert" when null),
  - `strain_screen.dart` (Belastung 0–21 + HR-zone-gap note),
  - `energy_screen.dart` (Energiebank + charged/drained + 14-night trend),
  - `bio_age_screen.dart` (Biologisches Alter + biomarker contributions),
  - `metric_detail_screen.dart` (any vital: HRV/RHR/HF/SpO₂/Temp/LF-HF history),
  - `stress_screen.dart` (dark semicircular gauge + trend).
- **Gesundheit grid completed** (`today_screen.dart` `_GesundheitTab`): added
  **Stress**, **SpO₂**, **Hauttemperatur**, **Biologisches Alter**, plus the
  Google-Health-parity **Schritte** and **Trainingstage** cards. Steps/training
  show "Keine Daten" — the Whoop accel is too low-rate to count steps and the
  sleep strap doesn't track activities, so no numbers are fabricated.
- **Router** (`core/router.dart`): wired `stress` → `StressScreen` (was falling
  through to MetricDetail); generalized `_stepSleep` → `_step(screen, delta)` so
  ‹ › day-nav now works in-place on **every** dark detail screen; all detail
  screens now receive `isLatest` + day-nav callbacks.
- **Consistency:** every screen + the bottom nav stays on `GHt.bg` — no light
  flashes when opening a detail screen.

**Verify:** `flutter analyze` → 0 errors (19 pre-existing warnings/infos, none in
the touched files). `flutter build apk --release` → success (53.7 MB).

---

## 2026-06-19 — UI: faithful Google Health (dark) structural redesign

**What:** Rebuilt the main UI to structurally clone the real Google Health
Android app (dark theme), replacing the earlier generic light-Material card
list that got the layout wrong.

- **New design system** `lib/theme/gh_theme.dart` (`GHt`): near-black surfaces,
  rounded dark tiles, sparse accents, light-weight numerals. App now uses
  `GHt.theme()` (dark) in `main.dart`.
- **New reusable widgets** `lib/widgets/gh/`:
  - `bento_card.dart` — the GH metric-card anatomy: title → big value →
    thin colored accent underline → weekday-dots row (S S M D M D F) → pill
    label ("Keine Daten" etc.). Used by the Gesundheit grid.
  - `weekday_dots.dart` — the S S M D M D F row with one weekday in a pill, plus
    the connected-dot ("Keine Daten") variant.
  - `gh_score_ring.dart` — the big circular score ring (Tagesform / calibrating).
  - `gh_hypnogram.dart` — dark 4-lane stage timeline (Wach/REM/Leicht/Tief) with
    bedtime→wake clock labels (`fmtClock`) + per-stage minutes/percent legend.
  - `gh_common.dart` — period tabs (T/W/M/3M/J), "Heute" + ‹ › day-nav circles,
    and the shared dark detail scaffold.
- **`today_screen.dart` rebuilt** as a 2-tab shell with bottom nav (Heute +
  Gesundheit), keeping the same constructor so router wiring is unchanged:
  - *Heute*: centered "Google Health" top bar, big circular Tagesform ring +
    right column of mini metric cards (Ruhepuls / HRV / Schlafdauer),
    "+ Eintragen"/"Starten" pills + edit square, onboarding 0/3 checklist card.
  - *Gesundheit*: 2-column bento grid (Schlafdauer, Tagesform-Index, Ruhepuls,
    HRV, Belastung, Energie) using `BentoCard`, real `Night` data with
    "Keine Daten"/"Wird kalibriert" empty states.
- **`gh_sleep_screen.dart` rebuilt** (dark) to match the Schlaf screen: app bar
  (back, +, ⋮), T/W/M/3M/J tabs, "Heute" + ‹ › day-nav (wired to
  onPrev/onNextDay via the router's new `_stepSleep`), big duration value +
  moon icon, hypnogram + legend when segments exist, else "Keine Daten".
- **Router/status strip/empty state** recolored to the dark tokens. Old light
  redesign deleted: `lib/theme/google_health_theme.dart`,
  `lib/widgets/google_health/`.

**Why:** The previous "Google Health" redesign matched neither the structure nor
the dark look of the real app; the user rejected it. This is a faithful
structural clone of the reference screenshots. Data/engine layer untouched.

**Verify:** `flutter analyze` → 0 errors (only pre-existing warnings).
`flutter build apk --release` → OK (54.0 MB).

---

## 2026-06-19 — Zepp/Amazfit native sleep algorithm as staging backend (dart:ffi)

**What:** Wired the reverse-engineered Zepp/Amazfit on-device sleep-staging
algorithm into the app as a selectable backend. Ships the original Huami
`libdataProcess.so` (arm64, loads natively on Android) + an NDK-built wrapper
`libzeppsleep.so` exposing `zepp_run_sleep()`, called via `dart:ffi`. New:
`lib/services/zepp_sleep_ffi.dart`, `lib/engine/zepp_staging.dart`; hook in
`night_builder.dart` (`useZeppBackend`, default on, auto-fallback to the Dart
stager when the lib isn't loadable — i.e. always on non-Android, so desktop/CI
keep working, NO emulation). Stages flow into the existing Google-Health sleep UI.

**Why / caveat:** the user wanted the extracted Zepp algo running on-device behind
the new Material 3 UI. **It only yields coarse output on Whoop data** (mostly
Light; Deep/REM need the band's firmware probabilities Whoop doesn't expose) — so
the built-in Dart algo12 stager remains the accurate path. Full detail:
`ZEPP_ALGO_INTEGRATION.md`. Native libs in `android/app/src/main/jniLibs/arm64-v8a/`.

## 2026-06-19 — Google Health (Fitbit) Material 3 re-skin: Today + Sleep

**What:** New visual design language faithfully replicating the **Google Health /
Fitbit (com.fitbit.FitbitMobile) Material 3 (Material You / Expressive)** look the
user loves — especially the **sleep duration** hero.

**Grounded in the real app:** design tokens extracted from the decompiled base APK
(`apktool d -s` on the RE server) — `res/values/{colors,dimens,fonts}.xml`. Pulled
the actual GM3 color roles (primary `#0B57D0` Google Blue, surface container
`#F0F4F9`, etc.), the GM3 shape scale (large 16 / large_increased 20 /
extra_large 28 dp), Google Sans typeface roles (brand + plain), and a hero vector
(`ic_heart_rate.xml` coral `#FA4D61`). Full token table + screen specs in
`design_ref/GOOGLE_HEALTH_DESIGN.md`; hero icons in `design_ref/icons/`.

**Built (additive — old Bevel theme untouched):**
- `lib/theme/google_health_theme.dart` — M3 light+dark theme (`ColorScheme.fromSeed`
  tuned to Google Blue then pinned to exact GM3 roles), type scale, 28 dp tonal
  cards, sleep-stage palette (Deep `#4A4AB8` · Light `#5B8DEF` · REM `#2BC4D4` ·
  Awake `#F2935C`).
- `lib/ui/screens/today_screen.dart` — Today health dashboard: scrollable rounded
  metric cards (Sleep · Resting HR · HRV · Readiness · Strain) with color-coded
  leading icons, big numbers, and trend sparklines. Wired to the `Night` model.
- `lib/ui/screens/gh_sleep_screen.dart` — the **Sleep detail hero**: big duration
  figure ("7h 32m"), sleep-score ring, horizontal **stacked stage timeline bar**
  (Deep/Light/REM/Awake, real proportions), bedtime→wake labels, and a stage
  legend with per-stage minutes + percentages. Reads `Night.segments` / `mins`.
- Reusable widgets `lib/widgets/google_health/`: `metric_card.dart` (+ sparkline),
  `sleep_stage_bar.dart`, `stage_legend.dart`, `section_header.dart`,
  `score_ring.dart`.

**Wiring:** `main.dart` now uses `GH.lightTheme()`; `core/router.dart` renders
`TodayScreen` as home and routes `'sleep'` → `GHSleepScreen` (old `HomeScreen` /
`SleepScreen` left in tree, now unrouted). `kScaffoldBackground` → GM3 `#F0F4F9`.

**Also fixed** 3 pre-existing compile errors in the unrelated, mid-refactor
`stress_screen.dart` (`stressColor` now takes the band string; `PlainHeader`
gets its required `subtitle`) so `flutter analyze` reports **0 errors**.

Files: `lib/theme/google_health_theme.dart`, `lib/ui/screens/{today,gh_sleep}_screen.dart`,
`lib/widgets/google_health/*`, `lib/main.dart`, `lib/core/router.dart`,
`lib/ui/screens/stress_screen.dart`, `design_ref/*`.

## 2026-06-18 — Stop fabricating sleep on the current/awake day (circadian gate)

**Bug:** the app showed a sleep score for "today" before the user had slept —
a calm, sedentary afternoon (sitting / desk work) was being detected as a night.

**Root cause:** `NightBuilder._sleepWindows` selected the sleep period as the
*longest* block whose HR sits below the day's ~45th percentile. That threshold is
purely relative, so there is *always* a "lower 45 %": on a day with no sleep at
all it still picks the calmest hours and calls them sleep. Validated on real
import data (Feb–Jun 2026): HR and motion **magnitude do not separate** a calm
afternoon from real sleep (median HR 54 vs 55, median motion 0.43 vs 0.42). The
only reliable separator is **circadian timing**.

**Fix:** enumerate *all* ≥2 h low-HR blocks and pick the one maximising
`durationHours × circadianWeight(localMidpoint)`, where the weight is a cosine
peaking ~03:30 local and bottoming out mid-afternoon. An accept gate
(`score ≥ 2.2`, or `≥6 h` long for day-sleepers) means a day with no real night
fabricates nothing.

**Backtest (real import, 94→ detections):**
- Before: 82 nocturnal nights + **12 daytime fabrications**.
- After: **84 nocturnal nights, 0 daytime fabrications** (also recovered 2 real
  nights the afternoon blocks had been out-competing).

Files: `lib/engine/night_builder.dart` (`_sleepWindows`, new `_circadianWeight`).
