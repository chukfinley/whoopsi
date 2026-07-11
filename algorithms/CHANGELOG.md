# Algorithms — Change Log

Running log of what we changed and **why it made the model better**. Newest first.
Numbers are honest cross-validation (GroupKFold-by-night, 78 nights / 38,450 windows)
unless marked OOF (full out-of-fold, mildly optimistic) or in-sample (dashboard only).
Verify current state in `CLAUDE.md` (canonical) before quoting.

---

## 2026-06-25 — Deep-locked RMSSD: HRV r 0.54→0.70 vs Whoop, recovery 0.10→0.48, the 0.69 hack is GONE

**Why:** The previous entry diagnosed the bottleneck — our whole-night wrist
RMSSD ran ~1.4× HOT (median ~132 ms vs Whoop 91 ms), saturating the HRV curve and
inverting the recovery signal (sensor r=0.10). We patched it with a fixed ×0.69
scalar (→r=0.35). This entry **fixes the root cause physiologically** instead of
scaling it away: lock RMSSD to slow-wave sleep + strict artifact rejection.

**Method search (`algo_zepp_recovery/rmssd_m3_combined.py`):** grid of
window {whole-night, deep-only, last-deep, deep+light} × artifact {Zepp
[0.75,1.5]×mean+3SD, Malik 20%, Kubios median, abs ΔRR cap, Zepp+Malik},
segment-aware RMSSD (Δ only between temporally adjacent kept beats), scored vs
**Whoop's reported HRV(ms)** — the physiological GT, NOT the recovery score.
**Winner: `deep_only | zepp`.** The SWS window is the dominant lever (it both
fixes the hot scale AND lifts correlation); stacking stricter artifact filters on
top *over-corrects* (deep sleep has few real artifacts).

**Production vs ceiling (`algo_zepp_recovery/rmssd_production.py`):** the grid used
the Whoop GT hypnogram (ceiling). Production has no GT, so deep windows come from
**our own stager** (algo12 "hybrid" OOF, deep recall 86.8%). They are essentially
tied — our stager is good enough that deep-locking barely degrades:

| RMSSD vs Whoop HRV | n | Pearson | MAE (ms) | median (ratio÷91) |
|---|--:|--:|--:|--:|
| whole-night baseline (zepp) | 81 | 0.54 | 35.5 | 122 (1.34, HOT) |
| **PRODUCTION (our-stager deep)** | **76** | **0.702** | **11.0** | **84.6 (0.93)** |
| ceiling (Whoop-GT deep) | 75 | 0.724 | 10.9 | 84.0 (0.92) |

Median lands at **84.6 ms with NO scalar** → the ×0.69 calibration is obsolete and
has been **removed**.

**End-to-end recovery (Zepp HRV+RHR fusion vs Whoop recovery, production RMSSD):**

| | Pearson | MAE |
|---|--:|--:|
| whole-night baseline | 0.01 | 20.6 |
| **PRODUCTION deep-locked** | **0.48** | **17.2** |
| formula ceiling (Whoop's own HRV+RHR) | 0.71 | 16.0 |

Recovery corr **0.01 → 0.48** (≈68% of the way to the formula ceiling). Remaining
gap to 0.71 = residual RR/RHR-extraction noise + sleep-stage misclassification;
gap from 0.71 to 1.0 = formula/feature loss (Whoop also uses skin-temp, resp-rate,
SpO2 we don't port).

**Files changed:**
- `common/preprocessing.py` — new `rmssd_zepp(rr, ts=None)` helper +
  `compute_hrv_rmssd(df, method='deep_locked', deep_mask=...)` option (default
  `'sws'` unchanged → all existing callers untouched; smoke-tested).
- `algo_zepp_recovery/run.py` — `build_nights` now deep-locks RMSSD via
  `load_stager_deep_secs()` (algo12 hybrid windows; falls back to the
  lowest-HR-quartile proxy when stager artifacts are absent); **`RMSSD_CAL=0.69`
  and the `zepp_cal_hrv_rhr` variant removed.** Re-run median = 93.5 ms (its own
  stricter sleep detector → 45 nights, slightly higher than the 84.6 ms of the
  authoritative `rmssd_production.py` over 76 nights).
- New: `algo_zepp_recovery/rmssd_m3_combined.py` (grid), `rmssd_production.py`
  (production validation), `rmssd_m3_results.json`, `rmssd_m3_summary.md`,
  `rmssd_production_results.json`.

**Caveats:** 76 nights, single subject, RR coverage 2026-01-28…05-27 only. Recovery
Pearson is noisy at this n (production 0.48 vs GT-deep 0.36 is within noise — both
≫ the 0.01 baseline). Headline = production (our-stager) numbers; GT-deep = ceiling.

---

## 2026-06-25 — algo_zepp_recovery: faithful port of Zepp readiness + honest validation (formula r=0.70, sensor r=0.10→0.35)

**Why:** The Zepp/Huami `libreadiness.so` recovery algorithm was just fully
reverse-engineered (`/tmp/fitiv/readiness_decomp/*.c`). Port it faithfully and
test whether it reproduces Whoop's recovery score, both from clean inputs and
from our own raw beat-to-beat RR.

**What we built (`algorithms/algo_zepp_recovery/`):**
- `zepp_recovery.py` — faithful port of the directly-computable core:
  - `compute_rmssd()` ← `R3_hrv_compute_2a9a38.c` (physiological window
    [0.75·meanRR, 1.5·meanRR] + 3-SD ectopic rejection, then √mean(ΔRR²)).
  - `hrv_subscore()` ← `heart_health_module_process.c` (30-day rolling z-score
    baseline `k·z·W+B`, W=10/B=80, d=−20 if z≥0 else 10; age-split population
    curve, threshold 101 ms young / 61 ms old; yesterday-blend with at/bt warm-up).
  - `rhr_subscore()` ← `rest_hr_module_process.c` (same shape, W=−12.5/B=85;
    population piecewise 4.1·hr−64 / 121−0.525·hr / 231−1.9·hr).
  - `sleep_subscore()` ← `R2_calculate_sleep_score.c` + 4 sub funcs (optional).
  - `fuse()` ← `final_fusion_module_process.c` — weakest-link weighted average
    `Σ s_i·exp(−(s_i/100)²) / (Σ w + 1e-8)`, 0xFF/invalid subs excluded.
- `run.py` — builds a per-night table (RMSSD/RHR/sleep) over all dense nights
  from `whoop_unified.db` (RR cols rr1/2/3Ms, sleep-window detection), scores
  chronologically with the rolling baseline, aligns to the morning-of GT date,
  and validates vs Whoop recovery. Artifacts: `features.csv`, `results.json`,
  `dashboard.html` + `scatter.png`.

**Subscores included:** {HRV, RHR} core (the directly-computable pair); a fuller
variant adds the sleep subscore from sensor-detected duration/onset. SkinTemp,
AHI, AFib and body-battery are excluded (native 0xFF) — they need binary LUTs /
per-minute passes not ported.

**Results — 44 nights with a usable sleep window, 39 matched to Whoop recovery
(2026-01-28 … 06-03). Assumed age 28/male (no birthdate in exports; max-HR 189
⇒ ~age 27 ⇒ young branch; gender unused by HRV/RHR):**

| Variant (vs Whoop recovery) | Pearson | Spearman | MAE |
|---|---:|---:|---:|
| HRV-only (sensor RR)        | −0.14 | −0.23 | 19.7 |
| RHR-only (sensor RR)        |  0.01 |  0.26 | 29.6 |
| HRV+RHR (sensor RR)         |  0.10 | −0.01 | 19.3 |
| HRV+RHR+Sleep (sensor RR)   |  0.16 |  0.16 | 21.0 |
| HRV+RHR (RMSSD calibrated)  |  0.35 |  0.31 | 19.6 |
| **HRV+RHR (Whoop inputs)**  | **0.70** | **0.63** | **16.9** |
| HRV-only (Whoop inputs)     |  0.64 |  0.61 | 16.9 |
| RHR-only (Whoop inputs)     |  0.72 |  0.60 | 16.9 |

**Key finding (honest):** The ported Zepp *formula* is faithful — fed Whoop's own
HRV/RHR it reproduces Whoop recovery at **r=0.70, MAE 16.9** (a single open
weakest-link formula ≈ Whoop's proprietary recovery). The sensor-RR pipeline
collapses to r=0.10 for one diagnosable reason: our wrist RR-derived RMSSD runs
~1.4× hot (median 132 ms vs Whoop 91 ms; corr 0.65, MAE 45 ms), pushing most
nights past the curve's 101 ms peak into its *declining* region, which inverts the
HRV signal. A fixed sensor-unit RMSSD calibration (×0.69, from HRV medians — NOT
fit to recovery) recovers r=0.35, confirming saturation as the bottleneck. Our
RHR extraction is already good (r=0.74, MAE 3.4 bpm vs Whoop RHR).

**Caveats:** only 39 GT-matched nights (RR-dense range Jan–Jun 2026); no
ground-truth birthdate (age assumed); WASO in the sleep sub is a coarse proxy;
baseline has a ~7–30 night warm-up; absolute MAE ~17 is partly because Whoop
recovery blends more than HRV/RHR. **Next:** improve RMSSD extraction (SWS-locked
window, stricter artifact rejection) to close the sensor→formula gap.

---

## 2026-06-19 — algo_zepp_fw: faithful firmware port + HONEST negative result (18.7% / best 36.1%)

**Why:** Synthesis step — reimplement the reverse-engineered Zepp/Amazfit on-device
sleep-staging firmware (`fw_decomp/ALGO_DECOMP.md` + `decomp_*.c`) in Python and
score it LONO against Whoop ground truth, apples-to-apples with algo12 (76.9%).

**What we built (`algorithms/algo_zepp_fw/`):**
- `firmware_algo.py` — faithful port: `stress_from_hrv()` (exact formula
  `clamp(((100−HRV)/40)*25−6.25,1,99)`, constants verified in flash), validity gate
  (>20 beats / ≤2 dropouts, carry-forward like the firmware accumulator),
  `derive_motion_features()` (consecutive-still counters + cumulative motion variance,
  FUN_080f6750), `AS_state_machine()` (sequential 30/25/50-min enter/exit gate,
  FUN_08112c00), `science_sleep_classify()` (the FIXED int16[26] model, argmax;
  weights NEVER refit). Top-level `stage_fn_for(...)`.
- `run_eval.py` — runs `run_lono` over all 80 nights; prints the faithful baseline
  FIRST, then the structuring-resolution search, then the verdict vs algo12.
- `RESULTS.md` — full writeup.

**Results (80 nights, 39,019 epochs @ 60 s):**
- **Faithful baseline (structuring C, RMSSD, AS gate on): 18.66% overall, kappa −0.016.**
  Reported before any search. Below the 50.9% Light-majority floor.
- Structuring gap (init function is an unreachable data label → feature→coefficient
  ordering unproven): tried **4 principled structurings** × {rmssd,sdnn} × {gate
  on/off} = 16 logged runs (NOT a brute-force permutation grid). **Winner:
  D_4x6_deltas / SDNN / gate off = 36.14%, kappa 0.142** — still below majority.
- **VERDICT: the faithful firmware port does NOT match/beat algo12 (−40.8 pp vs 76.9,
  −14.8 pp vs Light-majority).** Not an implementation bug.

**Why it fails (confirmed, not speculation):**
1. *AS-gating unit mismatch (dominant).* Firmware needs ≥25–30 min of zero
   gross-motion to enter sleep; its act_h flag uses native accel abs-deviation
   counts (thresh 560). Our act_h is a gyro-fraction proxy firing in 8.8% of epochs
   → AS gate marks **45.4% awake** vs true **6.6%**. Gate-off beats gate-on by
   7–11 pp everywhere — proof the gate is mis-calibrated to our units.
2. *HRV estimator mismatch.* Firmware `hrv` is a bounded 0–100 index (undecompiled
   leaf float pipeline), not raw RMSSD ms; we approximate via per-night log-RMSSD.
   Stress formula itself is exact (mean 26.8). RMSSD↔SDNN ≤0.5 pp.
3. *Fixed int16 model near-random (kappa≈0)* under all 4 inferred structurings;
   true ordering needs the unrecoverable `alg_science_sleep_init` body.
4. *Feature provenance:* gyro magnitude ≠ firmware accel abs-deviation — perfect
   logic, wrong units. Consistent with prior "accel-actigraphy is a dead end" finding.

**Bottom line:** algo12 (76.9%) remains champion. The Zepp firmware algorithm is
tightly coupled to the band's own sensor units + an unrecoverable feature ordering;
it does not transfer to Whoop data.

---

## 2026-06-19 — algo_zepp_fw: data pipeline + LONO harness for the Zepp FIRMWARE stager

**Why:** We are RE-ing the Zepp band **firmware** sleep stager (the phone
`libdataProcess.so` is a proven dead passthrough). The firmware's debug logs
(`hrv_stress,hrv=%f,...` / `...act_l=%d,act_h=%d`) show its inputs are HRV (from
PPG beat-to-beat RR), HR, and low/high motion activity. We have real RR intervals
in the unified DB (2026-01-28 → present), so we can build exactly those features
and score the recovered algorithm apples-to-apples with algo12.

**What we built (`algorithms/algo_zepp_fw/`):**
- `build_features.py` — per-epoch feature extractor (parameterizable epoch, default
  60 s, also 30 s). Per epoch: HR (mean/std/min/max); HRV from RR (RMSSD, SDNN,
  mean RR, pNN50, beat count); motion (gyro mean/p90/max/std as PRIMARY +
  firmware-style `act_l`/`act_h` low/high activity fractions; accel movement as
  secondary). Ground-truth alignment is **identical to algo12** (per-second
  deep-dive labels, majority-voted per epoch). One parquet/CSV per night.
- `eval_fw.py` — LONO harness taking a `stage_fn(train_nights, test_night) -> ints`.
  Reports overall 4-stage accuracy, per-stage recall/precision, Cohen's kappa, and
  confusion matrix using the **same metric definitions as algo12** so the firmware
  number is directly comparable to the 76.9% champion.
- `README.md` — feature schema (columns+units), epoch handling, usable-night/data
  gaps, and how to plug in the recovered firmware algorithm.

**Data coverage (honest):** 499 candidate sensor dates → **80 usable nights /
39,019 epochs** at 60 s (81 nights / 75,041 epochs at 30 s). 419 dates skipped for
lack of Whoop deep-dive GT; 0 skipped for lack of RR. RR exists only from
2026-01-28; HRV quality still varies with per-epoch `rr_count`.

**Placeholder baseline (harness sanity check, NOT the firmware algo):** a naive
stateless HR+RMSSD+motion threshold rule → **34.6% / kappa ≈ 0.00** at 60 s. Exists
only to prove the harness runs end-to-end; replace with the recovered firmware logic.

---

## 2026-06-19 — on-device algo12 port: Dart-reproducible LightGBM (77.8% LONO) → Flutter app

**Why:** The Flutter app's hand-tuned Dart heuristic (`app/lib/engine/sleep_staging.dart`)
collapsed to ~99% Light / ~0% Deep+REM on real Whoop nights. We need the real
algo12 accuracy running on-device, but the production `algo12_v3` model depends on
scipy (Welch PSD, sample-entropy) + PPG/temp features that can't run in pure Dart.

**What we did:** trained a **compact, Dart-portable** variant of algo12 on the
cached `dataset_aug.npz` (78 nights, 38,450 windows), using only the **101
features reproducible in Dart** + 13 per-night z-scored cols (dropped: lf_hf &
spectral bands, hr/rr entropy, rr_sampen, PPG, skin-temp, spo2, stress,
autonomic_balance). Same gate architecture (base4 + awake-gate + rem-gate,
LightGBM) and the same `decode_v3` `gate_prob` decode (gate-driven emissions,
aw_boost 3.5 / rem_boost 1.3, per-night symmetric EWMA on the REM gate, 4-state
Viterbi).

**Result — GroupKFold-by-night LONO (8-fold, honest held-out):**

| Stage | recall | GT support |
|------:|-------:|-----------:|
| Awake | 31.5% | 7% |
| Light | 88.2% | 51% |
| Deep  | **79.2%** | 21% |
| REM   | **66.3%** | 21% |

Overall **77.8%** (all-Light baseline 50.9%). Dropping the scipy/PPG/temp
features cost essentially nothing vs the full-feature `algo12_v3` (76.9% OOF) —
the autonomic/gyro/HR-variability + per-night-z signal the README identifies as
the real separators is fully portable. Awake recall is the one casualty of the
small model (the known still-but-awake problem); everything else holds.

**Before/after on 12 GT nights (old Dart heuristic vs this model, honest OOF):**
mean acc 36.8% → **79.7%**; pooled Deep 4.7% → **18.8%** (GT 20.9%); pooled REM
1.2% → **19.1%** (GT 22.2%).

**Export + on-device validation:**
- `algo12_seq/train_ondevice.py` — feature whitelist + LONO CV (`run_cv()`).
- `algo12_seq/export_ondevice.py` — trains final models on all 78 nights, dumps
  the LightGBM trees (1600 base + 2×300 gate) + decode params + transition/init
  log-priors to `app/assets/sleep_model.json` (7 MB).
- `algo12_seq/validate_dart.py` — re-implements the **exact Dart inference**
  (JSON tree-walk + gate_prob emissions + EWMA + Viterbi) in Python; confirms the
  export is faithful and the per-night distribution matches Whoop GT
  (model A6/L52/D21/R21 vs GT A6/L51/D21/R22).
- `algo12_seq/dart_diag.py` — replicates the OLD Dart heuristic to prove the bug
  (36.8% acc, Deep 4.7% / REM 1.2%) and `before_after.py` for the table above.

The Dart side (`app/lib/engine/{ml_features,sleep_model}.dart`) mirrors
`train_ondevice.py` 1:1, so there is no train/serve feature skew.

---

## 2026-06-19 — algo_zepp: RIGOROUS validation vs Whoop GT → Zepp native lib CANNOT stage Whoop data (drop it)

**TL;DR:** Ran the REAL recompiled Zepp lib (`libzeppsleep.so`/`libdataProcess.so` 02.13.14,
via `ssh root@claudecode` + qemu) on **15 Whoop nights with ground truth**. Result:
**0 of 15 nights produced any sleep stages.** Diagnosis (proven two ways) + the one
encoding fix that does help are below. New: `algo_zepp/prep_zepp_v2.py`,
`zepp_server_harness.py`, `validate_zepp.py`; regenerated `zepp_dashboard.html` with the
REAL Zepp-vs-Whoop comparison.

**Why "accurate some days, nonsense other days":** the app's `zepp_staging.dart` calls the
native lib first and `if (segments.isEmpty) → Dart fallback stager`. Since the lib returns
[] on Whoop data, the user almost always sees the **Dart fallback** (the "accurate" days).
On the rare days the lib emits passthrough noise it suppresses the fallback → "nonsense".
The Zepp backend itself was never staging anything.

**Root cause (disassembly-verified, 2 independent agents):** the native lib does NOT compute
stages from HR/activity/HRV. `zepp_run_sleep` RLE-passes the band FIRMWARE's per-minute
stage codes in **algo byte0**; the deep/REM probability bytes (5/6) are **IGNORED** by this
code path (proven: blank-byte0 + valid HR + deepProb=0xd0 ≥ the 0xc0 onset threshold → still
0 segs; pre-staged byte0 → output == input exactly, 0/420 min differ). `findStartSleepAndWakeUp`/
`coreAlgoForGetSleepTime` return 0 sleep sections regardless of HR, so `startSleep(1440) >
stopSleep(1439)` collapses. Adding the omitted JNI setup calls (`setSleepPlan` wide window,
`setDay/24HoursSleepDetectionStatus`) was tested on the server — **no effect**. Whoop gives
raw sensors but no firmware stages → the lib has nothing to pass through.

**Levers from the brief, measured:**
- (a) **Synthesize deepProb/remProb (byte5/6) from our RR-interval HRV** — built it
  (`prep_zepp_v2._synth_probs`, real per-min RMSSD/SDNN from rr1/rr2). **Does NOT work:** the
  lib ignores those bytes. 0/15 nights, unchanged.
- (b) **Activity encoding** — REAL FINDING that DOES matter: Whoop accel `|‖a‖-1g|` does NOT
  separate sleep from wake (sleep mean ~0.36 vs day ~0.45 — the project's accel-actigraphy
  dead end again); **GYRO does (~8x quieter in sleep)**. Switched activity to gyro p90 with
  SCALE=800 → quiet sleep lands median ~12 / p90 ~22 (≈85% under the lib's <21 sleep gate),
  vs the old accel encoding that put sleep at median 93 (looked MORE active than day). Correct
  on-device encoding even though it can't rescue the broken lib path.
- (c) **Upper bound:** hand-feed OUR coarse HRV/HR pre-staging into byte0 → lib finally emits
  a hypnogram, but only **32.8% 4-stage** (below the 50% baseline) because the lib's session
  detection pads the wake window with phantom REM/Awake (per-night wake errors up to +543 min
  — this IS the "nonsense window" failure mode, quantified).

**vs our own algo12: 32.8% (Zepp upper bound) « 77% (algo12, same 4-stage task).**

**Recommendation (in code):** the Zepp native backend cannot stage Whoop data — set
`NightBuilder.useZeppBackend=false` and use algo12. Updated `app/lib/engine/zepp_staging.dart`:
activity now from **gyro** (not accel), `kActScale=800`, and a validated doc comment stating
the limitation. No git commit (pre-publication).

## 2026-06-19 — algo_zepp: re-extraction playbook (survives Zepp app updates)

**What was added & why:** `algo_zepp/REVERSE_ENGINEERING.md` — a full reproducible
playbook to re-extract Zepp's native sleep algo when they ship an app/algorithm update,
so we can redo it in minutes instead of rediscovering everything. Covers: APK download
(Cloudflare → Playwright browser, apkmirror + apkcombo recipes), unpacking, locating the
algo `.so`, the Ghidra headless gotchas we burned hours on (image base 0x100000, exported
symbols are PLT thunks → decompile by real address, isolated scriptPath or it javac's 37k
jadx files, Ghidra 12 needs Java scripts not Jython), key symbol names (stable across
updates; addresses shift → re-find via `nm -D`), global extraction + recompile recipe, and
the I/O spec. Committed: `re_tools/{DecompAddr,DecompileFuncs}.java` (the Ghidra scripts),
`ZEPP_INPUT_SPEC.md`. On update: re-`nm` for new addresses → re-decompile → `diff` vs
committed C → re-port only what changed. See also memory `project_zepp_native_sleep_algo`.

## 2026-06-19 — algo_zepp: Zepp/Amazfit sleep-stager pipeline + dashboard (MOCK-ready)

**What was added & why:** Scaffolding to run the reverse-engineered Zepp/Amazfit
native sleep-staging algorithm (`libzeppsleep.so`, being recompiled by another
agent) on our real Whoop raw data and compare it against Whoop's ground-truth
hypnogram — so the moment the `.so` lands we just point one constant at it and run.

New package `algo_zepp/`:
- `zepp_ctypes.py` — ctypes binding for `libzeppsleep.so` via the planned flat ABI
  `zepp_run_sleep(hr1440, activity1440, gender,height,weight,age, out, max_out)`.
  **One-line swap to go live:** set `SO_PATH` (or env `ZEPP_SO_PATH`) to the real
  library. If absent/incompatible it falls back to a documented, deterministic
  **MOCK** stager (HR-floor + activity + ~90-min ultradian bias → plausible
  hypnogram), and every segment is flagged `mock=True` so the dashboard labels it.
  Zepp mode-code → stage map per spec (5=deep,4=light,8=rem,7/9=awake,3=nonwear,128=skip).
- `prep_whoop_to_zepp.py` — Whoop unified-DB → Zepp minute buffers, **reusing
  existing loaders** (`data.db_loader.load_from_db`,
  `algo5_ml.features._parse_deep_dive_sleep_bounds`). Builds 1440-min/day HR
  (uint8, 254=missing, median per minute) + prev/target/next-day windowing for the
  midnight crossing. **Activity encoding:** per-minute `movement` p90 × `ACT_SCALE`
  clipped to 0..255. ACT_SCALE=150 calibrated to this DB's movement distribution
  (median ~0.29, p90 ~1.0; the column is NOT clean gravity-removed g) — recheck
  this one constant against the native algo's expected scale when the .so lands.
- `run_zepp_dashboard.py` — runner: prep → run → align Zepp stages to Whoop GT
  minutes → per-night agreement% + stage-minute totals + 4×4 confusion → overall
  epoch accuracy → `algorithms/zepp_dashboard.html` (self-contained dark theme,
  matches gen_dashboard.py; banner + per-segment badge mark MOCK vs REAL).

**Nights (10, best sensor coverage with Whoop GT, dedup'd by sleep window):**
2026-02-04, 03-13, 01-30, 02-08, 01-31, 02-02, 02-10, 05-21, 02-03, 02-05.

**Status:** end-to-end validated with MOCK (overall 30.4% over 4,889 compared
minutes — placeholder, accuracy meaningless until the real .so is wired). Not a
model change; no impact on champion numbers.

## 2026-06-16 — algo12_v3: HSMM-style decoder + REM-gate smoothing  (CHAMPION)

**Result:** overall **76.9% OOF** (HSMM part nested-CV 76.80) · min-recall **73.5** ·
Awake 73.9 / Light 73.5 / Deep 85.8 / **REM 77.0**. vs v2: **+1.4pp overall, +3.6pp REM**.

**What changed (decode only — no model retraining):**
1. Replaced the v2 cascade (hard awake→rem assignment, then a 2-state light/deep
   Viterbi patched with bridges + duration floors) with a single principled
   **4-state Viterbi over gate-driven emissions** (`em_mode=gate_prob`): the binary
   awake/REM gates (AUC 0.91 / 0.92) get authority over the base 4-class posterior,
   with `aw_boost=3.5`, `rem_boost=1.3`. Soft gate-emissions beat the cascade's hard
   threshold-gating — this is the bulk of the win.
2. **Per-night symmetric EWMA smoothing of the REM-gate probability** (`alpha=0.5`)
   before decoding. REM occurs in late-night bouts; smoothing along the night lifts
   REM recall ~+3pp without sinking Light. Stacks on top of (1).

**Why it works:** the gates already separate the rare classes far better than a
4-class argmax; the old cascade threw that signal away with hard thresholds + many
hand-tuned bridge/floor knobs (which also overfit ~0.4pp). A clean 4-state Viterbi
with the gates as soft emissions is both simpler and stronger.

**How we found it:** a 10-sub-agent search (one avenue each) against the v2 baseline.
Only **two** avenues beat v2 and they **stack** → v3:
- HSMM/4-state-Viterbi decoder (`exp_hsmm/`)
- REM-gate EWMA smoothing (`exp_rem/`)

**Negative results (do not re-try without new data):**
- **More training data — impossible.** 78 nights is a hard sensor-coverage ceiling;
  the ~21 rejected deep_dive nights are degenerate (band not worn, or the labelled
  window points at daytime). `exp_data2/`.
- **Explicit HSMM duration modelling adds nothing** over the geometric-dwell 4-state
  Viterbi (+0.05pp) — the self-transition + strong emissions already capture dwell
  structure. So v3 uses plain `viterbi4`, not the full HSMM (300× faster, same score).
- **Stacking** algo5+v1+base4 OOF predictions: overall ties v2 but min-recall 71.7 < 73. `exp_stack/`.
- **Sequence model (BiGRU / temporal-context GBM):** 76.76 overall but Awake starves
  to 68 (min-recall −5pp); with gates it only ties v2. Its one edge is Deep recall. `exp_seq/`.
- **True beat-to-beat RR-HRV features in the gates:** +0.4pp only (best new feature
  `rr_n_znight` for awake). `exp_rr/`, `exp_rrgate/`.
- **Base-learner sweep** (LightGBM/XGB/CatBoost) & **new spectral/entropy features:**
  no win / starved under load. `exp_base/`, `exp_feat/`.

**Operational lesson:** running 10 heavy ML sub-agents at once thrashed the box
(load 66, most starved, orphan jobs respawned). Next time **cap concurrency to ~3-4**.

**Files:** `algo12_seq/predict_v3.CascadeModelV3`, `decode_v3.py`,
`models/decode_v3.{json,npz}`, `build_decode_v3.py`. Reuses the v2 feature windowing.

---

## 2026-06-15 — algo12_v2: decode + gate threshold tuning

**Result:** overall **75.5%** (nested-CV) · min-recall **73.0** ·
Awake 73.0 / Light 73.2 / Deep 84.0 / REM 73.0. vs v1: **+2.2pp overall, +2.2pp min-recall, every stage up.**

**What changed (decode only):** a coordinate-ascent + random search over the v1
cascade decode found that an **awake bridge (L=2)** plus a **new REM bridge (L=2)** —
filling short non-awake/non-REM gaps flanked on both sides — together with tuned gate
thresholds (`tau_a=0.42, tau_r=0.44`) and light/deep gains (1.2 / 0.9) recover the
restless-awake and fragmented-REM pockets the v1 decode dropped. The positional prior
and context-blend were **removed** (helped to drop them). Nested-CV verified (~0.4pp optimism).

**Files:** `algo12_seq/predict_v2.CascadeModelV2`, `decode_v2.py`,
`models/decode_v2.{json,npz}`, `build_decode_v2.py`, `exp_decode/`.

---

## 2026-06-14 — OpenStrap analysis + Python port + comparison dashboard

**Context:** evaluated the open-source [OpenStrap/analytics](https://github.com/OpenStrap/analytics)
Whoop-clone algorithm (published-formula, zero-ML) against our ML stack.

**What we did:**
- Confirmed the unified DB has **real beat-to-beat RR intervals** (cols `rr1Ms/rr2Ms`,
  ~15-20k clean beats/night, 2026-01-28→05-27) — the HRV signal our staging algos ignore.
- Ported OpenStrap faithfully to Python: `algo_openstrap/` (Cole-Kripke sleep,
  Banister TRIMP strain, Plews lnRMSSD recovery, Lomb-Scargle HRV, Baevsky stress).
- Built `build_openstrap_dashboard.py` → `openstrap_compare.html`: per-night hypnograms
  (Whoop truth vs our algos) on a shared time axis + RR-based daily metrics.

**Finding:** OpenStrap's sleep staging is weak (~33-42% vs Whoop truth) — pure heuristic,
no PSG training; our algo12 wins decisively. Its real value is the **RR-HRV pipeline**
for daily recovery/stress (a capability we lack), not the staging.

---

## Earlier (pre-2026-06-14) — see CLAUDE.md Score History

- **2026-06-12** algo12_seq v1 (cascade): first config with every stage ≥70% recall
  (73.3% overall). Breakthroughs: accel movement is a dead end (AUC 0.5); real
  separators are HR/HRV variability + gyro; per-night z-scoring lifted REM AUC
  0.72→0.905; dedicated gates beat 4-class argmax.
- algo4_calibrated daily scores (MAE 8.05), algo5_ml, and the score-reverse-engineering
  experiments — full table in `CLAUDE.md`.

## 2026-06-18 — Sleep as Android algorithm replica + HR-sufficiency test

- Decompiled Sleep Cycle + Sleep as Android (algorithms/competitor_analysis/).
- Re-implemented SaA's actigraphy hypnogram (front-end normalization → online V8 Deep/Light
  → 15-min deep-merge → REM injection → smart-wake) in algorithms/saa_replica/run_saa.py,
  run on whoop_unified.db, scored vs Whoop per-second labels (8 nights, May 2026).
- Finding: SaA actigraphy does NOT transfer to wrist data — ~27% (best 29%), SaA-gyro ~23%,
  naive HR-only ~36%, all BELOW the always-Light baseline (~50%). Hub data (HR+HRV+gyro) is
  sufficient (our ML algo12 ~77%); the simple hand-written algorithm is the limit, not the data.
- Gotcha fixed: Whoop hub accel rests near 0 (dynamic accel), movement = ‖accel‖ not |‖accel‖−1|.
- Dashboard: algorithms/saa_replica/saa_dashboard.html

## 2026-06-18 — SleepECG (open RR/HRV model) on our data + 3-way dashboard

- Confirmed SleepECG (cbrnr/sleepecg, pretrained MESA GRU) FITS our data: fed our beat-to-beat
  RR as heartbeat_times (no retraining, no ECG), reaches 66% Wake/REM/NREM + 72% sleep/wake vs
  Whoop labels (7 nights). Our algo5_ml: 89% sleep/wake, more robust; SleepECG better on 3-class.
- New: algorithms/sleepecg_compare/run_compare.py → sleepecg_dashboard.html (Whoop GT vs our
  RE-Whoop algo vs SleepECG, hypnograms + sleep/wake ribbon + HR). Needs tensorflow-cpu+sleepecg.
- Shared weakness: REM under-detected (HRV-only folds REM into NREM). Next: ensemble or fine-tune
  SleepECG GRU on our deep-dive ground truth.

## 2026-06-18 (later) — SleepECG dashboard: fixed alignment + crisp SVG + merge
- Fixed time-alignment bug: 'ours' was scored at a bogus 53% because HH:MM phases were mapped via
  wrong TZ (UTC+BERLIN). predict_phases uses naive system-local datetime.fromtimestamp; now inverted
  the same way (exact round-trip). Corrected: ours 62% 4-class / 91% sleep/wake (30s grid, algo5_ml).
- Replaced blurry embedded PNGs with crisp inline-SVG hypnograms (viewBox, preserveAspectRatio=none).
- Added MERGED track (our Wake+Light/Deep + SleepECG REM): 63% 4-class (+1pt avg; 53%→68% on 05-20).
  Next: fine-tune SleepECG Keras GRU on our deep-dive GT instead of off-the-shelf MESA.
