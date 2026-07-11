# Competitor Sleep-App Algorithm Teardown

Full reverse-engineering of two consumer sleep trackers, front to back, to extract
every algorithmic function for re-implementation in our own classifiers.

| App | Version | Pkg | APK | Obfuscated? |
|-----|---------|-----|-----|-------------|
| **Sleep Cycle** (Northcube) | 4.26.22-production | `com.northcube.sleepcycle` | 167 MB | **No** (real class names) |
| **Sleep as Android** (Urbandroid) | 20260616 | `com.urbandroid.sleep` | 50 MB | Partly (ProGuard helpers, logic readable) |

Source: APKMirror → jadx 1.5.1 decompile. Decompiled trees live in `/tmp/apk_re/{sleepcycle,sleepandroid}/src`.

## Sub-reports (the detail is here)
- [`saa_sleepstage.md`](saa_sleepstage.md) — Sleep as Android: actigraphy → Deep/Light/REM hypnogram + smart wake
- [`saa_audio_resp.md`](saa_audio_resp.md) — Sleep as Android: respiration, ultrasonic **sonar**, snore/sound TFLite models
- [`sc_sleepstage.md`](sc_sleepstage.md) — Sleep Cycle: movement+sound → sleep curve, quality %, smart alarm
- [`sc_audio_ml.md`](sc_audio_ml.md) — Sleep Cycle: full on-device audio ML pipeline (auroracle CRNN, snoracle, breathing)
- [`sc_pipeline_settings.json`](sc_pipeline_settings.json) — extracted CRNN pipeline config (ground truth)

---

## TL;DR — how each app actually works

### Sleep as Android — classic actigraphy, pure Java (no server ML)
The whole hypnogram is computed **on-device from one actigraph series** (1 sample / 10 s).

1. **Front-end** `ActivityAggregatorAccel`: `actigraph = |sample − movingMedian(window=6)|`.
   `HighActivity.NormalizedAmplitudeBased` normalizes against a 2 h running median + 2 h running max
   `mx`, then `value = min(mx,abs)^(1/log10(mx))`; flags `is_high = value > highThr`, `is_some = value > someThr`.
   Thresholds by "deep sleep sensitivity": high `6.75/4.5/3.0/2.0 ×1.1`, some `4.0/3.0/2.5/2.0`.
2. **Online stages** `DeepSleepDetectorV8` (V6 = legacy): `phase = (Σhigh over 6 < 1 || Σsome over 30 < checks) ? DEEP : LIGHT`, `checks ∈ {1,3,6,10}` by smart-wake sensitivity; first 12 pts UNKNOWN.
3. **Offline hypnogram** `computeHypnogramFromActigraphNew`: `DEEP if actigraph < 3.1` (v≥10008; 3.3/65th-pct older), else LIGHT; DEEP runs <15 min relabelled LIGHT.
4. **REM** = middle of a LIGHT block ≥15 min that follows a DEEP block ≥10 min (offset 10 min, ≤50 min, skip first 50 min). **AWAKE** from a separate detector, subtracted from REM.
5. **Quality** = `ΣDeep / (ΣDeep + ΣLight)`.
6. **Smart alarm** fires on first LIGHT inside the wake window.

Extras (all on-device Java, JTransforms FFT, no native DSP):
- **Respiration** from the **sonar activity envelope** (~5.4 Hz): FFT, peak in 0.067–1.333 Hz → bpm (8–20), median vote. Apnea = ≥15 breaths then gap with SNR>4.
- **Sonar**: loops an 18→22 kHz chirp out the speaker, Butterworth HP 17 kHz, activity = spectral flux of the 20–22 kHz band → doppler movement/breathing without any wearable.
- **Sound/snore**: TFLite. V4 `v4_model.q.tflite` @24 kHz log-mel (1024/≈230 hop, 64 bands, 40–5000 Hz) → 5 classes [snore,talk,laugh,cough,baby], thresholds 0.9/0.5/0.3/0.8/0.2, smoothed avg(10). V3 = per-class @12 kHz.

### Sleep Cycle — movement curve on-device, **stages from a closed native ML SDK**
1. **Two movement sources → one scalar stream** (`MovementSleepEvent`): accelerometer (`MovementDetector`: 400-sample mean-vector blocks, dynamic threshold `exp((x−0.327)/0.043)·(x<0.04?2.1:1)`, base `dLimit=0.0396×1.8`, 660 s self-calibration) and microphone (movement `= confidence × durationMs/1000`).
2. **4-stage hypnogram** (WAKE/REM/LIGHT/DEEP) is produced by the **native `com.sleepcycle.sdk`** (closed) as `SleepStageInterval`s. On-device Kotlin only post-processes: 30 s epochs, argmax vote over ±150 s (median 5), Gaussian-smooth stage (size 21/σ5) + movement (size 55/σ10), normalize, `curve = clamp(stage + movement, 0, 3)`, force last 3 min to WAKE.
3. **Quality %** is movement-based, NOT stage-derived: movements/hour normalized against the user's running Welford mean ±1.2σ + duration term `min(540,dur)/700`.
4. **Smart alarm** `WakeUpByMovementCountRuleNew`: mph thresholds by window (10 min: 8.5/11.0 … 90 min: 5.0/6.5); fires on 2 movements within 120 s.
5. **Audio ML** (fully decompiled `SoundAnalysisLegacy`, pure-Java DSP): **auroracle** CRNN — Hamming-2048 FFT → non-standard mel (64 bands, linear<1 kHz/log>1 kHz) → log-mel `[1,1,864,64]` → strong_preds[108,10] over 10 sound classes (Inhale/Exhale/Snoring/Movement/…) → median(3) → run-length events. **snoracle** = 86×64 mel patch → 128-d triplet-loss embedding → PCA(16-d) → KNN(k=3) snore fingerprint. **Breathing** = inhale/exhale columns + 6-frame history → tiny TFLite → `bpm = 648 / argmax(cval[25:81])`, clamped 8–25.
6. **Server**: only aggregate features uploaded (`ParadroidSurveySleepSession`) — full hypnogram stays on-device. Sleep Cycle's "smart" sleep-stage ML is **not in the APK** (native blob), unlike Sleep as Android.

---

## What this means for our Whoop classifiers

We already have `algo6_sleep_android/` and ML staging (`algo5_ml`, `algo12_seq`). Mapping:

| Idea worth porting | From | Where it fits |
|---|---|---|
| Actigraphy `|x − movingMedian(6)|` + amplitude normalization vs 2 h running median/max | SaA | Movement features in `algo5_ml/features.py`; we have real accel + RR |
| **DEEP if actigraph<thr; DEEP<15 min → LIGHT** smoothing | SaA | Post-processing step after our HSMM/Viterbi decoder |
| **REM = mid of LIGHT≥15 min after DEEP≥10 min** heuristic | SaA | Cheap REM prior; our Awake recall was the weak spot, REM next |
| Quality = `Deep/(Deep+Light)` and Welford-normalized movements/hour | both | A defensible "sleep score" baseline to compare against Whoop |
| 30 s epoch raster + median-vote + Gaussian smoothing of stage & movement | SC | Exactly the kind of decoder post-processing `algo12` needs |
| Respiration from envelope FFT (peak 0.067–1.333 Hz, median vote) | SaA | We have RR intervals already, but the FFT/vote scheme is reusable for resp-rate |
| log-mel sound-event CRNN for Snoring/Movement/Talking | both | Out of scope (we have no continuous audio), but documents the feature target |

**Key takeaway:** Sleep as Android is the better blueprint — its *entire* sleep-stage algorithm is open in the decompiled code and is a pure actigraphy heuristic we can replicate exactly. Sleep Cycle's movement/quality/alarm logic is open, but its actual stage classifier is a closed native ML SDK we can only see the I/O of.

> The user's own phones crash both apps; this teardown removes the dependency — we can reimplement these algorithms directly against our captured sensor DB.
