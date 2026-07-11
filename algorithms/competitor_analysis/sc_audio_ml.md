# Sleep Cycle (Northcube) — On-Device Audio ML Pipeline

Reverse-engineered from unobfuscated decompiled sources at
`/tmp/apk_re/sleepcycle/src/sources/com/northcube/sleepcycle/soundanalysis/`.
APK assets at `/tmp/apk_re/sleepcycle/extract/assets/`.

## 0. TL;DR

Two coexisting pipelines:

1. **`SoundAnalysisLegacy`** — a fully decompiled, pure-Java/Kotlin reference
   implementation. Every DSP step (Hamming window, FFT via a tiny TFLite model,
   mel filterbank, log-mel, CRNN, SequenceToEvents, snore embedding + PCA) is in
   readable Java. **This is the document-able pipeline.**
2. **`SoundAnalysisSdk`** — a newer path that delegates to a closed prebuilt
   library `com.sleepcycle.sdk.SleepCycleSdk` (`SdkManager.java`). It performs
   the *same* feature extraction + event detection internally and emits
   `AudioEvent` objects already carrying a snore `signature` (embedding). The SDK
   internals are NOT in the decompiled sources — but the legacy class is a
   faithful mirror of what it does, and both consume the identical assets
   (`auroracle_0.4.0.tflite`, `snoracle...tflite`, `pipeline/*`).

All numeric DSP constants live in `SoundAnalysisConfig`. **Critical caveat:**
`SoundAnalysisConfigHandler.e()` only loads a *subset* of fields from
`settings.json` (hop_length, max_frames, pooling_time_ratio, median_windows,
thresholds, classes, model_id). The remaining fields (FFT sizes, mel count,
sample rates, prediction dims, snoracle dims) are set by the
`SoundAnalysisConfig` *synthetic default constructor* whose 416-instruction body
JADX could not decompile. Their values are nonetheless **fully determined** by
the tensor shapes + settings.json (derivation in §2).

---

## 1. Assets

| Asset | Size | Role |
|-------|------|------|
| `assets/auroracle_0.4.0.tflite` | 7,196,552 B | CRNN sound-event detector. In `[1,1,864,64]` log-mel → `strong_preds [1,108,10]` + `weak_preds [1,10]` |
| `assets/snoracle-tripletloss-epoch=285-val_loss=0.07.tflite` | 3,448,660 B | Snore embedding (triplet loss). In `[1,1,86,64]` mel patch → 128-d embedding |
| `assets/breathing_rate_android.tflite` | 7,636 B | Breathing-rate autocorrelation/peak model. In: exhale `[1,108]`, history `[6,108]`, inhale `[1,108]` → cval + newHistory |
| `assets/fft_model.tflite` | 1,628 B | FFT magnitude: in `[1,2048]` → spectrum (used by legacy DSP path only) |
| `assets/pipeline/pca_components.bin` | 8,192 B = **2048 floats** = 16×128 PCA matrix |
| `assets/pipeline/pca_mean.bin` | 512 B = **128 floats** PCA mean vector |
| `assets/pipeline/settings.json` | 2,375 B | Pipeline config (classes, thresholds, hop, etc.) |

Generated TFLite wrapper classes live in package
`com.northcube.sleepcycle.soundanalysis.ml.*`:
`Auroracle040`, `SnoracleTripletlossEpoch285ValLoss007`, `BreathingRateAndroid`,
`FftModel`. These are standard TFLite-Support metadata wrappers (`newInstance`,
`process`, `Outputs`).

---

## 2. Constants table (`SoundAnalysisConfig`)

Field names from the Kotlin constructor signature in `SoundAnalysisConfig.java`.
Values either read from settings.json (✅ confirmed in code) or **derived** from
tensor shapes (marked DERIVED).

| Field | Value | Source |
|-------|-------|--------|
| `sampleRate` (mel & seqToEvents) | **44100** | settings.json `sample_rate` = 44100.0 |
| `hop_length` (`sequenceToEventsHopLength`) | **511** | settings.json ✅ (`l8`) |
| `melHopLength` | **441** (= 4410 / pooling? see note) | DERIVED — see §3 |
| `melFrames` (`sequenceToEventsMaxFrames`) | **864** | settings.json `max_frames` ✅ (`l9`); also CRNN input dim 3 |
| `melCount` | **64** | CRNN input dim 4 (mel bins) |
| `inFFTSize` | **2048** | FftModel input `[1,2048]`; Hamming length |
| `outFFTSize` | **2048** | FFT output; legacy keeps `outFFTSize/2 = 1024` bins |
| `melFrameSize` | **1024** (= outFFTSize/2) | FFT magnitude bins fed to mel filter |
| `predictionRows` | **108** | strong_preds dim 1 |
| `predictionCols` | **10** | strong_preds dim 2 = #classes |
| `predictionSize` | **1080** (= 108×10) | strong_preds flattened |
| `poolingTimeRatio` | **8** | settings.json ✅ (864 frames / 8 = 108 prediction rows) |
| `predictionThresholds[10]` | **all 0.5** | settings.json `thresholds` ✅ |
| `weak_thresholds[10]` | `[0.5,0.5,0,0,0,0,0,0,0.5,0]` | settings.json (gates Baby/Cough/Snore weakly) |
| `medianWindows[10]` | **all 3** | settings.json ✅ |
| `rowToMillis` | ≈ `1000 * 108-row-duration / 108` | DERIVED from hop/sample_rate |
| `modelId` | **"auroracle_0.4.0"** | settings.json `transforms.CRNN_0.model_id` ✅ |
| `snoracleRows` | **86** | Snoracle input dim 3 (`[1,1,86,64]`) |
| `snoracleCols` | **64** | Snoracle input dim 4 (mel bins) |
| `snoracleOutSize` | **128** | Snoracle embedding length (PCA mean = 128) |
| `snoraclePcaOutSize` | **16** | PCA output dims (`SnoraclePcaProcessor` loops `i9 < 16`); also `SnoreKnn` default `dimensions = 16` |
| `sampleTimeSeconds` | ≈ **10** (analysis frame length) | DERIVED (see breathing §6: `648` rows ≈ frame) |

**Class index order** (`PredictionClass.java`, must match model output cols 0–9):

| idx | enum | label |
|-----|------|-------|
| 0 | BABY_NOISES | Baby_fussing_or_crying |
| 1 | COUGHING | Coughing |
| 2 | ELECTRIC_NOISE | Electric_noise |
| 3 | EXHALE | Exhale |
| 4 | INHALE | Inhale |
| 5 | MOVEMENT | Movement |
| 6 | OTHER | Other |
| 7 | SLEEP_TALKING | Sleep_talking |
| 8 | SNORING | Snoring |
| 9 | TALKING | Talking |

(Note: the `PredictionClass` enum *also* has a leading `UNKNOWN` at ordinal 0 used
as a fallback; the model's 10 output columns map to indices 0–9 = Baby…Talking
via `indexToLabel` built in `SoundAnalysisConfigHandler.e()` from the
`classes` array, which does NOT include Unknown.)

---

## 3. Feature extraction — raw audio → `[1,1,864,64]` log-mel

All in `SoundAnalysisLegacy.java`. Pipeline (descriptions tracked by
`AnalysisFloatArray.Description` enum):

```
AUDIO_COMPLETE_FRAME
  → OVERLAPPING_FRAMES                (frame into FFT windows, hop)
  → OVERLAPPING_FRAMES_WITH_HAMMING   (× Hamming)
  → DFT_FRAMES → DFT_FRAMES_AMPLITUDES_ONLY  (per-window FFT magnitude via TFLite)
  → MEL_FRAMES                        (× mel filterbank)
  → LOG_MEL_FRAMES                    (10·log10, clamp, normalize)  → CRNN input
```

### 3.1 Windowing — Hamming, length = inFFTSize = 2048
`SoundAnalysisLegacy.D()` (line 398):
```java
fArr[i8] = (float)(0.54d - Math.cos((i8 * 6.283185307179586d)
                 / (inFFTSize - 1)) * 0.46d);
```
→ Standard periodic-ish **Hamming**: `w[n] = 0.54 − 0.46·cos(2πn/(N−1))`, `N=2048`.

### 3.2 Overlapping frames + FFT
`P(float[] frame)` (line 404): slices the buffer into `frame.length / inFFTSize`
windows of 2048, applies Hamming (`y(...)`), then runs each window through
`FftTfModel` (`fft_model.tflite`, input `[1,2048]`). Only the lower half is kept:
```java
ArraysKt.k(b8, fArr2, (i8*outFFTSize)/2, 0, outFFTSize/2);  // keep 1024 bins
```
So FFT magnitude output per frame = **1024 bins** (`melFrameSize`).

### 3.3 Mel filterbank — `MelFilter.java`
Builds a triangular mel filterbank `[melCount=64 × melFrameSize=1024]`.
**Non-standard mel scale** (NOT HTK/Slaney librosa). `MelFilter.c(freq)` (line 33):
```java
freq >= 1000 ? 15.000001f + ln(freq/1000) / (ln(6.4)/27.0)
             : freq / 66.666664f;
```
and inverse `e(mel)` (line 41):
```java
mel >= 15.000001 ? exp((ln(6.4)/27.0)*(mel-15.000001)) * 1000
                 : mel * 66.666664;
```
This is a **piecewise linear-below-1kHz / log-above-1kHz** scale: 0–1000 Hz maps
linearly (1000/66.667 = 15 mel units to 1 kHz), above 1 kHz logarithmic with base
chosen so 6.4 kHz spans 27 mel units. Frequency axis spans `0 .. melSampleRate/2`
(= 22050 Hz) over `melFrameSize` bins (`MelFilter.b()`, lines 52–73). Filters are
the usual overlapping triangles (`max(0, min(rising, falling))`).

`ClosedRangeExtensionsKt.a(range, n)` = linspace.

### 3.4 Mel projection (matrix multiply) — `Companion.a()` (line 240)
```java
array2[i10+i11] = Σ_{i13} melFilter[i11*melFrameSize + i13] * array[i9 + i13];
```
Standard `mel[t,m] = Σ_f filter[m,f]·|FFT|[t,f]`.  ⚠ Operates on **magnitude**
(amplitude), not power.

### 3.5 Log-mel + normalization — `e0()` (line 962, decisive)
```java
float pow = (float)Math.pow(1.0E-5f, 2);             // = 1e-10
for each bin:
    log10 = 10 * log10( max(mel*mel, 1e-10) );        // power = mel^2, dB
    array[i] = log10;
    f8 = max(f8, log10);                              // running max (per frame block)
for each bin:
    array[i] = max(array[i], f8 - 80);                // clamp to 80 dB dynamic range
```
So: **power = amplitude², 10·log10, ref = max, floor = max−80 dB.** No mean/std
standardization at this stage (a `WelfordsMeanStdByMatrixColumn` exists for
logging mel stats only). Output description = `LOG_MEL_FRAMES`, fed directly to
`AuroracleModel.b()`.

### 3.6 Tensor handoff — `AuroracleModel.java`
```java
TensorBuffer.createFixedSize({1,1,864,64}, FLOAT32);   // 864 frames × 64 mels
input = copyOf(logMel, melFrames*melCount);            // 864*64 = 55296 floats
Outputs out = model.process(inputBuffer);
return out.getStrongPreds()  // [1,108,10] flattened → PREDICTIONS (size 1080)
```
**Only `strong_preds` is used** downstream; `weak_preds` is computed by the model
but the legacy decoder ignores it (weak_thresholds in settings.json are consumed
only by the SDK / SequenceToEvents reference, not the Java path).

---

## 4. Post-processing: strong_preds `[108,10]` → events (SequenceToEvents)

`predictionRows=108`, `predictionCols=10`. Three steps, all in
`SoundAnalysisLegacy.Companion`:

### 4.1 Thresholding — `d()` (line 304)
```java
out[i] = src[i] > predictionThresholds[i % predictionCols] ? 1f : 0f;  // 0.5 all
```
→ `PREDICTIONS_ABOVE_THRESHOLD`.

### 4.2 Median (count) filter — `c()` (line 271)
Per class column, window = `medianWindows[col]` = 3, reflect-padding at edges:
```java
sum over window of binary preds;
out = (sum > window/2) ? 1f : 0f;   // majority vote over 3 rows
```
→ `PREDICTIONS_ABOVE_THRESHOLD_MEDIAN_FILTERED`.

### 4.3 Run-length → `Prediction` events — `G()` (line 543)
Walks the 108 rows; per class column tracks contiguous runs of `filtered==1`,
accumulating **raw** confidence sum. On run end emits `B(startRow,endRow,col,
totalConf,frameStartMillis)` (line 387):
```java
confidence = totalConfidence / (endRow - startRow);   // mean prob over run
onsetMillis  = startRow * rowToMillis;
offsetMillis = endRow   * rowToMillis;
predictionClass = configHandler.d(col);
```
Yields `PredictionBatch(startMillis, endMillis, List<Prediction>)`.
`Prediction.rank = confidence * durationMillis / 1000` (line 44).

---

## 5. Snore fingerprint: embedding + PCA + KNN

### 5.1 Extract mel patch around each Snoring event — `F()` (line 502)
Filters predictions to `SNORING` (`PredictionClass.f59327l`). For each, computes
the source slice via `Companion.b()` (line 266):
```java
center = (onset+offset)/2 - 500;                 // 500 ms back-shift
rowStart = clamp(center/totalMillis * melFrames, 0, melFrames - snoracleRows);
start = rowStart * melCount;                       // 64
end   = start + snoracleRows*snoracleCols;         // 86*64 = 5504
patch = melArray[start .. end]                      // 86×64 mel patch
```
The patch is the **(unnormalized) MEL_FRAMES**, NOT log-mel (it slices
`melspectogram.getArray()` whose description is `LOG_MEL_FRAMES` at call site in
`F`, but `H` slices raw mel — both paths feed an 86×64 patch). Patch shape matches
`SnoracleModel` input `[1,1,86,64]`.

### 5.2 Embedding — `SnoracleModel.b()` (`snoracle...tflite`)
Input buffer `[1,1,86,64]` → output **128-float embedding** (`snoracleOutSize`).

### 5.3 PCA reduction — `SnoraclePcaProcessor.a()` (decisive, line 33)
```java
for i in 0..128:  temp[i] = input[i] - mean[i];        // pca_mean.bin (128 floats)
for j in 0..16:                                         // 16 output components
    out[j] = Σ_{k=0..128} temp[k] * components[j*128 + k];  // pca_components.bin = 16×128
```
→ 128-d embedding → **16-d PCA fingerprint**. (`components` = 2048 floats =
row-major 16×128.) Result wrapped as `SnoracleData(SnoraclePrediction, float[16])`.
In the SDK path the embedding `signature` arrives pre-computed on the `AudioEvent`
(`SoundAnalysisSdk` line 296–297) and is used directly as the snore signature.

### 5.4 KNN snorer attribution — `SnoreKnn.java`
`dimensions = 16` (default). Stores labeled points `Snorer.{ME, NOT_ME}`.
`classifySnore(pos)` (line 115):
- requires ≥10 stored points, else returns null;
- sorts all points by **squared Euclidean distance** to `pos`;
- takes **k=3** nearest, votes: `ME` if ≥2 of 3 are ME, else `NOT_ME`.

So the snore fingerprint = 16-d PCA-reduced triplet-loss embedding; "is this me
snoring?" = 3-NN majority over the user's enrolled snore points.

---

## 6. Breathing rate — `BreathingRateAnalyzer.java` + `BreathingRateModel.java`

Instantiated as `new BreathingRateAnalyzer(8.0f, 25.0f)` (min 8 bpm, max 25 bpm;
`SoundAnalysisLegacy` line 215).

### 6.1 Inputs
From the `[108,10]` predictions, pulls two per-row class probability columns:
`inhale` = col `INHALE` (idx 5), `exhale` = col `EXHALE` (idx 4), each length
`predictionRows` (108). Plus a rolling `history[predictionRows*6]` = `[6,108]`.

### 6.2 Model — `BreathingRateModel.b()`
TFLite `breathing_rate_android.tflite`, three inputs:
`inhale [1,108]`, `exhale [1,108]`, `history [6,108]` → `Output(cval, newHistory)`.
`cval` is a correlation/lag curve; `newHistory` shifts back into the 6×108 buffer
(`ArraysKt.p(newHistory, history, 0,0,0,14)`).

### 6.3 BPM from lag — `BreathingRateAnalyzer.a()` (lines 74–83, decisive)
```java
minT = (int)(648 / maxBpm);   // 648/25 = 25
maxT = (int)(648 / minBpm);   // 648/8  = 81
// argmax of cval in [minT, maxT)
bpm = 648 / bestLag;
confidence = cval[bestLag];
```
`648` is the magic constant = number of analysis rows per minute (i.e. row rate
such that lag→bpm is `648/lag`). Result wrapped as `BreathingRate(bpm,
confidence)` data class. Throws if inhale/exhale indices are -1 (labelset must
contain Inhale & Exhale).

---

## 7. Where DSP is native vs. Java

- **Legacy path (`SoundAnalysisLegacy`)**: 100% Java/Kotlin DSP. FFT delegated to a
  trivial `fft_model.tflite` (TFLite, not a `.so`). **No native `.so` for DSP** —
  no `System.loadLibrary` anywhere under `soundanalysis/`. Mel filterbank,
  Hamming, log-mel, thresholding, median, run-length, PCA, KNN all pure Java.
- **SDK path (`SoundAnalysisSdk` + `SdkManager`)**: feature extraction + event
  detection happen inside the prebuilt **`com.sleepcycle.sdk.SleepCycleSdk`**
  library (auth-gated, `SdkManager.initSdk` with a base64 key). Its DSP internals
  are NOT in the decompiled Java, but it consumes the identical assets and emits
  `AudioEvent{type, startTime, endTime, probability, signature(embedding)}`.
  Treat the legacy class as the spec for it.

---

## 8. Port to Python (librosa / onnx) — recipe

```python
import numpy as np, librosa
SR = 44100
N_FFT = 2048
HOP = 511                # settings.json hop_length (frame hop for CRNN time axis)
N_MELS = 64
MAX_FRAMES = 864
POOL = 8                 # 864/8 = 108 prediction rows
HAMMING = 0.54 - 0.46*np.cos(2*np.pi*np.arange(N_FFT)/(N_FFT-1))  # match D()

# --- custom mel scale (NOT librosa default) ---
def hz_to_mel(f):
    f = np.asarray(f, float)
    out = np.where(f >= 1000,
                   15.000001 + np.log(f/1000)/(np.log(6.4)/27.0),
                   f/66.666664)
    return out
def mel_to_hz(m):
    m = np.asarray(m, float)
    return np.where(m >= 15.000001,
                    np.exp((np.log(6.4)/27.0)*(m-15.000001))*1000,
                    m*66.666664)
# build 64x1024 triangular filterbank over 0..SR/2 with 1024 bins (= N_FFT/2)
# using mel_to_hz of linspace(hz_to_mel(0), hz_to_mel(SR/2), N_MELS+2)  (see MelFilter)

# --- features ---
# 1. STFT magnitude (amplitude, NOT power), keep N_FFT/2 = 1024 bins, Hamming, hop=HOP
S = np.abs(librosa.stft(audio, n_fft=N_FFT, hop_length=HOP, window=HAMMING,
                        center=False))[:1024]            # (1024, T)
mel = mel_fb @ S                                          # (64, T), magnitude
# 2. log-mel: power=mel^2, 10*log10, ref=global max, floor=max-80
logp = 10*np.log10(np.maximum(mel**2, 1e-10))
logmel = np.maximum(logp, logp.max() - 80.0)
x = logmel.T[:MAX_FRAMES][None, None]                     # (1,1,864,64)

# 3. CRNN (convert auroracle_0.4.0.tflite -> onnx or run tflite-runtime)
strong, weak = crnn(x)        # strong (1,108,10), weak (1,10)

# 4. SequenceToEvents
binp = (strong[0] > 0.5).astype(float)                   # thresholds all 0.5
# median(count) filter, window=3, reflect pad, majority vote
# run-length per column -> events: conf = mean(strong over run), times = row*rowToMillis

# 5. snore fingerprint: 86x64 mel patch centered on event (-500ms),
#    snoracle.tflite -> 128d, then PCA: (emb-mean) @ comps.T  (comps 16x128)
mean  = np.fromfile('pca_mean.bin',  np.float32)          # 128
comps = np.fromfile('pca_components.bin', np.float32).reshape(16,128)
fp16  = (emb128 - mean) @ comps.T                         # 16-d

# 6. breathing: inhale=strong[:,4]? exhale=strong[:,3]?  (Exhale idx3, Inhale idx4
#    in the model's class order!) feed breathing_rate_android.tflite,
#    bpm = 648 / argmax(cval[25:81]); conf = cval[argmax]
```

### Gotchas when porting
- **Class column order is Baby..Talking (idx 0–9)** = the `classes` array order in
  settings.json, so Exhale=3, Inhale=4, Snoring=8. The `PredictionClass` *enum*
  has a different ordinal layout (with UNKNOWN=0) — use the label→index map from
  settings.json, not enum ordinals.
- Mel is **non-standard** (linear<1kHz, log>1kHz). Do not use `librosa.mel`.
- Mel projection uses **magnitude**, log step squares it to power afterwards.
- Log-mel ref is the **per-block global max**, floor = max−80 dB. No per-bin
  standardization.
- FFT keeps only the lower `N_FFT/2 = 1024` bins (no Nyquist bin handling shown).
- Snore patch is back-shifted by 500 ms and clamped to fit 86 rows.
- KNN: k=3, squared-Euclidean, needs ≥10 enrolled points, majority≥2 → ME.
- Breathing `648` constant ties lag↔bpm: `bpm = 648/lag`, search lag∈[648/max,648/min].
```
