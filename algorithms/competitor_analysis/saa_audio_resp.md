# Sleep as Android — Respiration, Sonar & Sound/Snore RE Report

Decompiled source root: `/tmp/apk_re/sleepandroid/src/sources/com/urbandroid/sleep/`
All three subsystems are **pure Java/Kotlin** (no native `.so` DSP). FFT = `org.jtransforms.fft.FloatFFT_1D` (JTransforms, packaged). TFLite inference via `org.tensorflow.lite.Interpreter`.

---

## 1. RESPIRATION (breathing-rate detection)

### Signal source — NOT raw accelerometer, NOT raw audio
The respiration detector is driven by the **sonar activity time-series**. `AbstractSonarConsumer.doOpen()` creates the detector and feeds it:

- `AbstractSonarConsumer.processChunk()` computes one `activity` float per audio chunk, shifts it into `float[] activity` (ring of length `dataWindowSize`), and every half-window calls `respiratoryDetector.detect(this.activity, activityCount)` (`AbstractSonarConsumer.java:266-267`).
- The detector input array is the **low-frequency envelope of ultrasonic-sonar activity** (chest movement modulating the reflected chirp). So respiration rides on top of the sonar (subsystem 2), not accel.

Effective sample rate of the respiration signal:
```
dataSampleRate = audioSampleRate / chunkSize            // AbstractSonarConsumer.java:130
chunkSize = Utility.DEFAULT_STREAM_BUFFER_SIZE = 8192    // Facebook Utility const
dataWindowSize     = (int)(60  * dataSampleRate)         // ~60 s window
dataWindowLongSize = (int)(600 * dataSampleRate)
```
At 44100 Hz audio → dataSampleRate ≈ **5.38 Hz**; at 48000 → ≈5.86 Hz. So `detect()` receives a ~60-s window of ~5–6 Hz activity samples (≈300–360 samples).

### Factory (`RespiratoryDetectorFactoryKt.java`)
`Experiments.isRespiratoryDetectionV2Experiment()` → V2 (`RespiratoryDetectorV21`) else V1 (`RespiratoryDetectorV1`).

### RespiratoryDetectorV21 algorithm (`v2/RespiratoryDetectorV21.java`)
Constants (constructor, lines 105-119):

| Const | Value | Meaning |
|-------|-------|---------|
| RESP_RATE_FROM | 8 | min plausible breaths/min |
| RESP_RATE_TO | 20 | max plausible breaths/min |
| BREATH_HISTORY | 10 | window of events for breath quorum |
| BREATH_QUORUM_1 | 6 | min valid-rate events |
| BREATH_QUORUM_2 | 6 | min events within ±1 of median |
| APNEA_HISTORY | 20 | events scanned for apnea |
| APNEA_BREATH_QUORUM | 15 | breath events required before apnea gap |
| avgSignalToNoiseRatio | `Moving.avg(10)` | SNR smoother |
| medianBuffer / thresholdBuffer | `FloatArrayBuffer(10000)` | peak-removal stats |
| lowActivity | `Moving.min(5)` | activity floor |

Per-window pipeline `doProcess(data, activity)` (lines 210-244):
1. `removePeaks(data)` — robust de-spike: subtract running median (`percentile 50` of medianBuffer), clamp to ±`max(1, median(thresholdBuffer))` (lines 304-318).
2. `fft()` — real FFT of the de-peaked window via `FloatFFT_1D(len).realForward`, wrapped in `FftResultRaw(data, sampleRate)` (lines 246-250). Energy bin magnitude = `sqrt(re²+im²)` (`FftResultRaw.getEnergy`).
3. Search band for the peak:
   ```
   d  = (RESP_RATE_FROM/60)*0.5  = (8/60)*0.5  ≈ 0.0667 Hz   // doProcess:220
   d2 = (RESP_RATE_TO/60)*4.0    = (20/60)*4.0 ≈ 1.333  Hz   // doProcess:221
   respRate = round( freq(maxEnergyBin(d,d2)) * 60 )
   if respRate > RESP_RATE_TO: respRate /= 2                 // octave fix
   valid = RESP_RATE_FROM <= respRate <= RESP_RATE_TO
   ```
   `FftResult.getFrequency(bin) = bin*0.5*sampleRate/size` (`FftResult.java:64-71`).
4. Push `BreathEvent(timestamp, respRate)`; trim history to MAX_HISTORY=20.
5. `detectHighActivity` — high if `sum|x-median| > lowActivity.apply(sum)*1.75` (line 207).
6. `detectBreath` — take last 10 valid events, compute **median resp rate** (`ScienceUtil.percentile(...,50)`), keep events within median±1, require ≥6 (BREATH_QUORUM_2); emit `onBreathDetected(ts, respRate)` for new ones (lines 150-197).
7. SNR = `energy(peakBin) / (energySum(d,d2)/binCount)`, smoothed by avg(10) (line 242).
8. `detectApnea` — if ≥20 events, prev resolved-as-breath, current not high-activity, ≥15 breaths in window, and **SNR > 4.0** → `onApneaDetected(ts, 1)` (lines 122-148).

First call requires `data.length >= 240`; later calls must match `expectedDataSize` (lines 284-302).

### Port-to-Python note (respiration)
Reproduce: per 60-s window of the sonar activity series (~5.4 Hz): subtract rolling median, clamp spikes, `np.fft.rfft`, find peak magnitude bin in 0.0667–1.333 Hz, `bpm = round(peak_freq*60)`, halve if >20, accept if 8–20. Then median-vote over last 10 windows (need 6 within ±1 bpm). Apnea = ≥15 breaths then a non-high-activity gap with SNR>4. Note: input is **sonar-derived**, so you must first run subsystem 2.

---

## 2. SONAR (ultrasonic doppler movement / breathing)

### Emitted waveform (`ChirpProducer.java`, `SonarConfig.java`)
Methods (`SonarConfig.SonarMethod`): `CHIRP_18_20(18000,22000)`, `CHIRP_18_20_REALLY(18000,20000)`, `MONO_18/19/20` (single 18/19/20 kHz tone). Mono → `DiffSonarConsumer`, chirp → `FftSonarConsumer` (`SonarConsumerFactory.java:18-19`).

Tone generated into an 8192-sample buffer (`Utility.DEFAULT_STREAM_BUFFER_SIZE`) at the device audio sample rate, played on a loop via `AudioTrack` (stream default 3 = MUSIC; bufferSize = sampleRate*10).

Chirp (`getChirp`, lines 95-102) — linear sweep with a half-sine envelope over the 8192 buffer:
```
inst_freq(i) = freqFrom + (freqTo-freqFrom)*i/8191
s[i] = cos(2π * inst_freq(i) * i / sampleRate) * sin(π*i/8192)
```
Mono tone (`getMonoTone`, lines 104-111):
```
s[i] = cos(2π * (freqFrom*N / sampleRate) * i / N)   // N=8192
```

### Demodulation / activity derivation
Recording input channel chosen in `SonarConfig.getRecordingInput()` (1 = MIC, 6 = VOICE_RECOGNITION when TensorFlow on, etc.). High-pass filter applied: `highPassButterworthUltrasound()` = **Butterworth high-pass, cutoff 17000 Hz, order 18** (`AudioTransformer.java:85-87`).

Two demodulation strategies (both return `ConsumerResult(signal, activity)`):

**FftSonarConsumer (chirp)** (`FftSonarConsumer.java:24-39`):
- FFT each chunk (high-passed), take energy bins in **20000–22000 Hz**, build column vector `fArr2`.
- `signal` = sum of energy in that band.
- `activity` = `ScienceUtil.deltaSum(currentColumn, lastColumn)` — L1 spectral-flux between consecutive chirp echoes (Doppler change ⇒ motion).

**DiffSonarConsumer (mono)** (`DiffSonarConsumer.java:50-60`):
- High-pass to time-domain `data`.
- `signal` = `sum(|data|)`.
- `activity` = `sum(|data - prevRecord|)` — frame-to-frame absolute difference.

### Ultrasound-support / signal-strength calibration (`AbstractSonarConsumer.processChunk`)
- First 15 chunks before chirp: accumulate `signalSumBeforeChirp`; then `startChirp()`.
- After chirp, 60 chunks: `signalStrength = (afterAvg/beforeAvg)`; `ultrasoundSupported = signalStrength >= 60.0` (lines 221-244). Persisted to Settings.

### LowLevelActivityAggregator (`LowLevelActivityAggregator.java`) — activity = |signal−baseline|/deviation
Constructor (sampleRate `i`):
```
f = i / 8192.0                                  // chunks per second
almostMax = Moving.quantileScalable(max(300, 60*f),  0.995)
baseline  = Moving.quantilePrecise (max(6,   10*f),  0.5)    // median
deviation = Moving.quantileScalable(max(30,  30*f),  0.5)    // median
aggregation = Moving.max((int)(10*f))
```
`update(f)` (lines 47-55):
```
min   = min(almostMax(f), f)                 // clip outliers to 99.5th pct
abs   = |min - baseline(min)|                // deviation from rolling median
dev   = deviation(abs)
act   = (dev==0) ? 1 : abs/dev               // normalized activity
aggregatedActivity = aggregation(act)        // rolling max over ~10 s
Result(actigraph=act, isHighActivity = act > 24.0)
```
`getAggregatedActivity()` returns 0 if no update in >10000 ms.

### Constants table (sonar)
| Const | Value |
|-------|-------|
| chunk / FFT size | 8192 samples |
| HP filter | Butterworth, 17000 Hz, order 18 |
| chirp envelope | `sin(π·i/8192)` |
| chirp band analysed | 20000–22000 Hz |
| ultrasound-supported threshold | signalStrength ≥ 60.0 |
| baseline / deviation quantile | 0.5 (median) |
| almostMax quantile | 0.995 |
| high-activity threshold | normalized activity > 24.0 |
| stale timeout | 10000 ms |

### Port-to-Python note (sonar)
Play looped 8192-sample chirp `cos(2π·f(i)·i/sr)·sin(π·i/8192)`, f sweeping 18→22 kHz. Record mic, Butterworth HP 17 kHz order 18, FFT each 8192 block, sum energy 20–22 kHz → column; `activity = Σ|col−prevCol|` (chirp) or `Σ|x−prevX|` (mono). Then normalize: `act = |clip(x,p99.5) − rolling_median| / rolling_median(abs_dev)`; high-activity if act>24; respiration consumes the per-chunk `activity` stream.

---

## 3. SOUND / SNORE classification (TFLite)

Two generations live in the tree. **V4 is the current 5-category model**; V3 is the older per-class ensemble.

### Model loading (`snoring/tensorflow/model/TFLiteModel.java`)
- Loads asset by name via `context.getAssets().openFd(modelAsset)` → memory-mapped `MappedByteBuffer` → `new Interpreter(buffer)`.
- Input = direct `ByteBuffer` of `inputDimension.totalSize * 4` bytes (float32, native order). Output = `float[1][outputDim]`. `process(float[])` fills input, `tflite.run(input, output)`, returns `output[0]`.

### Audio feature extraction (shared MFCC/Log-Mel-Spectrum)
`MelSpectrumFeature(name, frameSec, hopSec, noMelBands)` (`tensorflow/feature/MelSpectrumFeature.java`):
- `frameSize = prevPowerOf2((int)(frameSec * sampleRate))` (rounds frame down to power of 2).
- hop = `(int)(sampleRate * hopSec)`; numFrames = `(N - frameSize)/hop + 1`.
- Each frame → `MelSpectrum.process`.

`MelSpectrum` (`tensorflow/mfcc/MelSpectrum.java`) per frame:
1. Hamming window: `0.54 - 0.46*cos(2π·i/(size-1))` (`HammingWindow.java:14`).
2. `FloatFFT_1D(frameSize).realForward`.
3. Power spectrum: `energy[i] = (mag[i]²)/N` (`getPowerSpectrum`).
4. Mel filterbank → `noMelBands` bands.
5. `logMels`: `robustLog(x) = max(log(x), -30); 0→-30` (floor −30).

`MelFilterbank` (`tensorflow/mfcc/MelFilterbank.java`): **fixed band 40–5000 Hz** (`MelSpectrumFeature.java:39` passes `minFreq=40.0, maxFreq=5000.0`). Mel scale HTK-style: `mel = 1125·ln(1 + f/700)`, inverse `f = 700·(e^(mel/1125)-1)`. Triangular-ish weighting (rising `(i-lo+1)`, falling `(hi-i+1)`).

### V4 model — `v4_model.q.tflite` (current)
Loader: `Classifier.open()` → `new TFLClassifier_10s_lmsd2_5cat(context, "v4_model.q.tflite")` (`Classifier.java:148`).

`TFLClassifier_10s_lmsd2_5cat` (`classifier/tfv4/...`):
- Input tensor shape **[1, 1024, 64, 1]**, output **5** (`TensorShape(1,1024,64,1)`, dim 5; line 38).
- Feature: `MelSpectrumFeature("LMS", frameSec=0.05, hopSec=0.0096, noMelBands=64)` (line 40).
- **Required input sample rate = 24000 Hz**; min duration ≥ 2.0 s (lines 72-79).
- Preprocessing of LMS tensor: `Tensor2D(lms).normalize().rightPadX(1024).sliceX(0,1024).flatten()` (line 50).
  - `normalize()` = z-score over whole tensor: `(x-mean)/(std+0.001)` (`Tensor2D.java:118-127`).
  - pad/truncate time axis to 1024 frames.

Audio path into V4 (`TensorflowAudioConsumerV4.java`):
- `sampleRate = 24000`; `chunkSize = 24000` (1 s chunks); `preprocess`: `lowPass6K().resampleIP(24000)` (lines 81,133,160).
- Buffers last 10 chunks (`SafeChunksBuffer(10)`); classifies every **3rd** chunk on ≥3 chunks of history → joins chunks (≥3 s, up to 10 s) (`processChunk:170`, `Classifier.classify:62-73`).
- Optional `noiseMixin`: add `random*0.01 - 0.005`-ish dither (`Classifier.java:69`).

**V4 output index → SoundClass mapping** (`Classifier.classify`, lines 79-93):
| out idx | class | EventLabel |
|--------|-------|-----------|
| 0 | SNORE | SNORING (+addSnore) |
| 1 | TALK  | TALK |
| 2 | LAUGH | LAUGH |
| 3 | COUGH (handleSick) | SICK |
| 4 | BABY  | BABY |
| — | OTHER | (no label) |

**V4 thresholds** — per-class sensitivity 1/2/3 → threshold (`TensorflowAudioConsumerV4Kt.thresholdValue`, `Classifier.open`):
| class | sens=1 | sens=2 | sens=3 |
|-------|--------|--------|--------|
| SNORE / TALK / LAUGH | 0.9 | 0.5 | 0.3 |
| SICK(COUGH) / BABY | 0.8 | 0.4 | 0.2 |

Post-processing: each class score is smoothed by `Moving.avg(10)`; fires if `avg(score) > threshold` (`commonHandler$lambda$0`, line 37). Priority order when picking the single reported class: TALK > SNORE > COUGH > LAUGH > BABY > OTHER (`processChunk:172-187`). Sound events rate-limited to ≥30 s apart; SNORE also triggers anti-snoring ≥60 s apart.

### V3 models (older, per-class binary) — `v3_*.q.tflite`
`TensorflowAudioConsumerV3.java` loads separate models: **`v3_snore.q.tflite`, `v3_talk.q.tflite`, `v3_sick.q.tflite`, `v3_laugh.q.tflite`, `v3_baby.q.tflite`** (lines 159-194).

`TFLClassifier_3s_lmf_2L_025s` (`classifier/tfv3/...`):
- Input shape **[1, 239, 42, 2]**, output **2** (softmax 2-class). default I/O nodes `conv2d_1_input` / `dense_3/Softmax` (lines 47, 116).
- **Sample rate = 12000 Hz**, input length = **3.0 s** (lines 105-112).
- Features: `MelSpectrumFeature("LMS", 0.025, 0.0125, 42)` + `RelativeAmplitudeFeature("AMPL", 0.025, 0.0125)`. The two channels = LMS and AMPL tiled to 42 (`concatenateZAndFlatten(tileY(ampl,42))`, line 64).
- Output = `process[argmax]` if argmax≠0 (index 1 = positive), else 0 (lines 74-77).

V3 ensemble snore (`EnsembleSnoreClassifier.java`): 30-s buffer, mean of short classifier + `BreathFrequencyClassifier`. Thresholds by sensitivity:
- meanSnoreThreshold: sens1=0.2, sens2=0.1, sens3=0.05 (line 29).
- breathFreqThreshold: 0.035 / 0.025 / 0.015 (lines 31-35).
- V3 talk/laugh mean thresholds 0.2/0.1/0.05; sick 0.16/0.08/0.04; baby 0.2/0.1/0.05.

`cnn_mfcc_old.tflite` — referenced as the legacy/old MFCC CNN model (older snoring classifier path under `snoring/classifier/old/`); superseded by V3/V4.

### Port-to-Python note (sound/snore)
For **v4_model.q.tflite**: resample audio to 24 kHz, low-pass 6 kHz. Log-mel: Hamming frame = prevPow2(0.05·24000)=1024 samples, hop=0.0096·24000≈230, 64 mel bands, mel range 40–5000 Hz, power = mag²/N, log floor −30. Stack frames → [T,64], z-score whole array `(x-mean)/(std+1e-3)`, pad/truncate T to 1024 → tensor [1,1024,64,1]. Run TFLite → 5 logits [snore,talk,laugh,cough,baby]. Smooth each with moving avg(10); threshold per table. For **v3_*.q.tflite**: 12 kHz, 3 s, frame=prevPow2(0.025·12000)=256, hop=0.0125·12000=150, 42 mels, plus relative-amplitude channel tiled to 42 → [1,239,42,2], softmax2, take P(class=1).

### Global constants table (sound)
| Item | V4 | V3 |
|------|----|----|
| asset | v4_model.q.tflite | v3_{snore,talk,sick,laugh,baby}.q.tflite |
| sample rate | 24000 | 12000 |
| input length | ≥2 s (uses ~10 s buffer, pad 1024 frames) | 3.0 s |
| input shape | [1,1024,64,1] | [1,239,42,2] |
| outputs | 5 (softmax) | 2 (softmax) |
| frameSec / hopSec | 0.05 / 0.0096 | 0.025 / 0.0125 |
| mel bands | 64 | 42 |
| mel freq range | 40–5000 Hz | 40–5000 Hz |
| window | Hamming (0.54/0.46) | Hamming |
| log floor | −30 | −30 |
| normalization | z-score (std+0.001) | z-score + AMPL channel |
| smoothing | Moving.avg(10) | Moving.avg/mean(30) |
| event min gap | 30 s; antisnore 60 s | 30 s |
