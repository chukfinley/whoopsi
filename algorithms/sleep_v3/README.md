# sleep_v3 — clean raw-sensor sleep staging (HGB + GRU)

Rebuild of the WHOOP sleep-stage pipeline from **raw on-strap sensor rows only**
(`sensor_records`).  It does not read the WHOOP cloud/deep-dive stress curve at
prediction time.

## Why this exists — audit of the old algo12 pipeline

The old `algorithms/algo12_seq` / `algokit` feature path had several defects
that capped accuracy and created train/serve skew:

1. **Training-only leaked feature.** `stress_mean` was copied from WHOOP's own
   deep-dive sleep-stress graph into training windows; at inference it was
   hard-coded to `1.0`.  It had ~1% gain importance in the model, so the model
   was partly trained on a feature unavailable at prediction.
2. **Optical/raw features vanished at inference.** Training used
   `db_loader` (which decoded `ppg_amplitude`, `ppg_quality`, `red_led`,
   `ir_led`, `signal_conf` from `rawHex` and merged `whoop_capture.db` first),
   while `algokit.load_raw_night` omitted those columns entirely.  At scoring
   time they became zero/NaN.
3. **Half the 1 Hz rows were thrown away.** `build_training_data` and
   `HybridModel._windows` ran `df.iloc[::2]` whenever the median timestamp gap
   was < 1.5 s — dropping every second row and half of the beat intervals.
4. **Only `rr1Ms` was used.** `rr2Ms` / `rr3Ms` were ignored (rr2 is present on
   ~7% of rows, and up to 4 beats can ride in one packet).
5. **Bad 92-byte packets were mixed in.** ~2–3% of rows are a different packet
   format (184 hex chars, format B); the importer mis-decodes them as huge
   RR counts / garbage accel.  They were filtered out here.
6. **Headline was optimistic.** The cached `algo12_ctx` UI number (82.42% /
   κ 0.742) uses base posteriors from models trained on all 78 nights.  Its
   honest out-of-fold number is ~80.15% / κ 0.69.
7. `spo2Percent` is not a true blood-oxygen percentage (median ~64%); it is a
   raw optical channel.  It is still useful as a raw signal, but is not called
   SpO2 clinically here.

## What this pipeline does

* Reads the unified DB rows at full 1 Hz (no downsampling).
* Concatenates **all** valid RR intervals (`rr1Ms`+`rr2Ms`+`rr3Ms`) in row order,
  computes RMSSD/SDNN/pNN/Poincaré/sample entropy/spectral LF-HF from the actual
  beat sequence.
* Parses the raw 0x2F inner bytes from `rawHex` (55 selected optical/unknown
  bytes: 15,24,25,28–33,35,36,40,44,47,48,61,65,67,73,97–101,106,107) plus
  their per-window mean/std/min/max/range and key pair ratios.
* Uses accel/gyro movement, posture change, skin temperature, the raw
  `spo2Percent` channel, clock/cycle features, and per-night z-score/rank
  features (computed over the night's windows).
* Context features: lags +1..+3 and -1..-2, centred rolling mean/std at
  3/5/10/15/30/45 windows (1 window = 60 s; window width 120 s, stride 60 s),
  cumulative mean, deviation from 10-window rolling mean, for 22 key signals.
* Model: small `HistGradientBoostingClassifier` (400 trees, 48 leaves) on
  800 base+context features, plus a small bidirectional GRU (~150k params) on
  the 373 usable base features.  Final probability = 0.6·HGB + 0.4·GRU.
  Training uses night-grouped validation only; no night appears in both train
  and test.

## Results (78 nights, per-minute agreement with WHOOP hypnogram)

| model | validation | accuracy | kappa | min stage recall |
|---|---|---:|---:|---:|
| old feature set, LGBM (argmax) | 5-fold group | 76.57% | 0.6392 | 50.7% |
| clean features, LGBM | 5-fold group OOF | 83.23% | 0.7415 | 74.6% |
| clean features, GRU sequence | 5-fold group OOF | 81.32% | 0.7185 | 78.5% |
| clean features, LGBM+GRU (w=0.35) | 5-fold group OOF | **84.07%** | **0.7558** | 77.7% |
| clean features, HGB | GroupKFold(5) OOF | 83.50% | 0.7444 | 74.4% |
| clean features, HGB | forward last 15 nights | 84.63% | 0.7579 | 75.2% |
| clean features, GRU sequence | forward last 15 nights | 82.37% | 0.7300 | 78.4% |
| **clean features, HGB+GRU (w=0.40)** | **GroupKFold(5) OOF** | **84.33%** | **0.7589** | **77.7%** |
| **clean features, HGB+GRU (w=0.40)** | **forward last 15 nights** | **85.11%** | **0.7668** | **77.3%** |

Forward holdout = last 15 nights (2026-05-12 … 2026-05-27, 7,788 windows),
never seen in training.  OOF = GroupKFold(5) by night over 38,450 windows.

Stage recall for the forward HGB+GRU ensemble: awake 81.6%, light 85.8%,
deep 92.3%, REM 77.3%.  Its 5-fold OOF stage recall is awake 77.7%,
light 85.0%, deep 90.7%, REM 78.4%.  The old `algo12_ctx` claim was
79.85–80.15% OOF / κ 0.69; this is ~+4–5 pp accuracy and +0.07 kappa over it
on the same target.

## Caveats

* Labels are WHOOP's own hypnogram (not PSG).  The model copies WHOOP's stage
  decisions better; it is not proven to be more physiological than WHOOP.
* 78 nights, one wearer.  The forward holdout covers 15 nights in May.
* Context features look both backwards and forwards; this is retrospective
  scoring (after the night), not a causal real-time classifier.
* Input window is the WHOOP sleep window for these benchmarks; the existing
  `algo_sleepwindow` detects onset/offset with ~2 min median error when used
  in the app.
* Nights with very sparse capture (~60 rows per 120 s window, e.g.
  2026-04-11/14) still have lower accuracy (~63%); `hr_frac` exposes this.
* Early nights (Jan–Feb 2026) have empty `rawHex`, so optical-byte features are
  NaN; the model handles them, but they cannot benefit from those channels.

## Files / usage

* `features.py` — raw DB loader + per-window feature extraction.
* `context.py` — rolling/lag context features.
* `build_dataset.py` — builds `features_clean.npz` from raw DB + label grid.
* `train.py` — LGBM/HGB training, GroupKFold OOF and chronological holdout.
* `sequence.py`, `train_seq.py` — BiGRU model.
* `predict.py` — predict a night from raw DB:
  `python3 algorithms/sleep_v3/predict.py --start <unix> --end <unix>`
* `models/` — final `hgb.joblib`, `seq.pt`, `meta.json`.
