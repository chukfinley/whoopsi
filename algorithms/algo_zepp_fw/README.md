# algo_zepp_fw — Zepp/Amazfit FIRMWARE sleep-stager evaluation harness

Data pipeline + LONO evaluation harness to test the **reverse-engineered Zepp
band firmware** sleep-staging algorithm against Whoop ground-truth.

This targets the **firmware** stager, **not** the phone `libdataProcess.so` (which
is a proven dead passthrough — see project memory `project_zepp_native_sleep_algo`
and `algo_zepp/`). The firmware algorithm's debug logs reveal its inputs:

```
hrv_stress, hrv=%f, stress=%d, stress_sleep=%f
hrv_stress, pos=%d, all=%d, act_l=%d, act_h=%d
```

So its feature family is: **HRV** (from PPG beat-to-beat / RR intervals), **HR**,
and **motion activity** split into a low band (`act_l`) and a high band (`act_h`).
We build exactly those per-epoch features from our Whoop unified DB so the
recovered firmware algorithm can be plugged in and scored.

---

## Why we can do this now

Earlier Zepp work stalled because the phone `.so` just relayed device-computed
stages. The firmware algo instead consumes **raw HR + HRV + motion**, and our
unified DB has **real beat-to-beat RR intervals** (Whoop strap PPG, ~2026-01-28 →
present, 30-50% of records carry a valid RR1). That RR stream gives us the HRV
signal the firmware depends on — the exact input the phone `.so` lacked.

---

## Files

| File | Purpose |
|---|---|
| `build_features.py` | Per-epoch feature extractor → one parquet/CSV per night under `features/` |
| `eval_fw.py` | LONO harness: takes a `stage_fn`, reports accuracy / recall / precision / kappa / confusion matrix |
| `features/` | Output: `<date>_epoch<N>s.parquet` per night + `_index_epoch<N>s.csv` |

---

## Usage

```bash
cd algorithms
# 1. Build features (default 60 s epochs — firmware works at 1 sample/min)
OMP_NUM_THREADS=4 python3 -m algo_zepp_fw.build_features            # 60 s
python3 -m algo_zepp_fw.build_features --epoch 30                   # 30 s
python3 -m algo_zepp_fw.build_features --epoch 60 --csv             # also CSV

# 2. Run the placeholder LONO baseline (proves the harness end-to-end)
python3 -m algo_zepp_fw.eval_fw --epoch 60
```

---

## Epoch handling

- **Parameterizable**, default **60 s** (the firmware runs at 1 sample / minute,
  index 0 = local midnight per `algo_zepp/ZEPP_INPUT_SPEC.md`). `--epoch 30` is
  also supported for finer-grained experiments.
- Epochs tile the Whoop sleep window `[start_ts, end_ts]` (from the deep-dive
  header), stepping by `epoch_sec` (non-overlapping).
- An epoch is kept only if it has ≥ `0.20 × (epoch_sec / sample_interval)` sensor
  samples *and* at least one per-second ground-truth label in range.
- A night is kept only if it yields ≥ 50 epochs (same threshold as algo12) and
  has ≥ 1 epoch with usable RR/HRV.

---

## Feature schema (exact columns + units)

One row = one epoch. Columns:

| column | unit | meaning |
|---|---|---|
| `date` | str `YYYY-MM-DD` | night date (deep-dive key) |
| `epoch_idx` | int | epoch index within the night (0-based) |
| `epoch_start_ts` | unix seconds | start of the epoch |
| `epoch_sec` | seconds | epoch length (60 or 30) |
| `t_min` | minutes | minutes since sleep onset (firmware-style time base) |
| `n_samples` | count | sensor records inside this epoch |
| **HR** | | |
| `hr_mean` | bpm | mean HR (valid 30–220) — firmware `HR` input |
| `hr_std` | bpm | HR standard deviation |
| `hr_min` / `hr_max` | bpm | min / max HR |
| **HRV (from RR intervals)** | | the firmware `hrv=%f` family |
| `rr_rmssd` | ms | RMSSD — vagal tone, closest analogue to firmware `hrv` |
| `rr_sdnn` | ms | SDNN — overall RR variability |
| `rr_mean` | ms | mean RR interval |
| `rr_pnn50` | % | % of successive RR diffs > 50 ms |
| `rr_count` | count | beats pooled in this epoch (rr1+rr2) |
| **Motion / activity** | | the firmware `act_l` / `act_h` family |
| `gyro_mean` | device units | mean abs gyro magnitude (PRIMARY motion signal) |
| `gyro_p90` | device units | 90th-pct gyro (best sleep/wake separator on Whoop) |
| `gyro_max` | device units | max abs gyro |
| `gyro_std` | device units | gyro std |
| `act_l` | fraction 0–1 | fraction of samples with LOW motion (firmware `act_l`) |
| `act_h` | fraction 0–1 | fraction of samples with HIGH/gross motion (firmware `act_h`) |
| `accel_mv_mean` | g | mean accel movement \|accel\|−1g (SECONDARY) |
| `accel_mv_p90` | g | 90th-pct accel movement |
| `accel_mv_max` | g | max accel movement |
| **Label** | | |
| `stage_int` | int | Whoop GT stage: 0=awake, 1=light, 2=deep, 3=rem |
| `stage` | str | same, as `awake`/`light`/`deep`/`rem` |

### Motion thresholds (in `build_features.py`)
Gyro is the primary motion feature (on Whoop, gyro separates sleep/wake far better
than accel magnitude). `act_l` / `act_h` mirror the firmware's low/high activity
counts:
- `GYRO_LOW_THRESH  = 0.02` — below = essentially still
- `GYRO_HIGH_THRESH = 0.10` — above = clear gross movement / wake-like
- `act_l` = fraction of epoch samples with `LOW < gyro <= HIGH`
- `act_h` = fraction of epoch samples with `gyro > HIGH`

Tune these once the firmware's real activity-binning is recovered.

### Ground-truth alignment
Identical to `algo5_ml`/`algo12`: per-second Whoop labels (deep-dive
`heart_rate_zones` → `PHASE_MAP`) are majority-voted within each epoch. This makes
the labels directly comparable to the existing classifiers.

---

## Usable nights / data gaps (honest)

- RR intervals exist **2026-01-28 → present**; nights before that have HR+motion
  but **no HRV** and are skipped (the firmware algo needs HRV).
- **Nights skipped because there is no Whoop deep-dive ground truth** are the large
  majority (419 of 499 candidate sensor dates at 60 s) — we only have ~80 nights
  with both sensor coverage *and* GT in the RR-covered range.
- Build output (this run):
  - **60 s epochs:** **80 usable nights, 39,019 epochs**, 100% with HRV (rr≥2).
  - **30 s epochs:** **81 usable nights, 75,041 epochs**, 100% with HRV.
- "100% with HRV" means *every kept epoch* pooled ≥2 beats; it does **not** mean
  every original sensor record had RR (only ~30-50% do). Pooling rr1+rr2 across a
  60 s epoch with ~30-60 records is enough to clear the ≥2-beat bar almost always.
  RMSSD/SDNN quality still varies with per-epoch beat count (`rr_count`) — filter
  on `rr_count` if you need high-confidence HRV.
- Per-night class balance is logged in `features/_index_epoch<N>s.csv`
  (awake/light/deep/rem epoch counts + RR coverage).

---

## How to plug in the recovered firmware algorithm

`eval_fw.run_lono(nights, stage_fn)` accepts any callable:

```python
def stage_fn(train_nights: list[pd.DataFrame], test_night: pd.DataFrame) -> np.ndarray:
    # return one int per epoch of test_night, 0=awake 1=light 2=deep 3=rem
    ...
```

- For a **stateless rule** (e.g. the ported firmware C logic), ignore
  `train_nights` and map each epoch's `hr_mean` / `rr_rmssd` / `act_l` / `act_h`
  through the recovered algorithm. This is the expected shape for the firmware
  port — it carries its own internal state across epochs, no training needed.
- For a **learned model**, fit on `train_nights` and predict `test_night` (true
  leave-one-night-out).

Then:

```python
from algo_zepp_fw.eval_fw import load_nights, run_lono
nights = load_nights(60)
run_lono(nights, my_firmware_stage_fn)
```

The reported metrics (overall accuracy, per-stage recall/precision, Cohen's kappa,
confusion matrix) use the **same definitions and stage convention as algo12**, so
the firmware number is directly comparable to the algo12 champion (76.9% LONO).

### Placeholder baseline (sanity check only)
`eval_fw.placeholder_stage_fn` is a naive stateless HR+RMSSD+motion threshold rule
that exists ONLY to prove the harness runs end-to-end. Its LONO baseline is
**34.6% / kappa ≈ 0.00** at 60 s — i.e. barely better than Light-majority guessing.
It is **not** the firmware algorithm and is not meant to be competitive; replace it
with the recovered firmware logic.
