# sleep_psg — device-agnostic sleep stager, validated against PSG

`sleep_v3`/`sleep_v4` learn the WHOOP hypnogram. Their ceiling is WHOOP itself.
This package trains on public data sets that have **wrist or ECG signals and a
sleep-lab (PSG) hypnogram from the same night**, so the reference is the lab, not
WHOOP. Our own WHOOP nights are a third data set (labels = WHOOP).

## Data

| Set | Signals used | Nights | Labels | Access |
|---|---|---:|---|---|
| `walch` — PhysioNet sleep-accel 1.0.0 | Apple Watch accel (→ 1 Hz magnitude), HR | 31 | PSG | open |
| `hmc` — PhysioNet hmc-sleep-staging 1.1 | PSG ECG → R-peaks → IBI (no wrist motion) | 151 | PSG (lights off → on) | open |
| `slpdb` — PhysioNet MIT-BIH Polysomnographic | PSG ECG → IBI | 16 | PSG (R&K) | open |
| `cinc18` — PhysioNet/CinC Challenge 2018 training | PSG ECG → IBI | 448 of 994 (prep still running) | PSG (AASM) | open |
| `psgwatch` — Univ. Warsaw, doi:10.58132/DCQYO1 | GENEActiv wrist accel | 37 | PSG (AASM, 20 s → 30 s) | open, CC BY |
| `newcastle` — Zenodo 1160410 | GENEActiv wrist accel (sleep-clinic patients) | 27 | PSG | open, CC BY |
| `aauwss` — Zenodo 16919071 | Empatica E4 wrist PPG → beats + accel | 13 | PSG (AASM) | open, CC BY |
| `whoop` — own strap | RR (up to 4/row), HR, XYZ accel (sleep_v4 decoder) | 78 | WHOOP hypnogram | private, never commit |

Stages: 0 awake, 1 light (N1+N2), 2 deep (N3), 3 REM. Epoch 30 s.

Raw downloads and conversion run on **dps** (home line has little bandwidth):
`dps:/mnt/10TB/psg/` (raw), `prep/` scripts, `run_prep.sh` (docker, `--cpus=1.2`),
output `dps:/mnt/10TB/psg/out/*.npz` (~20 MB total). Only `out/` comes home:
`rsync -a dps:/mnt/10TB/psg/out/ sleep_psg/data/compact/`.
PhysioNet open files are on `s3://physionet-open/<project>/<version>` (use
`aws s3 sync --no-sign-request`; the `wget -r` route is ~50× slower).

WHOOP: `python3 sleep_psg/prep/prep_whoop.py` (reads the unified DB + `algo12_seq/dataset_aug.npz`).

## Findings during the build

- WHOOP rows arrive every **2 s**, not 1 s. Beats carry the row clock, so beat
  adjacency is only a coarse gap test (< 3.5 s).
- The old importer columns `accelX/Y/Z`/`gyro` are mis-decoded (big-endian at the wrong
  offset). Correct: little-endian float32 XYZ from inner[37] (`sleep_v4/signals.read_rows`,
  found by the sleep_v4 thread). |a| median 1.34 → 1.00 g.
- Motion for every device = norm of the difference of consecutive XYZ vectors on a 2 s grid
  (arm rotation turns the vector at ~1 g). WHOOP motion wake AUC 0.57 (old columns) → 0.92.
- Clock alignment checked per set by motion wake AUC and ±1 h shifts (Newcastle: shift 0 best).
  AAUWSS annotation clock = local time (offset −1 h / −2 h found by matching aligned PPG in raw BVP).
- Breathing from RSA (peak frequency 0.12–0.45 Hz in the IBI series, its sharpness and
  variability) lifted every cardiac set (HMC 0.498 → 0.510, slpdb 0.37 → 0.42).
- More CinC 2018 nights help most on cardiac sets (HMC 0.510 → 0.551).
- Wearanize+ OA (130 people, E4 PPG + accel + PSG, Radboud repository) was unreachable
  on 2026-12-27 (data.ru.nl timeouts). Add it when the host answers.
- All features are robust-z-scored inside each night. This removes device scale
  (Apple g vs WHOOP gyro, ECG vs strap beat timing).

## Model

`featurize.py`: 54 sensor features per 30 s epoch in 3 groups (IBI-HRV + RSA breathing,
HR, motion) + 2 time features + 3 group masks = 57 inputs. `train.py`: BiGRU 3×128 over the
whole night, random crops of 720 epochs, modality dropout (each available group off with
p 0.3 per night, at least one group always kept). Class weights sqrt-inverse-frequency.
5 folds grouped by person (md5 of dataset:subject; slpdb a/b = one person), GPU.

Evaluation rules (after the independent review, see below):
- An epoch counts only if it has a label and at least one real sensor sample (beat, HR or
  motion) inside [t, t+30). Labelled epochs without any sample are excluded from loss,
  κ and TST, and counted per set (`scored_epochs_without_sensor_excluded`).
- TST error is per person (slpdb a/b parts summed first).
- WHOOP labels: majority of the WHOOP deep-dive seconds inside each 30 s epoch, on a
  gap-free grid from night start to night end (earlier versions duplicated 120 s window
  labels shifted by 30 s; those numbers were too high by ~1 pp).
- Cache key = content (name, size, mtime) of every compact file + featurizer source.

## Results (2026-12-27, out-of-fold)

κ = Cohen's kappa, 4 classes. TST = total sleep time, mean absolute error per person.
PSG rows = agreement with the sleep lab, people never seen in training.
`whoop` row = agreement with the WHOOP hypnogram, **one person**: folds split nights,
not people, so it is a personal night test, not a test on unseen people.
Staging is retrospective inside a known window (night bounds from the reference); it is
not an independent detection of sleep onset/offset from a whole day.

Same config, three training mixes (first run, 2×64 GRU, old gyro motion, before fixes):

| Trained on | Walch κ | HMC κ | WHOOP κ / acc |
|---|---|---|---|
| PSG only | 0.540 | 0.480 | 0.537 / 70.5 % |
| WHOOP only | 0.427 | 0.280 | 0.707 / 80.5 % |
| all three | 0.546 | 0.483 | 0.709 / 80.7 % |

Current `v8_fixed` (all 8 sets, 3×128, 60 epochs, 3 seeds, all review fixes):

| Set | persons | κ | acc | sleep/wake κ | TST MAE | TST within ±30 min | excluded epochs w/o sensor |
|---|---:|---:|---:|---:|---:|---:|---:|
| walch (Apple Watch HR+acc) | 31 | 0.601 | 74.5 % | 0.601 | 16.1 min | 81 % | 811 |
| aauwss (E4 PPG+acc) | 13 | 0.540 | 69.6 % | 0.553 | 22.3 min | 69 % | 315 |
| psgwatch (accel only) | 37 | 0.431 | 63.2 % | 0.616 | 31.4 min | 62 % | 0 |
| newcastle (accel, patients) | 27 | 0.216 | 45.3 % | 0.322 | 83.7 min | 48 % | 0 |
| hmc (ECG) | 149 | 0.563 | 71.1 % | 0.608 | 27.9 min | 70 % | 155 |
| cinc18 (ECG) | 614 | 0.517 | 71.1 % | 0.553 | 33.3 min | 63 % | 2967 |
| slpdb (ECG, apnea) | 16 | 0.491 | 70.8 % | 0.522 | 34.0 min | 56 % | 0 |
| **whoop (vs WHOOP, 1 person)** | 78 nights | **0.743** | **82.7 %** | 0.750 | **8.9 min** | **99 %** | 2989 |

HMC SN036/SN098 are dropped (ECG gives only 4–5 beats). PSGWatch has 5,167 unscored
epochs (PsgWatch-36: 765/944); those are -1 and not counted.

All runs: `results/*.json`. `score.py` ranks runs on the same test folds (0.5 × mean κ of
walch/psgwatch/aauwss + 0.5 × WHOOP κ); it is a model-selection aid, so the selected
config's numbers are slightly optimistic.

Reading:
- In the controlled first comparison (same config) a WHOOP-only model reaches κ 0.43 on
  Walch, PSG-only 0.54, both 0.55. Later gains (0.60) mix data, features and model size,
  so they are not caused by lab data alone.
- The PSG-only model agrees with WHOOP at κ 0.54. There is no paired WHOOP+PSG night, so
  this says nothing exact about WHOOP's own error against a lab.
- vs WHOOP labels this generic model (82.7 %) is below `sleep_v4` (86.9 %), which uses
  WHOOP-only optical bytes. Goal here = lab agreement on any device.
- SAND (open-source WHOOP app) states κ 0.43 on an unnamed public sleep-lab set.

## Independent review (2026-12-27, sleep_v4 thread, other model)

Found and fixed: WHOOP label shift/duplication, prediction timeline ≠ training timeline,
labelled epochs without sensor data counted, slpdb NUL tokens (slp41/45 lost), slpdb TST
per file instead of per person, name-only cache key, 10-IBI crash, motion-only nights could
lose their only modality. Still open: `sleep_v4/` (source of `signals.read_rows`) must be
committed for a clean checkout to import.

## Use

```
python3 sleep_psg/train.py --train walch,hmc,slpdb,psgwatch,newcastle,aauwss,cinc18,whoop \
    --epochs 60 --hidden 128 --layers 3 --seeds 5 --tag final --final-only --save-final
python3 sleep_psg/predict.py --start <unix> --end <unix> [--json out.json]
# -> total_sleep_min (measured epochs only), minutes per stage, no_data_min;
#    'unknown' when < 50 % of the window has sensor data
```
`models/` is gitignored (trained on private WHOOP nights). Rebuild with the command above.
Converters on dps: `prep/run_prep.sh`-style docker calls, see `prep/*.py` headers.

## Next

0. Finish CinC 2018 (dps tmux `psgprep2`, `out/cinc18_*`; 614/994 in v8), rsync, rerun v8 config + final.
0b. End-to-end test: detect the window (algo_sleepwindow) instead of using reference bounds.
1. DREAMT (Empatica wrist PPG + accel + PSG, ~100 people): PhysioNet credentialed
   access, needs the owner's account + DUA. Nearest match to WHOOP sensors.
2. MESA / SHHS / CFS via NSRR (thousands of nights, PPG/ECG + actigraphy): data request.
3. Larger model + pretraining on NSRR, fine-tune on DREAMT, adapt on WHOOP.
4. Self-supervised pretraining on unlabelled WHOOP nights (no subscription needed).
