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

`featurize.py`: 51 features per epoch in 3 groups (IBI-HRV, HR, motion) + 2 time
features + 3 group masks. `train.py`: BiGRU (2×64) over the whole night, random
crops of 720 epochs, modality dropout (each group off with p 0.3 per night) so one
model works with ECG only, watch HR+motion, or full strap data. Class weights
sqrt-inverse-frequency. 5 folds grouped by subject, 3 seeds, GPU, ~1 min per run.

```
python3 sleep_psg/train.py --train walch,hmc,whoop --epochs 40 --seeds 3
```

## Results (2026-12-27, out-of-fold, subject never seen in training)

κ = Cohen's kappa, 4 classes. TST = total sleep time per night, mean absolute error.
PSG rows = agreement with the sleep lab. `whoop` row = agreement with the WHOOP hypnogram.

First run (walch+hmc+whoop, 2×64 GRU, gyro motion):

| Trained on | Walch κ | HMC κ | WHOOP κ / acc |
|---|---|---|---|
| PSG only | 0.540 | 0.480 | 0.537 / 70.5 % |
| WHOOP only | 0.427 | 0.280 | 0.707 / 80.5 % |
| all three | 0.546 | 0.483 | 0.709 / 80.7 % |

Current best `v7_h128` (all 8 sets, 3×128 BiGRU, 60 epochs, 3 seeds):

| Set | nights | κ | acc | sleep/wake κ | TST MAE | TST within ±30 min |
|---|---:|---:|---:|---:|---:|---:|
| walch (Apple Watch) | 31 | 0.590 | 73.8 % | 0.623 | 14.6 min | 90 % |
| aauwss (E4 PPG+acc) | 13 | 0.492 | 66.8 % | 0.527 | 28.8 min | 61 % |
| psgwatch (accel only) | 37 | 0.414 | 61.9 % | 0.612 | 33.7 min | 57 % |
| newcastle (accel, patients) | 27 | 0.235 | 46.7 % | 0.384 | 70.8 min | 44 % |
| hmc (ECG) | 151 | 0.551 | 70.3 % | 0.584 | 30.0 min | 69 % |
| cinc18 (ECG) | 448 | 0.513 | 70.9 % | 0.548 | 33.5 min | 65 % |
| slpdb (ECG, apnea) | 16 | 0.490 | 71.1 % | 0.504 | 31.5 min | 50 % |
| **whoop (vs WHOOP)** | 78 | **0.742** | **82.9 %** | 0.706 | **7.5 min** | **100 %** |

All runs: `results/*.json`; ranking with `python3 sleep_psg/score.py` (0.5 × mean κ of
walch/psgwatch/aauwss + 0.5 × WHOOP κ).

Reading:
- A model that only copies WHOOP reaches κ 0.43 against the lab on Walch; lab data lifts it
  to 0.59. The PSG-only model agrees with WHOOP at κ 0.54 — about WHOOP's own error vs a lab.
- vs WHOOP labels this generic model (82.9 %) is below `sleep_v4` (86.9 %), which uses
  WHOOP-only optical bytes. Goal here = lab agreement on any device.
- SAND (open-source WHOOP app) states κ 0.43 on an unnamed public sleep-lab set.

## Use

```
python3 sleep_psg/train.py --train walch,hmc,slpdb,psgwatch,newcastle,aauwss,cinc18,whoop \
    --epochs 60 --hidden 128 --layers 3 --seeds 5 --tag final --final-only --save-final
python3 sleep_psg/predict.py --start <unix> --end <unix>     # TST, minutes per stage, hypnogram
```
`models/` is gitignored (trained on private WHOOP nights). Rebuild with the command above.
Converters on dps: `prep/run_prep.sh`-style docker calls, see `prep/*.py` headers.

## Next

0. Finish CinC 2018 (dps tmux `psgprep2`, `out/cinc18_*`), rsync, rerun `v7_h128` + final.
1. DREAMT (Empatica wrist PPG + accel + PSG, ~100 people): PhysioNet credentialed
   access, needs the owner's account + DUA. Nearest match to WHOOP sensors.
2. MESA / SHHS / CFS via NSRR (thousands of nights, PPG/ECG + actigraphy): data request.
3. Larger model + pretraining on NSRR, fine-tune on DREAMT, adapt on WHOOP.
4. Self-supervised pretraining on unlabelled WHOOP nights (no subscription needed).
