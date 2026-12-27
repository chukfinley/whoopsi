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
| `whoop` — own strap | RR (rr1-3), HR, gyro as motion | 78 | WHOOP hypnogram | private, never commit |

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
- WHOOP accel per row is near noise for sleep: wake AUC 0.57 (12 nights). The gyro
  channel gives 0.71, so the WHOOP motion slot uses gyro.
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

κ = Cohen's kappa, 4 classes. PSG rows = agreement with the sleep lab.

| Trained on | Walch (PSG) κ / acc | HMC (PSG) κ / acc | WHOOP nights (vs WHOOP) κ / acc |
|---|---|---|---|
| PSG only (walch+hmc) | 0.540 / 71.6 % | 0.480 / 63.9 % | 0.537 / 70.5 % |
| WHOOP only | 0.427 / 63.5 % | 0.280 / 53.2 % | 0.707 / 80.5 % |
| **all three** | **0.546 / 71.6 %** | **0.483 / 64.2 %** | **0.709 / 80.7 %** |

Stage recall, all-three model: Walch awake 55.5 / light 74.8 / deep 71.5 / REM 70.1 %;
HMC 62.0 / 63.1 / 69.6 / 63.1 %.

Reading:
- A model that only copies WHOOP reaches κ 0.43 against the lab on Walch. Training on
  PSG lifts that to 0.55. The lab data adds real physiology the WHOOP labels lack.
- The PSG-only model agrees with WHOOP at κ 0.54. That is the size of WHOOP's own
  error against a lab: WHOOP is not the truth.
- Adding WHOOP nights costs nothing on PSG and gives the WHOOP-domain fit.
- vs WHOOP labels this generic model (80.7 %) is below `sleep_v4` (86.9 %), which uses
  WHOOP-only raw optical bytes. Different goal: v4 = best WHOOP clone, this = best
  lab agreement.
- SAND (open-source WHOOP app) states κ 0.43 on "a public sleep-lab dataset"
  (data set not named). Walch κ 0.546 here is higher, but it is a fair comparison only
  on the same data set.

## Next

1. DREAMT (Empatica wrist PPG + accel + PSG, ~100 people): PhysioNet credentialed
   access, needs the owner's account + DUA. Nearest match to WHOOP sensors.
2. MESA / SHHS / CFS via NSRR (thousands of nights, PPG/ECG + actigraphy): data request.
3. Larger model + pretraining on NSRR, fine-tune on DREAMT, adapt on WHOOP.
4. Self-supervised pretraining on unlabelled WHOOP nights (no subscription needed).
