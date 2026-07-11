# exp_base — stronger base4 + gate learners feeding the v2 cascade

Goal: beat the v2 champion (nested-CV: Aw73.0/Li73.2/De84.0/REM73.0, overall
75.5, min-recall 73.0) by upgrading the EMISSIONS (base4 + awake/rem gates),
keeping the tuned v2 decode cascade.

## Pipeline (all honest GroupKFold-by-night, no leakage)
1. `common.py` — load dataset_aug.npz, add per-night z-scored ZCOLS (same lever
   as regen_gates.py), 5-fold GroupKFold OOF generators.
2. `sweep_gates.py awake|rem` — sweep LightGBM/XGBoost/HistGBT learners for each
   gate, maximize OOF one-vs-rest + vs-light AUC. Caches every candidate's OOF.
3. `sweep_base4.py` — same for the 4-class base, macro-AUC + light/deep AUC.
4. `build_and_eval.py` — pick best singles + soft-vote ensembles, run through the
   FROZEN v2 decode and a coord-ascent re-tune; report recalls vs v2.

## Files
- `gate_{awake,rem}_oof.npz` / `_results.json` — per-candidate OOF + AUCs
- `base4_oof.npz` / `base4_results.json`
- `eval_summary.json` — final comparison
- `oof_base_best.npz` — cached best emissions (p4, pa, pr + ensemble variants)

## Repro
```bash
cd algo12_seq/exp_base
OMP_NUM_THREADS=4 python3 sweep_gates.py awake
OMP_NUM_THREADS=4 python3 sweep_gates.py rem
OMP_NUM_THREADS=4 python3 sweep_base4.py
OMP_NUM_THREADS=4 python3 build_and_eval.py
```

## Libraries
LightGBM 4.6.0, XGBoost 3.2.0, sklearn HistGBT 1.8.0. CatBoost NOT installed.
