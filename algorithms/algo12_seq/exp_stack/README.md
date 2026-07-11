# exp_stack — Stacking meta-learner over diverse OOF base predictors

Stacked generalization to beat the algo12_v2 cascade champion
(honest nested-CV GroupKFold-by-night, 78 nights):
**Aw 73.0 / Li 73.2 / De 84.0 / REM 73.0, overall 75.5%, min-recall 73.0%.**

## Base predictors stacked (all OUT-OF-FOLD, verified)

| Array | Type | OOF mechanism |
|---|---|---|
| `oof_v2.npz` p4 | 4-class proba | GroupKFold(5), per-night z-scored feats (`regen_gates.py`) |
| `oof_v2.npz` pa | awake-gate proba | GroupKFold(5) |
| `oof_v2.npz` pr | rem-gate proba | GroupKFold(5) |
| `oof_best_aug.npz` p4 | alt 4-class proba | GroupKFold(5) base |
| `algo5_pred.npy` | hard 0..3 | GroupKFold(5) HistGBT+Viterbi (`algo5_predict.py`) |
| `hybrid_pred.npy` | hard 0..3 | deterministic fn of algo5 + oof_v2 gates → OOF |
| `sleepecg_3c.npy` | hard 3-class | pretrained external (wrn-gru-mesa), never fit on our data |

**Verification:** `dataset.npz` (where algo5/hybrid/sleepecg were built) and
`dataset_aug.npz` (where oof_v2 was built) have *identical* row order — y,
night_ids, timestamps all `np.array_equal` True. So every array aligns to the
same 38,450 windows / 78 nights. No in-sample array was used.

## Pipeline (repro)

```bash
cd algorithms/algo12_seq/exp_stack
OMP_NUM_THREADS=4 python3 build_meta.py        # 2nd-level OOF meta-probs + full-data models
OMP_NUM_THREADS=4 python3 decode_stack.py      # decode comparison (OOF-tuned, optimistic)
OMP_NUM_THREADS=4 python3 nested_stack.py pmeta_lr   # HONEST nested-CV (apples-to-apples vs v2)
```

`build_meta.py` trains the meta-learner with an inner GroupKFold(5) on the base
OOF arrays, so its output (`meta_oof.npz`) is itself a proper second-level OOF
prediction (stacked generalization). `nested_stack.py` removes the only
remaining optimism (decode-threshold tuning) exactly like
`exp_decode/nested_cv.py` did for v2.

## Artifacts
- `meta_oof.npz` — pmeta_lr, pmeta_lgb (second-level OOF 4-class probs)
- `models/meta_models.joblib` — full-data scaler + LR + LGB + feat names
- `lr_importances.json`, `lgb_importances.json` — who it trusts per class
- `stack_decode_results.json` — OOF-tuned decode recalls
- `nested_stack_pmeta_*.json` — HONEST per-class recalls (the headline)
