# exp_seq — Temporal sequence-model experiments for algo12

Goal: beat the v2 cascade champion (nested-CV, 78 nights):
Aw 73.0 / Li 73.2 / De 84.0 / REM 73.0, overall 75.5%, min-recall 73.0%.

All experiments use **honest GroupKFold(5) by `night_id`** (no leakage). Feature
scaling is fit on train only; per-night z-scoring is computed strictly within a
night (never crosses the train/test boundary). Run everything with
`OMP_NUM_THREADS=4`.

## Files
- `common.py` — data load, per-night z-scoring (mirrors `regen_gates.ZCOLS`),
  GroupKFold splits, scoring/report, the v2 baseline constants.
- `rnn_seq.py` — **BiGRU / BiLSTM** sequence model (PyTorch 2.11 CPU).
  Masked multi-night batching, focal OR class-weighted CE (protects Awake/REM),
  StandardScaler per fold. Emits per-window 4-class posteriors + a gate-blend
  variant. `--cell {gru,lstm} --hidden --layers --epochs --gamma --bs
  --awake-w --rem-w --deep-w --tag`.
- `gbm_context.py` — **GPU-free alternative**: LightGBM on features augmented
  with a +/-K temporal context window (concatenated, per night, ts-ordered).
  Optional light 4-state Viterbi smoothing. `--K --trees --leaves --viterbi`.
- `decode_on_seq.py` — **seq + gates hybrid**: takes any model's `*_proba.npz`
  and runs the production v2 cascade decode (`exp_decode/search.decode` with
  `models/decode_v2.json`) using the seq model's light/deep posterior, while
  Awake/REM are still hard-assigned by the OOF gates. This is the
  combine-emissions-with-gates idea.
- `summarize.py` — aggregates all `*_result.json` and tabulates vs v2.

## Repro
```bash
cd algorithms && source .venv/bin/activate
cd algo12_seq/exp_seq
OMP_NUM_THREADS=4 python3 -u gbm_context.py --K 2 --trees 250 --viterbi
OMP_NUM_THREADS=4 python3 -u rnn_seq.py --cell gru --hidden 96 --layers 2 --epochs 35
# combine the best seq emissions with the production gates:
OMP_NUM_THREADS=4 python3 decode_on_seq.py gbm_ctx_K2_proba.npz
OMP_NUM_THREADS=4 python3 decode_on_seq.py rnn_gru96_proba.npz
python3 summarize.py
```

## Results (honest GroupKFold(5) by night, 78 nights, 2026-06-16)

| model | A | L | D | R | overall | min-recall |
|---|---:|---:|---:|---:|---:|---:|
| **v2 cascade champion** | 73.0 | 73.2 | 84.0 | 73.0 | 75.50 | **73.0** |
| GBM-ctx K=1 (411 feats) argmax | 68.0 | 73.3 | 90.3 | 74.3 | **76.76** | 68.0 |
| GBM-ctx K=1 + v2 cascade gates (hybrid) | 74.3 | 72.4 | 86.0 | 73.4 | 75.62 | 72.4 |

**Verdict: the temporal-context model does NOT beat the cascade.**
- Plain argmax: best *overall* (76.76, +1.3pp) and big Deep gain (90.3 vs 84.0),
  but Awake collapses to 68% (min-recall -5pp) - the same rare-class starvation
  that motivated the gates.
- Gate-hybrid (seq emissions for light/deep, gates own Awake/REM): ties v2 on
  overall (75.62 vs 75.50) but min-recall 72.4 (-0.6pp). No improvement; clearly
  behind the v3 HSMM champion (76.9 / min 73.5, see `algorithms/CLAUDE.md`).

Matches the main-session conclusion ("seq = no win or starved"). The temporal
context's only real edge is Deep recall (86-90 vs 84); it costs Awake/Light, so
it is not a net win on min-recall.

The RNN (BiGRU) was built and runs but a single CPU fold is ~600-700s; full
5-fold (~50-60 min) kept getting reaped by the session task manager. Since the
context-GBM (a cheaper temporal model) already loses, the RNN is very unlikely
to win - the bottleneck is the 6.9%-Awake imbalance and 78-night ceiling, not
temporal capacity. For a definitive RNN number on a quiet box:
`python3 -u rnn_seq.py --cell gru --hidden 96 --epochs 35`.
