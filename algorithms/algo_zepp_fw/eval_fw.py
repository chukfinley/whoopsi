"""Leave-One-Night-Out (LONO) evaluation harness for the reverse-engineered
Zepp/Amazfit firmware sleep stager.

Takes any callable `stage_fn(features_df) -> array of per-epoch stage ints` and
scores it against Whoop ground-truth, night-by-night, then reports the SAME
metrics algo12's eval reports so the numbers are directly comparable:

  * overall 4-stage accuracy
  * per-stage recall + precision (Awake / Light / Deep / REM)
  * Cohen's kappa
  * confusion matrix (rows = ground truth, cols = predicted)

Stage int convention is identical to algo5/algo12:
    0=awake, 1=light, 2=deep, 3=rem   (PHASE_TO_INT)

The harness is "LONO" in the supervised sense: for a learned stage_fn it would
fit on N-1 nights and predict the held-out night. The default placeholder
stage_fn is a stateless HR+motion threshold rule (no fitting needed), so it gets
the same held-out treatment trivially — it just proves the harness runs
end-to-end and prints a baseline. Drop in the recovered firmware algorithm as
`stage_fn` to get its real LONO number.

Run:
    cd algorithms && python3 -m algo_zepp_fw.eval_fw                 # 60 s features
    cd algorithms && python3 -m algo_zepp_fw.eval_fw --epoch 30
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parent.parent))
from algo5_ml.features import INT_TO_PHASE                            # noqa: E402

FEATURES_DIR = _THIS.parent / "features"
STAGES = [0, 1, 2, 3]
STAGE_NAMES = [INT_TO_PHASE[i].capitalize() for i in STAGES]  # Awake/Light/Deep/Rem


# --------------------------------------------------------------------------------
def load_nights(epoch_sec: int) -> list[pd.DataFrame]:
    files = sorted(glob.glob(str(FEATURES_DIR / f"*_epoch{epoch_sec}s.parquet")))
    return [pd.read_parquet(f) for f in files]


# --------------------------------------------------------------------------------
# Metrics — replicated to match algo12's reporting exactly.
def cohen_kappa(y_true: np.ndarray, y_pred: np.ndarray, labels=STAGES) -> float:
    cm = confusion_matrix(y_true, y_pred, labels)
    n = cm.sum()
    if n == 0:
        return float("nan")
    po = np.trace(cm) / n
    row = cm.sum(axis=1) / n
    col = cm.sum(axis=0) / n
    pe = float(np.sum(row * col))
    if pe == 1.0:
        return 1.0
    return (po - pe) / (1.0 - pe)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels=STAGES) -> np.ndarray:
    idx = {l: i for i, l in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            cm[idx[t], idx[p]] += 1
    return cm


def per_stage_recall_precision(cm: np.ndarray):
    recall, precision = {}, {}
    for i, lbl in enumerate(STAGES):
        tp = cm[i, i]
        support = cm[i, :].sum()
        pred = cm[:, i].sum()
        recall[lbl] = tp / support if support else float("nan")
        precision[lbl] = tp / pred if pred else float("nan")
    return recall, precision


# --------------------------------------------------------------------------------
def run_lono(nights: list[pd.DataFrame], stage_fn, verbose=True):
    """Leave-one-night-out. `stage_fn(train_nights, test_night_df)` -> pred ints.

    For a stateless rule, stage_fn ignores `train_nights`. For a learned model it
    fits on train_nights and predicts test_night_df.
    """
    all_true, all_pred = [], []
    per_night_acc = []
    for i in range(len(nights)):
        test = nights[i]
        train = [nights[j] for j in range(len(nights)) if j != i]
        pred = np.asarray(stage_fn(train, test), dtype=int)
        true = test["stage_int"].to_numpy(dtype=int)
        if len(pred) != len(true):
            raise ValueError(f"stage_fn returned {len(pred)} preds for {len(true)} epochs "
                             f"(night {test['date'].iloc[0]})")
        all_true.append(true)
        all_pred.append(pred)
        per_night_acc.append(float(np.mean(pred == true)))

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)

    cm = confusion_matrix(y_true, y_pred)
    overall = float(np.mean(y_true == y_pred))
    recall, precision = per_stage_recall_precision(cm)
    kappa = cohen_kappa(y_true, y_pred)

    if verbose:
        print("\n" + "=" * 60)
        print(f"LONO results — {len(nights)} nights, {len(y_true)} epochs")
        print("=" * 60)
        print(f"Overall 4-stage accuracy : {overall*100:.2f}%")
        print(f"Cohen's kappa            : {kappa:.3f}")
        print(f"Mean per-night accuracy  : {np.mean(per_night_acc)*100:.2f}% "
              f"(± {np.std(per_night_acc)*100:.1f})")
        print("\nPer-stage:")
        print(f"  {'stage':<7}{'recall':>9}{'precision':>11}{'support':>9}")
        for i, lbl in enumerate(STAGES):
            sup = int(cm[i, :].sum())
            print(f"  {STAGE_NAMES[i]:<7}{recall[lbl]*100:>8.1f}%"
                  f"{precision[lbl]*100:>10.1f}%{sup:>9}")
        print("\nConfusion matrix (rows=GT, cols=pred):")
        hdr = "       " + "".join(f"{n:>8}" for n in STAGE_NAMES)
        print(hdr)
        for i in range(len(STAGES)):
            print(f"  {STAGE_NAMES[i]:<5}" + "".join(f"{cm[i, j]:>8}" for j in range(len(STAGES))))
        print("=" * 60)

    return dict(overall=overall, kappa=kappa, recall=recall,
                precision=precision, confusion=cm,
                per_night_acc=per_night_acc)


# --------------------------------------------------------------------------------
# Placeholder stage_fn — a simple, stateless HR + motion threshold rule. NOT the
# firmware algorithm; just enough to prove the harness runs and give a baseline.
def placeholder_stage_fn(train_nights, test_night: pd.DataFrame) -> np.ndarray:
    """Naive per-night-relative rule (0=awake,1=light,2=deep,3=rem):
      * gross motion (act_h high) or HR well above night-median -> Awake
      * low HR + high HRV (RMSSD) -> Deep
      * elevated HR + low HRV, still -> REM
      * otherwise -> Light
    Uses only HR, RMSSD and motion — exactly the firmware's input family.
    """
    d = test_night
    hr = d["hr_mean"].to_numpy(dtype=float)
    rmssd = d["rr_rmssd"].to_numpy(dtype=float)
    act_h = d["act_h"].to_numpy(dtype=float)

    hr_valid = hr[np.isfinite(hr)]
    hr_med = np.nanmedian(hr_valid) if len(hr_valid) else 60.0
    rm_valid = rmssd[np.isfinite(rmssd)]
    rm_med = np.nanmedian(rm_valid) if len(rm_valid) else 40.0

    pred = np.full(len(d), 1, dtype=int)  # default Light
    for i in range(len(d)):
        h = hr[i] if np.isfinite(hr[i]) else hr_med
        r = rmssd[i] if np.isfinite(rmssd[i]) else rm_med
        a = act_h[i] if np.isfinite(act_h[i]) else 0.0
        if a > 0.05 or h > hr_med + 6:
            pred[i] = 0          # Awake
        elif h < hr_med - 2 and r > rm_med:
            pred[i] = 2          # Deep
        elif h > hr_med + 1 and r < rm_med:
            pred[i] = 3          # REM
        else:
            pred[i] = 1          # Light
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoch", type=int, default=60)
    args = ap.parse_args()

    nights = load_nights(args.epoch)
    if not nights:
        print(f"No feature files for epoch={args.epoch}s in {FEATURES_DIR}.\n"
              f"Run: python3 -m algo_zepp_fw.build_features --epoch {args.epoch}")
        return
    print(f"Loaded {len(nights)} nights (epoch={args.epoch}s). "
          f"Running placeholder LONO baseline ...")
    run_lono(nights, placeholder_stage_fn)


if __name__ == "__main__":
    main()
