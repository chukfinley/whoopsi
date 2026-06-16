"""algo12_v2 — production cascade with the tuned decode (2026-06-15).

CascadeModelV2.predict(night_df, start_ts, end_ts) -> (timestamps, phases)
phases int 0=awake,1=light,2=deep,3=rem per 2-min window.

Pipeline: base4 (4-class) + awake-gate + rem-gate on the 137-feature set, then
the tuned cascade decode (decode_v2). Reuses HybridModel's feature windowing so
the feature build is identical to the shipped model. Nested-CV: 73.1->75.5 acc,
min-recall 70.8->73.0, every stage up vs the old cascade/hybrid.
"""
import sys, json
from pathlib import Path
import numpy as np
import joblib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from predict import HybridModel  # reuse _windows + _add_znight (identical feature build)
from algo5_ml.features import FEATURE_NAMES
from decode_v2 import decode_night

MODELS = HERE / "models"


class CascadeModelV2(HybridModel):
    def __init__(self):
        # don't call super().__init__ (it loads the hybrid models we don't use)
        self.base4 = joblib.load(MODELS / "base4.joblib")
        self.gate_a = joblib.load(MODELS / "gate_awake.joblib")
        self.gate_r = joblib.load(MODELS / "gate_rem.joblib")
        dec = np.load(MODELS / "decode_v2.npz")
        self.lt_ld, self.li_ld, self.pos_prior = dec["lt_ld"], dec["li_ld"], dec["pos_prior"]
        self.cfg = json.load(open(MODELS / "decode_v2.json"))
        self.meta = json.load(open(MODELS / "meta.json"))
        self.zcols = self.meta["znight_cols"]
        self._frac_i = FEATURE_NAMES.index("fraction_of_night")

    def predict(self, night_df, start_ts, end_ts):
        X115, Xaug, tss = self._windows(night_df, start_ts, end_ts)
        if len(tss) == 0:
            return np.array([]), np.array([])
        Xz = np.nan_to_num(self._add_znight(Xaug), nan=0.0, posinf=0.0, neginf=0.0)
        frac = np.nan_to_num(Xaug[:, self._frac_i], nan=0.0)
        p4 = self.base4.predict_proba(Xz)
        pa = self.gate_a.predict_proba(Xz)[:, 1]
        pr = self.gate_r.predict_proba(Xz)[:, 1]
        labels = decode_night(p4, pa, pr, frac, self.cfg, self.lt_ld, self.li_ld, self.pos_prior)
        return np.array(tss), np.array(labels)
