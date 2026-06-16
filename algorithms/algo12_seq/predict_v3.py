"""algo12_v3 — production decoder = 4-state Viterbi over gate-driven emissions
(HSMM-search winner) + per-night EWMA-smoothed REM gate. Replaces the v2 cascade.

CascadeModelV3.predict(night_df, start_ts, end_ts) -> (timestamps, phases int).
Full-OOF 76.90 / min 73.5 / REM 77.0 (v2: 75.49 / 73.4 / 73.4). HSMM part
nested-CV verified at 76.80 / 73.5.
"""
import sys, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from predict_v2 import CascadeModelV2  # reuse model loading + feature windowing
import decode_v3 as H

MODELS = HERE / "models"


def _ewma_sym(p, alpha):
    f = np.empty_like(p); b = np.empty_like(p)
    f[0] = p[0]
    for i in range(1, len(p)):
        f[i] = alpha * p[i] + (1 - alpha) * f[i - 1]
    b[-1] = p[-1]
    for i in range(len(p) - 2, -1, -1):
        b[i] = alpha * p[i] + (1 - alpha) * b[i + 1]
    return 0.5 * (f + b)


class CascadeModelV3(CascadeModelV2):
    def __init__(self):
        super().__init__()  # loads base4 + gate_awake + gate_rem + zcols + frac index
        self.cfg = json.load(open(MODELS / "decode_v3.json"))
        fp = np.load(MODELS / "decode_v3.npz")
        self.log_trans_full = fp["log_trans_full"]
        self.log_init = fp["log_init"]
        self.pos_prior = fp["pos_prior"]

    def predict(self, night_df, start_ts, end_ts):
        X115, Xaug, tss = self._windows(night_df, start_ts, end_ts)
        if len(tss) == 0:
            return np.array([]), np.array([])
        Xz = np.nan_to_num(self._add_znight(Xaug), nan=0.0, posinf=0.0, neginf=0.0)
        frac = np.nan_to_num(Xaug[:, self._frac_i], nan=0.0)
        p4 = self.base4.predict_proba(Xz)
        pa = self.gate_a.predict_proba(Xz)[:, 1]
        pr = self.gate_r.predict_proba(Xz)[:, 1]
        a = self.cfg.get("rem_smooth_alpha", 0.0)
        if a > 0 and len(pr) > 1:
            pr = _ewma_sym(pr, a)
        c = self.cfg
        log_em = H.build_emissions(p4, pa, pr, c["gate_w"], c["temp"], c["adaptive_gate"],
                                   mode=c["em_mode"], aw_boost=c["aw_boost"], rem_boost=c["rem_boost"])
        log_em = H.apply_pos_prior(log_em, frac, self.pos_prior, c["prior_alpha"])
        labels = H.viterbi4(log_em, self.log_trans_full, self.log_init)
        return np.array(tss), np.array(labels)
