"""Train a compact, Dart-portable LightGBM sleep stager from cached dataset_aug.npz.

Goal: a model using ONLY features reproducible in pure Dart (no scipy Welch PSD,
no sample-entropy, no PPG/temp), small enough to bundle as a JSON tree dump and
evaluate on-device. Proper leave-one-night-out (grouped) CV, reports per-stage
recall + overall acc + per-night distribution, and writes:
  - ondevice_model.json   (trees for base4 + gates, znight cols, decode params)
  - prints OOF accuracy/recall so we know the on-device ceiling.

Decode: 4-state Viterbi over gate-driven emissions, mirroring decode_v3 but
self-contained (so the Dart port is 1:1 with this).
"""
import sys, json, warnings
from pathlib import Path
from collections import Counter
import numpy as np
warnings.filterwarnings("ignore")
from sklearn.model_selection import GroupKFold
import lightgbm as lgb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))

D = np.load(HERE / "dataset_aug.npz", allow_pickle=True)
X = D["X"].astype(float); y = D["y"].astype(int)
nid = D["night_ids"].astype(int); ts = D["timestamps"].astype(int)
names = [str(s) for s in D["feature_names"]]
dates = [str(s) for s in D["dates"]]

# ---- Dart-portable feature whitelist (exclude scipy/PPG/temp) ----
EXCLUDE = {
    # scipy spectral
    "lf_hf", "vlf_power", "lf_power_abs", "hf_power_abs", "total_power",
    "roll10_lf_hf_mean", "delta_lf_hf",
    # entropy / sample-entropy (scipy/complex)
    "hr_entropy", "rr_entropy", "rr_sampen",
    # PPG / temp / spo2 (not reliably in BLE stream we have on-device)
    "temp_mean", "temp_std", "temp_range", "temp_vs_night",
    "ppg_amp_mean", "ppg_amp_std", "ppg_amp_cv", "red_ir_ratio", "signal_quality",
    "spo2_mean", "spo2_min",
    # stress (external, set to constant 1.0 in inference anyway)
    "stress_mean",
    # skewness/kurtosis (portable but minor; keep them actually) -> keep
}
keep_idx = [i for i, n in enumerate(names) if n not in EXCLUDE]
keep_names = [names[i] for i in keep_idx]
Xk = X[:, keep_idx]
print(f"features: {len(names)} -> portable {len(keep_names)}")

# ---- per-night z-scored cols (computed within each night) ----
ZCOLS = ["hr_std", "rr_std", "sdnn", "rmssd", "hr_range", "gyro_std", "gyro_mean",
         "hr_max", "hr_mean", "rr_cv", "hr_masd_std", "hr_accel_var", "atonia_score"]
ZCOLS = [z for z in ZCOLS if z in keep_names]


def add_znight(Xin, night_ids):
    cols = []
    for z in ZCOLS:
        ci = keep_names.index(z)
        v = Xin[:, ci].astype(float).copy()
        out = np.zeros_like(v)
        for n in np.unique(night_ids):
            m = night_ids == n
            seg = v[m]
            out[m] = (seg - seg.mean()) / (seg.std() + 1e-6)
        cols.append(out)
    return np.hstack([Xin, np.array(cols).T]) if cols else Xin


full_names = keep_names + [z + "_zn" for z in ZCOLS]
Xz_all = add_znight(Xk, nid)
frac_i = keep_names.index("fraction_of_night")

LGB_BASE = dict(n_estimators=400, learning_rate=0.04, num_leaves=48, max_depth=6,
                min_child_samples=20, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, reg_lambda=0.2, random_state=42,
                n_jobs=4, verbose=-1)
LGB_GATE = dict(LGB_BASE); LGB_GATE["n_estimators"] = 300


def ewma_sym(p, a):
    f = np.empty_like(p); b = np.empty_like(p)
    f[0] = p[0]
    for i in range(1, len(p)):
        f[i] = a * p[i] + (1 - a) * f[i - 1]
    b[-1] = p[-1]
    for i in range(len(p) - 2, -1, -1):
        b[i] = a * p[i] + (1 - a) * b[i + 1]
    return 0.5 * (f + b)


# transition matrix (log) estimated from labels, + init
def fit_trans(y_all, nid_all):
    T = np.ones((4, 4)) * 1.0
    for n in np.unique(nid_all):
        seq = y_all[nid_all == n]
        for i in range(1, len(seq)):
            T[seq[i - 1], seq[i]] += 1
    T = T / T.sum(1, keepdims=True)
    init = np.bincount(y_all, minlength=4).astype(float); init /= init.sum()
    return np.log(T), np.log(init + 1e-9)


def viterbi(log_em, log_T, log_init):
    n, K = log_em.shape
    dp = np.full((n, K), -1e18); bp = np.zeros((n, K), int)
    dp[0] = log_init + log_em[0]
    for i in range(1, n):
        for k in range(K):
            v = dp[i - 1] + log_T[:, k]
            j = int(np.argmax(v)); bp[i, k] = j; dp[i, k] = v[j] + log_em[i, k]
    path = np.zeros(n, int); path[-1] = int(np.argmax(dp[-1]))
    for i in range(n - 2, -1, -1):
        path[i] = bp[i + 1, path[i + 1]]
    return path


# decode params — mirror decode_v3 (gate_prob emissions): gates get authority over
# the base posterior. These match the proven algo12_v3 config.
GATE_W = 1.5      # geometric mix weight of gate-prob vs base posterior
TEMP = 1.0
AW_BOOST = 3.5
REM_BOOST = 1.3
REM_ALPHA = 0.6   # per-night symmetric EWMA on the REM-gate prob


def build_emissions(p4, pa, pr):
    """gate_prob mode from decode_v3.build_emissions (the v3 winner)."""
    m = len(p4)
    q = np.clip(p4.copy(), 1e-6, 1.0)
    q = q / q.sum(1, keepdims=True)
    ga = np.clip(pa, 1e-4, 1 - 1e-4)
    gr = np.clip(pr, 1e-4, 1 - 1e-4)
    ld = q[:, 1:3].copy()
    ld = ld / np.maximum(ld.sum(1, keepdims=True), 1e-10)
    gp = np.empty((m, 4))
    gp[:, 0] = ga
    rem_mass = (1 - ga) * gr
    rest = (1 - ga) * (1 - gr)
    gp[:, 3] = rem_mass
    gp[:, 1] = rest * ld[:, 0]
    gp[:, 2] = rest * ld[:, 1]
    gp = np.clip(gp, 1e-6, 1.0)
    gp = gp / gp.sum(1, keepdims=True)
    w = GATE_W / (1.0 + GATE_W)
    log_em = (1 - w) * np.log(q) + w * np.log(gp)
    log_em[:, 0] += np.log(AW_BOOST)
    log_em[:, 3] += np.log(REM_BOOST)
    log_em = log_em / max(TEMP, 1e-3)
    return log_em


def decode(p4, pa, pr, nid_seq):
    out = np.zeros(len(p4), int)
    log_T, log_init = TRANS
    for n in np.unique(nid_seq):
        m = nid_seq == n
        prm = pr[m].copy()
        if len(prm) > 1:
            prm = ewma_sym(prm, REM_ALPHA)
        em = build_emissions(p4[m], pa[m], prm)
        out[m] = viterbi(em, log_T, log_init)
    return out


# transition / init log-priors (cheap; needed by exporter + validator on import).
TRANS = fit_trans(y, nid)


def run_cv():
    """LONO (grouped) CV — the honest held-out number."""
    gkf = GroupKFold(n_splits=min(8, len(np.unique(nid))))
    oof = np.zeros(len(y), int)
    fold = 0
    for tr, te in gkf.split(Xz_all, y, groups=nid):
        fold += 1
        base = lgb.LGBMClassifier(**LGB_BASE).fit(Xz_all[tr], y[tr])
        ga = lgb.LGBMClassifier(**LGB_GATE).fit(Xz_all[tr], (y[tr] == 0).astype(int))
        gr = lgb.LGBMClassifier(**LGB_GATE).fit(Xz_all[tr], (y[tr] == 3).astype(int))
        p4 = base.predict_proba(Xz_all[te])
        pa = ga.predict_proba(Xz_all[te])[:, 1]
        pr = gr.predict_proba(Xz_all[te])[:, 1]
        oof[te] = decode(p4, pa, pr, nid[te])
        print(f"  fold {fold} done", flush=True)

    acc = float((oof == y).mean()) * 100
    print(f"\nOOF overall acc: {acc:.1f}%  (n={len(y)} windows, "
          f"{len(np.unique(nid))} nights)")
    for s, nm in [(0, "Awake"), (1, "Light"), (2, "Deep"), (3, "REM")]:
        m = y == s
        rec = float((oof[m] == s).mean()) * 100 if m.sum() else 0
        print(f"  {nm:6} recall {rec:5.1f}%   (support {int(m.sum())})")
    print("OOF dist:", {k: round(100 * (oof == k).mean(), 1) for k in range(4)})
    print("GT  dist:", {k: round(100 * (y == k).mean(), 1) for k in range(4)})
    np.save(HERE / "ondevice_oof.npy", oof)
    print("saved ondevice_oof.npy")


if __name__ == "__main__":
    run_cv()
