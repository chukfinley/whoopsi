"""Deeper/richer decode search — NEW knobs the first search (exp_decode/search.py)
lacked. Operates purely on cached OOF arrays (oof_v2.npz). NO retraining.

Anchor (OOF-tuned champion, best_decode.json):
  acc 75.49, min 73.4  (A74.1 L73.5 D82.8 R73.4)
Honest nested-CV champion: acc 75.46, min 73.0.

NEW knobs vs first search:
  CALIBRATION (cal_mode): 'none' | 'platt' | 'isotonic'
      fit a 1-D calibrator on pa (awake-vs-rest) and pr (rem-vs-rest among
      non-awake). In nested-CV this is fit on TRAIN folds only.
  PER-NIGHT QUANTILE gates (qa_mode/qr_mode):
      'global'   -> fixed tau (old behaviour)
      'quantile' -> per night, flag the top (target_a) fraction of windows as
                    awake by that night's gate-prob quantile, blended with a
                    global floor via q_blend. Same for REM.
      'z'        -> per-night z-score threshold (old adaptive)
  HYSTERESIS bridges (hys_*): enter/exit asymmetric thresholds for awake & rem
      runs decided by gate-prob margin, not just run length.
  MARGIN bridge (mbridge_*): fill a short non-awake run flanked by awake if the
      run's mean gate-margin stays below a cutoff (gate-prob-aware bridge).
  2-D JOINT logistic boundary (joint2d): learned logistic on (pa,pr) deciding
      awake/rem/other; coefficients fit on TRAIN (nested) or full OOF.
  3-STATE Viterbi (three_state): optional light/deep/rem Viterbi over the
      non-awake remainder instead of binary light/deep + separate REM gate.
  LD temperature (ld_temp): softmax temperature on light/deep emission.

Objective (same as first search): maximise overall accuracy subject to
min-per-class recall >= 0.70; prefer raising the minimum.
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent.parent))
sys.path.insert(0, str(ROOT / "exp_decode"))
import search as s  # reuse load, viterbi2, bridge, floor_run, recalls, build_pos_prior

from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

INT_TO_PHASE = s.INT_TO_PHASE


# ───────────────────────── calibration ─────────────────────────
def fit_calibrator(scores, labels, mode):
    """Return a function score->calibrated_prob. labels binary."""
    if mode == "none":
        return lambda x: x
    if mode == "platt":
        lr = LogisticRegression(C=1.0, solver="lbfgs")
        lr.fit(scores.reshape(-1, 1), labels)
        return lambda x: lr.predict_proba(x.reshape(-1, 1))[:, 1]
    if mode == "isotonic":
        ir = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        ir.fit(scores, labels)
        return lambda x: ir.predict(x)
    raise ValueError(mode)


def make_calibrators(P, cfg):
    """Fit awake & rem calibrators on this P (train-fold safe). Returns (fa, fr)."""
    y, pa, pr = P["y"], P["pa"], P["pr"]
    fa = fit_calibrator(pa, (y == 0).astype(int), cfg["cal_mode"])
    nonaw = y != 0
    if cfg["cal_mode"] == "none" or nonaw.sum() < 50:
        fr = fit_calibrator(pr, (y == 3).astype(int), cfg["cal_mode"])
    else:
        fr = fit_calibrator(pr[nonaw], (y[nonaw] == 3).astype(int), cfg["cal_mode"])
    return fa, fr


def fit_joint2d(P):
    """Logistic mapping (pa,pr)->[awake,rem,other] via two 1-vs-rest models.
    Returns (clf_a, clf_r)."""
    y, pa, pr = P["y"], P["pa"], P["pr"]
    Xf = np.column_stack([pa, pr, pa * pr, pa ** 2, pr ** 2])
    ca = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced")
    ca.fit(Xf, (y == 0).astype(int))
    cr = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced")
    cr.fit(Xf, (y == 3).astype(int))
    return ca, cr


# ───────────────────── per-night gate scoring ──────────────────
def night_gate(score_full, idx, mode, tau, target, q_blend, z_tau):
    """Return (per-window score on idx, per-window threshold on idx)."""
    sub = score_full[idx]
    if mode == "global":
        return sub, np.full(len(sub), tau)
    if mode == "z":
        mu, sd = sub.mean(), sub.std()
        if sd < 1e-6:
            zz = np.zeros_like(sub)
        else:
            zz = (sub - mu) / sd
        return zz, np.full(len(sub), z_tau)
    if mode == "quantile":
        # threshold so ~target fraction of this night exceeds it; blend with
        # a global tau floor so quiet nights don't over-flag.
        q = np.quantile(sub, 1.0 - target)
        thr = q_blend * q + (1 - q_blend) * tau
        return sub, np.full(len(sub), thr)
    raise ValueError(mode)


def context_blend(p, alpha, look):
    """Vectorized causal trailing-mean blend (matches search.context_blend:
    p[i] = (1-a)*p[i] + a*mean(p[max(0,i-look):i]))."""
    if alpha <= 0:
        return p
    n = len(p)
    if n < 2:
        return p
    csum = np.zeros((n + 1, p.shape[1]))
    np.cumsum(p, axis=0, out=csum[1:])
    i = np.arange(n)
    lo = np.maximum(0, i - look)
    cnt = np.maximum(i - lo, 1)
    trail = (csum[i] - csum[lo]) / cnt[:, None]
    out = (1 - alpha) * p + alpha * trail
    out[0] = p[0]  # i=0 has no trailing context
    return out / np.maximum(out.sum(1, keepdims=True), 1e-10)


def mbridge(seq, margin, L, mcut, val):
    """Fill a non-val run of length<=L flanked by val if its mean margin<mcut.
    margin is the per-window gate margin (score - thr) for `val`."""
    if L <= 0:
        return seq
    seq = seq.copy(); i = 0
    while i < len(seq):
        if seq[i] != val:
            j = i
            while j < len(seq) and seq[j] != val:
                j += 1
            if ((j - i) <= L and i > 0 and j < len(seq)
                    and seq[i - 1] == val and seq[j] == val
                    and margin[i:j].mean() < mcut):
                seq[i:j] = val
            i = j
        else:
            i += 1
    return seq


# ─────────────────── light/deep/rem 3-state Viterbi ────────────
def trans_ldr(y, nid):
    """3-state (light=0,deep=1,rem=2) transition log-matrix from labels."""
    remap = {1: 0, 2: 1, 3: 2}
    c = np.ones((3, 3)) * 0.1
    for n in set(nid):
        seq = [remap[v] for v in y[nid == n] if v in remap]
        for i in range(len(seq) - 1):
            c[seq[i], seq[i + 1]] += 1
    t = c / c.sum(1, keepdims=True)
    return np.log(np.clip(t, 1e-10, 1.0))


def init_ldr(y):
    remap = {1: 0, 2: 1, 3: 2}
    init = np.bincount([remap[v] for v in y if v in remap], minlength=3).astype(float)
    return np.log(np.clip(init / init.sum(), 1e-10, 1.0))


def viterbi3(log_em, log_trans, log_init):
    """Vectorized 3-state Viterbi (broadcast over the 3 target states)."""
    T = log_em.shape[0]
    V = np.empty((T, 3)); bp = np.empty((T, 3), int)
    V[0] = log_init + log_em[0]
    lt = log_trans  # (from, to)
    for t in range(1, T):
        cand = V[t - 1][:, None] + lt  # (from, to)
        bp[t] = cand.argmax(0)
        V[t] = cand[bp[t], np.arange(3)] + log_em[t]
    path = np.empty(T, int); path[-1] = int(V[-1].argmax())
    for t in range(T - 2, -1, -1):
        path[t] = bp[t + 1, path[t + 1]]
    return path


# ───────────────────────── main decode ─────────────────────────
def decode(P, cfg):
    y, frac = P["y"], P["frac"]
    p4, ts = P["p4"], P["ts"]
    pos_prior, lt_ld, li_ld = P["pos_prior"], P["lt_ld"], P["li_ld"]
    fa, fr = P["_fa"], P["_fr"]
    ca, cr = P.get("_ca"), P.get("_cr")
    pa_c = fa(P["pa"]); pr_c = fr(P["pr"])
    if cfg["joint2d"]:
        Xf = np.column_stack([P["pa"], P["pr"], P["pa"] * P["pr"],
                              P["pa"] ** 2, P["pr"] ** 2])
        pa_j = ca.predict_proba(Xf)[:, 1]
        pr_j = cr.predict_proba(Xf)[:, 1]

    pred = np.zeros(len(y), int)
    g = np.array([1.0, cfg["gain_l"], cfg["gain_d"], 1.0])
    nbins = pos_prior.shape[0]
    lt_ldr = P.get("_lt_ldr"); li_ldr = P.get("_li_ldr")

    for idx in P["night_order"]:
        m = len(idx)
        if cfg["joint2d"]:
            sa_full, sr_full = pa_j, pr_j
        else:
            sa_full, sr_full = pa_c, pr_c
        sa, ta = night_gate(sa_full, idx, cfg["qa_mode"], cfg["tau_a"],
                            cfg["target_a"], cfg["q_blend"], cfg["za"])
        sr, tr = night_gate(sr_full, idx, cfg["qr_mode"], cfg["tau_r"],
                            cfg["target_r"], cfg["q_blend"], cfg["zr"])
        ma = sa - ta
        mr = sr - tr
        if cfg["joint"]:
            awake = (ma >= 0) & (ma >= mr)
            rem = (~awake) & (mr >= 0)
        else:
            awake = ma >= 0
            rem = (~awake) & (mr >= 0)

        out = np.full(m, -1)
        out[awake] = 0
        out[rem] = 3
        rest = out == -1
        if cfg["three_state"]:
            # 3-state Viterbi over the WHOLE non-awake remainder (light/deep/rem)
            ri = np.where(~awake)[0]
            if len(ri):
                em = p4[idx[ri]][:, 1:4].copy()
                em = em / np.maximum(em.sum(1, keepdims=True), 1e-10)
                b = np.clip((frac[idx[ri]] * nbins).astype(int), 0, nbins - 1)
                pp = pos_prior[b][:, 1:4]
                em = em * (pp ** cfg["prior_alpha"])
                em = em * np.array([cfg["gain_l"], cfg["gain_d"], 1.0])
                if cfg["ld_temp"] != 1.0:
                    em = em ** (1.0 / cfg["ld_temp"])
                em = em / np.maximum(em.sum(1, keepdims=True), 1e-10)
                path = viterbi3(np.log(np.clip(em, 1e-10, 1.0)), lt_ldr, li_ldr)
                lab3 = np.array([1, 2, 3])[path]
                for k, lb in zip(ri, lab3):
                    out[k] = lb
        elif rest.any():
            ri = np.where(rest)[0]
            post = p4[idx[ri]][:, 1:3].copy()
            post = post / np.maximum(post.sum(1, keepdims=True), 1e-10)
            b = np.clip((frac[idx[ri]] * nbins).astype(int), 0, nbins - 1)
            pp = pos_prior[b][:, 1:3]
            post = post * (pp ** cfg["prior_alpha"])
            post = post * g[1:3]
            if cfg["ld_temp"] != 1.0:
                post = post ** (1.0 / cfg["ld_temp"])
            post = post / np.maximum(post.sum(1, keepdims=True), 1e-10)
            post = context_blend(post, cfg["blend_alpha"], cfg["blend_look"])
            path = s.viterbi2(np.log(np.clip(post, 1e-10, 1.0)), lt_ld, li_ld)
            for k, p in zip(ri, path):
                out[k] = 1 if p == 0 else 2

        # post-processing
        out = s.floor_run(out, 2, cfg["deep_floor"])
        out = s.floor_run(out, 3, cfg["rem_floor"])
        if cfg["rem_bridge_L"]:
            out = s.bridge(out, cfg["rem_bridge_L"], 3)
        # margin-aware awake bridge (hysteresis): bridge short non-awake runs
        # flanked by awake whose awake-margin stays modest (close to threshold)
        if cfg["mbridge_L"]:
            out = mbridge(out, ma, cfg["mbridge_L"], cfg["mbridge_cut"], 0)
        if cfg["bridge_L"]:
            out = s.bridge(out, cfg["bridge_L"], 0)
        pred[idx] = out
    return pred


def score(y, yp):
    r, _ = s.recalls(y, yp)
    acc = (y == yp).mean()
    mn = r.min()
    feasible = mn >= 0.70
    obj = mn + (0.5 * acc if feasible else 0.0)
    return obj, mn, acc, r


DEFAULT = dict(
    # gates
    tau_a=0.40, tau_r=0.40, za=1.0, zr=1.0,
    qa_mode="global", qr_mode="global",   # global|quantile|z
    target_a=0.10, target_r=0.22, q_blend=0.5,
    joint=False, joint2d=False,
    # calibration
    cal_mode="none",   # none|platt|isotonic
    # light/deep
    prior_alpha=0.6, blend_alpha=0.2, blend_look=3,
    ld_self=1.4, ld_temp=1.0, three_state=False,
    deep_floor=4, rem_floor=3, gain_l=1.0, gain_d=1.0,
    # bridges
    bridge_L=0, rem_bridge_L=0, mbridge_L=0, mbridge_cut=0.3,
)


def ld_counts(y, nid):
    """Raw light/deep transition counts (independent of self_mult), cached."""
    c = np.ones((2, 2)) * 0.1
    remap = {1: 0, 2: 1}
    for n in set(nid):
        s_ = [remap[v] for v in y[nid == n] if v in remap]
        for i in range(len(s_) - 1):
            c[s_[i], s_[i + 1]] += 1
    return c


def trans_ld_from_counts(c, self_mult):
    t = c / c.sum(1, keepdims=True)
    for i in range(2):
        t[i, i] = min(0.985, t[i, i] * self_mult)
        t[i, 1 - i] = 1 - t[i, i]
    return np.log(np.clip(t, 1e-10, 1.0))


def prep(P, cfg):
    """Attach trans matrices + calibrators + joint2d models (all from THIS P)."""
    P = dict(P)
    if "_ld_counts" not in P:
        P["_ld_counts"] = ld_counts(P["y"], P["nid"])
    P["lt_ld"] = trans_ld_from_counts(P["_ld_counts"], cfg["ld_self"])
    if cfg["three_state"]:
        P["_lt_ldr"] = trans_ldr(P["y"], P["nid"])
        P["_li_ldr"] = init_ldr(P["y"])
    cache = P.setdefault("_cal_cache", {})
    cm = cfg["cal_mode"]
    if cm not in cache:
        cache[cm] = make_calibrators(P, cfg)
    P["_fa"], P["_fr"] = cache[cm]
    if cfg["joint2d"]:
        if "_j2d" not in P:
            P["_j2d"] = fit_joint2d(P)
        P["_ca"], P["_cr"] = P["_j2d"]
    return P


def evaluate(Pbase, cfg, fit_P=None):
    """Decode Pbase with cfg. Calibrators/transitions fit on fit_P (defaults to
    Pbase). For honest nested-CV pass fit_P=train, Pbase=heldout."""
    src = fit_P if fit_P is not None else Pbase
    fit = prep(src, cfg)
    # transfer fitted objects onto the eval night structure
    Pe = dict(Pbase)
    for kk in ("lt_ld", "_lt_ldr", "_li_ldr", "_fa", "_fr", "_ca", "_cr"):
        if kk in fit:
            Pe[kk] = fit[kk]
        elif kk in Pe:
            del Pe[kk]
    if "_ca" not in Pe and cfg["joint2d"]:
        Pe["_ca"], Pe["_cr"] = fit["_ca"], fit["_cr"]
    yp = decode(Pe, cfg)
    return score(Pbase["y"], yp), yp


def make_P(y, nid, ts, frac, p4, pa, pr):
    night_order = [np.where(nid == n)[0][np.argsort(ts[np.where(nid == n)[0]])]
                   for n in sorted(set(nid))]
    return dict(y=y, nid=nid, ts=ts, frac=frac, p4=p4, pa=pa, pr=pr,
                pos_prior=s.build_pos_prior(y, frac), li_ld=s.log_init_ld(y),
                night_order=night_order, _ld_counts=ld_counts(y, nid),
                _cal_cache={})
