"""Production decode v2 — the tuned cascade from the 2026-06-15 decode search.

Lifts the winning generalized cascade (algo12_seq/exp_decode/search.py) into a
stable production module. Config in models/decode_v2.json (from best_decode.json).
Nested-CV verified: overall 73.1 -> 75.5, min-recall 70.8 -> 73.0, every stage up.

decode_night(p4, pa, pr, frac, cfg, lt_ld, li_ld, pos_prior) -> int labels
  p4 : (m,4) base 4-class posterior
  pa : (m,)  awake-gate P(awake)
  pr : (m,)  rem-gate P(rem)
  frac: (m,) fraction_of_night per window
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


# ── building blocks (mirror exp_decode/search.py, frozen) ──
def trans_ld(y, nid, self_mult=1.0):
    c = np.ones((2, 2)) * 0.1
    remap = {1: 0, 2: 1}
    for n in set(nid):
        s = [remap[v] for v in y[nid == n] if v in remap]
        for i in range(len(s) - 1):
            c[s[i], s[i + 1]] += 1
    t = c / c.sum(1, keepdims=True)
    for i in range(2):
        t[i, i] = min(0.985, t[i, i] * self_mult)
        t[i, 1 - i] = 1 - t[i, i]
    return np.log(np.clip(t, 1e-10, 1.0))


def log_init_ld(y):
    init = np.bincount([{1: 0, 2: 1}[v] for v in y if v in (1, 2)], minlength=2).astype(float)
    return np.log(np.clip(init / init.sum(), 1e-10, 1.0))


def build_pos_prior(y, frac, nbins=10):
    base = np.bincount(y, minlength=4) / len(y)
    prior = np.ones((nbins, 4))
    b = np.clip((frac * nbins).astype(int), 0, nbins - 1)
    for k in range(nbins):
        m = b == k
        if m.sum() > 20:
            pk = np.bincount(y[m], minlength=4) / m.sum()
            prior[k] = pk / np.maximum(base, 1e-6)
    return prior


def viterbi2(log_em, log_trans, log_init):
    T = log_em.shape[0]
    V = np.empty((T, 2)); bp = np.empty((T, 2), int)
    V[0] = log_init + log_em[0]
    t00, t10 = log_trans[0, 0], log_trans[1, 0]
    t01, t11 = log_trans[0, 1], log_trans[1, 1]
    for t in range(1, T):
        a, b = V[t - 1, 0], V[t - 1, 1]
        c0a, c0b = a + t00, b + t10
        if c0a >= c0b:
            V[t, 0] = c0a + log_em[t, 0]; bp[t, 0] = 0
        else:
            V[t, 0] = c0b + log_em[t, 0]; bp[t, 0] = 1
        c1a, c1b = a + t01, b + t11
        if c1a >= c1b:
            V[t, 1] = c1a + log_em[t, 1]; bp[t, 1] = 0
        else:
            V[t, 1] = c1b + log_em[t, 1]; bp[t, 1] = 1
    path = np.empty(T, int); path[-1] = 0 if V[-1, 0] >= V[-1, 1] else 1
    for t in range(T - 2, -1, -1):
        path[t] = bp[t + 1, path[t + 1]]
    return path


def context_blend(p, alpha, look):
    if alpha <= 0:
        return p
    p = p.copy()
    for i in range(1, len(p)):
        lo = max(0, i - look)
        p[i] = (1 - alpha) * p[i] + alpha * p[lo:i].mean(0)
    return p / np.maximum(p.sum(1, keepdims=True), 1e-10)


def floor_run(lab, val, mn):
    lab = list(lab); i = 0
    while i < len(lab):
        if lab[i] == val:
            j = i
            while j < len(lab) and lab[j] == val:
                j += 1
            if j - i < mn:
                bef = lab[i - 1] if i > 0 else (1 if val != 1 else 0)
                for k in range(i, j):
                    lab[k] = bef
            i = j
        else:
            i += 1
    return np.array(lab)


def bridge(seq, L, val):
    if L <= 0:
        return seq
    seq = seq.copy(); i = 0
    while i < len(seq):
        if seq[i] != val:
            j = i
            while j < len(seq) and seq[j] != val:
                j += 1
            if (j - i) <= L and i > 0 and j < len(seq) and seq[i - 1] == val and seq[j] == val:
                seq[i:j] = val
            i = j
        else:
            i += 1
    return seq


def zscore_night(p):
    mu, sd = p.mean(), p.std()
    if sd < 1e-6:
        return np.zeros_like(p)
    return (p - mu) / sd


# ── single-night decode (cfg = best_decode.json) ──
def decode_night(p4, pa, pr, frac, cfg, lt_ld, li_ld, pos_prior):
    m = len(p4)
    g = np.array([1.0, cfg["gain_l"], cfg["gain_d"], 1.0])
    nbins = pos_prior.shape[0]

    sa = zscore_night(pa) if cfg["adaptive_a"] else pa
    ta = cfg["za"] if cfg["adaptive_a"] else cfg["tau_a"]
    sr = zscore_night(pr) if cfg["adaptive_r"] else pr
    tr = cfg["zr"] if cfg["adaptive_r"] else cfg["tau_r"]

    if cfg["joint"]:
        ma, mr = sa - ta, sr - tr
        awake = (ma >= 0) & (ma >= mr)
        rem = (~awake) & (mr >= 0)
    else:
        awake = sa >= ta
        rem = (~awake) & (sr >= tr)

    out = np.full(m, -1)
    out[awake] = 0
    out[rem] = 3
    rest = out == -1
    if rest.any():
        ri = np.where(rest)[0]
        post = p4[ri][:, 1:3].copy()
        post = post / np.maximum(post.sum(1, keepdims=True), 1e-10)
        b = np.clip((frac[ri] * nbins).astype(int), 0, nbins - 1)
        pp = pos_prior[b][:, 1:3]
        post = post * (pp ** cfg["prior_alpha"])
        post = post * g[1:3]
        post = post / np.maximum(post.sum(1, keepdims=True), 1e-10)
        post = context_blend(post, cfg["blend_alpha"], cfg["blend_look"])
        path = viterbi2(np.log(np.clip(post, 1e-10, 1.0)), lt_ld, li_ld)
        for k, p in zip(ri, path):
            out[k] = 1 if p == 0 else 2

    out = floor_run(out, 2, cfg["deep_floor"])
    out = floor_run(out, 3, cfg["rem_floor"])
    if cfg["rem_bridge_L"]:
        out = bridge(out, cfg["rem_bridge_L"], 3)
    if cfg["bridge_L"]:
        out = bridge(out, cfg["bridge_L"], 0)
    return out


def load_cfg(path=None):
    p = Path(path) if path else HERE / "models" / "decode_v2.json"
    return json.load(open(p))
