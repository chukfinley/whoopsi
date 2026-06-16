"""Duration-aware decoders for the algo12 4-class sleep-stage problem.

Two decoders, both consuming the leakage-safe OOF arrays (oof_v2.npz):

  1. viterbi4   : standard 4-state Viterbi with gate-blended emissions
                  (geometric dwell baseline — the "no duration model" control).
  2. hsmm_decode: 4-state Hidden Semi-Markov Model. Explicit per-state dwell-time
                  distributions (NB or empirical histogram) + non-self transition
                  matrix + positional priors. Segmental Viterbi decode per night.

Emissions for BOTH are built by blending the base 4-class posterior p4 with the
awake-gate pa and rem-gate pr (the gates are calibrated stronger than p4's argmax
for awake/rem). All parameters fit on TRAIN nights only (no leakage); decode runs
per night.

Everything mirrors search.py conventions (label order 0=aw,1=light,2=deep,3=rem).
"""
import numpy as np

INT_TO_PHASE = {0: "awake", 1: "light", 2: "deep", 3: "rem"}
NEG = -1e9


# ─────────────────────────── parameter fitting ───────────────────────────
def fit_transition(y, night_order, eps=0.5):
    """4x4 transition counts -> row-normalized. For the HSMM we zero the diagonal
    (dwell handled by duration model) and renormalize; for plain Viterbi we keep it."""
    c = np.full((4, 4), eps)
    for idx in night_order:
        s = y[idx]
        for i in range(len(s) - 1):
            c[s[i], s[i + 1]] += 1
    return c


def trans_full(counts):
    t = counts / counts.sum(1, keepdims=True)
    return np.log(np.clip(t, 1e-10, 1.0))


def trans_nodiag(counts):
    """Transition among DIFFERENT states (segment->segment), diagonal removed."""
    c = counts.copy()
    np.fill_diagonal(c, 0.0)
    c += 1e-6
    t = c / c.sum(1, keepdims=True)
    return np.log(np.clip(t, 1e-10, 1.0))


def fit_init(y, night_order):
    c = np.full(4, 0.5)
    for idx in night_order:
        c[y[idx][0]] += 1
    return np.log(c / c.sum())


def fit_pos_prior(y, frac, nbins=10):
    base = np.bincount(y, minlength=4) / len(y)
    prior = np.ones((nbins, 4))
    b = np.clip((frac * nbins).astype(int), 0, nbins - 1)
    for k in range(nbins):
        m = b == k
        if m.sum() > 20:
            pk = np.bincount(y[m], minlength=4) / m.sum()
            prior[k] = pk / np.maximum(base, 1e-6)
    return prior


def bouts(seq):
    out = []
    i = 0
    while i < len(seq):
        j = i
        while j < len(seq) and seq[j] == seq[i]:
            j += 1
        out.append((int(seq[i]), j - i))
        i = j
    return out


def fit_duration_logpmf(y, night_order, Dmax, mode="nb", smooth=1.0):
    """Return logpmf[state, d] for d in 1..Dmax (index 0 unused).

    mode='nb'   : negative-binomial moment-matched per state, evaluated on 1..Dmax.
    mode='hist' : smoothed empirical histogram (Laplace), tail mass folded into Dmax.
    """
    from scipy.stats import nbinom
    durs = {k: [] for k in range(4)}
    for idx in night_order:
        for st, L in bouts(y[idx]):
            durs[st].append(L)
    logpmf = np.full((4, Dmax + 1), NEG)
    for k in range(4):
        a = np.array(durs[k]) if durs[k] else np.array([1])
        if mode == "nb":
            m, v = a.mean(), a.var()
            if v > m + 1e-6:
                p = m / v
                r = m * p / (1 - p)
            else:
                r, p = max(m, 1.0), 0.9
            d = np.arange(1, Dmax + 1)
            # NB on (d-1) counts of failures: support starts at 1
            pmf = nbinom.pmf(d - 1, r, p)
            pmf = pmf + 1e-9
            pmf = pmf / pmf.sum()
            logpmf[k, 1:] = np.log(pmf)
        else:  # hist
            h = np.bincount(np.clip(a, 1, Dmax), minlength=Dmax + 1).astype(float)
            h[1:] += smooth
            h[0] = 0
            h = h / h.sum()
            logpmf[k, 1:] = np.log(np.clip(h[1:], 1e-10, 1.0))
    return logpmf


# ─────────────────────────── emissions ───────────────────────────
def build_emissions(p4, pa, pr, gate_w, temp, adaptive_gate=False,
                    mode="blend", aw_boost=1.0, rem_boost=1.0):
    """Build a 4-class log-emission from base posterior p4 + gates pa, pr.

    p4    : (m,4) base 4-class posterior
    pa,pr : (m,) gate P(awake), P(rem)  (well-calibrated, stronger than p4 argmax)
    gate_w: weight on the gate evidence
    temp  : emission temperature (>1 softens, <1 sharpens)
    mode:
      'blend'      -> p4 + gate_w * gate_loglik (gates as soft multiplicative ev)
      'gate_prob'  -> construct a 4-prob from gates: awake=pa, rem=(1-pa)*pr,
                      light/deep split by p4's light:deep ratio over remainder,
                      then mix with raw p4 by gate_w. (gates get more authority)
    aw_boost, rem_boost : extra log-odds boost on awake / rem channels.
    """
    m = len(p4)
    q = np.clip(p4.copy(), 1e-6, 1.0)
    q = q / q.sum(1, keepdims=True)

    if adaptive_gate:
        def z(p):
            mu, sd = p.mean(), p.std()
            if sd < 1e-6:
                return np.full_like(p, 0.5)
            return 1.0 / (1.0 + np.exp(-(p - mu) / sd))
        ga, gr = z(pa), z(pr)
    else:
        ga, gr = pa, pr
    ga = np.clip(ga, 1e-4, 1 - 1e-4)
    gr = np.clip(gr, 1e-4, 1 - 1e-4)

    if mode == "gate_prob":
        # gate-driven 4-prob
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
        # geometric mix of p4 and gate-prob, weighted by gate_w
        w = gate_w / (1.0 + gate_w)
        log_em = (1 - w) * np.log(q) + w * np.log(gp)
    else:  # blend
        gate_ll = np.zeros((m, 4))
        gate_ll[:, 0] = np.log(ga)
        gate_ll[:, 3] = np.log(gr)
        nonrest = np.log(np.clip((1 - ga) * (1 - gr), 1e-6, 1.0))
        gate_ll[:, 1] = nonrest
        gate_ll[:, 2] = nonrest
        log_em = np.log(q) + gate_w * gate_ll

    log_em[:, 0] += np.log(max(aw_boost, 1e-6))
    log_em[:, 3] += np.log(max(rem_boost, 1e-6))
    log_em = log_em / max(temp, 1e-3)
    return log_em


def apply_pos_prior(log_em, frac, pos_prior, alpha):
    if alpha <= 0:
        return log_em
    nbins = pos_prior.shape[0]
    b = np.clip((frac * nbins).astype(int), 0, nbins - 1)
    return log_em + alpha * np.log(np.clip(pos_prior[b], 1e-6, 1e6))


# ─────────────────────────── standard 4-state Viterbi ───────────────────────────
def viterbi4(log_em, log_trans, log_init):
    T = log_em.shape[0]
    V = np.empty((T, 4)); bp = np.zeros((T, 4), int)
    V[0] = log_init + log_em[0]
    for t in range(1, T):
        for j in range(4):
            cand = V[t - 1] + log_trans[:, j]
            k = int(np.argmax(cand))
            V[t, j] = cand[k] + log_em[t, j]
            bp[t, j] = k
    path = np.empty(T, int); path[-1] = int(np.argmax(V[-1]))
    for t in range(T - 2, -1, -1):
        path[t] = bp[t + 1, path[t + 1]]
    return path


# ─────────────────────────── HSMM segmental Viterbi ───────────────────────────
def hsmm_decode(log_em, log_trans_nd, log_init, log_dur, Dmax, dur_w=1.0):
    """Explicit-duration HSMM Viterbi (segmental), vectorized over duration.

    States 0..3. Duration model log_dur[state, d], d in 1..Dmax. Transition
    log_trans_nd is between DIFFERENT states (no self). Emission log_em is
    per-window log-likelihood; a segment's emission score is the sum over its
    windows. dur_w scales the duration log-penalty.

    Complexity O(T * S * Dmax) but the d-loop is numpy-vectorized.
    """
    T, S = log_em.shape
    cum = np.zeros((T + 1, S))
    np.cumsum(log_em, axis=0, out=cum[1:])

    # prev_best_in[t, j] = best score of a path whose LAST completed segment ends
    #   at t and transitions INTO a new segment of state j next. = best[t] + trans[:,j]
    best = np.full((T, S), NEG)
    bp_state = np.full((T, S), -1, int)
    bp_start = np.full((T, S), -1, int)

    durw = dur_w * log_dur  # (S, Dmax+1)

    for t in range(T):
        dmax = min(Dmax, t + 1)
        d = np.arange(1, dmax + 1)
        starts = t - d + 1                       # (dmax,)
        for j in range(S):
            seg_em = cum[t + 1, j] - cum[starts, j]      # (dmax,)
            dsc = durw[j, 1:dmax + 1]                    # (dmax,)
            # predecessor score for each start
            pred = np.empty(dmax)
            pred_state = np.empty(dmax, int)
            # start==0 case -> init
            m0 = starts == 0
            if m0.any():
                pred[m0] = log_init[j]
                pred_state[m0] = -2
            mp = ~m0
            if mp.any():
                sidx = starts[mp] - 1                    # predecessor end positions
                cand = best[sidx] + log_trans_nd[:, j]   # (k, S)
                cand[:, j] = NEG                         # forbid self
                bi = np.argmax(cand, axis=1)
                pred[mp] = cand[np.arange(len(bi)), bi]
                pred_state[mp] = bi
            tot = pred + seg_em + dsc
            k = int(np.argmax(tot))
            best[t, j] = tot[k]
            bp_state[t, j] = pred_state[k]
            bp_start[t, j] = starts[k]

    j = int(np.argmax(best[T - 1]))
    path = np.empty(T, int)
    t = T - 1
    while t >= 0:
        start = bp_start[t, j]
        path[start:t + 1] = j
        prev = bp_state[t, j]
        if prev == -2 or start == 0:
            break
        j = prev
        t = start - 1
    return path


# ─────────────────────────── scoring ───────────────────────────
def recalls(yt, yp):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2, 3])
    r = np.array([cm[i, i] / cm[i].sum() if cm[i].sum() else 0.0 for i in range(4)])
    return r, cm


def objective(r, acc):
    mn = r.min()
    return mn + (0.5 * acc if mn >= 0.70 else 0.0)
