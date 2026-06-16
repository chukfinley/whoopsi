# Algorithms — Change Log

Running log of what we changed and **why it made the model better**. Newest first.
Numbers are honest cross-validation (GroupKFold-by-night, 78 nights / 38,450 windows)
unless marked OOF (full out-of-fold, mildly optimistic) or in-sample (dashboard only).
Verify current state in `CLAUDE.md` (canonical) before quoting.

---

## 2026-06-16 — algo12_v3: HSMM-style decoder + REM-gate smoothing  (CHAMPION)

**Result:** overall **76.9% OOF** (HSMM part nested-CV 76.80) · min-recall **73.5** ·
Awake 73.9 / Light 73.5 / Deep 85.8 / **REM 77.0**. vs v2: **+1.4pp overall, +3.6pp REM**.

**What changed (decode only — no model retraining):**
1. Replaced the v2 cascade (hard awake→rem assignment, then a 2-state light/deep
   Viterbi patched with bridges + duration floors) with a single principled
   **4-state Viterbi over gate-driven emissions** (`em_mode=gate_prob`): the binary
   awake/REM gates (AUC 0.91 / 0.92) get authority over the base 4-class posterior,
   with `aw_boost=3.5`, `rem_boost=1.3`. Soft gate-emissions beat the cascade's hard
   threshold-gating — this is the bulk of the win.
2. **Per-night symmetric EWMA smoothing of the REM-gate probability** (`alpha=0.5`)
   before decoding. REM occurs in late-night bouts; smoothing along the night lifts
   REM recall ~+3pp without sinking Light. Stacks on top of (1).

**Why it works:** the gates already separate the rare classes far better than a
4-class argmax; the old cascade threw that signal away with hard thresholds + many
hand-tuned bridge/floor knobs (which also overfit ~0.4pp). A clean 4-state Viterbi
with the gates as soft emissions is both simpler and stronger.

**How we found it:** a 10-sub-agent search (one avenue each) against the v2 baseline.
Only **two** avenues beat v2 and they **stack** → v3:
- HSMM/4-state-Viterbi decoder (`exp_hsmm/`)
- REM-gate EWMA smoothing (`exp_rem/`)

**Negative results (do not re-try without new data):**
- **More training data — impossible.** 78 nights is a hard sensor-coverage ceiling;
  the ~21 rejected deep_dive nights are degenerate (band not worn, or the labelled
  window points at daytime). `exp_data2/`.
- **Explicit HSMM duration modelling adds nothing** over the geometric-dwell 4-state
  Viterbi (+0.05pp) — the self-transition + strong emissions already capture dwell
  structure. So v3 uses plain `viterbi4`, not the full HSMM (300× faster, same score).
- **Stacking** algo5+v1+base4 OOF predictions: overall ties v2 but min-recall 71.7 < 73. `exp_stack/`.
- **Sequence model (BiGRU / temporal-context GBM):** 76.76 overall but Awake starves
  to 68 (min-recall −5pp); with gates it only ties v2. Its one edge is Deep recall. `exp_seq/`.
- **True beat-to-beat RR-HRV features in the gates:** +0.4pp only (best new feature
  `rr_n_znight` for awake). `exp_rr/`, `exp_rrgate/`.
- **Base-learner sweep** (LightGBM/XGB/CatBoost) & **new spectral/entropy features:**
  no win / starved under load. `exp_base/`, `exp_feat/`.

**Operational lesson:** running 10 heavy ML sub-agents at once thrashed the box
(load 66, most starved, orphan jobs respawned). Next time **cap concurrency to ~3-4**.

**Files:** `algo12_seq/predict_v3.CascadeModelV3`, `decode_v3.py`,
`models/decode_v3.{json,npz}`, `build_decode_v3.py`. Reuses the v2 feature windowing.

---

## 2026-06-15 — algo12_v2: decode + gate threshold tuning

**Result:** overall **75.5%** (nested-CV) · min-recall **73.0** ·
Awake 73.0 / Light 73.2 / Deep 84.0 / REM 73.0. vs v1: **+2.2pp overall, +2.2pp min-recall, every stage up.**

**What changed (decode only):** a coordinate-ascent + random search over the v1
cascade decode found that an **awake bridge (L=2)** plus a **new REM bridge (L=2)** —
filling short non-awake/non-REM gaps flanked on both sides — together with tuned gate
thresholds (`tau_a=0.42, tau_r=0.44`) and light/deep gains (1.2 / 0.9) recover the
restless-awake and fragmented-REM pockets the v1 decode dropped. The positional prior
and context-blend were **removed** (helped to drop them). Nested-CV verified (~0.4pp optimism).

**Files:** `algo12_seq/predict_v2.CascadeModelV2`, `decode_v2.py`,
`models/decode_v2.{json,npz}`, `build_decode_v2.py`, `exp_decode/`.

---

## 2026-06-14 — OpenStrap analysis + Python port + comparison dashboard

**Context:** evaluated the open-source [OpenStrap/analytics](https://github.com/OpenStrap/analytics)
Whoop-clone algorithm (published-formula, zero-ML) against our ML stack.

**What we did:**
- Confirmed the unified DB has **real beat-to-beat RR intervals** (cols `rr1Ms/rr2Ms`,
  ~15-20k clean beats/night, 2026-01-28→05-27) — the HRV signal our staging algos ignore.
- Ported OpenStrap faithfully to Python: `algo_openstrap/` (Cole-Kripke sleep,
  Banister TRIMP strain, Plews lnRMSSD recovery, Lomb-Scargle HRV, Baevsky stress).
- Built `build_openstrap_dashboard.py` → `openstrap_compare.html`: per-night hypnograms
  (Whoop truth vs our algos) on a shared time axis + RR-based daily metrics.

**Finding:** OpenStrap's sleep staging is weak (~33-42% vs Whoop truth) — pure heuristic,
no PSG training; our algo12 wins decisively. Its real value is the **RR-HRV pipeline**
for daily recovery/stress (a capability we lack), not the staging.

---

## Earlier (pre-2026-06-14) — see CLAUDE.md Score History

- **2026-06-12** algo12_seq v1 (cascade): first config with every stage ≥70% recall
  (73.3% overall). Breakthroughs: accel movement is a dead end (AUC 0.5); real
  separators are HR/HRV variability + gyro; per-night z-scoring lifted REM AUC
  0.72→0.905; dedicated gates beat 4-class argmax.
- algo4_calibrated daily scores (MAE 8.05), algo5_ml, and the score-reverse-engineering
  experiments — full table in `CLAUDE.md`.
