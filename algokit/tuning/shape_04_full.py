"""Context-window SHAPE search, full sweep.

One evaluate takes about a minute with OMP_NUM_THREADS=2. Left unbounded, the
16 OpenMP threads thrash against the other jobs on this box and the same
evaluate takes about 48 minutes, so always run this bounded:

    OMP_NUM_THREADS=2 python3 -u shape_04_full.py

Question: the shipped context model reads a dense symmetric +-8 window. Sleep
has structure at several timescales at once - a transition is a local event, a
cycle runs about 90 minutes - so a dense short window may be at once too narrow
for cycle-scale information and too wide to stay sharp at a transition. Every
shape below is judged against that +-8 reference, by kappa and by the weakest
stage, never by accuracy alone.
"""
from shape_lib import run

H = ("The context window's shape is under-explored: dense +-8 may be at once too "
     "narrow for cycle-scale information and too wide to stay sharp at a transition.")

core8 = list(range(-8, 9))
core4 = list(range(-4, 5))
core2 = list(range(-2, 3))

SHAPES = [
    # --- how wide should a DENSE symmetric window be? ---
    ("ref_dense8", range(-8, 9), "Reproduce the published +-8 reference."),
    ("dense2", range(-2, 3), "Very narrow dense core."),
    ("dense4", range(-4, 5), "Narrow dense core."),
    ("dense12", range(-12, 13), "Wider dense window."),
    ("dense20", range(-20, 21), "Much wider dense window, 246 features."),
    ("dense30", range(-30, 31), "Very wide dense window, 366 features."),

    # --- SPARSE multi-scale: same reach, far fewer features ---
    ("sparse_cycle", (-90, -45, -20, -8, -3, -1, 0, 1, 3, 8, 20, 45, 90),
     "Log-ish spacing out to one sleep cycle (90 min) in 13 offsets."),
    ("sparse_wide", (-120, -60, -30, -15, -6, -2, 0, 2, 6, 15, 30, 60, 120),
     "Powers-of-two spacing out to two hours."),
    ("sparse_tight", (-30, -12, -5, -2, -1, 0, 1, 2, 5, 12, 30),
     "Sparse, but only out to half an hour."),

    # --- DENSE CORE + SPARSE OUTRIGGERS: sharp locally, long reach ---
    ("core4_out_cycle", core4 + [-90, -45, -24, -12, 12, 24, 45, 90],
     "Sharp +-4 core plus outriggers to one sleep cycle."),
    ("core8_out_hour", core8 + [-60, -40, -25, -16, 16, 25, 40, 60],
     "Dense +-8 core plus outriggers to one hour."),
    ("core8_out_cycle", core8 + [-120, -90, -60, -30, -16, 16, 30, 60, 90, 120],
     "Dense +-8 core plus outriggers to two hours."),
    ("core2_out_cycle", core2 + [-90, -45, -20, -9, -4, 4, 9, 20, 45, 90],
     "Very sharp +-2 core plus a log-spaced ladder."),

    # --- ASYMMETRY: does past or future carry more? ---
    ("future_heavy", range(-4, 17), "More future than past: 4 back, 16 forward."),
    ("past_only", range(-16, 1), "Past and present only, no future at all."),
    ("future_only", range(0, 17), "Present and future only, no past at all."),
]

for name, offs, note in SHAPES:
    try:
        run(name, offs, H, note)
    except Exception as e:                        # keep the sweep going
        print(f"{name}: FAILED {e!r}", flush=True)
