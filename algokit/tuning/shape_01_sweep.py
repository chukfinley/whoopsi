"""Shape search, batch 1: how wide should a dense symmetric window be, and
does a sparse multi-scale set beat a dense one at the same feature cost?"""
from shape_lib import run

H = "The context window's shape is under-explored; dense +-8 may be both too narrow for cycle-scale info and too wide at a transition."

run("ref_dense8", range(-8, 9), H, "Reproduce the published +-8 reference.")
run("dense4", range(-4, 5), H, "Narrower dense core.")
run("dense12", range(-12, 13), H, "Wider dense window.")
run("dense20", range(-20, 21), H, "Much wider dense window; feature count 246.")
run("sparse_multiscale", (-90, -45, -20, -8, -3, -1, 0, 1, 3, 8, 20, 45, 90), H,
    "Log-ish spacing out to one sleep cycle (90 min) at 13 offsets.")
