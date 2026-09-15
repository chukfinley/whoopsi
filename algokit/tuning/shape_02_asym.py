"""Shape search, batch 2: asymmetry, and a dense core plus sparse outriggers."""
from shape_lib import run

H = "The context window's shape is under-explored; dense +-8 may be both too narrow for cycle-scale info and too wide at a transition."

core8 = list(range(-8, 9))
core4 = list(range(-4, 5))

run("past_heavy", range(-16, 5), H, "More past than future: 16 back, 4 forward.")
run("future_heavy", range(-4, 17), H, "More future than past: 4 back, 16 forward.")
run("core8_outriggers", core8 + [-60, -40, -25, -16, 16, 25, 40, 60], H,
    "Dense +-8 core plus sparse outriggers out to one hour.")
run("core4_outriggers", core4 + [-90, -45, -24, -12, 12, 24, 45, 90], H,
    "Sharp +-4 core plus outriggers out to one sleep cycle.")
