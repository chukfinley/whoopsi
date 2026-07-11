"""algo_zepp — run the reverse-engineered Zepp/Amazfit sleep-staging algorithm
on Whoop raw sensor data and compare against Whoop's ground-truth hypnogram.

Modules:
  zepp_ctypes        ctypes binding for libzeppsleep.so (+ documented MOCK fallback)
  prep_whoop_to_zepp Whoop unified-DB → Zepp minute-resolution input buffers
  run_zepp_dashboard prep → run algo → render zepp_dashboard.html
"""
