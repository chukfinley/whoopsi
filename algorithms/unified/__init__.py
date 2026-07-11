"""Unified Whoop metrics pipeline.

One JSON per day containing ALL computed metrics (sleep, recovery, strain,
HRV/RHR/respiratory/SpO2, stress, calories, steps) side-by-side with the
official Whoop ground-truth value and the delta between them.

Architecture:
  io.py        - load sensor + ground-truth data, slice per day
  contract.py  - DayContext dataclass + the compute() module interface + helpers
  pipeline.py  - orchestrator: runs each metric module per day, assembles JSON
  metrics/     - one file per metric area, each exposing compute(ctx) -> dict
"""
