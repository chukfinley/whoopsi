"""
Bevel / Superset EnergyBank charge / drain reconstruction.

Reverse-engineered from the decrypted arm64 Mach-O
(bevel/extracted/Payload/Superset.app/Superset).

EnergyBank is a time-series of `energyValue` samples (a "battery") that the app
decomposes into charge (gains) and drain (losses). The core decomposition is in
FUN_10103c0ec and is byte-verified:

    delta = energyValue[t] - energyValue[t-1]
    if delta > 0:  energyCharged += delta
    if delta < 0:  energyDrained += abs(delta)

(NaN sample value 0x7fc00000 = gap, skipped.) The charge/drain segment date-runs
feed EnergyBankChartChargeOverlay / EnergyBankChartActivityOverlay.

The per-sample energyValue generator (what makes the battery rise/fall) is
runtime-driven: recovery + sleep charge it, activity/strain drain it, anchored to
a `typicalChargeAtTime` baseline. The exact coefficients are NOT inline constants,
so charge_drain_decomposition() (HIGH confidence) is exact, while
simulate_energy_series() (MED) is a documented model, not an extracted formula.

See energy_bank.md for disassembly addresses and confidence levels.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Sequence

NAN_SENTINEL = float("nan")  # binary uses 0x7fc00000 to mark gaps


# ---------------------------------------------------------------------------
# Charge / drain decomposition  (HIGH confidence — exact, FUN_10103c0ec)
# ---------------------------------------------------------------------------

@dataclass
class EnergyDecomposition:
    energy_charged: float                 # Σ positive deltas
    energy_drained: float                 # Σ |negative deltas|  (stored positive)
    charge_segments: list = field(default_factory=list)  # (start_i, end_i) rising runs
    drain_segments: list = field(default_factory=list)   # (start_i, end_i) falling runs


def charge_drain_decomposition(energy_values: Sequence[float]) -> EnergyDecomposition:
    """Split an energyValue series into charge (gains) and drain (losses).

    Exact port of FUN_10103c0ec (byte-verified):
        delta = value[t] - value[t-1]
        delta > 0 -> energyCharged += delta        (rising run = charge overlay)
        delta < 0 -> energyDrained += |delta|      (falling run = activity/drain overlay)
        NaN value  -> gap, skipped (no delta counted across it)

    Returns EnergyDecomposition with totals and contiguous rising/falling segment
    index ranges (the date-runs the app draws as chart overlays).
    Confidence: HIGH.
    """
    charged = 0.0
    drained = 0.0
    charge_segments: list = []
    drain_segments: list = []

    prev = None
    prev_i = None
    cur_sign = 0          # +1 rising, -1 falling, 0 none
    seg_start = None

    def close_segment(end_i):
        nonlocal cur_sign, seg_start
        if cur_sign > 0 and seg_start is not None:
            charge_segments.append((seg_start, end_i))
        elif cur_sign < 0 and seg_start is not None:
            drain_segments.append((seg_start, end_i))
        cur_sign = 0
        seg_start = None

    for i, v in enumerate(energy_values):
        if v != v:  # NaN gap -> reset, close any open segment
            close_segment(prev_i if prev_i is not None else i)
            prev = None
            prev_i = None
            continue
        if prev is not None:
            delta = v - prev
            if delta > 0.0:
                charged += delta
                if cur_sign != 1:
                    close_segment(prev_i)
                    cur_sign = 1
                    seg_start = prev_i
            elif delta < 0.0:
                drained += abs(delta)
                if cur_sign != -1:
                    close_segment(prev_i)
                    cur_sign = -1
                    seg_start = prev_i
            # delta == 0 keeps the current run open
        prev = v
        prev_i = i
    close_segment(prev_i if prev_i is not None else 0)

    return EnergyDecomposition(charged, drained, charge_segments, drain_segments)


# ---------------------------------------------------------------------------
# Per-sample energy series  (MED — documented model, NOT an extracted formula)
# ---------------------------------------------------------------------------

def simulate_energy_series(
    typical_charge_at_time: Sequence[float],
    recovery_charge: Sequence[float],
    activity_drain: Sequence[float],
    *,
    start_value: float | None = None,
    capacity: float = 100.0,
) -> list[float]:
    """Reference model for the energyValue series the bank charges/drains.

    NOT byte-extracted (the on-device generator composes Decimal/Date series via
    several async steps with runtime-driven coefficients). This captures the
    documented direction so charge_drain_decomposition() can be exercised:

        value(t) = clamp( anchor + Σ_{<=t} recovery_charge − Σ_{<=t} activity_drain ,
                          0, capacity )

    where `anchor` defaults to typical_charge_at_time[0] (or start_value), i.e.
    the bank starts near its typical level and is charged by recovery/sleep,
    drained by activity/strain. Calibrate against real energyValue before
    trusting magnitudes. Confidence: MED (shape), LOW (coefficients).
    """
    n = len(typical_charge_at_time)
    anchor = start_value if start_value is not None else (
        typical_charge_at_time[0] if n else capacity)
    out: list[float] = []
    level = anchor
    for i in range(n):
        c = recovery_charge[i] if i < len(recovery_charge) else 0.0
        d = activity_drain[i] if i < len(activity_drain) else 0.0
        level = level + c - d
        level = max(0.0, min(capacity, level))
        out.append(level)
    return out


if __name__ == "__main__":
    # smoke: a day that charges overnight then drains during a workout
    series = [60, 65, 72, 80, 85, 84, 70, 55, 50, 58, 62]
    d = charge_drain_decomposition(series)
    print("charged:", d.energy_charged, "drained:", d.energy_drained)
    print("charge segments:", d.charge_segments)
    print("drain  segments:", d.drain_segments)
    # with a NaN gap
    series2 = [60, 64, float("nan"), 50, 56]
    print(charge_drain_decomposition(series2))
