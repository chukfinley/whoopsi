"""Algorithm 11: Whoop-Optimized Master Algorithm

Reverse-engineered Whoop algorithm with optimized parameters:
- Recovery: ~7-8 MAE expected
- Sleep Score: ~2-3 MAE expected
- Strain: ~2-3 MAE expected

See engine.py for full implementation.
"""

from .engine import (
    WhoopOptimizedEngine,
    compute_recovery,
    compute_sleep_score,
    compute_strain,
    compute_sleep_rhr,
    compute_sws_hrv,
    compute_respiratory_rate,
    classify_sleep_phases,
    validate_against_ground_truth,
    # Parameters
    RECOVERY_PARAMS,
    SLEEP_PARAMS,
    STRAIN_PARAMS,
    PHASE_PARAMS,
)

__version__ = "11.0.0"
__all__ = [
    "WhoopOptimizedEngine",
    "compute_recovery",
    "compute_sleep_score",
    "compute_strain",
    "compute_sleep_rhr",
    "compute_sws_hrv",
    "compute_respiratory_rate",
    "classify_sleep_phases",
    "validate_against_ground_truth",
    "RECOVERY_PARAMS",
    "SLEEP_PARAMS",
    "STRAIN_PARAMS",
    "PHASE_PARAMS",
]
