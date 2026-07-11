"""algo_noop — Python port of the NOOP app's scoring engine.

Faithful port of the Dart analytics in
``noop/flutter_app/lib/analytics/`` (itself a faithful port of the Kotlin
``com.noop.analytics``): HRV (RMSSD w/ Malik cleaning), EWMA personal
baselines, the recovery ("Charge") logistic, Edwards-TRIMP strain ("Effort"),
the HR-driven sleep stager, and the daily orchestrator.

Exposes :class:`NoopEngine`, whose per-metric EWMA baselines roll across days
exactly like ``baselines.dart`` — instantiate once, call ``analyze_day`` per
day in chronological order.
"""

from .engine import NoopEngine

__all__ = ["NoopEngine"]
