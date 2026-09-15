"""Importing this package registers every algorithm.

One subpackage per algorithm. Add a new one by creating the folder, defining
a class that subclasses DailyScoreAlgorithm and/or SleepStageAlgorithm with
@register, and adding it to the import list below.
"""
from . import (actigraphy, algo12, algo12_variants, geniemax, hrv_stager,  # noqa: F401
               openstrap, sleepwindow)

__all__ = ["actigraphy", "algo12", "algo12_variants", "geniemax", "hrv_stager",
           "openstrap", "sleepwindow"]
