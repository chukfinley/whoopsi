"""Sleep-window detector (onset/offset), adapted from algorithms/algo_sleepwindow."""
from .algorithm import available, detect_window  # noqa: F401

__all__ = ["detect_window", "available"]
