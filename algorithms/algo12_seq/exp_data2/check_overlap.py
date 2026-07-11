"""For the G3/G4 rejected nights, check WHERE the sensor data is relative to the
GT sleep window — is it a timezone/offset mismatch, or genuinely no overlap?"""
import sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from data.db_loader import load_from_db
from algo5_ml.features import _parse_deep_dive_sleep_bounds

CHECK = ["2026-03-22", "2026-02-16", "2026-03-16", "2026-03-15",
         "2026-01-09", "2026-01-22", "2025-12-18", "2026-03-23"]

df = load_from_db()
ts_all = df["timestamp"].values.astype(float)
print(f"DB ts range: {datetime.fromtimestamp(ts_all.min(),timezone.utc)} .. "
      f"{datetime.fromtimestamp(ts_all.max(),timezone.utc)}")
for d in CHECK:
    sg, s, e = _parse_deep_dive_sleep_bounds(d)
    if sg is None:
        print(f"{d}: no GT"); continue
    inwin = ((ts_all >= s) & (ts_all <= e)).sum()
    # data within +-12h of window
    near = ((ts_all >= s - 12*3600) & (ts_all <= e + 12*3600)).sum()
    # nearest sensor ts to window center
    c = (s + e) / 2
    nearest = ts_all[np.argmin(np.abs(ts_all - c))]
    gap_h = (nearest - c) / 3600.0
    print(f"{d}: win=[{datetime.fromtimestamp(s,timezone.utc):%m-%d %H:%M}.."
          f"{datetime.fromtimestamp(e,timezone.utc):%m-%d %H:%M}] "
          f"in_window={inwin} near(+-12h)={near} nearest_gap={gap_h:+.1f}h")
