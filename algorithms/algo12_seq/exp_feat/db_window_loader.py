"""Memory-light per-night sensor loader. Queries unified + capture DB for ONLY
a given [start_ts, end_ts] range and returns a small DataFrame with the same
columns build_aug.py relies on. Avoids the 2.67M-row full-DataFrame OOM spike
when the machine is under load from parallel agents.

Mirrors db_loader._load_from_unified_db / _load_from_capture_db decoding for the
columns we need: hr, rr1_ms, acc_x/y/z, movement, gyro, spo2, skin_temp,
ppg_amplitude. Dedup by timestamp (capture priority, matching db_loader).
"""
import sqlite3, struct, math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent  # algorithms/
UNIFIED = ROOT / "data" / "raw" / "whoop_unified.db"
CAPTURE = ROOT / "data" / "raw" / "whoop_capture.db"


def _decode_unified_row(row):
    (db_ts, db_hr, db_rr1, db_rrc, db_rr2, db_ax, db_ay, db_az, db_gyro,
     db_spo2, raw_hex, db_skin) = row
    if not db_hr or db_hr <= 30:
        return None
    ax = float(db_ax) if db_ax and abs(db_ax) < 20 else 0.0
    ay = float(db_ay) if db_ay and abs(db_ay) < 20 else 0.0
    az = float(db_az) if db_az and abs(db_az) < 20 else 0.0
    gy = float(db_gyro) if db_gyro and abs(db_gyro) < 50 else 0.0
    spo2 = int(db_spo2) if db_spo2 and 50 < db_spo2 < 110 else None
    mv = abs(math.sqrt(ax * ax + ay * ay + az * az) - 1.0) if all(abs(v) < 20 for v in (ax, ay, az)) else 0.0
    skin = float(db_skin) if db_skin and db_skin > 25 else 0.0
    ppg = ppg_q = red = ir = sigc = 0
    if raw_hex and len(raw_hex) >= 32:
        try:
            raw = bytes.fromhex(raw_hex)
            if len(raw) >= 16 and raw[0] == 0xAA and raw[1] == 0x01:
                inner = raw[8:-4]
                if skin == 0.0 and len(inner) >= 67:
                    t = struct.unpack_from('<H', inner, 65)[0]
                    if 2500 < t < 4200:
                        skin = t / 100.0
                if len(inner) > 27:
                    ppg = inner[26]; ppg_q = inner[27]
                if len(inner) > 99:
                    red = inner[98]; ir = inner[99]
                if len(inner) > 107:
                    sigc = inner[107]
        except (ValueError, struct.error):
            pass
    return dict(timestamp=db_ts, hr=db_hr,
                rr1_ms=(db_rr1 if db_rr1 and 200 < db_rr1 < 2500 else np.nan),
                rr2_ms=(db_rr2 if db_rr2 and 200 < db_rr2 < 2500 else np.nan),
                acc_x=ax, acc_y=ay, acc_z=az, movement=mv, gyro=gy,
                spo2=spo2, skin_temp=skin, ppg_amplitude=ppg, ppg_quality=ppg_q,
                red_led=red, ir_led=ir, signal_conf=sigc)


def load_night(start_ts, end_ts):
    rows = {}
    # unified DB (primary)
    if UNIFIED.exists():
        db = sqlite3.connect(str(UNIFIED))
        cur = db.cursor()
        cur.execute("PRAGMA table_info(sensor_records)")
        cols = {r[1] for r in cur.fetchall()}
        skin_sel = "skin_temp" if "skin_temp" in cols else "NULL"
        cur.execute(f"""SELECT timestamp, heartRate, rr1Ms, rrCount, rr2Ms,
                          accelX, accelY, accelZ, gyro, spo2Percent, rawHex, {skin_sel}
                        FROM sensor_records WHERE timestamp BETWEEN ? AND ?
                        ORDER BY timestamp""", (int(start_ts) - 2, int(end_ts) + 2))
        for r in cur:
            rec = _decode_unified_row(r)
            if rec:
                rows[rec["timestamp"]] = rec  # unified first
        db.close()
    # capture DB fills gaps (db_loader gives capture priority, but unified has PPG;
    # for our new feats unified is preferred, so only fill missing timestamps)
    if CAPTURE.exists():
        db = sqlite3.connect(str(CAPTURE))
        cur = db.cursor()
        try:
            cur.execute("""SELECT timestamp, heartRate, rr1Ms, rrCount,
                              accelX, accelY, accelZ, gyro, spo2Percent, rawHex
                           FROM sensor_records WHERE timestamp BETWEEN ? AND ?
                           ORDER BY timestamp""", (int(start_ts) - 2, int(end_ts) + 2))
            for (ts, hr, rr1, rrc, ax, ay, az, gyro, spo2, raw_hex) in cur:
                if ts in rows:
                    continue
                if not hr or hr <= 30:
                    continue
                axf = float(ax) if ax and abs(ax) < 20 else 0.0
                ayf = float(ay) if ay and abs(ay) < 20 else 0.0
                azf = float(az) if az and abs(az) < 20 else 0.0
                gyf = float(gyro) if gyro and abs(gyro) < 50 else 0.0
                spv = int(spo2) if spo2 and 50 < spo2 < 110 else None
                mv = abs(math.sqrt(axf*axf+ayf*ayf+azf*azf) - 1.0) if all(abs(v) < 20 for v in (axf, ayf, azf)) else 0.0
                ppg = ppg_q = red = ir = sigc = 0
                if raw_hex and len(raw_hex) >= 32 and not str(raw_hex).startswith("hr_ble:"):
                    try:
                        raw = bytes.fromhex(raw_hex)
                        if len(raw) >= 16 and raw[0] == 0xAA and raw[1] == 0x01:
                            inner = raw[8:-4]
                            if len(inner) > 27:
                                ppg = inner[26]; ppg_q = inner[27]
                            if len(inner) > 99:
                                red = inner[98]; ir = inner[99]
                            if len(inner) > 107:
                                sigc = inner[107]
                    except (ValueError, struct.error):
                        pass
                rows[ts] = dict(timestamp=ts, hr=hr,
                                rr1_ms=(rr1 if rr1 and 200 < rr1 < 2500 else np.nan),
                                rr2_ms=np.nan,
                                acc_x=axf, acc_y=ayf, acc_z=azf, movement=mv,
                                gyro=gyf, spo2=spv, skin_temp=0.0, ppg_amplitude=ppg,
                                ppg_quality=ppg_q, red_led=red, ir_led=ir, signal_conf=sigc)
        except sqlite3.OperationalError:
            pass
        db.close()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(sorted(rows.values(), key=lambda d: d["timestamp"]))
    return df
