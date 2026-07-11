"""Load sensor data from companion app and/or unified sensor databases.

Supports two DB formats:
- whoop_capture.db: old BLE companion app (re-decodes rawHex AA01 frames)
- whoop_unified.db: new unified DB from btsnoop/traffic capture (direct columns)

Automatically merges both if present, deduplicates by timestamp.
"""

import sqlite3
import struct
import math
from pathlib import Path
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd

DB_PATH = Path(__file__).resolve().parent / "raw" / "whoop_capture.db"
UNIFIED_DB_PATH = Path(__file__).resolve().parent / "raw" / "whoop_unified.db"
BERLIN = timedelta(hours=1)


def decode_aa01_inner(raw: bytes) -> dict | None:
    """Decode an AA01-framed 0x2F sensor packet from raw bytes."""
    if len(raw) < 16:
        return None
    if raw[0] != 0xAA or raw[1] != 0x01:
        return None

    inner = raw[8:-4]  # strip 8-byte header + 4-byte CRC
    if len(inner) < 52 or inner[0] != 0x2F:
        return None

    ts = struct.unpack("<I", inner[7:11])[0]
    if ts < 1600000000 or ts > 1800000000:  # valid: ~2020 to ~2027
        return None

    spo2_raw = inner[14]
    spo2 = spo2_raw + 10 if 0 < spo2_raw < 100 else None

    # HR/RR extraction based on inner size
    if len(inner) <= 80:
        # 76-byte format: direct HR
        hr = inner[19] if len(inner) > 19 else 0
        rr_count = inner[20] if len(inner) > 20 else 0
        rr1 = struct.unpack("<H", inner[21:23])[0] if len(inner) >= 23 else 0
        rr2 = struct.unpack("<H", inner[23:25])[0] if len(inner) >= 25 else 0
    else:
        # 112-byte format: RR intervals, compute HR
        rr_count = inner[15]
        rr1 = struct.unpack("<H", inner[16:18])[0] if rr_count >= 1 and len(inner) >= 18 else 0
        rr2 = struct.unpack("<H", inner[18:20])[0] if rr_count >= 2 and len(inner) >= 20 else 0
        hr = 60000 // rr1 if 200 < rr1 < 2000 else 0

    # Accel/Gyro (verified offsets)
    gyro = struct.unpack(">f", inner[36:40])[0] if len(inner) >= 40 else 0.0
    acc_x = struct.unpack(">f", inner[40:44])[0] if len(inner) >= 44 else 0.0
    acc_y = struct.unpack(">f", inner[44:48])[0] if len(inner) >= 48 else 0.0
    acc_z = struct.unpack(">f", inner[48:52])[0] if len(inner) >= 52 else 0.0

    # Validate floats
    for v in [gyro, acc_x, acc_y, acc_z]:
        if not math.isfinite(v) or abs(v) > 100:
            gyro = acc_x = acc_y = acc_z = 0.0
            break

    movement = abs(math.sqrt(acc_x**2 + acc_y**2 + acc_z**2) - 1.0) if all(
        math.isfinite(v) for v in [acc_x, acc_y, acc_z]) else 0.0

    # Skin temperature from AS6221 sensor: inner bytes [65:66] as LE uint16 / 100
    # Valid range 25-42°C (2500-4200 raw)
    skin_temp = 0.0
    if len(inner) >= 67:
        temp_raw = struct.unpack_from('<H', inner, 65)[0]
        if 2500 < temp_raw < 4200:
            skin_temp = temp_raw / 100.0

    # PPG optical sensor data
    ppg_amplitude = inner[26] if len(inner) > 26 else 0
    ppg_quality = inner[27] if len(inner) > 27 else 0
    red_led = inner[98] if len(inner) > 98 else 0
    ir_led = inner[99] if len(inner) > 99 else 0
    signal_conf = inner[107] if len(inner) > 107 else 0

    return {
        "timestamp": ts,
        "hr": hr,
        "rr_count": rr_count,
        "rr1_ms": rr1 if 200 < rr1 < 2500 else np.nan,
        "rr2_ms": rr2 if 200 < rr2 < 2500 else np.nan,
        "acc_x": acc_x,
        "acc_y": acc_y,
        "acc_z": acc_z,
        "movement": movement,
        "gyro": gyro,
        "spo2": spo2,
        "skin_temp": skin_temp,
        "ppg_amplitude": ppg_amplitude,
        "ppg_quality": ppg_quality,
        "red_led": red_led,
        "ir_led": ir_led,
        "signal_conf": signal_conf,
    }


def _load_from_capture_db(db_path: Path) -> list[dict]:
    """Load and re-decode sensor records from the old companion app DB."""
    if not db_path.exists():
        return []

    db = sqlite3.connect(str(db_path))
    cur = db.cursor()

    cur.execute("SELECT COUNT(*) FROM sensor_records")
    total = cur.fetchone()[0]
    print(f"  capture DB has {total} records, re-decoding rawHex...")

    cur.execute("""SELECT timestamp, heartRate, rr1Ms, rrCount,
                           accelX, accelY, accelZ, gyro, spo2Percent,
                           rawHex
                    FROM sensor_records ORDER BY timestamp""")

    rows = []
    decoded = 0
    direct = 0

    for db_ts, db_hr, db_rr1, db_rrc, db_ax, db_ay, db_az, db_gyro, db_spo2, raw_hex in cur:
        if raw_hex and len(raw_hex) >= 32 and not raw_hex.startswith("hr_ble:"):
            try:
                raw = bytes.fromhex(raw_hex)
                rec = decode_aa01_inner(raw)
                if rec and rec.get("hr", 0) > 0:
                    decoded += 1
                    rec["datetime_utc"] = datetime.fromtimestamp(rec["timestamp"], timezone.utc)
                    rec["datetime_local"] = rec["datetime_utc"] + BERLIN
                    rec["date"] = rec["datetime_local"].date()
                    rows.append(rec)
                    continue
            except (ValueError, struct.error):
                pass

        # Use DB column values directly (including accel/gyro/spo2)
        if db_hr and db_hr > 30:
            direct += 1
            ts = db_ts if db_ts > 1600000000 else int(datetime.now(timezone.utc).timestamp())

            # Validate accel values (reject garbage float overflow)
            acc_x = float(db_ax) if db_ax and abs(db_ax) < 20 else 0.0
            acc_y = float(db_ay) if db_ay and abs(db_ay) < 20 else 0.0
            acc_z = float(db_az) if db_az and abs(db_az) < 20 else 0.0
            gyro_val = float(db_gyro) if db_gyro and abs(db_gyro) < 50 else 0.0
            spo2_val = int(db_spo2) if db_spo2 and 50 < db_spo2 < 110 else None

            if all(abs(v) < 20 for v in [acc_x, acc_y, acc_z]):
                movement = abs(math.sqrt(acc_x**2 + acc_y**2 + acc_z**2) - 1.0)
            else:
                movement = 0.0

            rows.append({
                "timestamp": ts,
                "hr": db_hr,
                "rr_count": db_rrc or 0,
                "rr1_ms": db_rr1 if db_rr1 and 200 < db_rr1 < 2500 else np.nan,
                "rr2_ms": np.nan,
                "acc_x": acc_x, "acc_y": acc_y, "acc_z": acc_z,
                "movement": movement, "gyro": gyro_val, "spo2": spo2_val,
                "skin_temp": 0.0,  # not available from DB fields
                "ppg_amplitude": 0, "ppg_quality": 0,
                "red_led": 0, "ir_led": 0, "signal_conf": 0,
                "datetime_utc": datetime.fromtimestamp(ts, timezone.utc),
                "datetime_local": datetime.fromtimestamp(ts, timezone.utc) + BERLIN,
                "date": (datetime.fromtimestamp(ts, timezone.utc) + BERLIN).date(),
            })

    db.close()
    print(f"  Decoded {decoded} from rawHex, {direct} from DB fields")
    return rows


def _load_from_unified_db(db_path: Path) -> list[dict]:
    """Load sensor records from unified DB (btsnoop/traffic capture).

    This DB has direct columns (no rawHex re-decoding needed).
    Data may be at 2-second intervals (btsnoop capture) instead of 1-second.
    """
    if not db_path.exists():
        return []

    db = sqlite3.connect(str(db_path))
    cur = db.cursor()

    cur.execute("SELECT COUNT(*) FROM sensor_records")
    total = cur.fetchone()[0]
    print(f"  unified DB has {total} records, loading direct columns...")

    # Check if skin_temp column exists
    cur.execute("PRAGMA table_info(sensor_records)")
    columns = {row[1] for row in cur.fetchall()}
    has_skin_temp_col = "skin_temp" in columns

    # Filter to valid timestamp range (2025-2027)
    if has_skin_temp_col:
        cur.execute("""SELECT timestamp, heartRate, rr1Ms, rrCount, rr2Ms,
                              accelX, accelY, accelZ, gyro, spo2Percent, rawHex,
                              skin_temp
                       FROM sensor_records
                       WHERE timestamp BETWEEN 1735689600 AND 1798761600
                       ORDER BY timestamp""")
    else:
        cur.execute("""SELECT timestamp, heartRate, rr1Ms, rrCount, rr2Ms,
                              accelX, accelY, accelZ, gyro, spo2Percent, rawHex,
                              NULL as skin_temp
                       FROM sensor_records
                       WHERE timestamp BETWEEN 1735689600 AND 1798761600
                       ORDER BY timestamp""")

    rows = []
    for row in cur:
        db_ts, db_hr, db_rr1, db_rrc, db_rr2, db_ax, db_ay, db_az, db_gyro, db_spo2, raw_hex, db_skin_temp = row
        if not db_hr or db_hr <= 30:
            continue

        acc_x = float(db_ax) if db_ax and abs(db_ax) < 20 else 0.0
        acc_y = float(db_ay) if db_ay and abs(db_ay) < 20 else 0.0
        acc_z = float(db_az) if db_az and abs(db_az) < 20 else 0.0
        gyro_val = float(db_gyro) if db_gyro and abs(db_gyro) < 50 else 0.0
        spo2_val = int(db_spo2) if db_spo2 and 50 < db_spo2 < 110 else None

        if all(abs(v) < 20 for v in [acc_x, acc_y, acc_z]):
            movement = abs(math.sqrt(acc_x**2 + acc_y**2 + acc_z**2) - 1.0)
        else:
            movement = 0.0

        # Use skin_temp column directly if available and valid
        skin_temp = float(db_skin_temp) if db_skin_temp and db_skin_temp > 25 else 0.0

        # Decode PPG data (and skin_temp fallback) from rawHex
        ppg_amplitude = 0
        ppg_quality = 0
        red_led = 0
        ir_led = 0
        signal_conf = 0
        if raw_hex and len(raw_hex) >= 32:
            try:
                raw = bytes.fromhex(raw_hex)
                if len(raw) >= 16 and raw[0] == 0xAA and raw[1] == 0x01:
                    inner = raw[8:-4]
                    # Fallback: extract skin_temp from rawHex if column was 0
                    if skin_temp == 0.0 and len(inner) >= 67:
                        temp_raw = struct.unpack_from('<H', inner, 65)[0]
                        if 2500 < temp_raw < 4200:
                            skin_temp = temp_raw / 100.0
                    # PPG optical sensor data
                    if len(inner) > 27:
                        ppg_amplitude = inner[26]
                        ppg_quality = inner[27]
                    if len(inner) > 99:
                        red_led = inner[98]
                        ir_led = inner[99]
                    if len(inner) > 107:
                        signal_conf = inner[107]
            except (ValueError, struct.error):
                pass

        rows.append({
            "timestamp": db_ts,
            "hr": db_hr,
            "rr_count": db_rrc or 0,
            "rr1_ms": db_rr1 if db_rr1 and 200 < db_rr1 < 2500 else np.nan,
            "rr2_ms": db_rr2 if db_rr2 and 200 < db_rr2 < 2500 else np.nan,
            "acc_x": acc_x, "acc_y": acc_y, "acc_z": acc_z,
            "movement": movement, "gyro": gyro_val, "spo2": spo2_val,
            "skin_temp": skin_temp,
            "ppg_amplitude": ppg_amplitude, "ppg_quality": ppg_quality,
            "red_led": red_led, "ir_led": ir_led, "signal_conf": signal_conf,
            "datetime_utc": datetime.fromtimestamp(db_ts, timezone.utc),
            "datetime_local": datetime.fromtimestamp(db_ts, timezone.utc) + BERLIN,
            "date": (datetime.fromtimestamp(db_ts, timezone.utc) + BERLIN).date(),
        })

    db.close()
    print(f"  Loaded {len(rows)} valid records from unified DB")
    return rows


def load_from_db(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Load sensor records from all available databases.

    Merges capture DB and unified DB, deduplicates by timestamp.
    """
    all_rows = []

    # Load from old capture DB
    if db_path.exists():
        all_rows.extend(_load_from_capture_db(db_path))

    # Load from unified DB
    if UNIFIED_DB_PATH.exists():
        all_rows.extend(_load_from_unified_db(UNIFIED_DB_PATH))

    if not all_rows:
        print(f"No data found in any DB")
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    # Deduplicate by timestamp (capture DB takes priority for overlapping timestamps)
    df = df.drop_duplicates(subset=["timestamp"], keep="first")
    df = df.sort_values("timestamp").reset_index(drop=True)
    print(f"  Total after merge+dedup: {len(df)} records")
    return df


if __name__ == "__main__":
    df = load_from_db()
    print(f"\nTotal: {len(df)} records")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"\nPer day:")
    for d, g in df.groupby("date"):
        valid_hr = g["hr"][g["hr"] > 30]
        valid_rr = g["rr1_ms"].dropna()
        print(f"  {d}: {len(g)} samples, {len(valid_hr)} valid HR "
              f"(avg={valid_hr.mean():.0f}), {len(valid_rr)} RR intervals")
