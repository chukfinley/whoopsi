#!/usr/bin/env python3
"""Import sensor data from HTTP traffic captures into unified SQLite DB.

Decodes HTTP/2 frames → extracts gzipped AA01 sensor packets → inserts into DB.
Deduplicates via UNIQUE index on timestamp. Merges with existing BLE capture data.

Usage:
    # Create unified DB from old BLE data + new traffic captures:
    python3 import_traffic_to_db.py --old-db ~/git/whoop/algorithms/data/raw/whoop_capture.db \
                                     --traffic ~/captured_traffic/ \
                                     --output ~/git/whoop/algorithms/data/raw/whoop_unified.db

    # Just import new traffic into existing unified DB:
    python3 import_traffic_to_db.py --traffic ~/captured_traffic/ \
                                     --output ~/git/whoop/algorithms/data/raw/whoop_unified.db
"""

import struct, gzip, zlib, sqlite3, sys, time, os
from pathlib import Path
from datetime import datetime, timezone


MIN_REASONABLE_TS = 1500000000  # ~2017-07
MAX_REASONABLE_TS = int(time.time()) + (30 * 86400)  # now + 30 days


def decode_aa01_sensor(packet):
    """Decode a 124-byte AA01 sensor packet. Returns dict or None."""
    if len(packet) < 124:
        return None
    if packet[0] != 0xAA or packet[1] != 0x01:
        return None

    # Extract inner payload (skip 8-byte header, 4-byte CRC32 at end)
    inner = packet[8:-4]
    if len(inner) < 52:
        return None

    pkt_type = inner[0]
    if pkt_type != 0x2F:
        return None

    # Timestamp at inner[7:11] LE uint32
    ts = struct.unpack_from("<I", inner, 7)[0]
    if ts < MIN_REASONABLE_TS or ts > MAX_REASONABLE_TS:
        return None

    # SpO2 at inner[14]
    spo2_raw = inner[14]
    spo2 = (spo2_raw + 10) if 1 <= spo2_raw <= 99 else 0

    # HR from RR intervals (112-byte inner format)
    if len(inner) > 80:
        rr_count = inner[15]
        rr1 = (
            struct.unpack_from("<H", inner, 16)[0]
            if rr_count >= 1 and len(inner) > 17
            else 0
        )
        rr2 = (
            struct.unpack_from("<H", inner, 18)[0]
            if rr_count >= 2 and len(inner) > 19
            else 0
        )
        rr3 = 0
        hr = (60000 // rr1) if 201 <= rr1 <= 1999 else 0
    else:
        # 76-byte inner: direct HR at [19]
        hr = inner[19] if len(inner) > 19 else 0
        rr_count = inner[20] if len(inner) > 20 else 0
        rr1 = struct.unpack_from("<H", inner, 21)[0] if len(inner) > 22 else 0
        rr2 = struct.unpack_from("<H", inner, 23)[0] if len(inner) > 24 else 0
        rr3 = struct.unpack_from("<H", inner, 25)[0] if len(inner) > 26 else 0

    # Accel/gyro at inner[36-51] BE floats
    gyro = struct.unpack_from(">f", inner, 36)[0] if len(inner) > 39 else 0.0
    accel_x = struct.unpack_from(">f", inner, 40)[0] if len(inner) > 43 else 0.0
    accel_y = struct.unpack_from(">f", inner, 44)[0] if len(inner) > 47 else 0.0
    accel_z = struct.unpack_from(">f", inner, 48)[0] if len(inner) > 51 else 0.0

    # Skin temperature from AS6221 sensor: inner bytes [65:66] as LE uint16 / 100
    # Valid range 25-42°C (2500-4200 raw)
    skin_temp = 0.0
    if len(inner) >= 67:
        temp_raw = struct.unpack_from('<H', inner, 65)[0]
        if 2500 < temp_raw < 4200:
            skin_temp = temp_raw / 100.0

    return {
        "timestamp": ts,
        "heartRate": hr,
        "rrCount": rr_count,
        "rr1Ms": rr1,
        "rr2Ms": rr2,
        "rr3Ms": rr3,
        "accelX": accel_x,
        "accelY": accel_y,
        "accelZ": accel_z,
        "gyro": gyro,
        "spo2Percent": spo2,
        "byte16": inner[16] if len(inner) > 16 else 0,
        "byte17": inner[17] if len(inner) > 17 else 0,
        "byte66": inner[66] if len(inner) > 66 else 0,
        "byte68": inner[68] if len(inner) > 68 else 0,
        "byte105": inner[105] if len(inner) > 105 else 0,
        "byte106": inner[106] if len(inner) > 106 else 0,
        "rawHex": packet.hex(),
        "skinTemp": skin_temp,
    }


def _decode_body_to_records(body_bytes):
    """Decode one completed HTTP body into AA01 sensor records."""
    raw = None
    for fn in [gzip.decompress, zlib.decompress, lambda d: zlib.decompress(d, -15)]:
        try:
            raw = fn(body_bytes)
            break
        except Exception:
            pass
    if raw is None:
        raw = body_bytes

    records = []
    offset = 0
    while offset + 124 <= len(raw):
        if raw[offset] == 0xAA and raw[offset + 1] == 0x01:
            record = decode_aa01_sensor(raw[offset : offset + 124])
            if record:
                records.append(record)
            offset += 124
        else:
            offset += 1
    return records


def _looks_like_valid_h2_frame(length, ftype, sid):
    """Heuristics to reject false frame headers while resyncing."""
    if ftype < 0 or ftype > 9:
        return False
    if length < 0 or length > (16 * 1024 * 1024):
        return False

    # Connection-level frames must be stream 0
    if ftype in (4, 6, 7, 8) and sid != 0:
        # WINDOW_UPDATE can be both stream and connection level
        if ftype != 8:
            return False

    # Stream-level frames must not be stream 0
    if ftype in (0, 1, 2, 3, 5, 9) and sid == 0:
        return False

    # Strict lengths for specific frame types
    if ftype == 3 and length != 4:  # RST_STREAM
        return False
    if ftype == 6 and length != 8:  # PING
        return False
    if ftype == 8 and length != 4:  # WINDOW_UPDATE
        return False
    if ftype == 4 and (length % 6) != 0:  # SETTINGS
        return False

    # In Whoop traffic we only see client-initiated odd stream IDs.
    # Reject huge/even IDs to avoid lock-in on false positives.
    if sid != 0:
        if sid % 2 == 0:
            return False
        if sid > 1_000_000:
            return False

    # Data/headers frame lengths are usually small in this capture.
    if ftype in (0, 1, 9) and length > 256 * 1024:
        return False

    return True


def extract_sensor_data_from_h2_stream(data):
    """Parse HTTP/2 frames from byte stream and extract AA01 sensor records.

    Robust against desync/corruption by re-scanning one byte at a time when a
    frame header is invalid. Also handles stream-id reuse by finalizing bodies
    on END_STREAM instead of merging all DATA frames by stream id globally.
    """
    from collections import defaultdict

    active_streams = defaultdict(bytearray)
    records = []

    pos = 0
    parsed_frames = 0
    desync_steps = 0

    while pos + 9 <= len(data):
        # Skip HTTP/2 connection preface if present
        if data[pos : pos + 24] == b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n":
            pos += 24
            continue

        length = (data[pos] << 16) | (data[pos + 1] << 8) | data[pos + 2]
        ftype = data[pos + 3]
        flags = data[pos + 4]
        sid = struct.unpack(">I", data[pos + 5 : pos + 9])[0] & 0x7FFFFFFF

        # Sanity checks; if invalid, advance by 1 byte and resync
        if not _looks_like_valid_h2_frame(length, ftype, sid):
            pos += 1
            desync_steps += 1
            continue

        frame_end = pos + 9 + length
        if frame_end > len(data):
            # Could be truncated tail or desync; try resync first.
            pos += 1
            desync_steps += 1
            continue

        payload = data[pos + 9 : frame_end]
        pos = frame_end
        parsed_frames += 1

        # Only DATA frames carry request/response bodies.
        if ftype != 0:
            continue
        if sid == 0:
            # stream 0 is connection-level; ignore
            continue

        active_streams[sid].extend(payload)

        # END_STREAM: complete body for this request/response
        if flags & 0x01:
            body = bytes(active_streams[sid])
            if body:
                records.extend(_decode_body_to_records(body))
            active_streams.pop(sid, None)

    # Flush incomplete streams (captures often end mid-connection)
    for sid, body in list(active_streams.items()):
        if body:
            records.extend(_decode_body_to_records(bytes(body)))

    print(
        f"  H2 parser: parsed {parsed_frames:,} frames, {desync_steps:,} resync steps"
    )
    return records


def create_db(path):
    """Create unified sensor DB with same schema as old BLE capture DB."""
    conn = sqlite3.connect(str(path))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sensor_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
            capturedAt INTEGER NOT NULL,
            timestamp INTEGER NOT NULL,
            heartRate INTEGER NOT NULL,
            rrCount INTEGER NOT NULL,
            rr1Ms INTEGER NOT NULL,
            rr2Ms INTEGER NOT NULL,
            rr3Ms INTEGER NOT NULL,
            accelX REAL NOT NULL,
            accelY REAL NOT NULL,
            accelZ REAL NOT NULL,
            gyro REAL NOT NULL,
            spo2Percent INTEGER NOT NULL,
            byte16 INTEGER NOT NULL,
            byte17 INTEGER NOT NULL,
            byte66 INTEGER NOT NULL,
            byte68 INTEGER NOT NULL,
            byte105 INTEGER NOT NULL,
            byte106 INTEGER NOT NULL,
            rawHex TEXT NOT NULL,
            skin_temp REAL DEFAULT 0.0
        )
    """)
    # Add skin_temp column to existing DBs that don't have it yet
    try:
        conn.execute("ALTER TABLE sensor_records ADD COLUMN skin_temp REAL DEFAULT 0.0")
    except sqlite3.OperationalError:
        pass  # Column already exists
    conn.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS index_sensor_records_timestamp
        ON sensor_records (timestamp)
    """)
    conn.commit()
    return conn


def import_old_db(conn, old_db_path):
    """Import all records from old BLE capture DB, skipping duplicates."""
    if not os.path.exists(old_db_path):
        print(f"  Old DB not found: {old_db_path}")
        return 0

    old = sqlite3.connect(str(old_db_path))
    old.row_factory = sqlite3.Row
    cursor = old.execute("SELECT COUNT(*) FROM sensor_records")
    total = cursor.fetchone()[0]
    print(f"  Old DB: {total:,} records")

    imported = 0
    skipped = 0
    batch = []

    # Check if old DB has capturedAt column
    old_cols = [col[1] for col in old.execute("PRAGMA table_info(sensor_records)")]
    has_captured_at = "capturedAt" in old_cols

    for row in old.execute("SELECT * FROM sensor_records ORDER BY timestamp"):
        batch.append(
            (
                row["capturedAt"] if has_captured_at else row["timestamp"],
                row["timestamp"],
                row["heartRate"],
                row["rrCount"],
                row["rr1Ms"],
                row["rr2Ms"],
                row["rr3Ms"],
                row["accelX"],
                row["accelY"],
                row["accelZ"],
                row["gyro"],
                row["spo2Percent"],
                row["byte16"],
                row["byte17"],
                row["byte66"],
                row["byte68"],
                row["byte105"],
                row["byte106"],
                row["rawHex"],
                0.0,  # skin_temp not available from old DB fields
            )
        )

        if len(batch) >= 10000:
            result = conn.executemany(
                """
                INSERT OR IGNORE INTO sensor_records
                (capturedAt, timestamp, heartRate, rrCount, rr1Ms, rr2Ms, rr3Ms,
                 accelX, accelY, accelZ, gyro, spo2Percent,
                 byte16, byte17, byte66, byte68, byte105, byte106, rawHex, skin_temp)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
                batch,
            )
            imported += result.rowcount
            skipped += len(batch) - result.rowcount
            batch = []

    if batch:
        result = conn.executemany(
            """
            INSERT OR IGNORE INTO sensor_records
            (capturedAt, timestamp, heartRate, rrCount, rr1Ms, rr2Ms, rr3Ms,
             accelX, accelY, accelZ, gyro, spo2Percent,
             byte16, byte17, byte66, byte68, byte105, byte106, rawHex, skin_temp)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
            batch,
        )
        imported += result.rowcount
        skipped += len(batch) - result.rowcount

    conn.commit()
    old.close()
    print(f"  Imported: {imported:,} new, {skipped:,} duplicates skipped")
    return imported


def import_traffic(conn, traffic_dir):
    """Import sensor data from HTTP traffic capture .bin files."""
    traffic_path = Path(traffic_dir)
    up_files = sorted(traffic_path.glob("*_UP.bin"), key=lambda f: f.name)
    print(f"  Traffic files: {len(up_files)} uploads")

    if not up_files:
        return 0

    # Concatenate all UP files into one H2 byte stream
    stream = bytearray()
    for f in up_files:
        stream.extend(f.read_bytes())

    print(f"  Total upload bytes: {len(stream):,}")

    # Extract sensor records
    records = extract_sensor_data_from_h2_stream(bytes(stream))
    print(f"  Decoded AA01 sensor records: {len(records):,}")

    if not records:
        return 0

    # Insert with dedup
    now_ms = int(time.time() * 1000)
    batch = []
    for r in records:
        batch.append(
            (
                now_ms,
                r["timestamp"],
                r["heartRate"],
                r["rrCount"],
                r["rr1Ms"],
                r["rr2Ms"],
                r["rr3Ms"],
                r["accelX"],
                r["accelY"],
                r["accelZ"],
                r["gyro"],
                r["spo2Percent"],
                r["byte16"],
                r["byte17"],
                r["byte66"],
                r["byte68"],
                r["byte105"],
                r["byte106"],
                r["rawHex"],
                r["skinTemp"],
            )
        )

    result = conn.executemany(
        """
        INSERT OR IGNORE INTO sensor_records
        (capturedAt, timestamp, heartRate, rrCount, rr1Ms, rr2Ms, rr3Ms,
         accelX, accelY, accelZ, gyro, spo2Percent,
         byte16, byte17, byte66, byte68, byte105, byte106, rawHex, skin_temp)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """,
        batch,
    )
    conn.commit()

    imported = result.rowcount
    skipped = len(batch) - imported
    print(f"  Imported: {imported:,} new, {skipped:,} duplicates skipped")

    # Date range
    if records:
        ts_min = min(r["timestamp"] for r in records)
        ts_max = max(r["timestamp"] for r in records)
        print(
            f"  Date range: {datetime.fromtimestamp(ts_min, tz=timezone.utc)} → {datetime.fromtimestamp(ts_max, tz=timezone.utc)}"
        )

    return imported


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Import Whoop sensor data into unified DB"
    )
    parser.add_argument(
        "--old-db", help="Path to old BLE capture DB(s), comma-separated"
    )
    parser.add_argument("--traffic", help="Path to captured traffic directory")
    parser.add_argument(
        "--output",
        default=os.path.expanduser("~/git/whoop/algorithms/data/raw/whoop_unified.db"),
        help="Output unified DB path",
    )
    args = parser.parse_args()

    print(f"Unified DB: {args.output}")
    conn = create_db(args.output)

    # Import old BLE capture DBs
    if args.old_db:
        for db_path in args.old_db.split(","):
            db_path = db_path.strip()
            print(f"\nImporting old DB: {db_path}")
            import_old_db(conn, db_path)

    # Import from traffic captures
    if args.traffic:
        print(f"\nImporting traffic: {args.traffic}")
        import_traffic(conn, args.traffic)

    # Summary
    cursor = conn.execute("""
        SELECT COUNT(*) as total,
               MIN(timestamp) as ts_min,
               MAX(timestamp) as ts_max
        FROM sensor_records
    """)
    row = cursor.fetchone()
    total, ts_min, ts_max = row
    print(f"\n{'=' * 60}")
    print(f"Unified DB total: {total:,} records")
    if ts_min and ts_max:
        print(
            f"Date range: {datetime.fromtimestamp(ts_min, tz=timezone.utc)} → {datetime.fromtimestamp(ts_max, tz=timezone.utc)}"
        )

    # Per-day breakdown
    print(f"\nPer day:")
    for row in conn.execute("""
        SELECT date(timestamp, 'unixepoch', 'localtime') as day, COUNT(*) as cnt
        FROM sensor_records
        WHERE timestamp > 1600000000
        GROUP BY day ORDER BY day
    """):
        print(f"  {row[0]}: {row[1]:>8,} records")

    conn.close()
    print(f"\nDone: {args.output}")


if __name__ == "__main__":
    main()
