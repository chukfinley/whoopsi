#!/usr/bin/env python3
"""Parse btsnoop_hci.log files and extract Whoop AA01 sensor data into unified SQLite DB.

Extracts BLE ATT Handle Value Notifications containing AA01 sensor packets from
Android HCI snoop logs. Decodes 0x2F sensor packets and imports into the same
unified DB schema used by import_traffic_to_db.py.

Usage:
    python3 parse_hci.py --input /path/to/btsnoop_hci.log
    python3 parse_hci.py --input hci.log hci.log.last --output whoop_unified.db
"""

import argparse
import os
import sqlite3
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BTSNOOP_MAGIC = b"btsnoop\x00"
BTSNOOP_HEADER_LEN = 16  # 8 magic + 4 version + 4 datalink type

# HCI packet types (H4 format)
HCI_TYPE_ACL = 0x02

# L2CAP channel IDs
L2CAP_CID_ATT = 0x0004

# ATT opcodes
ATT_HANDLE_VALUE_NTF = 0x1B

# Timestamp: btsnoop uses microseconds since 0000-01-01 00:00:00
# We don't use btsnoop timestamps (we get timestamps from the AA01 packets themselves)

MIN_REASONABLE_TS = 1500000000  # ~2017-07
MAX_REASONABLE_TS = int(time.time()) + (30 * 86400)


def decode_aa01_sensor(packet):
    """Decode a 124-byte AA01 sensor packet. Returns dict or None."""
    if len(packet) < 124:
        return None
    if packet[0] != 0xAA or packet[1] != 0x01:
        return None

    inner = packet[8:-4]
    if len(inner) < 52:
        return None

    pkt_type = inner[0]
    if pkt_type != 0x2F:
        return None

    ts = struct.unpack_from("<I", inner, 7)[0]
    if ts < MIN_REASONABLE_TS or ts > MAX_REASONABLE_TS:
        return None

    spo2_raw = inner[14]
    spo2 = (spo2_raw + 10) if 1 <= spo2_raw <= 99 else 0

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
        hr = inner[19] if len(inner) > 19 else 0
        rr_count = inner[20] if len(inner) > 20 else 0
        rr1 = struct.unpack_from("<H", inner, 21)[0] if len(inner) > 22 else 0
        rr2 = struct.unpack_from("<H", inner, 23)[0] if len(inner) > 24 else 0
        rr3 = struct.unpack_from("<H", inner, 25)[0] if len(inner) > 26 else 0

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


def parse_btsnoop(filepath):
    """Parse a btsnoop_hci.log file and yield (direction, hci_type, data) tuples.

    direction: 0 = sent (host->controller), 1 = received (controller->host)
    """
    with open(filepath, "rb") as f:
        header = f.read(BTSNOOP_HEADER_LEN)
        if len(header) < BTSNOOP_HEADER_LEN:
            print(f"  ERROR: File too short for btsnoop header: {filepath}")
            return

        magic = header[:8]
        if magic != BTSNOOP_MAGIC:
            print(f"  ERROR: Not a btsnoop file (bad magic): {filepath}")
            return

        version, dltype = struct.unpack(">II", header[8:16])
        if dltype != 1002:
            print(f"  WARNING: Unexpected datalink type {dltype} (expected 1002 for HCI H4)")

        record_num = 0
        while True:
            rec_hdr = f.read(24)
            if len(rec_hdr) < 24:
                break  # EOF

            orig_len, inc_len, flags, drops = struct.unpack(">IIII", rec_hdr[:16])
            ts_raw = struct.unpack(">q", rec_hdr[16:24])[0]

            data = f.read(inc_len)
            if len(data) < inc_len:
                break  # Truncated

            record_num += 1

            # flags bit 0: 0=sent, 1=received
            direction = flags & 0x01

            if len(data) < 1:
                continue

            # H4 format: first byte is HCI packet type
            hci_type = data[0]
            hci_payload = data[1:]

            yield direction, hci_type, hci_payload

    print(f"  Parsed {record_num:,} HCI records from {Path(filepath).name}")


def extract_att_notifications(filepath):
    """Extract ATT Handle Value Notification payloads from a btsnoop file.

    Returns list of (att_handle, value_bytes) tuples.
    """
    notifications = []

    for direction, hci_type, payload in parse_btsnoop(filepath):
        # We only care about received ACL data (BLE data from strap)
        if hci_type != HCI_TYPE_ACL:
            continue
        if direction != 1:  # Only received packets
            continue

        if len(payload) < 4:
            continue

        # HCI ACL header: handle(2 LE) + total_length(2 LE)
        # handle includes flags in upper bits
        acl_handle = struct.unpack_from("<H", payload, 0)[0]
        acl_total_len = struct.unpack_from("<H", payload, 2)[0]

        acl_data = payload[4:]
        if len(acl_data) < 4:
            continue

        # L2CAP header: length(2 LE) + CID(2 LE)
        l2cap_len = struct.unpack_from("<H", acl_data, 0)[0]
        l2cap_cid = struct.unpack_from("<H", acl_data, 2)[0]

        if l2cap_cid != L2CAP_CID_ATT:
            continue

        l2cap_payload = acl_data[4:]
        if len(l2cap_payload) < 1:
            continue

        att_opcode = l2cap_payload[0]
        if att_opcode != ATT_HANDLE_VALUE_NTF:
            continue

        if len(l2cap_payload) < 3:
            continue

        att_handle = struct.unpack_from("<H", l2cap_payload, 1)[0]
        att_value = l2cap_payload[3:]

        notifications.append((att_handle, att_value))

    return notifications


def find_aa01_packets(notifications):
    """Find and reassemble AA01 sensor packets from ATT notifications.

    AA01 packets are 124 bytes but BLE MTU may split them across multiple
    notifications. We scan for 0xAA 0x01 prefix and collect 124 bytes.
    """
    records = []
    buffer = bytearray()

    for att_handle, value in notifications:
        # Check if this notification starts a new AA01 packet
        if len(value) >= 2 and value[0] == 0xAA and value[1] == 0x01:
            # Process any complete packet in buffer first
            if len(buffer) >= 124:
                record = decode_aa01_sensor(bytes(buffer[:124]))
                if record:
                    records.append(record)
            buffer = bytearray(value)
        elif len(buffer) > 0:
            # Continue assembling current packet
            buffer.extend(value)

        # Check if buffer has a complete 124-byte packet
        while len(buffer) >= 124:
            if buffer[0] == 0xAA and buffer[1] == 0x01:
                record = decode_aa01_sensor(bytes(buffer[:124]))
                if record:
                    records.append(record)
                buffer = buffer[124:]
            else:
                # Scan forward for next AA01 marker
                idx = buffer.find(b"\xAA\x01", 1)
                if idx >= 0:
                    buffer = buffer[idx:]
                else:
                    buffer.clear()
                    break

    # Handle remaining buffer
    if len(buffer) >= 124 and buffer[0] == 0xAA and buffer[1] == 0x01:
        record = decode_aa01_sensor(bytes(buffer[:124]))
        if record:
            records.append(record)

    return records


def create_db(path):
    """Create unified sensor DB with same schema as import_traffic_to_db.py."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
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


def insert_records(conn, records):
    """Insert records into DB, returning (new, duplicate) counts."""
    if not records:
        return 0, 0

    now_ms = int(time.time() * 1000)
    batch = []
    for r in records:
        batch.append((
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
        ))

    result = conn.executemany("""
        INSERT OR IGNORE INTO sensor_records
        (capturedAt, timestamp, heartRate, rrCount, rr1Ms, rr2Ms, rr3Ms,
         accelX, accelY, accelZ, gyro, spo2Percent,
         byte16, byte17, byte66, byte68, byte105, byte106, rawHex, skin_temp)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, batch)
    conn.commit()

    new = result.rowcount
    dupes = len(batch) - new
    return new, dupes


def main():
    parser = argparse.ArgumentParser(
        description="Parse btsnoop_hci.log files and extract Whoop sensor data into unified DB"
    )
    parser.add_argument(
        "--input", "-i",
        nargs="+",
        required=True,
        help="One or more btsnoop_hci.log files (.log or .log.last)",
    )
    parser.add_argument(
        "--output", "-o",
        default=os.path.expanduser("~/git/whoop/algorithms/data/raw/whoop_unified.db"),
        help="Output SQLite DB path (default: algorithms/data/raw/whoop_unified.db)",
    )
    args = parser.parse_args()

    print(f"Output DB: {args.output}")
    conn = create_db(args.output)

    total_packets = 0
    total_sensor = 0
    total_new = 0
    total_dupes = 0
    all_records = []

    for filepath in args.input:
        if not os.path.exists(filepath):
            print(f"\n  WARNING: File not found: {filepath}")
            continue

        print(f"\nProcessing: {filepath}")
        filesize = os.path.getsize(filepath)
        print(f"  File size: {filesize:,} bytes")

        # Extract ATT notifications
        notifications = extract_att_notifications(filepath)
        print(f"  ATT notifications: {len(notifications):,}")
        total_packets += len(notifications)

        # Find AA01 sensor packets
        records = find_aa01_packets(notifications)
        print(f"  AA01 sensor records (0x2F): {len(records):,}")
        total_sensor += len(records)

        # Insert into DB
        new, dupes = insert_records(conn, records)
        print(f"  Imported: {new:,} new, {dupes:,} duplicates")
        total_new += new
        total_dupes += dupes
        all_records.extend(records)

    # Summary
    print(f"\n{'=' * 60}")
    print(f"Summary:")
    print(f"  Files processed:    {len(args.input)}")
    print(f"  ATT notifications:  {total_packets:,}")
    print(f"  Sensor records:     {total_sensor:,}")
    print(f"  New records:        {total_new:,}")
    print(f"  Duplicates skipped: {total_dupes:,}")

    if all_records:
        ts_min = min(r["timestamp"] for r in all_records)
        ts_max = max(r["timestamp"] for r in all_records)
        print(f"  Date range: {datetime.fromtimestamp(ts_min, tz=timezone.utc)} -> "
              f"{datetime.fromtimestamp(ts_max, tz=timezone.utc)}")

    # DB totals
    cursor = conn.execute("""
        SELECT COUNT(*), MIN(timestamp), MAX(timestamp)
        FROM sensor_records
    """)
    row = cursor.fetchone()
    if row[0]:
        print(f"\nDB total: {row[0]:,} records")
        if row[1] and row[2]:
            print(f"DB range: {datetime.fromtimestamp(row[1], tz=timezone.utc)} -> "
                  f"{datetime.fromtimestamp(row[2], tz=timezone.utc)}")

    conn.close()
    print(f"\nDone: {args.output}")


if __name__ == "__main__":
    main()
