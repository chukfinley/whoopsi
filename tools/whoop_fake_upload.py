"""Build fake AA01 0x2F sensor packets and upload to Whoop API.

Tests whether Whoop server-side accepts synthesized sensor data and
creates activities/scores from it.

USAGE:
    python3 whoop_fake_upload.py --dry-run   # build payload, print, no send
    python3 whoop_fake_upload.py --send      # actual POST to Whoop
"""
import argparse
import binascii
import gzip
import json
import os
import struct
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests


TOKEN_PATH = Path.home() / ".whoop" / "token.json"
ENDPOINT = "https://api.prod.whoop.com/metrics-service/v1/metrics"

USER_AGENT = "Whoop-Android\\5.443.0"

PKT_TYPE_SENSOR = 0x2F


def crc16_modbus(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc & 0xFFFF


def build_sensor_packet(ts: int, hr: int, spo2: int = 97, accel=(0.02, 0.03, 0.98), gyro: float = 0.5) -> bytes:
    """Build a 124-byte AA01 packet (Format A historical sensor).

    Layout (matches WhoopDataDecoder.kt + addon decoder):
      inner[0]   = 0x2F packet type
      inner[1]   = 0x12 (sub-format indicator for Format A)
      inner[2-6] = sub-header / counter / flags
      inner[7-10]= timestamp uint32 LE
      inner[11-13]= flags
      inner[14]  = SpO2 raw (percentage = +10, valid 1-99)
      inner[15]  = RR count
      inner[16-17]= RR1 ms uint16 LE (HR = 60000/rr1)
      inner[18-19]= RR2 ms uint16 LE
      inner[36-39] = gyro float32 BE
      inner[40-51] = accel x/y/z float32 BE
    """
    inner = bytearray(112)
    inner[0] = PKT_TYPE_SENSOR
    inner[1] = 0x12
    # Timestamp
    struct.pack_into("<I", inner, 7, ts)
    # SpO2 (stored as raw, decoder adds +10)
    if 11 <= spo2 <= 100:
        inner[14] = max(1, spo2 - 10)
    # RR data — HR target
    rr1 = max(300, min(2000, 60000 // max(hr, 30)))
    inner[15] = 1  # rr_count
    struct.pack_into("<H", inner, 16, rr1)
    struct.pack_into("<H", inner, 18, rr1)  # rr2 = same
    # Motion: gyro + accel as BE floats
    struct.pack_into(">f", inner, 36, gyro)
    struct.pack_into(">f", inner, 40, accel[0])
    struct.pack_into(">f", inner, 44, accel[1])
    struct.pack_into(">f", inner, 48, accel[2])

    payload_len = len(inner)
    length_field = payload_len + 4  # +CRC32

    # Header
    header = bytearray(8)
    header[0] = 0xAA
    header[1] = 0x01
    struct.pack_into("<H", header, 2, length_field)
    header[4] = 0x01  # routing: strap→app
    header[5] = 0x00
    h_crc = crc16_modbus(bytes(header[:6]))
    struct.pack_into("<H", header, 6, h_crc)

    # Payload CRC32
    p_crc = binascii.crc32(bytes(inner)) & 0xFFFFFFFF

    return bytes(header) + bytes(inner) + struct.pack("<I", p_crc)


def build_fake_nap(start_ts: int, duration_sec: int = 1800, hr: int = 55) -> bytes:
    """Build concatenated AA01 packets for a fake nap."""
    pkts = []
    import random
    random.seed(start_ts)
    for i in range(duration_sec):
        # Slight HR variability ±3 bpm
        h = max(45, hr + random.randint(-3, 3))
        # Very low movement, mostly Z=gravity
        accel = (
            0.01 + random.uniform(-0.005, 0.005),
            0.02 + random.uniform(-0.005, 0.005),
            0.97 + random.uniform(-0.01, 0.01),
        )
        gyro = random.uniform(0.1, 0.8)
        pkts.append(build_sensor_packet(start_ts + i, h, spo2=97, accel=accel, gyro=gyro))
    return b"".join(pkts)


def load_token() -> str:
    if not TOKEN_PATH.exists():
        sys.exit("No token.json — run `whoop login` first")
    td = json.loads(TOKEN_PATH.read_text())
    tok = td.get("access_token") or td.get("AccessToken")
    if not tok:
        sys.exit("No access_token in token.json")
    return tok


def post_metrics(body_gz: bytes, token: str, strap_serial: str | None = None) -> tuple[int, dict, bytes]:
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/octet-stream",
        "Content-Encoding": "gzip",
        "Accept-Encoding": "gzip",
        "User-Agent": USER_AGENT,
        "x-whoop-app-version": "5.443.0",
        "x-whoop-device-platform": "ANDROID",
        "x-whoop-time-zone": "Europe/Berlin",
        "x-whoop-strap-id": strap_serial or "5AG0206142",
        "x-whoop-hw-version": "13.82.0",
        "x-whoop-fw-version": "50.36.2.0",
        "x-whoop-dsp-version": "11.1.32",
        "x-whoop-binary-version": "5",
        "x-whoop-binary-flags": "0",
    }
    r = requests.post(ENDPOINT, data=body_gz, headers=headers, timeout=30)
    return r.status_code, dict(r.headers), r.content


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", help="ISO datetime local (CEST) for nap start, default = today 11:00 local")
    ap.add_argument("--duration", type=int, default=1800, help="Nap duration in seconds")
    ap.add_argument("--hr", type=int, default=55, help="Target HR bpm during nap")
    ap.add_argument("--strap-serial", default=os.environ.get("WHOOP_STRAP_SERIAL"))
    ap.add_argument("--dry-run", action="store_true", help="Build only, no POST")
    ap.add_argument("--send", action="store_true", help="Actually POST to Whoop")
    args = ap.parse_args()

    tz = timezone(timedelta(hours=2))  # CEST
    if args.start:
        start_dt = datetime.fromisoformat(args.start).replace(tzinfo=tz)
    else:
        today = datetime.now(tz).date()
        start_dt = datetime.combine(today, datetime.min.time()).replace(hour=11, tzinfo=tz)
    start_ts = int(start_dt.timestamp())

    print(f"Fake nap window:")
    print(f"  Start (local CEST): {start_dt}")
    print(f"  Start (UTC):        {datetime.fromtimestamp(start_ts, tz=timezone.utc)}")
    print(f"  Duration:           {args.duration}s = {args.duration/60:.1f} min")
    print(f"  Target HR:          {args.hr} bpm")
    print(f"  Packets:            {args.duration} (1 Hz)")

    body = build_fake_nap(start_ts, args.duration, args.hr)
    print(f"\nUncompressed body: {len(body):,} bytes ({len(body)/1024:.1f} KB)")

    body_gz = gzip.compress(body, compresslevel=6)
    print(f"Gzipped body:      {len(body_gz):,} bytes ({len(body_gz)/1024:.1f} KB)")

    # Sanity: first packet decode
    print(f"\nFirst packet hex (first 32 bytes): {body[:32].hex()}")

    if args.dry_run and not args.send:
        print("\n[DRY-RUN] not sending. Pass --send to actually upload.")
        return

    if not args.send:
        print("\nUse --send to actually POST")
        return

    token = load_token()
    print(f"\nPOST {ENDPOINT}")
    print(f"  Authorization: Bearer {token[:30]}...")
    print(f"  Body size: {len(body_gz):,} gz / {len(body):,} raw")

    status, resp_hdr, resp_body = post_metrics(body_gz, token, strap_serial=args.strap_serial)
    print(f"\n=== Response ===")
    print(f"  Status: {status}")
    for k, v in resp_hdr.items():
        if k.lower() in ("content-type", "content-length", "x-amzn-requestid", "x-amzn-errortype"):
            print(f"  {k}: {v}")
    print(f"\n  Body ({len(resp_body)} bytes): {resp_body[:500]!r}")


if __name__ == "__main__":
    main()
