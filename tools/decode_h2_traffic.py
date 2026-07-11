#!/usr/bin/env python3
"""Decode captured HTTP/2 binary traffic from Frida SSL hooks.

SSL_write/read capture chunks that don't align to HTTP/2 frame boundaries.
This script concatenates everything into a byte stream and parses HTTP/2 frames.

Usage:
    python3 decode_h2_traffic.py ~/captured_traffic/
"""

import struct, json, gzip, zlib, sys
from pathlib import Path
from collections import defaultdict

try:
    import hpack
except ImportError:
    print("pip install hpack")
    sys.exit(1)

FRAME_TYPES = {
    0: "DATA",
    1: "HEADERS",
    2: "PRIORITY",
    3: "RST_STREAM",
    4: "SETTINGS",
    5: "PUSH_PROMISE",
    6: "PING",
    7: "GOAWAY",
    8: "WINDOW_UPDATE",
    9: "CONTINUATION",
}


def parse_frames(data):
    """Parse all HTTP/2 frames from a byte stream."""
    frames = []
    pos = 0
    while pos + 9 <= len(data):
        length = (data[pos] << 16) | (data[pos + 1] << 8) | data[pos + 2]
        ftype = data[pos + 3]
        flags = data[pos + 4]
        sid = struct.unpack(">I", data[pos + 5 : pos + 9])[0] & 0x7FFFFFFF
        pos += 9

        # Sanity check: frame length shouldn't be absurdly large
        if length > 16 * 1024 * 1024:  # > 16MB is suspicious
            break

        if pos + length > len(data):
            break  # Incomplete frame

        payload = data[pos : pos + length]
        pos += length
        frames.append(
            {
                "type": ftype,
                "flags": flags,
                "sid": sid,
                "length": length,
                "payload": payload,
            }
        )
    return frames, pos


def try_decompress(data):
    """Try gzip, zlib, brotli, raw UTF-8."""
    for fn in [gzip.decompress, zlib.decompress, lambda d: zlib.decompress(d, -15)]:
        try:
            return fn(data).decode("utf-8", errors="replace")
        except:
            pass
    try:
        import brotli

        return brotli.decompress(data).decode("utf-8", errors="replace")
    except:
        pass
    try:
        t = data.decode("utf-8")
        if (
            len(t) > 0
            and sum(c.isprintable() or c in "\n\r\t" for c in t) / len(t) > 0.8
        ):
            return t
    except:
        pass
    return None


def main():
    traffic_dir = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "captured_traffic"
    )

    # Concatenate all UP and DN files separately, in order
    up_files = sorted(traffic_dir.glob("*_UP.bin"), key=lambda f: f.name)
    dn_files = sorted(traffic_dir.glob("*_DN.bin"), key=lambda f: f.name)

    print(f"Files: {len(up_files)} UP, {len(dn_files)} DN")

    for direction, files in [("UPLOAD", up_files), ("DOWNLOAD", dn_files)]:
        print(f"\n{'=' * 80}")
        print(f"  {direction}")
        print(f"{'=' * 80}")

        # Concatenate all into one byte stream
        stream = bytearray()
        for f in files:
            stream.extend(f.read_bytes())

        print(f"Total bytes: {len(stream):,}")

        # Parse HTTP/2 frames
        decoder = hpack.Decoder()
        frames, consumed = parse_frames(bytes(stream))
        print(f"Parsed {len(frames)} HTTP/2 frames ({consumed:,} bytes consumed)\n")

        # Track streams
        stream_headers = {}  # sid → headers dict
        stream_data = defaultdict(bytearray)  # sid → accumulated data

        results = []

        for frame in frames:
            sid = frame["sid"]
            ftype = frame["type"]
            flags = frame["flags"]
            payload = frame["payload"]

            if ftype == 1:  # HEADERS
                offset = 0
                if flags & 0x08:  # PADDED
                    pad = payload[0]
                    offset = 1
                    payload = payload[offset : len(payload) - pad]
                    offset = 0
                if flags & 0x20:  # PRIORITY
                    offset += 5
                try:
                    hdrs = decoder.decode(payload[offset:])
                    header_dict = {}
                    for k, v in hdrs:
                        k = k.decode() if isinstance(k, bytes) else k
                        v = v.decode() if isinstance(v, bytes) else v
                        header_dict[k] = v

                    stream_headers[sid] = header_dict

                    method = header_dict.get(":method", "")
                    path = header_dict.get(":path", "")
                    status = header_dict.get(":status", "")
                    authority = header_dict.get(":authority", "")
                    content_type = header_dict.get("content-type", "")

                    if method:
                        url = f"https://{authority}{path}" if authority else path
                        print(f">>> {method} {url}")
                        for k, v in header_dict.items():
                            if k not in (
                                ":method",
                                ":path",
                                ":scheme",
                                ":authority",
                                ":status",
                            ):
                                print(f"    {k}: {v[:120]}")
                    elif status:
                        # Find matching request
                        print(f"<<< HTTP {status} (stream {sid})")
                        for k, v in header_dict.items():
                            if k not in (":status",):
                                print(f"    {k}: {v[:120]}")

                    results.append({"stream": sid, "headers": header_dict})

                except Exception as e:
                    print(f"  [HPACK error stream {sid}: {e}]")

            elif ftype == 0:  # DATA
                stream_data[sid].extend(payload)

                # If END_STREAM, decode body
                if flags & 0x01:
                    body = bytes(stream_data[sid])
                    decoded = try_decompress(body)

                    hdrs = stream_headers.get(sid, {})
                    method = hdrs.get(":method", "")
                    path = hdrs.get(":path", "")

                    label = f"{method} {path}" if method else f"stream {sid}"

                    if decoded:
                        # Try JSON
                        try:
                            parsed = json.loads(decoded)
                            preview = json.dumps(parsed, indent=2, ensure_ascii=False)
                            if len(preview) > 1000:
                                print(
                                    f"    BODY [{label}] ({len(body)}→{len(decoded)} bytes, JSON):"
                                )
                                print(f"    {preview[:1000]}...")
                            else:
                                print(
                                    f"    BODY [{label}] ({len(body)}→{len(decoded)} bytes, JSON):"
                                )
                                print(f"    {preview}")
                        except:
                            print(
                                f"    BODY [{label}] ({len(body)}→{len(decoded)} bytes, text):"
                            )
                            print(f"    {decoded[:500]}")
                    else:
                        # Check for protobuf-like structure
                        if body and (
                            body[0] in (0x08, 0x0A, 0x10, 0x12, 0x18, 0x1A, 0x20, 0x22)
                        ):
                            print(
                                f"    BODY [{label}] ({len(body)} bytes, likely protobuf)"
                            )
                        else:
                            print(f"    BODY [{label}] ({len(body)} bytes, binary)")

                        # Show hex preview for binary
                        if len(body) > 0:
                            hex_preview = body[:64].hex()
                            ascii_preview = "".join(
                                chr(b) if 32 <= b < 127 else "." for b in body[:64]
                            )
                            print(f"    Hex:   {hex_preview}")
                            print(f"    ASCII: {ascii_preview}")

                    # Attach body to results
                    for r in reversed(results):
                        if r["stream"] == sid:
                            r["body_size"] = len(body)
                            r["body_decoded"] = decoded[:5000] if decoded else None
                            break

                    stream_data[sid] = bytearray()

            elif ftype == 4:  # SETTINGS
                pass
            elif ftype == 8:  # WINDOW_UPDATE
                pass

    # Save
    out = traffic_dir / "decoded_summary.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=str, ensure_ascii=False)
    print(f"\nSaved to: {out}")


if __name__ == "__main__":
    main()
