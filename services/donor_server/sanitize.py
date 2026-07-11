#!/usr/bin/env python3
"""
Strip auth/identity material from decoded WHOOP donor traffic.

The raw donor blobs are HTTP/2 wire bytes; tokens sit in HPACK-compressed headers,
so they can only be removed AFTER decoding (tools/decode_h2_traffic.py). Run this on
the decoded output before storing/using it, then delete the raw blobs.

Provides:
  redact_headers(dict) -> dict     # drop/blank sensitive headers
  scrub_text(str)      -> str      # regex-redact bearer/JWT/cognito tokens anywhere
  sanitize_file(path)              # in-place scrub of a decoded text/json file

CLI:  sanitize.py <decoded_dir_or_file> [more ...]
"""
import re
import sys
from pathlib import Path

SENSITIVE_HEADERS = {
    "authorization", "cookie", "set-cookie", "x-amz-security-token",
    "x-api-key", "x-auth-token", "proxy-authorization", "www-authenticate",
    "x-whoop-user-id", "x-user-id",
}

# JWTs, Bearer tokens, Cognito-style ids, long base64/hex secrets
TOKEN_PATTERNS = [
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]{16,}", re.I),
    re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),  # JWT
    re.compile(r'"(access_token|id_token|refresh_token|token)"\s*:\s*"[^"]+"', re.I),
    re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I),  # UUID/sub
]


def redact_headers(headers: dict) -> dict:
    out = {}
    for k, v in headers.items():
        if k.lower() in SENSITIVE_HEADERS:
            out[k] = "<redacted>"
        else:
            out[k] = v
    return out


def scrub_text(text: str) -> str:
    for pat in TOKEN_PATTERNS:
        text = pat.sub("<redacted>", text)
    return text


def sanitize_file(path: Path) -> int:
    try:
        raw = path.read_text(errors="replace")
    except Exception:
        return 0
    scrubbed = scrub_text(raw)
    if scrubbed != raw:
        path.write_text(scrubbed)
        return 1
    return 0


def main(argv):
    if not argv:
        print(__doc__)
        return 1
    changed = 0
    for arg in argv:
        p = Path(arg)
        files = p.rglob("*") if p.is_dir() else [p]
        for f in files:
            if f.is_file() and f.suffix in (".txt", ".json", ".log", ".ndjson", ""):
                changed += sanitize_file(f)
    print(f"[sanitize] redacted {changed} file(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
