#!/usr/bin/env python3
"""
WHOOP Data-Donor collection server.

Receives raw HTTP/2 plaintext blobs mirrored by the donor APK (donor.js).
Each POST /donate carries {device, dir, ts, b64}. We append the decoded bytes
to a per-device, per-direction raw stream file. A separate step decodes those
with tools/decode_h2_traffic.py and imports via tools/import_traffic_to_db.py.

Run:  uvicorn server:app --host 0.0.0.0 --port 8787
"""
import base64
import json
import os
import time
from pathlib import Path

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse

DATA = Path(os.environ.get("DONOR_DATA", Path(__file__).parent / "data"))
DATA.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="whoop-donor-collect")


def _safe(s: str, n: int = 40) -> str:
    return "".join(c for c in (s or "") if c.isalnum() or c in "-_")[:n] or "unknown"


@app.post("/donate")
async def donate(request: Request):
    # Content-Type may be application/json; parse defensively.
    raw = await request.body()
    try:
        obj = json.loads(raw)
    except Exception:
        raise HTTPException(400, "bad json")

    device = _safe(obj.get("device") or request.headers.get("X-Donor-Device", "unknown"))
    direction = _safe(obj.get("dir") or request.headers.get("X-Donor-Dir", "NA"), 4)
    ts = int(obj.get("ts") or time.time() * 1000)
    b64 = obj.get("b64", "")
    try:
        payload = base64.b64decode(b64)
    except Exception:
        raise HTTPException(400, "bad b64")
    if not payload:
        return {"ok": True, "stored": 0}

    ddir = DATA / device
    ddir.mkdir(exist_ok=True)

    # Append to a rolling raw stream per direction (server decodes HTTP/2 later).
    stream = ddir / f"{direction}.stream.bin"
    with open(stream, "ab") as f:
        f.write(payload)

    # Also keep individual timestamped blobs (audit / re-decode).
    blob = ddir / f"{ts}_{direction}.bin"
    with open(blob, "wb") as f:
        f.write(payload)

    # Update "latest" pointer + manifest so we always know each donor's newest data.
    manifest = ddir / "manifest.json"
    m = {}
    if manifest.exists():
        try:
            m = json.loads(manifest.read_text())
        except Exception:
            m = {}
    m["device"] = device
    m["last_seen"] = ts
    m["last_dir"] = direction
    m["total_bytes"] = m.get("total_bytes", 0) + len(payload)
    m["blobs"] = m.get("blobs", 0) + 1
    manifest.write_text(json.dumps(m, indent=2))

    return {"ok": True, "stored": len(payload), "device": device}


@app.get("/stats")
async def stats():
    out = []
    for d in sorted(DATA.iterdir()):
        mf = d / "manifest.json"
        if mf.exists():
            try:
                out.append(json.loads(mf.read_text()))
            except Exception:
                pass
    total = sum(x.get("total_bytes", 0) for x in out)
    return JSONResponse({"donors": len(out), "total_bytes": total, "detail": out})


@app.get("/")
async def root():
    return {"service": "whoop-donor-collect", "endpoints": ["/donate (POST)", "/stats (GET)"]}
