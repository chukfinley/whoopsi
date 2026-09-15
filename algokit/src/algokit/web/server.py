"""Static file server for the algokit UI.

Deliberately dumb: it serves the UI assets and the JSON that
`algokit precompute` already wrote. No evaluation happens on a request, so a
click is a disk read and nothing else.
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from ..core.precompute import WEB_DIR

# The tuning leaderboard is written by the research workers, not by
# precompute, so it is served straight from where they append to it.
TUNING = Path(__file__).resolve().parents[3] / "tuning"
LEADERBOARD = TUNING / "leaderboard.json"
CTX_LEADERBOARD = TUNING / "ctx_leaderboard.json"

STATIC = Path(__file__).resolve().parent / "static"
CONTENT_TYPES = {".html": "text/html; charset=utf-8",
                 ".js": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8",
                 ".json": "application/json"}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _file(self, path: Path, root: Path) -> None:
        p = path.resolve()
        if not str(p).startswith(str(root.resolve())) or not p.is_file():
            return self._json({"error": f"not found: {path.name}"}, 404)
        self._send(200, p.read_bytes(), CONTENT_TYPES.get(p.suffix, "application/octet-stream"))

    def do_GET(self) -> None:
        u = urlparse(self.path)
        path = unquote(u.path)
        if path in ("/", "/index.html"):
            return self._file(STATIC / "index.html", STATIC)
        if path.startswith("/static/"):
            return self._file(STATIC / path[len("/static/"):], STATIC)
        if path == "/data/index.json":
            f = WEB_DIR / "index.json"
            if not f.exists():
                return self._json({"error": "not precomputed",
                                   "hint": "run: algokit precompute"}, 503)
            return self._file(f, WEB_DIR)
        if path == "/data/research.json":
            def load(f):
                if not f.exists():
                    return []
                try:
                    return json.loads(f.read_text())
                except json.JSONDecodeError:
                    return []   # a worker may be mid-write; empty beats a 500
            def score(row, field):
                """Sort key that survives whatever a worker actually wrote.

                These files are appended to by parallel workers, and at least
                one recorded a nested object where a number was expected. A
                malformed row should sort last, not take the whole endpoint
                down with a TypeError.
                """
                v = (row.get("result") or {}).get(field)
                return -v if isinstance(v, (int, float)) else 9e9

            rows = load(LEADERBOARD)
            rows.sort(key=lambda r: score(r, "objective"))
            ctx = load(CTX_LEADERBOARD)
            ctx.sort(key=lambda r: score(r, "acc"))
            return self._json({"rows": rows, "ctx": ctx})
        if path.startswith("/data/day/"):
            return self._file(WEB_DIR / "day" / Path(path).name, WEB_DIR)
        self._json({"error": "not found"}, 404)


def serve(host: str = "127.0.0.1", port: int = 8777) -> None:
    if not (WEB_DIR / "index.json").exists():
        print("warning: nothing precomputed yet — run `algokit precompute` first")
    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"algokit UI on http://{host}:{port}  (ctrl-c to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        srv.server_close()
