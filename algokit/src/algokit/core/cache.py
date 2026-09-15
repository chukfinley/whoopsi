"""Disk + memory caching.

Everything in this toolkit is deterministic given (data on disk, algorithm,
parameters), so nothing should ever be computed twice. Three layers were slow
enough to matter:

  * `load_ground_truth()` parsed 289 deep-dive payloads on *every* call
  * each night re-read ~28k rows out of a 1.3 GB sqlite file
  * the web UI re-ran a full evaluation per click, in its own process

So: memoise in-process, and persist to `.cache/` so a second process (the UI)
gets the first one's work for free.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any, Callable

CACHE_DIR = Path(__file__).resolve().parents[3] / ".cache"


def _key(*parts: Any) -> str:
    raw = json.dumps(parts, default=str, sort_keys=True).encode()
    return hashlib.sha1(raw).hexdigest()[:20]


def disk_cached(namespace: str, *parts: Any, compute: Callable[[], Any],
                enabled: bool = True) -> Any:
    """Return a cached value, computing and storing it on a miss."""
    if not enabled:
        return compute()
    d = CACHE_DIR / namespace
    f = d / f"{_key(*parts)}.pkl"
    if f.exists():
        try:
            with f.open("rb") as fh:
                return pickle.load(fh)
        except Exception:
            f.unlink(missing_ok=True)   # a corrupt entry is just a miss
    value = compute()
    try:
        d.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        with tmp.open("wb") as fh:
            pickle.dump(value, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(f)                   # atomic, so a killed run cannot corrupt
    except Exception:
        pass
    return value


def source_fingerprint(*paths: Path) -> str:
    """Cheap identity for input files: size + mtime, not a full hash, because
    the sensor database is over a gigabyte."""
    sig = []
    for p in paths:
        p = Path(p)
        sig.append((str(p), p.stat().st_size, int(p.stat().st_mtime)) if p.exists() else (str(p), 0, 0))
    return _key(*sig)


def clear(namespace: str | None = None) -> int:
    """Delete cached entries. Returns how many files went."""
    target = CACHE_DIR / namespace if namespace else CACHE_DIR
    if not target.exists():
        return 0
    n = 0
    for f in target.rglob("*.pkl"):
        f.unlink()
        n += 1
    return n
