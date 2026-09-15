"""Shared helpers for the context-window shape search (shape_*.py)."""
import time
import ctx_lib as C


def run(name, offsets, hypothesis, notes="", record=True, **kw):
    offs = list(offsets)
    t0 = time.time()
    X = C.build(offs)
    r = C.evaluate(X, **kw)
    dt = time.time() - t0
    C.show(f"{name} (n={len(offs)})", r)
    print(f"{'':36} offsets={offs}  [{dt:.0f}s]", flush=True)
    if record:
        cfg = {"offsets": offs, "n_offsets": len(offs)}
        cfg.update(kw)
        C.record(f"shape:{name}", hypothesis, r, cfg, notes)
    return r
