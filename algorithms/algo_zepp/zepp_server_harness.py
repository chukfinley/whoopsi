#!/usr/bin/env python3
"""Runs ON THE SERVER (/root/zepp_re/recompile/arm). Reads a nights JSON
(produced by prep_zepp_v2.py), calls the REAL libzeppsleep.so via zepp_run.py
for each night, writes segments back to an output JSON.

Usage (on server):
    python3 zepp_server_harness.py in_nights.json out_segs.json
"""
import sys, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zepp_run  # the real-lib wrapper in the same dir


def main():
    in_path, out_path = sys.argv[1], sys.argv[2]
    nights = json.load(open(in_path))
    out = []
    for nt in nights:
        p = nt["person"]
        try:
            segs = zepp_run.run_sleep(
                hr_target=bytes(nt["hr_target"]),
                hr_prev=bytes(nt["hr_prev"]),
                algo_target=bytes(nt["algo_target"]),
                algo_prev=bytes(nt["algo_prev"]),
                algo_next=None,
                gender=p["gender"], height=p["height"], weight=p["weight"],
                age=p["age"], goal=p["goal"],
            )
            err = None
        except Exception as e:  # noqa: BLE001
            segs, err = [], f"{type(e).__name__}: {e}"
        out.append({"date": nt["date"], "segments": segs, "error": err})
        nseg = len(segs)
        modes = {}
        for s, e2, m in segs:
            modes[m] = modes.get(m, 0) + (e2 - s + 1)
        print(f"  {nt['date']}: {nseg} segs  modes={modes}  err={err}")
    json.dump(out, open(out_path, "w"))
    print(f"wrote {len(out)} -> {out_path}")


if __name__ == "__main__":
    main()
