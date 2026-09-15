"""algokit command line: list algorithms, run them, score them."""
from __future__ import annotations

import argparse
from datetime import datetime

from . import algos  # noqa: F401  (registers everything)
from .core import evaluate, io, registry
from .core.types import Profile


def _profile(args) -> Profile:
    return Profile(age=args.age, weight_kg=args.weight, height_cm=args.height,
                   sex=args.sex, body_fat=args.body_fat)


def cmd_list(args) -> int:
    for name in registry.names():
        print("  " + registry.get(name).describe())
    print(f"\ndaily-score: {', '.join(registry.daily()) or '-'}")
    print(f"sleep-stage: {', '.join(registry.staging()) or '-'}")
    return 0


def cmd_days(args) -> int:
    days = io.available_days(min_records=args.min_records)
    truth = io.load_ground_truth()
    both = [d for d in days if d in truth]
    print(f"days with >= {args.min_records} sensor records: {len(days)}")
    print(f"of those, with Whoop ground truth:            {len(both)}")
    if both:
        print(f"range: {both[0]} .. {both[-1]}")
    return 0


def cmd_eval(args) -> int:
    algo = registry.get(args.algo)
    truth = io.load_ground_truth()
    days = io.available_days(min_records=args.min_records)
    days = [d for d in days if d in truth]
    if args.since:
        since = datetime.strptime(args.since, "%Y-%m-%d").date()
        days = [d for d in days if d >= since]
    if args.limit:
        days = days[-args.limit:]
    if not days:
        print("no days match; try --min-records lower")
        return 1

    print(f"{algo.describe()}")
    print(f"scoring {len(days)} days: {days[0]} .. {days[-1]}\n")
    res = evaluate.run(algo, days, _profile(args), truth, verbose=args.verbose)

    ag = res.daily_agreement()
    if ag:
        print("daily scores vs Whoop:")
        for a in ag:
            print("  " + str(a))
    if res.hypnograms:
        n, mae, bias = res.tst_agreement()
        print(f"\nsleep staging ({len(res.hypnograms)} nights):")
        if n:
            print(f"  total sleep time   n={n} MAE={mae:.1f} min  bias={bias:+.1f} min")
        sd = res.stage_duration_agreement()
        for s, v in sd.items():
            if v == v:
                print(f"  {s:<6} duration MAE  {v:6.1f} min")
        sa = res.stage_agreement()
        if sa:
            print(f"\n  4-stage epoch agreement: {sa}")
        sw = res.sleep_wake_agreement()
        if sw:
            print(f"  sleep/wake:              {sw}")
    if res.skipped:
        print(f"\nskipped: {res.skipped}")
    return 0


def cmd_precompute(args) -> int:
    from .core.precompute import build
    idx = build(_profile(args), args.min_records, args.limit)
    print(f"{idx['generated_for_days']} days, {len(idx['algorithms'])} algorithms")
    for s in idx["summary"]:
        acc = f"{s['accuracy']*100:.1f}%" if s.get("accuracy") else "-"
        sw = f"{s['sleep_wake']*100:.1f}%" if s.get("sleep_wake") else "-"
        print(f"  {s['name']:<14} nights={s.get('nights',0):<4} 4-stage={acc:<7} sleep/wake={sw}")
    return 0


def cmd_cache(args) -> int:
    from .core.cache import CACHE_DIR, clear
    if args.clear:
        print(f"removed {clear(args.namespace)} cached files")
    else:
        print(f"cache dir: {CACHE_DIR}")
        if CACHE_DIR.exists():
            for d in sorted(p for p in CACHE_DIR.iterdir() if p.is_dir()):
                n = sum(1 for _ in d.rglob("*"))
                print(f"  {d.name:<18} {n} files")
    return 0


def cmd_new(args) -> int:
    from .scaffold import create
    path = create(args.name, args.kind, args.source)
    print(f"created {path}")
    print("registered in algos/__init__.py — `algokit list` will show it once "
          "you fill in the model")
    return 0


def cmd_serve(args) -> int:
    from .web import serve
    serve(args.host, args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="algokit", description=__doc__)
    p.add_argument("--age", type=float, default=30.0)
    p.add_argument("--weight", type=float, default=75.0)
    p.add_argument("--height", type=float, default=178.0)
    p.add_argument("--sex", choices=["male", "female"], default="male")
    p.add_argument("--body-fat", type=float, default=None)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="show registered algorithms").set_defaults(fn=cmd_list)

    d = sub.add_parser("days", help="show data coverage")
    d.add_argument("--min-records", type=int, default=20000)
    d.set_defaults(fn=cmd_days)

    e = sub.add_parser("eval", help="run an algorithm and score it vs Whoop")
    e.add_argument("algo")
    e.add_argument("--limit", type=int, default=None, help="use only the last N days")
    e.add_argument("--since", type=str, default=None)
    e.add_argument("--min-records", type=int, default=20000)
    e.add_argument("--verbose", action="store_true")
    e.set_defaults(fn=cmd_eval)

    pc = sub.add_parser("precompute", help="compute everything the UI shows, once")
    pc.add_argument("--limit", type=int, default=None)
    pc.add_argument("--min-records", type=int, default=20000)
    pc.set_defaults(fn=cmd_precompute)

    ca = sub.add_parser("cache", help="inspect or clear the cache")
    ca.add_argument("--clear", action="store_true")
    ca.add_argument("--namespace", default=None)
    ca.set_defaults(fn=cmd_cache)

    nw = sub.add_parser("new", help="scaffold a new algorithm package")
    nw.add_argument("name", help="lower_snake_case package name")
    nw.add_argument("--kind", choices=["stages", "daily", "both"], default="both")
    nw.add_argument("--source", default="TODO: paper or repo")
    nw.set_defaults(fn=cmd_new)

    w = sub.add_parser("serve", help="start the local web UI")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8777)
    w.set_defaults(fn=cmd_serve)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
