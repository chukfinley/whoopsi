"""Put the raw-feature conclusions on the shared ctx leaderboard.

Results are averaged over classifier seeds first. The seed spread on this
dataset is about 0.002 kappa, which is the size of several of the single-family
effects, so a single-seed number cannot separate them and only a mean is worth
recording.

    python3 raw_record.py <spec> [<spec> ...]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

import ctx_lib as C

RES = Path(__file__).resolve().parent / "raw_results.json"

HYP = ("The context stacker only ever sees the base model's opinions, never the "
       "measurements behind them, so appending the original features should "
       "recover what the 125->4 compression threw away")


def agg(rs):
    labs = ("awake", "light", "deep", "rem")
    rec = {k: mean(x["recall"][k] for x in rs) for k in labs}
    return {"acc": mean(x["acc"] for x in rs),
            "kappa": mean(x["kappa"] for x in rs),
            "kappa_sd": pstdev([x["kappa"] for x in rs]),
            "recall": rec,
            "min_recall": min(rec.values()),
            "n_features": rs[0]["n_features"],
            "n_seeds": len(rs),
            "beats_context_ref": mean(x["acc"] for x in rs) > C.CONTEXT_REF["acc"],
            "beats_shipped": mean(x["acc"] for x in rs) > C.BASELINE["acc"]}


def main():
    by = defaultdict(list)
    for r in json.loads(RES.read_text()):
        if r.get("mode", "full") == "full":
            by[r["spec"].split("^")[0]].append(r)

    ref = agg(by["ref"])
    for spec in sys.argv[1:]:
        a = agg(by[spec])
        cfg = dict(by[spec][0]["config"])
        cfg.pop("random_state", None)
        cfg["offsets"] = "range(-8,9)"
        cfg["seeds"] = sorted(int(x["spec"].split("^")[1]) if "^" in x["spec"] else 0
                              for x in by[spec])
        note = (f"mean over {a['n_seeds']} seeds. Reference in the same sweep, "
                f"{ref['n_seeds']} seeds: acc {ref['acc']*100:.2f}% "
                f"kappa {ref['kappa']:.4f} (sd {ref['kappa_sd']:.4f}) "
                f"min_recall {ref['min_recall']*100:.1f}% -> "
                f"dacc {(a['acc']-ref['acc'])*100:+.2f}pp "
                f"dkappa {a['kappa']-ref['kappa']:+.4f} "
                f"dmin_recall {(a['min_recall']-ref['min_recall'])*100:+.1f}pp")
        C.record(f"raw_{spec}", HYP, a, cfg, note)
        C.show(spec, a)
        print("   ", note)


if __name__ == "__main__":
    main()
