"""Copy selected rows from raw_results.json onto the shared ctx leaderboard.

The family scan produces a lot of rows and most of them are only interesting as
a group, so the leaderboard gets the ones that carry a conclusion rather than
every run.

    python3 raw_record.py <spec> [<spec> ...]
"""
import json
import sys
from pathlib import Path

import ctx_lib as C

HERE = Path(__file__).resolve().parent
RES = HERE / "raw_results.json"

HYP = ("The context stacker only ever sees the base model's opinions, never the "
       "measurements behind them, so appending the original features should "
       "recover what the 125->4 compression threw away")


def main():
    rows = {r["spec"]: r for r in json.loads(RES.read_text())
            if r.get("mode", "full") == "full"}
    ref = rows.get("ref")
    for spec in sys.argv[1:]:
        r = rows[spec]
        res = {k: r[k] for k in ("acc", "kappa", "recall", "min_recall",
                                 "n_features", "beats_context_ref",
                                 "beats_shipped")}
        note = ""
        if ref and spec != "ref":
            note = (f"vs reference in the same sweep: acc {ref['acc']*100:.2f}% "
                    f"kappa {ref['kappa']:.4f} min_recall {ref['min_recall']*100:.1f}%"
                    f" -> dacc {(r['acc']-ref['acc'])*100:+.2f}pp "
                    f"dkappa {r['kappa']-ref['kappa']:+.4f} "
                    f"dmin_recall {(r['min_recall']-ref['min_recall'])*100:+.1f}pp")
        C.record(f"raw_{spec}", HYP, res, r["config"], note)
        C.show(spec, r)
        if note:
            print("   ", note)


if __name__ == "__main__":
    main()
