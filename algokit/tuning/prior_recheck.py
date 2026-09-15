"""Re-verify baseline + the blend candidate after harness.py changed underneath
(per-night index arrays are now time-sorted)."""
from dataclasses import replace
import research as R

base = R.baseline_config()
for name, cfg in [
    ("baseline", base),
    ("blend gw1.0 awb9 remb1.0", replace(base, em_mode="blend", gate_w=1.0, aw_boost=9, rem_boost=1.0)),
    ("blend gw0.8 awb9 remb1.3", replace(base, em_mode="blend", gate_w=0.8, aw_boost=9, rem_boost=1.3)),
    ("blend gw0.6 awb9 remb1.3", replace(base, em_mode="blend", gate_w=0.6, aw_boost=9, rem_boost=1.3)),
]:
    r = R.evaluate(cfg)
    print(f"{name:26s} acc={r['acc']*100:.2f} k={r['kappa']:.4f} "
          f"minr={r['min_recall']*100:.1f} st={r['structure_err']:.3f} "
          f"obj={r['objective']:.4f} rec={ {k: round(v,3) for k,v in r['recall'].items()} }")
