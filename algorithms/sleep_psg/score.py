"""Combined score: mean kappa over wrist PSG sets (walch, psgwatch, aauwss) and WHOOP nights."""
import sys, json, glob
rows = []
for f in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else 'sleep_psg/results/*.json')):
    r = json.load(open(f)); d = r['datasets']
    if not all(k in d for k in ('walch', 'psgwatch', 'aauwss', 'whoop')): continue
    wr = (d['walch']['kappa'] + d['psgwatch']['kappa'] + d['aauwss']['kappa']) / 3
    rows.append((0.5 * wr + 0.5 * d['whoop']['kappa'], r['tag'], wr, d['whoop']['kappa'], d['whoop']['tst_mae_min'], d['walch']['tst_mae_min'], d.get('hmc', {}).get('kappa')))
for s, t, wr, wk, wt, at, hk in sorted(rows, reverse=True):
    print(f"{s:.4f} {t:22s} wristPSG_k={wr:.3f} whoop_k={wk:.3f} whoop_TST={wt}min walch_TST={at}min hmc_k={hk}")
