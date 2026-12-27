import sys, json
for f in sys.argv[1:]:
    r = json.load(open(f)); print('==', r['tag'])
    for ds, m in r['datasets'].items():
        print(f"{ds:10s} n={m['nights']:4d} kappa={m['kappa']:.3f} acc={m['acc']:.3f} sleep/wake_kappa={m['kappa_sleep_wake']:.3f} TST_MAE={m['tst_mae_min']:5.1f}min bias={m['tst_bias_min']:6.1f} within30={m['tst_within_30min']:.2f}")
