#!/usr/bin/env python3
"""Train + cross-validate a device-agnostic sleep stager (BiGRU over a whole night).

Data: data/compact/*.npz (prep/*). Validation: 5 folds grouped by subject; every
dataset is split into all 5 folds, so each recording is predicted exactly once by
a model that never saw that person.

  python3 sleep_psg/train.py --train walch,hmc            # PSG only
  python3 sleep_psg/train.py --train walch,hmc,whoop      # PSG + own WHOOP nights
  python3 sleep_psg/train.py --train whoop                # WHOOP-clone only
Writes results/<tag>.json with per-dataset accuracy / kappa / recall.
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time, hashlib
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from sklearn.metrics import cohen_kappa_score, confusion_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from featurize import featurize, featurize_cov, GROUPS, NAMES

CACHE = HERE / 'data/cache.npz'


def _cache_key(files):
    """Content key: file name + size + mtime of every compact file, plus the featurizer source."""
    h = hashlib.md5(open(HERE / 'featurize.py', 'rb').read())
    for f in files:
        st = os.stat(f); h.update(f'{os.path.basename(f)}:{st.st_size}:{int(st.st_mtime)}'.encode())
    return h.hexdigest()


def build_cache(force=False):
    """Per record: X, M, y (epochs without any sensor sample set to -1), raw label count stats."""
    files = sorted(glob.glob(str(HERE / 'data/compact/*.npz')))
    key = _cache_key(files)
    if CACHE.exists() and not force:
        c = np.load(CACHE, allow_pickle=True)
        if 'key' in c.files and str(c['key']) == key:
            return [dict(X=c['X'][i], M=c['M'][i], y=c['y'][i], ds=str(c['ds'][i]), sub=str(c['sub'][i]),
                         f=str(c['files'][i]), n_unc=int(c['n_unc'][i])) for i in range(len(c['files']))]
    recs, skipped = [], []
    for f in files:
        r = dict(np.load(f, allow_pickle=True))
        if (r['lab'] >= 0).sum() < 60:      # unscored record
            print('skip unscored', os.path.basename(f)); skipped.append(os.path.basename(f)); continue
        X, M, y, t, _, cov = featurize_cov(r)
        y = y.astype(np.int64)
        n_unc = int(((y >= 0) & ~cov).sum())   # scored epochs with no sensor sample at all
        y[~cov] = -1
        if (y >= 0).sum() < 60:
            print('skip no sensor data', os.path.basename(f)); skipped.append(os.path.basename(f)); continue
        recs.append(dict(X=X, M=M, y=y, ds=str(r['dataset']), sub=str(r['subject']), f=os.path.basename(f), n_unc=n_unc))
        print('feat', os.path.basename(f), X.shape, 'uncovered scored', n_unc, flush=True)
    np.savez(CACHE, key=key, files=np.array([r['f'] for r in recs]), skipped=np.array(skipped, dtype=str),
             X=np.array([r['X'] for r in recs], dtype=object), M=np.array([r['M'] for r in recs], dtype=object),
             y=np.array([r['y'] for r in recs], dtype=object), ds=np.array([r['ds'] for r in recs]),
             sub=np.array([r['sub'] for r in recs]), n_unc=np.array([r['n_unc'] for r in recs]))
    return recs


# feature column index per group (time columns are always on)
GIDX = {g: [i for i, n in enumerate(NAMES) if n.startswith(g + '_')] for g in GROUPS}


class Net(nn.Module):
    def __init__(self, d_in, h=64, layers=2, p=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Dropout(p))
        self.gru = nn.GRU(h, h, layers, batch_first=True, bidirectional=True, dropout=p)
        self.out = nn.Sequential(nn.Dropout(p), nn.Linear(2 * h, 4))

    def forward(self, x):
        z, _ = self.gru(self.inp(x))
        return self.out(z)


def make_input(r, drop=None):
    X = r['X'].copy(); M = r['M'].copy()
    if drop:
        for g in drop:
            gi = GROUPS.index(g)
            X[:, GIDX[g]] = 0; M[:, gi] = 0
    return np.hstack([X, M]).astype(np.float32)


def modality_drop(r, rng):
    """Drop each available sensor group with p 0.3, but always keep at least one group."""
    have = [g for gi, g in enumerate(GROUPS) if r['M'][:, gi].mean() > 0.2]
    drop = [g for g in have if rng.random() < 0.3]
    if len(drop) == len(have) and have:
        drop.remove(drop[rng.integers(len(drop))])
    return drop


def train_fold(train, args, dev, seed):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    d_in = train[0]['X'].shape[1] + 3
    net = Net(d_in, args.hidden, args.layers, args.dropout).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-3)
    ys = np.concatenate([r['y'] for r in train]); ys = ys[ys >= 0]
    cw = (len(ys) / (4 * np.bincount(ys, minlength=4).clip(1))) ** 0.5
    loss_f = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=dev), ignore_index=-1, reduction='none')
    dsw = {'whoop': args.whoop_weight}
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * int(np.ceil(len(train) / args.batch)))
    for ep in range(args.epochs):
        net.train()
        order = rng.permutation(len(train))
        for b in range(0, len(order), args.batch):
            batch = [train[i] for i in order[b:b + args.batch]]
            # random crop so the net sees night segments too, keeps padding small
            xs, ys_, ws = [], [], []
            for r in batch:
                T = len(r['y']); L = min(T, args.crop)
                s = rng.integers(0, T - L + 1)
                x = make_input(r, modality_drop(r, rng))[s:s + L]
                xs.append(x); ys_.append(r['y'][s:s + L]); ws.append(dsw.get(r['ds'], 1.0))
            L = max(len(y) for y in ys_)
            X = np.zeros((len(xs), L, d_in), np.float32); Y = np.full((len(xs), L), -1, np.int64)
            for i, (x, y) in enumerate(zip(xs, ys_)):
                X[i, :len(x)] = x; Y[i, :len(y)] = y
            X = torch.from_numpy(X).to(dev); Y = torch.from_numpy(Y).to(dev)
            W = torch.tensor(ws, dtype=torch.float32, device=dev)[:, None].expand_as(Y)
            out = net(X)
            l = loss_f(out.reshape(-1, 4), Y.reshape(-1)).reshape(Y.shape)
            valid = (Y >= 0).float()
            loss = (l * W * valid).sum() / (W * valid).sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    return net


@torch.no_grad()
def predict(net, r, dev, drop=None):
    net.eval()
    x = torch.from_numpy(make_input(r, drop)[None]).to(dev)
    return torch.softmax(net(x)[0], -1).cpu().numpy()


def subject_key(r):
    sub = r['sub']
    if r['ds'] == 'slpdb':          # slp01a / slp01b are one person
        sub = sub.rstrip('ab')
    return f"{r['ds']}:{sub}"


def fold_of(r, k=5):
    return int(hashlib.md5(subject_key(r).encode()).hexdigest(), 16) % k


def night_duration(y, p):
    """Total sleep time (min) per night: true vs predicted, on scored epochs."""
    k = y >= 0
    return (np.isin(y[k], [1, 2, 3]).sum() * 0.5, np.isin(p[k], [1, 2, 3]).sum() * 0.5)


def metrics(y, p):
    k = y >= 0; y, p = y[k], p[k]
    cm = confusion_matrix(y, p, labels=[0, 1, 2, 3])
    rec = (cm.diagonal() / cm.sum(1).clip(1)).round(3).tolist()
    y3 = np.where(y == 2, 1, y); p3 = np.where(p == 2, 1, p)   # wake / NREM / REM
    return dict(n=int(len(y)), acc=round(float((y == p).mean()), 4), kappa=round(float(cohen_kappa_score(y, p)), 4),
                acc3=round(float((y3 == p3).mean()), 4), kappa3=round(float(cohen_kappa_score(y3, p3)), 4),
                recall_awake_light_deep_rem=rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', default='walch,hmc')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--crop', type=int, default=720)
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--dropout', type=float, default=0.3)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--whoop-weight', type=float, default=1.0)
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--rebuild', action='store_true')
    ap.add_argument('--save-final', action='store_true', help='also train on all data and save model')
    ap.add_argument('--final-only', action='store_true', help='skip cross-validation, only train + save final models')
    args = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    recs = build_cache(args.rebuild)
    tr_sets = set(args.train.split(','))
    tag = args.tag or ('train_' + '+'.join(sorted(tr_sets)))
    t0 = time.time()
    P = [np.zeros((len(r['y']), 4)) for r in recs]
    for k in ([] if args.final_only else range(5)):
        train = [r for r in recs if r['ds'] in tr_sets and fold_of(r) != k]
        test = [i for i, r in enumerate(recs) if fold_of(r) == k]
        for s in range(args.seeds):
            net = train_fold(train, args, dev, seed=100 * k + s)
            for i in test:
                P[i] += predict(net, recs[i], dev) / args.seeds
        print(f'fold {k} done {time.time() - t0:.0f}s', flush=True)
    res = {'tag': tag, 'train': sorted(tr_sets), 'args': vars(args), 'datasets': {}}
    for ds in ([] if args.final_only else sorted(set(r['ds'] for r in recs))):
        ii = [i for i, r in enumerate(recs) if r['ds'] == ds]
        y = np.concatenate([recs[i]['y'] for i in ii]); p = np.concatenate([P[i].argmax(1) for i in ii])
        m = metrics(y, p); m['nights'] = len(ii)
        # per-night kappa median (robust headline for small sets)
        # TST per person (slpdb a/b parts are summed before the absolute error)
        per = {}
        for i in ii:
            tt, tp = night_duration(recs[i]['y'], P[i].argmax(1))
            k_ = subject_key(recs[i]); a_ = per.setdefault(k_, [0.0, 0.0]); a_[0] += tt; a_[1] += tp
        tst = np.array(list(per.values()))
        err = tst[:, 1] - tst[:, 0]
        m['persons'] = len(per)
        m['scored_epochs_without_sensor_excluded'] = int(sum(recs[i]['n_unc'] for i in ii))
        m['tst_mae_min'] = round(float(np.abs(err).mean()), 1)
        m['tst_bias_min'] = round(float(err.mean()), 1)
        m['tst_within_30min'] = round(float((np.abs(err) <= 30).mean()), 3)
        yy = np.concatenate([recs[i]['y'] for i in ii]); pp = np.concatenate([P[i].argmax(1) for i in ii]); kk = yy >= 0
        m['kappa_sleep_wake'] = round(float(cohen_kappa_score(yy[kk] > 0, pp[kk] > 0)), 4)
        m['kappa_night_median'] = round(float(np.median([cohen_kappa_score(recs[i]['y'][recs[i]['y'] >= 0], P[i].argmax(1)[recs[i]['y'] >= 0]) for i in ii if (recs[i]['y'] >= 0).sum() >= 20])), 4)
        res['datasets'][ds] = m
        print(ds, json.dumps(m), flush=True)
    os.makedirs(HERE / 'results', exist_ok=True)
    if not args.final_only:
      json.dump(res, open(HERE / f'results/{tag}.json', 'w'), indent=1)
      np.savez_compressed(HERE / f'results/{tag}_oof.npz', files=np.array([r.get('f', r['ds'] + '_' + r['sub']) for r in recs]),
                        P=np.array(P, dtype=object))
    if args.save_final:
        train = [r for r in recs if r['ds'] in tr_sets]
        os.makedirs(HERE / 'models', exist_ok=True)
        for s in range(args.seeds):
            net = train_fold(train, args, dev, seed=900 + s)
            torch.save({'state': net.state_dict(), 'args': vars(args), 'names': NAMES}, HERE / f'models/{tag}_s{s}.pt')
        print('saved final models')


if __name__ == '__main__':
    main()
