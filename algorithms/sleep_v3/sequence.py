#!/usr/bin/env python3
"""Small bidirectional GRU over per-window features (the sequence model in the
GBDT + GRU ensemble).  It adds temporal context beyond the GBDT's window features
and is deliberately tiny (~150k params): 78 nights do not support an LLM."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from features import STAGES

class SeqNet(nn.Module):
    def __init__(self, D, H=96):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(D, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.2))
        self.rnn = nn.GRU(128, H, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(2*H, 96), nn.GELU(), nn.Dropout(0.15), nn.Linear(96, 4))
    def forward(self, x, lens):
        z = self.inp(x)
        p = pack_padded_sequence(z, lens.cpu(), batch_first=True, enforce_sorted=False)
        o, _ = self.rnn(p); o, _ = pad_packed_sequence(o, batch_first=True)
        return self.head(o)


def prepare_train(X, nid, seed=42):
    X = X.astype(np.float32).copy(); X[~np.isfinite(X)] = np.nan
    valid = np.isfinite(X).mean(0); std = np.nanstd(X, axis=0)
    cols = np.where((valid > 0.5) & (std > 1e-6))[0]
    X = X[:, cols]
    med = np.nanmedian(X, axis=0); Xf = np.where(np.isfinite(X), X, med)
    mu = Xf.mean(0); sd = Xf.std(0) + 1e-6
    Xs = np.clip((Xf - mu) / sd, -6, 6).astype(np.float32)
    return Xs, cols, med, mu, sd


def train(X, y, nid, seeds=(42,43,44), epochs=22, device=None):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    Xs, cols, med, mu, sd = prepare_train(X, nid)
    models = []
    seqs = []
    for k in sorted(set(nid.tolist())):
        idx = np.where(nid == k)[0]
        if len(idx): seqs.append((torch.from_numpy(Xs[idx]), torch.from_numpy(y[idx].astype(np.int64))))
    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        net = SeqNet(Xs.shape[1]).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        lossfn = nn.CrossEntropyLoss(weight=torch.tensor([6.,1.,3.,2.], device=device), label_smoothing=0.03, reduction='sum')
        for ep in range(epochs):
            net.train(); order = np.random.permutation(len(seqs))
            for i in range(0, len(order), 8):
                idx = order[i:i+8]
                bx = pad_sequence([seqs[j][0] for j in idx], batch_first=True).to(device)
                by = pad_sequence([seqs[j][1] for j in idx], batch_first=True, padding_value=-100).to(device)
                lens = torch.tensor([len(seqs[j][0]) for j in idx])
                opt.zero_grad(); logits = net(bx, lens); mask = by >= 0
                loss = lossfn(logits[mask], by[mask]) / max(mask.sum().item(), 1)
                loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step()
        models.append({k: v.detach().cpu() for k, v in net.state_dict().items()})
    return {'models': models, 'cols': cols, 'med': med, 'mu': mu, 'sd': sd, 'feature_names': None}


def predict_proba(model_bundle, X, feature_names=(), device=None):
    """X is (T, D) base features for one night."""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    names = model_bundle.get('feature_names')
    cols = model_bundle['cols']
    if names:
        idx = [names.index(c) for c in model_bundle['cols_names']]
        Xn = X[:, idx].astype(np.float32)
    else:
        Xn = X[:, cols].astype(np.float32)
    Xn[~np.isfinite(Xn)] = np.nan
    Xf = np.where(np.isfinite(Xn), Xn, model_bundle['med'])
    Xs = np.clip((Xf - model_bundle['mu']) / model_bundle['sd'], -6, 6).astype(np.float32)
    x = torch.from_numpy(Xs).unsqueeze(0).to(device)
    lens = torch.tensor([len(Xs)])
    ps = []
    for sd_ in model_bundle['models']:
        net = SeqNet(Xs.shape[1]).to(device)
        net.load_state_dict({k: v.to(device) for k, v in sd_.items()}); net.eval()
        with torch.no_grad():
            logits = net(x, lens)
            ps.append(torch.softmax(logits[0], 1).cpu().numpy())
    return np.mean(ps, axis=0)
