"""BiGRU / BiLSTM sequence model over per-night ordered window features.

Improvements over the abandoned seq_model.py:
  - batched, masked training of multiple nights at once (faster, smoother grads)
  - focal loss OR class-weighted CE (protect Awake/REM)
  - StandardScaler fit on TRAIN only (no leakage)
  - optional emission blend with the existing OOF gates (pa/pr) at decode time
  - honest GroupKFold(5) by night

Reports:
  RNN-raw : argmax of posteriors
  RNN-blend : posteriors with awake/rem gate-prob blended in, then argmax
"""
import sys, time, argparse, json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(4)


class BiRNN(nn.Module):
    def __init__(self, n_feat, hidden=128, layers=2, n_class=4, drop=0.3, cell="gru"):
        super().__init__()
        rnn = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn(n_feat, hidden, num_layers=layers, batch_first=True,
                       bidirectional=True, dropout=drop if layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(hidden, n_class))

    def forward(self, x):  # x: (B, T, F)
        h, _ = self.rnn(x)
        return self.head(h)  # (B, T, C)


def focal_ce(logits, target, mask, class_w, gamma):
    """logits (B,T,C), target (B,T), mask (B,T) bool. Focal-weighted CE."""
    B, T, Cc = logits.shape
    logp = torch.log_softmax(logits, dim=2)
    logp_t = logp.gather(2, target.unsqueeze(2)).squeeze(2)  # (B,T)
    p_t = logp_t.exp()
    w = class_w[target]  # (B,T)
    loss = -w * ((1 - p_t) ** gamma) * logp_t
    loss = loss[mask]
    return loss.mean()


def make_batches(seqs, bs, rng):
    order = list(range(len(seqs)))
    rng.shuffle(order)
    for i in range(0, len(order), bs):
        yield [seqs[j] for j in order[i:i + bs]]


def pad_batch(batch, device):
    """batch = list of (Xseq (T,F), yseq (T,)). Returns padded tensors+mask."""
    Tmax = max(len(b[0]) for b in batch)
    F = batch[0][0].shape[1]
    B = len(batch)
    Xp = np.zeros((B, Tmax, F), np.float32)
    yp = np.zeros((B, Tmax), np.int64)
    mk = np.zeros((B, Tmax), bool)
    for i, (Xs, ys) in enumerate(batch):
        T = len(Xs)
        Xp[i, :T] = Xs; yp[i, :T] = ys; mk[i, :T] = True
    return (torch.tensor(Xp, device=device), torch.tensor(yp, device=device),
            torch.tensor(mk, device=device))


def train_model(train_seqs, n_feat, class_w, cell, hidden, layers, epochs, lr,
                gamma, bs, device):
    model = BiRNN(n_feat, hidden=hidden, layers=layers, cell=cell).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    cw = torch.tensor(class_w, dtype=torch.float32, device=device)
    rng = np.random.default_rng(0)
    for ep in range(epochs):
        model.train()
        for batch in make_batches(train_seqs, bs, rng):
            Xp, yp, mk = pad_batch(batch, device)
            opt.zero_grad()
            logits = model(Xp)
            loss = focal_ce(logits, yp, mk, cw, gamma)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
    return model


@torch.no_grad()
def predict_proba(model, Xs, device):
    model.eval()
    xt = torch.tensor(Xs[None], dtype=torch.float32, device=device)
    return torch.softmax(model(xt).squeeze(0), dim=1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=["gru", "lstm"], default="gru")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--gamma", type=float, default=1.5, help="focal gamma; 0=plain weighted CE")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--awake-w", type=float, default=3.5)
    ap.add_argument("--rem-w", type=float, default=1.6)
    ap.add_argument("--deep-w", type=float, default=1.3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    device = "cpu"
    X, y, nid, ts, fn = C.load_raw()
    Xz, fnz = C.add_znight(X, nid, fn)
    C.print_dist(y, nid)
    # gates for blend variant
    oof = np.load(C.ROOT / "oof_v2.npz")
    pa, pr = oof["pa"], oof["pr"]

    # sqrt-inverse-freq base (gentler than raw inverse-freq), normalised to light=1,
    # then per-class multipliers. Avoids the awake weight blowing up to ~26.
    counts = np.bincount(y, minlength=4).astype(float)
    base_w = np.sqrt(counts.sum() / (4 * counts))
    base_w = base_w / base_w[1]  # normalise to light=1
    class_w = base_w.copy()
    class_w[0] *= args.awake_w
    class_w[3] *= args.rem_w
    class_w[2] *= args.deep_w
    print(f"class weights: {np.round(class_w,3)}  cell={args.cell} h={args.hidden} "
          f"L={args.layers} ep={args.epochs} gamma={args.gamma}", flush=True)

    proba = np.zeros((len(y), 4))
    t0 = time.time()
    for k, (tr, te) in enumerate(C.splits(Xz, y, nid, args.folds)):
        scaler = StandardScaler().fit(Xz[tr])
        Xs = scaler.transform(Xz).astype(np.float32)
        tr_nights = sorted(set(nid[tr].tolist()))
        order = C.night_order(nid, ts)
        train_seqs = [(Xs[order[n]], y[order[n]]) for n in tr_nights]
        model = train_model(train_seqs, Xz.shape[1], class_w, args.cell, args.hidden,
                            args.layers, args.epochs, args.lr, args.gamma, args.bs, device)
        for n in sorted(set(nid[te].tolist())):
            idx = order[n]
            proba[idx] = predict_proba(model, Xs[idx], device)
        print(f"  fold {k+1}/{args.folds} [{time.time()-t0:.0f}s]", flush=True)

    tag = args.tag or f"{args.cell}_h{args.hidden}_g{args.gamma}"
    res = {}
    yp_raw = proba.argmax(1)
    res["raw"] = C.report(f"RNN-{tag} raw", y, yp_raw)

    # blend variant: nudge posterior toward awake/rem where gates are confident
    for ba, br in [(0.3, 0.3), (0.5, 0.5)]:
        pb = proba.copy()
        pb[:, 0] = (1 - ba) * pb[:, 0] + ba * pa
        pb[:, 3] = (1 - br) * pb[:, 3] + br * pr
        pb = pb / pb.sum(1, keepdims=True)
        res[f"blend{ba}"] = C.report(f"RNN-{tag} blend(a={ba},r={br})", y, pb.argmax(1))

    np.savez_compressed(C.HERE / f"rnn_{tag}_proba.npz", proba=proba, y=y, nid=nid, ts=ts)
    json.dump(res, open(C.HERE / f"rnn_{tag}_result.json", "w"), indent=2)
    print(f"\nsaved rnn_{tag} [{time.time()-t0:.0f}s total]")


if __name__ == "__main__":
    main()
