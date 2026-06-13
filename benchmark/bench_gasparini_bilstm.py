"""Reproduction of Gasparini et al. 2022's best model on ToL 4-class inner speech
(paper headline 36.1% grand mean). The paper does not specify hidden sizes,
learning rate, epochs, batch size or dropout; values marked [GUESS] below are
standard defaults filled in by us, not from the paper.
"""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent

# ---- filled-in hyperparameters (NOT from the paper) ----
HIDDEN   = 128   
DENSE1   = 128   
DENSE2   = 64    
DROP     = 0.4    
LR       = 0.01 
MOMENTUM = 0.9   
EPOCHS   = 200   
BATCH    = 32    
FOLDS    = 5      
SEED     = 0
SUBS     = list(range(1, 11))


class GaspariniBiLSTM(nn.Module):
    """BiLSTM -> dropout -> dense(ReLU) -> dropout -> dense(ReLU) -> dense(softmax).
    Input (B, C, T) is read as a length-T sequence of C-dim vectors."""
    def __init__(self, C, T, K):
        super().__init__()
        self.lstm = nn.LSTM(C, HIDDEN, batch_first=True, bidirectional=True)
        self.drop1 = nn.Dropout(DROP)
        self.fc1 = nn.Linear(2 * HIDDEN, DENSE1)
        self.drop2 = nn.Dropout(DROP)
        self.fc2 = nn.Linear(DENSE1, DENSE2)
        self.out = nn.Linear(DENSE2, K)
        self.act = nn.ReLU()

    def forward(self, x):                       # x: (B, C, T)
        x = x.transpose(1, 2)                   # (B, T, C)
        seq, _ = self.lstm(x)
        z = self.drop1(seq[:, -1, :])           # last-timestep features
        z = self.drop2(self.act(self.fc1(z)))
        z = self.act(self.fc2(z))
        return self.out(z)


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True


def ztrial(X):
    mu = X.mean(-1, keepdims=True); sd = X.std(-1, keepdims=True) + 1e-7
    return ((X - mu) / sd).astype(np.float32)


def run_fold(Xtr, Ytr, Xte, Yte, C, T, K, device):
    set_seed(SEED)
    net = GaspariniBiLSTM(C, T, K).to(device)
    tl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr)),
                    batch_size=BATCH, shuffle=True, drop_last=True,
                    pin_memory=device.type == "cuda")
    vl = DataLoader(TensorDataset(torch.from_numpy(Xte), torch.from_numpy(Yte)),
                    batch_size=BATCH*2, pin_memory=device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(net.parameters(), lr=LR, momentum=MOMENTUM)
    best, final = 0.0, 0.0
    for ep in range(EPOCHS):
        net.train()
        for xb, yb in tl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss_fn(net(xb), yb).backward()
            opt.step()
        net.eval(); c = n = 0
        with torch.no_grad():
            for xb, yb in vl:
                xb, yb = xb.to(device), yb.to(device)
                c += (net(xb).argmax(1) == yb).sum().item(); n += xb.size(0)
        acc = c / n
        best = max(best, acc); final = acc
    return best, final


def main():
    proc = (HERE / "../data").resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[reproduce] Gasparini BiLSTM on ToL 4-class | within-subject {FOLDS}-fold "
          f"CV | device={device}", flush=True)
    print(f"[hparams GUESSED] hidden={HIDDEN} dense=({DENSE1},{DENSE2}) drop={DROP} "
          f"SGD lr={LR} mom={MOMENTUM} epochs={EPOCHS} batch={BATCH}", flush=True)

    reported = {1: 38.60, 2: 40.17, 3: 37.60, 4: 33.67, 5: 31.67,
                6: 34.81, 7: 34.83, 8: 36.60, 9: 38.00, 10: 35.33}
    rows = []
    for s in SUBS:
        X = np.load(proc / f"sub-{s:02d}_inner_X.npy").astype(np.float32)
        Y = np.load(proc / f"sub-{s:02d}_inner_Y.npy").astype(np.int64)
        X = ztrial(X)                            # normalise; no extra bandpass
        C, T, K = X.shape[1], X.shape[2], int(Y.max()) + 1
        skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
        bests, finals = [], []
        for tr, te in skf.split(np.zeros(len(Y)), Y):
            b, f = run_fold(X[tr], Y[tr], X[te], Y[te], C, T, K, device)
            bests.append(b); finals.append(f)
        bm, fm = np.mean(bests)*100, np.mean(finals)*100
        rows.append((s, bm, fm, reported[s]))
        print(f"  sub-{s:02d}: best {bm:6.2f}%  final {fm:6.2f}%   "
              f"(Gasparini reported {reported[s]:.2f}%)", flush=True)

    bg = np.mean([r[1] for r in rows])
    fg = np.mean([r[2] for r in rows])
    rg = np.mean([r[3] for r in rows])
    print("\n" + "=" * 66)
    print(" Gasparini BiLSTM reproduction | ToL 4-class | chance 25.0%")
    print("-" * 66)
    for s, bm, fm, rep in rows:
        print(f"  sub-{s:02d}   ours best {bm:6.2f}  final {fm:6.2f}   "
              f"reported {rep:6.2f}   (best-vs-reported {bm-rep:+.2f})")
    print("-" * 66)
    print(f"  GRAND MEAN   ours best {bg:.2f}%   ours final {fg:.2f}%   "
          f"Gasparini reported {rg:.2f}%")
    print("=" * 66)


if __name__ == "__main__":
    main()
