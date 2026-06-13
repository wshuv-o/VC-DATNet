"""Cross-subject pretrain + within-subject finetune for ds004196 (single condition).

Unlike Nieto (Pron+Inner+Vis), ds004196 only has Inner. So "multi-task" here
becomes: pretrain on N-1 source subjects' Inner trials, finetune on the
target subject's Inner trials (5-fold CV).
"""
from __future__ import annotations
import argparse, copy, csv, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.signal import butter, filtfilt
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from datnet import DATNet, DATNetConfig


def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def bandpass(X, lo, hi, fs, order=4):
    nyq = 0.5*fs
    b, a = butter(order, [lo/nyq, hi/nyq], btype="band")
    return filtfilt(b, a, X, axis=-1).astype(np.float32)


def per_trial_zscore(X):
    mu = X.mean(axis=-1, keepdims=True)
    sd = X.std(axis=-1, keepdims=True) + 1e-7
    return ((X - mu) / sd).astype(np.float32)


def mixup(xb, yb, alpha):
    if alpha <= 0:
        return xb, yb, None, 1.0
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(xb.size(0), device=xb.device)
    return lam*xb + (1-lam)*xb[perm], yb, yb[perm], lam


def train_epoch(net, loader, optim, sched, loss_fn, device, mix_a):
    net.train()
    n, c, ls = 0, 0, 0.0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True)
        xm, ya, ybp, lam = mixup(xb, yb, mix_a)
        optim.zero_grad(set_to_none=True)
        logits = net(xm)
        loss = (lam*loss_fn(logits, ya) + (1-lam)*loss_fn(logits, ybp)) if ybp is not None else loss_fn(logits, ya)
        loss.backward(); optim.step()
        if sched is not None: sched.step()
        ls += loss.item()*xb.size(0)
        c += (logits.argmax(1) == ya).sum().item()
        n += xb.size(0)
    return ls/n, c/n


@torch.no_grad()
def eval_epoch(net, loader, loss_fn, device):
    net.eval()
    n, c, ls = 0, 0, 0.0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True)
        logits = net(xb)
        ls += loss_fn(logits, yb).item()*xb.size(0)
        c += (logits.argmax(1) == yb).sum().item()
        n += xb.size(0)
    return ls/n, c/n


def load_subject(proc, sid):
    X = np.load(proc / f"sub-{sid:02d}_inner_X.npy")
    Y = np.load(proc / f"sub-{sid:02d}_inner_Y.npy")
    return X, Y


def make_pooled(proc, subjects, bp_lo, bp_hi, fs):
    Xs, Ys = [], []
    for s in subjects:
        X, Y = load_subject(proc, s)
        X = bandpass(X, bp_lo, bp_hi, fs)
        X = per_trial_zscore(X)
        Xs.append(X); Ys.append(Y)
    return np.concatenate(Xs, axis=0), np.concatenate(Ys, axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--proc_dir", required=True)
    p.add_argument("--target", type=int, required=True)
    p.add_argument("--source_subjects", type=int, nargs="+", required=True)
    p.add_argument("--fs", type=float, default=256.0)
    p.add_argument("--band_lo", type=float, default=4.0)
    p.add_argument("--band_hi", type=float, default=40.0)
    p.add_argument("--pretrain_epochs", type=int, default=100)
    p.add_argument("--finetune_epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--ft_batch_size", type=int, default=32)
    p.add_argument("--lr_pre", type=float, default=5e-4)
    p.add_argument("--lr_ft", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--mixup_alpha", type=float, default=0.3)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="multitask_singlecond")
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = Path(args.proc_dir)

    print(f"[src] subjects {args.source_subjects}")
    X_src, Y_src = make_pooled(proc, args.source_subjects, args.band_lo, args.band_hi, args.fs)
    print(f"[src] pooled: X={X_src.shape}  classes={np.bincount(Y_src).tolist()}")

    X_tg, Y_tg = load_subject(proc, args.target)
    X_tg = bandpass(X_tg, args.band_lo, args.band_hi, args.fs)
    X_tg = per_trial_zscore(X_tg)
    print(f"[tgt] sub-{args.target:02d}: X={X_tg.shape}  classes={np.bincount(Y_tg).tolist()}")

    num_classes = int(max(Y_src.max(), Y_tg.max())) + 1
    cfg = DATNetConfig(
        in_channels=X_tg.shape[1], in_samples=X_tg.shape[2], num_classes=num_classes,
        temporal_kernels=(32, 64, 96, 128), filters_per_branch=8,
        pool_window=64, pool_stride=16,
        embed_dim=32, num_heads=8, num_layers=2, ffn_hidden=128,
        attn_dropout=0.3, ffn_dropout=0.3, stream_dropout=0.5,
    )

    print(f"\n[pretrain] {args.pretrain_epochs} ep on {len(X_src)} trials")
    net = DATNet(cfg).to(device)
    src_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_src), torch.from_numpy(Y_src)),
        batch_size=args.batch_size, shuffle=True, drop_last=True,
        pin_memory=device.type=="cuda",
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optim = torch.optim.AdamW(net.parameters(), lr=args.lr_pre, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.pretrain_epochs*max(1,len(src_loader)))
    t0 = time.time()
    for ep in range(1, args.pretrain_epochs+1):
        trl, tra = train_epoch(net, src_loader, optim, sched, loss_fn, device, args.mixup_alpha)
        if ep == 1 or ep % 10 == 0 or ep == args.pretrain_epochs:
            print(f"  pre ep {ep:3d}/{args.pretrain_epochs}  tr {tra:.4f}  loss {trl:.4f}", flush=True)
    print(f"[pretrain] done in {(time.time()-t0)/60:.1f} min")
    pre_state = copy.deepcopy(net.state_dict())

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_accs = []
    for k, (tr, te) in enumerate(skf.split(X_tg, Y_tg), start=1):
        print(f"\n=== ft fold {k}/{args.folds}  train n={len(tr)} test n={len(te)} ===")
        net_ft = DATNet(cfg).to(device)
        net_ft.load_state_dict(pre_state)
        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_tg[tr]), torch.from_numpy(Y_tg[tr])),
            batch_size=args.ft_batch_size, shuffle=True, drop_last=True, pin_memory=device.type=="cuda",
        )
        test_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_tg[te]), torch.from_numpy(Y_tg[te])),
            batch_size=args.ft_batch_size*2, shuffle=False, pin_memory=device.type=="cuda",
        )
        optim_ft = torch.optim.AdamW(net_ft.parameters(), lr=args.lr_ft, weight_decay=args.weight_decay)
        sched_ft = torch.optim.lr_scheduler.CosineAnnealingLR(optim_ft, T_max=args.finetune_epochs*max(1,len(train_loader)))
        best = 0.0
        for ep in range(1, args.finetune_epochs+1):
            trl, tra = train_epoch(net_ft, train_loader, optim_ft, sched_ft, loss_fn, device, args.mixup_alpha)
            tel, tea = eval_epoch(net_ft, test_loader, loss_fn, device)
            if tea > best: best = tea
            if ep == 1 or ep % 20 == 0 or ep == args.finetune_epochs:
                print(f"  ft ep {ep:3d}/{args.finetune_epochs}  tr {tra:.4f}  te {tea:.4f}  best {best:.4f}", flush=True)
        fold_accs.append(best)
        print(f"  -> fold {k} best = {best:.4f}")

    m, s = float(np.mean(fold_accs)), float(np.std(fold_accs))
    print("\n" + "="*60)
    print(f"[done] multitask sub-{args.target:02d}  CV mean = {m:.4f} +/- {s:.4f}  best = {max(fold_accs):.4f}")
    print(f"[done] per-fold = {[round(a,4) for a in fold_accs]}")

    results = (HERE / "../results/ds004196_multitask.csv").resolve()
    results.parent.mkdir(parents=True, exist_ok=True)
    new = not results.exists()
    with results.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["target", "seed", "tag", "cv_mean", "cv_std", "best",
                        "f1", "f2", "f3", "f4", "f5", "n_source"])
        w.writerow([args.target, args.seed, args.tag, round(m, 4), round(s, 4),
                    round(max(fold_accs), 4),
                    *[round(a, 4) for a in fold_accs], len(X_src)])
    print(f"[saved] -> {results}")


if __name__ == "__main__":
    main()
