"""Train VC-DATNet on the best (subject, representation) pairs and save the
best-fold checkpoint per pair plus per-epoch metrics under checkpoints/.
Outputs feed downstream figure scripts (fig_filter_freq.py).
"""
from __future__ import annotations
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import argparse, json, sys, time, random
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


# ============================ defaults ============================

FS = 256.0
EPOCHS = 300   # manuscript default
BATCH = 16
LR, WD = 5e-4, 5e-4
LABEL_SMOOTH, MIXUP_A = 0.1, 0.3
SEED = 0
FOLDS = 5

# VC-DATNet config matches the manuscript
DATNET_KW = dict(
    temporal_kernels=(32, 64, 96, 128),
    filters_per_branch=8,
    pool_window=64,
    pool_stride=16,
    embed_dim=32,
    num_heads=8,
    num_layers=4,
    ffn_hidden=128,
    stream_dropout=0.6,
    attn_dropout=0.5,
    ffn_dropout=0.5,
)

# (subject, representation, data_dir)
TARGETS = [
    ("01", "sensor", "data"),
    ("01", "source", "data_source"),
    ("04", "source", "data_source"),
    ("06", "source", "data_source"),
    ("10", "source", "data_source"),
]


# ============================ helpers ============================

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True


def bandpass(X, lo, hi, fs, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [lo/nyq, hi/nyq], btype="band")
    return filtfilt(b, a, X, axis=-1).astype(np.float32)


def ztrial(X):
    mu = X.mean(-1, keepdims=True); sd = X.std(-1, keepdims=True) + 1e-7
    return ((X - mu) / sd).astype(np.float32)


def mixup(xb, yb, alpha):
    if alpha <= 0:
        return xb, yb, None, 1.0
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(xb.size(0), device=xb.device)
    return lam*xb + (1-lam)*xb[perm], yb, yb[perm], lam


def evaluate(net, loader, device, return_preds=False):
    net.eval()
    correct = total = 0
    y_t, y_p, all_logits = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = net(xb)
            pred = out.argmax(1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)
            if return_preds:
                y_t.append(yb.cpu().numpy())
                y_p.append(pred.cpu().numpy())
                all_logits.append(out.cpu().numpy())
    acc = correct / total
    if return_preds:
        return acc, np.concatenate(y_t), np.concatenate(y_p), np.concatenate(all_logits, 0)
    return acc


def run_one(sub, rep, ddir, ckpt_root, device):
    print(f"\n{'='*70}\n  sub-{sub} | {rep} | data={ddir}\n{'='*70}", flush=True)

    X = np.load(HERE / ddir / f"sub-{sub}_inner_X.npy").astype(np.float32)
    Y = np.load(HERE / ddir / f"sub-{sub}_inner_Y.npy").astype(np.int64)
    Xp = ztrial(bandpass(X, 4, 40, FS))
    C, T = Xp.shape[1], Xp.shape[2]
    K = int(Y.max()) + 1
    print(f"  X={Xp.shape}  K={K}  C={C}  T={T}", flush=True)

    out_dir = ckpt_root / f"sub-{sub}_{rep}"
    out_dir.mkdir(parents=True, exist_ok=True)

    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    fold_results = {}
    log_path = out_dir / "training_log.jsonl"
    log_f = log_path.open("w")

    for fold_idx, (tr, te) in enumerate(skf.split(np.zeros(len(Y)), Y), 1):
        set_seed(SEED)
        cfg = DATNetConfig(in_channels=C, in_samples=T, num_classes=K, **DATNET_KW)
        net = DATNet(cfg).to(device)

        Xtr, Ytr = Xp[tr], Y[tr]
        Xte, Yte = Xp[te], Y[te]
        tl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr)),
                        batch_size=BATCH, shuffle=True, drop_last=True,
                        pin_memory=device.type == "cuda")
        vl = DataLoader(TensorDataset(torch.from_numpy(Xte), torch.from_numpy(Yte)),
                        batch_size=BATCH*2, pin_memory=device.type == "cuda")

        loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS*max(1, len(tl)))

        best_acc = 0.0
        best_state = None
        for ep in range(1, EPOCHS + 1):
            net.train()
            tr_correct = tr_total = 0; tr_loss_sum = 0.0
            for xb, yb in tl:
                xb, yb = xb.to(device), yb.to(device)
                xm, ya, yb2, lam = mixup(xb, yb, MIXUP_A)
                opt.zero_grad(set_to_none=True)
                logit = net(xm)
                loss = (lam*loss_fn(logit, ya) + (1-lam)*loss_fn(logit, yb2)
                        ) if yb2 is not None else loss_fn(logit, ya)
                loss.backward(); opt.step(); sch.step()
                tr_loss_sum += loss.item() * xb.size(0)
                pred = logit.argmax(1)
                tr_correct += ((pred == ya).float() * lam + (pred == yb2 if yb2 is not None else pred == ya).float() * (1-lam)).sum().item()
                tr_total += xb.size(0)

            te_acc = evaluate(net, vl, device)
            te_loss = 0.0  # placeholder; can be computed if needed
            log_f.write(json.dumps({
                "subject": sub, "representation": rep, "fold": fold_idx, "epoch": ep,
                "train_acc": tr_correct / max(1, tr_total),
                "train_loss": tr_loss_sum / max(1, tr_total),
                "test_acc": te_acc,
            }) + "\n")
            log_f.flush()

            if te_acc > best_acc:
                best_acc = te_acc
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        # save best-epoch checkpoint
        ckpt = {
            "state_dict": best_state,
            "cfg": {**DATNET_KW, "in_channels": C, "in_samples": T, "num_classes": K},
            "subject": sub, "representation": rep, "fold": fold_idx,
            "best_test_acc": best_acc, "epochs": EPOCHS,
        }
        torch.save(ckpt, out_dir / f"best_fold{fold_idx}.pt")
        # also save test-set predictions from best epoch
        net.load_state_dict(best_state)
        _, y_true, y_pred, logits = evaluate(net, vl, device, return_preds=True)
        np.savez(out_dir / f"preds_fold{fold_idx}.npz",
                 y_true=y_true, y_pred=y_pred, logits=logits, test_indices=te)
        fold_results[fold_idx] = float(best_acc)
        print(f"  fold {fold_idx}/5  best test acc = {100*best_acc:.2f}%", flush=True)

    log_f.close()
    best_fold = max(fold_results, key=fold_results.get)
    meta = {
        "subject": sub, "representation": rep,
        "fold_accuracies": fold_results,
        "best_fold": best_fold, "best_acc": fold_results[best_fold],
        "cv_mean": np.mean(list(fold_results.values())),
        "cv_std": float(np.std(list(fold_results.values()))),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"  -> CV mean = {100*meta['cv_mean']:.2f}%   best fold = {best_fold} "
          f"({100*meta['best_acc']:.2f}%)", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", default=str(HERE / "checkpoints"))
    ap.add_argument("--only", help="comma-separated subjects to run (e.g. '01,04')")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device={device}  epochs={EPOCHS}", flush=True)
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}  "
              f"({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)", flush=True)

    ckpt_root = Path(args.ckpt_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    only = set(args.only.split(",")) if args.only else None

    t0 = time.time()
    for sub, rep, ddir in TARGETS:
        if only and sub not in only:
            continue
        run_one(sub, rep, ddir, ckpt_root, device)

    print(f"\n[train] ALL DONE in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
