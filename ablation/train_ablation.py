"""Variance-stream ablation: train dual / mean_only / var_only under one protocol
and log per-fold accuracy to a CSV. Autodetects Kaggle data root if running there.
"""
from __future__ import annotations
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from datnet import DATNet, DATNetConfig


# ============================================================================
# Defaults (kept identical to the manuscript pipeline; do not change casually)
# ============================================================================
FS = 256.0
EPOCHS_DEFAULT = 300
BATCH = 16
LR, WD = 5e-4, 5e-4
LABEL_SMOOTH, MIXUP_A = 0.1, 0.3
SEED = 0
FOLDS = 5

# Architecture knobs (must match the manuscript Table 5)
DATNET_BASE = dict(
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

# Per-dataset metadata. Folder names follow the manuscript repo layout.
DATASET_META = {
    "tol": {
        "subjects": [f"{i:02d}" for i in range(1, 11)],
        "num_classes": 4,
        "rep_dirs": {"sensor": "data_tol_sensor", "source": "data_tol_source"},
    },
    "bispeech": {
        "subjects": ["01", "02", "03", "05"],
        "num_classes": 8,
        "rep_dirs": {"sensor": "data_bispeech_sensor",
                     "source": "data_bispeech_source"},
    },
    "syncspeech": {
        "subjects": ["01", "02", "03"],
        "num_classes": 8,
        "rep_dirs": {"sensor": "data_syncspeech_sensor",
                     "source": "data_syncspeech_source"},
    },
}

# Ablation mode -> (use_mean_stream, use_variance_stream)
MODE_FLAGS = {
    "dual":      (True,  True),
    "mean_only": (True,  False),
    "var_only":  (False, True),
}


# ============================================================================
# Helpers
# ============================================================================
def set_seed(s: int) -> None:
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True


def bandpass(X: np.ndarray, lo: float, hi: float, fs: float, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    b, a = butter(order, [lo / nyq, hi / nyq], btype="band")
    return filtfilt(b, a, X, axis=-1).astype(np.float32)


def ztrial(X: np.ndarray) -> np.ndarray:
    mu = X.mean(-1, keepdims=True); sd = X.std(-1, keepdims=True) + 1e-7
    return ((X - mu) / sd).astype(np.float32)


def mixup_batch(xb, yb, alpha):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(xb.size(0), device=xb.device)
    return lam * xb + (1 - lam) * xb[idx], yb, yb[idx], lam


def find_data_root(user_arg: str | None) -> Path:
    """Prefer explicit --data_root, else autodetect on Kaggle, else local."""
    if user_arg:
        return Path(user_arg).expanduser().resolve()
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        # Use the first subdirectory under /kaggle/input that contains a
        # data_tol_source folder (the canonical signal it's our dataset).
        for d in kaggle_input.iterdir():
            if d.is_dir() and (d / "data_tol_source").exists():
                return d
        # Fall back to /kaggle/input itself
        return kaggle_input
    # Local development fallback (parent of this script)
    return HERE.parent


def load_subject(data_root: Path, dataset: str, rep: str, sub: str) -> tuple[np.ndarray, np.ndarray]:
    """Load preprocessed X (B, C, T) and labels Y (B,) for one subject."""
    rep_dir = DATASET_META[dataset]["rep_dirs"][rep]
    folder = data_root / rep_dir
    x_path = folder / f"sub-{sub}_inner_X.npy"
    y_path = folder / f"sub-{sub}_inner_Y.npy"
    if not x_path.exists():
        raise FileNotFoundError(
            f"Missing {x_path}. Check --data_root and the Kaggle dataset layout."
        )
    X = np.load(x_path).astype(np.float32)
    Y = np.load(y_path).astype(np.int64)
    return X, Y


def train_one_fold(net: nn.Module,
                   x_tr: torch.Tensor, y_tr: torch.Tensor,
                   x_te: torch.Tensor, y_te: torch.Tensor,
                   *, epochs: int, device: torch.device,
                   verbose_every: int = 0) -> float:
    """Train net on (x_tr, y_tr); return BEST test accuracy across epochs."""
    net = net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)

    x_tr, y_tr = x_tr.to(device), y_tr.to(device)
    x_te, y_te = x_te.to(device), y_te.to(device)
    dl = DataLoader(TensorDataset(x_tr, y_tr), batch_size=BATCH, shuffle=True)

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        net.train()
        for xb, yb in dl:
            xa, ya, yb2, lam = mixup_batch(xb, yb, MIXUP_A)
            opt.zero_grad()
            logits = net(xa)
            loss = lam * lossf(logits, ya) + (1 - lam) * lossf(logits, yb2)
            loss.backward()
            opt.step()
        sched.step()

        net.eval()
        with torch.no_grad():
            pred = net(x_te).argmax(1)
            acc = (pred == y_te).float().mean().item()
        if acc > best_acc:
            best_acc = acc
        if verbose_every and epoch % verbose_every == 0:
            print(f"      ep{epoch:3d}  test_acc={acc:.4f}  best={best_acc:.4f}",
                  flush=True)
    return best_acc


# ============================================================================
# Runner
# ============================================================================
def run_subject(data_root: Path,
                dataset: str, rep: str, sub: str, mode: str,
                epochs: int, device: torch.device,
                writer: csv.DictWriter, verbose_every: int) -> None:
    """5-fold CV for one (dataset, rep, subject, mode) cell. Writes 5 CSV rows."""
    use_mean, use_var = MODE_FLAGS[mode]
    set_seed(SEED)

    X, Y = load_subject(data_root, dataset, rep, sub)
    Xp = ztrial(bandpass(X, 4.0, 40.0, FS))
    n_classes = int(DATASET_META[dataset]["num_classes"])
    in_channels, in_samples = Xp.shape[1], Xp.shape[2]

    # Convert to tensors once
    Xt = torch.from_numpy(Xp)
    Yt = torch.from_numpy(Y)

    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for k, (tr_idx, te_idx) in enumerate(skf.split(np.arange(len(Y)), Y), 1):
        cfg = DATNetConfig(
            in_channels=in_channels,
            in_samples=in_samples,
            num_classes=n_classes,
            use_mean_stream=use_mean,
            use_variance_stream=use_var,
            **DATNET_BASE,
        )
        net = DATNet(cfg)
        n_params = net.parameter_count()

        t0 = time.time()
        acc = train_one_fold(
            net, Xt[tr_idx], Yt[tr_idx], Xt[te_idx], Yt[te_idx],
            epochs=epochs, device=device, verbose_every=verbose_every,
        )
        dt = time.time() - t0
        writer.writerow({
            "dataset": dataset, "rep": rep, "subject": sub, "mode": mode,
            "fold": k, "best_test_acc": f"{acc:.6f}",
            "n_params": n_params, "wall_sec": f"{dt:.1f}",
            "epochs": epochs, "in_channels": in_channels, "n_classes": n_classes,
        })
        print(f"  [{dataset} {rep} sub-{sub} mode={mode}] "
              f"fold {k}/{FOLDS}  acc={acc*100:.2f}%  "
              f"({dt:.0f}s, {n_params/1e3:.1f}K params)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", type=str, default=None,
                   help="Root folder containing data_tol_sensor/, data_tol_source/, "
                        "etc. Defaults to a Kaggle-mounted dataset or this script's "
                        "parent directory.")
    p.add_argument("--out", type=str, default="results.csv",
                   help="Where to write the per-fold results CSV. "
                        "On Kaggle this should usually be /kaggle/working/results.csv.")
    p.add_argument("--datasets", nargs="+",
                   choices=list(DATASET_META.keys()),
                   default=["tol"],
                   help="Datasets to run (default: tol).")
    p.add_argument("--reps", nargs="+", choices=["sensor", "source"],
                   default=["source"],
                   help="Signal representations to run (default: source).")
    p.add_argument("--subjects", nargs="+", default=None,
                   help="Subject IDs to run (e.g. 01 02 03). Default: all in dataset.")
    p.add_argument("--modes", nargs="+",
                   choices=list(MODE_FLAGS.keys()),
                   default=["dual", "mean_only", "var_only"],
                   help="Ablation modes to compare (default: all three).")
    p.add_argument("--epochs", type=int, default=EPOCHS_DEFAULT,
                   help=f"Epochs per fold (default {EPOCHS_DEFAULT}; "
                        f"manuscript uses 300, 150 is a defensible fast option).")
    p.add_argument("--verbose_every", type=int, default=0,
                   help="If >0, print per-epoch test acc every N epochs.")
    args = p.parse_args()

    data_root = find_data_root(args.data_root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"VC-DATNet ablation runner", flush=True)
    print(f"  data_root  : {data_root}", flush=True)
    print(f"  out        : {out_path}", flush=True)
    print(f"  datasets   : {args.datasets}", flush=True)
    print(f"  reps       : {args.reps}", flush=True)
    print(f"  modes      : {args.modes}", flush=True)
    print(f"  epochs     : {args.epochs}", flush=True)
    print(f"  device     : {device} "
          f"({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})",
          flush=True)
    print("", flush=True)

    fieldnames = ["dataset", "rep", "subject", "mode", "fold",
                  "best_test_acc", "n_params", "wall_sec", "epochs",
                  "in_channels", "n_classes"]
    # Append mode if the file exists, so resumed runs don't lose prior rows.
    file_exists = out_path.exists()
    with open(out_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        t0 = time.time()
        for dataset in args.datasets:
            meta = DATASET_META[dataset]
            subjects = args.subjects or meta["subjects"]
            for rep in args.reps:
                for sub in subjects:
                    for mode in args.modes:
                        run_subject(data_root, dataset, rep, sub, mode,
                                    args.epochs, device, writer,
                                    args.verbose_every)
                        f.flush()
        dt = (time.time() - t0) / 60
        print(f"\nDone. Total wall-time: {dt:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
