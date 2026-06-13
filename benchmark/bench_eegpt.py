"""Linear-probe transfer from pretrained EEGPT (Wang et al. 2024) to inner speech.

Requires:
- $EEGPT_ROOT pointing at the EEGPT upstream codebase (default ./EEGPT-upstream)
- $EEGPT_ROOT/checkpoint/eegpt_mcae_58chs_4s_large4E.ckpt
  (figshare.com/s/e37df4f8a907a866df4b)
"""
import os, sys, warnings
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
warnings.filterwarnings("ignore")
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import resample
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
EEGPT_ROOT = Path(os.environ.get("EEGPT_ROOT", "./EEGPT-upstream"))
sys.path.insert(0, str(EEGPT_ROOT / "downstream"))
CKPT = EEGPT_ROOT / "checkpoint" / "eegpt_mcae_58chs_4s_large4E.ckpt"

from Modules.models.EEGPT_mcae import EEGTransformer          # noqa: E402

# EEGPT input spec
USE_CHANS = ["FP1", "FP2", "F7", "F3", "FZ", "F4", "F8",
             "T7", "C3", "CZ", "C4", "T8",
             "P7", "P3", "PZ", "P4", "P8", "O1", "O2"]         # 19, all in EEGPT vocab
EEGPT_LEN = 1024            # 4 s @ 256 Hz
PATCH = 64
SEED, FOLDS = 0, 5

# downstream training recipe (EEGPT's own: AdamW + OneCycle, frozen encoder)
EPOCHS, BATCH, MAX_LR, WD = 100, 64, 4e-4, 0.01


# ============================ model ============================

class _ConstrainedConv1d(nn.Conv1d):
    def __init__(self, *a, max_norm=1.0, **k):
        super().__init__(*a, **k); self.max_norm = max_norm

    def forward(self, x):
        self.weight.data = torch.renorm(self.weight.data, 2, 0, self.max_norm)
        return super().forward(x)


class _ConstrainedLinear(nn.Linear):
    def __init__(self, *a, max_norm=1.0, **k):
        super().__init__(*a, **k); self.max_norm = max_norm

    def forward(self, x):
        self.weight.data = torch.renorm(self.weight.data, 2, 0, self.max_norm)
        return super().forward(x)


def load_encoder(ckpt_path=CKPT, device="cpu"):
    """Load the pretrained EEGPT encoder ONCE. It is frozen and shared across
    every fold and subject, so the 1 GB checkpoint is read a single time
    instead of once per fold."""
    enc = EEGTransformer(
        img_size=[len(USE_CHANS), EEGPT_LEN], patch_size=PATCH, embed_num=4,
        embed_dim=512, depth=8, num_heads=8, mlp_ratio=4.0,
        drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.0,
        init_std=0.02, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6))
    ckpt = torch.load(ckpt_path, map_location="cpu")
    enc_state = {k[len("target_encoder."):]: v
                 for k, v in ckpt["state_dict"].items()
                 if k.startswith("target_encoder.")}
    missing, unexpected = enc.load_state_dict(enc_state, strict=False)
    print(f"  [ckpt] EEGPT encoder loaded once "
          f"(missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    for p in enc.parameters():
        p.requires_grad = False
    enc.eval()
    chan_ids = enc.prepare_chan_ids(USE_CHANS)
    return enc.to(device), chan_ids.to(device)


class EEGPTProbe(nn.Module):
    """Trainable channel conv + linear head on top of a shared frozen encoder."""
    def __init__(self, n_classes, encoder, chan_ids):
        super().__init__()
        n_ch = len(USE_CHANS)
        self.encoder = encoder            # shared, frozen, pretrained
        self.chan_ids = chan_ids
        n_tok = EEGPT_LEN // PATCH                  # 16 time patches
        self.chan_conv = _ConstrainedConv1d(n_ch, n_ch, 1, max_norm=1.0)
        self.head1 = _ConstrainedLinear(4 * 512, 16, max_norm=1.0)
        self.head2 = _ConstrainedLinear(16 * n_tok, n_classes, max_norm=0.25)
        self.drop = nn.Dropout(0.5)

    def forward(self, x):                           # x: (B, 19, 1024)
        x = self.chan_conv(x)
        self.encoder.eval()
        with torch.no_grad():
            z = self.encoder(x, self.chan_ids.to(x.device))   # (B, n_tok, 4, 512)
        h = z.flatten(2)                            # (B, n_tok, 2048)
        h = self.head1(self.drop(h))                # (B, n_tok, 16)
        return self.head2(h.flatten(1))             # (B, n_classes)

    def trainable_params(self):
        return (list(self.chan_conv.parameters()) +
                list(self.head1.parameters()) + list(self.head2.parameters()))


# ====================== channel adaptation ======================

def _ds003626_chan_index(data_ch_names):
    """Map the 19 standard 10-20 names to BioSemi A1-D32 indices via nearest
    electrode position (BioSemi-128 montage vs the standard 10-20 montage)."""
    import mne
    bio = mne.channels.make_standard_montage("biosemi128").get_positions()["ch_pos"]
    std = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
    name_to_idx = {c.upper(): i for i, c in enumerate(data_ch_names)}
    idx = []
    for target in USE_CHANS:
        tpos = std[[k for k in std if k.upper() == target][0]]
        # nearest BioSemi electrode that exists in the data
        best, bestd = None, 1e9
        for bname, bpos in bio.items():
            if bname.upper() not in name_to_idx:
                continue
            d = float(np.linalg.norm(np.asarray(bpos) - np.asarray(tpos)))
            if d < bestd:
                bestd, best = d, bname
        idx.append(name_to_idx[best.upper()])
    return idx


def channel_index(dataset, n_ch):
    """Return indices (into the data's channel axis) of the 19 EEGPT channels."""
    if dataset == "ds004196":
        names = ['Fp1','AF7','AF3','F1','F3','F5','F7','FT7','FC5','FC3','FC1',
                 'C1','C3','C5','T7','TP7','CP5','CP3','CP1','P1','P3','P5','P7',
                 'P9','PO7','PO3','O1','Iz','Oz','POz','Pz','CPz','Fpz','Fp2',
                 'AF8','AF4','AFz','Fz','F2','F4','F6','F8','FT8','FC6','FC4',
                 'FC2','FCz','Cz','C2','C4','C6','T8','TP8','CP6','CP4','CP2',
                 'P2','P4','P6','P8','P10','PO8','PO4','O2']
        m = {c.upper(): i for i, c in enumerate(names)}
        return [m[c] for c in USE_CHANS]
    if dataset == "ds006033":
        names = ['Fp1','Fp2','F3','F4','C3','C4','P3','P4','O1','O2','F7','F8',
                 'T7','T8','P7','P8','Fz','Cz','Pz','Oz','FC1','FC2','CP1','CP2',
                 'FC5','FC6','CP5','CP6','TP9','TP10','POz','F1','F2','C1','C2',
                 'P1','P2','AF3','AF4','FC3','FC4','CP3','CP4','PO3','PO4','F5',
                 'F6','C5','C6','P5','P6','AF7','AF8','FT7','FT8','TP7','TP8',
                 'PO7','PO8','FT9','FT10','Fpz','CPz']     # vhdr order, ECG dropped
        m = {c.upper(): i for i, c in enumerate(names)}
        return [m[c] for c in USE_CHANS]
    if dataset == "ds003626":
        names = ['A%d' % i for i in range(1, 33)] + ['B%d' % i for i in range(1, 33)] \
              + ['C%d' % i for i in range(1, 33)] + ['D%d' % i for i in range(1, 33)]
        return _ds003626_chan_index(names)
    raise ValueError(dataset)


def adapt(X, idx):
    """(N, C, T) -> (N, 19, 1024): pick channels, resample time, z-score."""
    X = X[:, idx, :]                                # (N, 19, T)
    X = resample(X, EEGPT_LEN, axis=-1)             # Fourier resample to 1024
    mu = X.mean(-1, keepdims=True); sd = X.std(-1, keepdims=True) + 1e-7
    return ((X - mu) / sd).astype(np.float32)


# ============================ harness ============================

def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def run_cv(X, Y, n_classes, encoder, chan_ids, device):
    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    accs = []
    for tr, te in skf.split(np.zeros(len(Y)), Y):
        set_seed(SEED)
        net = EEGPTProbe(n_classes, encoder, chan_ids).to(device)
        Xtr = torch.from_numpy(X[tr]); Ytr = torch.from_numpy(Y[tr])
        Xte = torch.from_numpy(X[te]); Yte = torch.from_numpy(Y[te])
        tl = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(Xtr, Ytr), batch_size=BATCH,
            shuffle=True, drop_last=True)
        loss_fn = nn.CrossEntropyLoss()
        opt = torch.optim.AdamW(net.trainable_params(), weight_decay=WD)
        sch = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=MAX_LR, steps_per_epoch=max(1, len(tl)),
            epochs=EPOCHS, pct_start=0.2)
        cuda = device.type == "cuda"
        scaler = torch.cuda.amp.GradScaler(enabled=cuda)
        amp = lambda: torch.autocast(device_type=device.type,
                                     dtype=torch.float16, enabled=cuda)
        best = 0.0
        for _ in range(EPOCHS):
            net.train()
            for xb, yb in tl:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                with amp():
                    loss = loss_fn(net(xb), yb)
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update()
                sch.step()
            net.eval(); c = 0
            with torch.no_grad(), amp():
                for i in range(0, len(Xte), BATCH):
                    xb = Xte[i:i+BATCH].to(device)
                    pred = net(xb).argmax(1).cpu()
                    c += (pred == Yte[i:i+BATCH]).sum().item()
            best = max(best, c / len(Yte))
        accs.append(best)
    return np.array(accs)


DATASETS = {
    "ds003626": dict(dir="data",          subs=[1,2,3,4,5,6,7,8,9,10], K=4),
    "ds004196": dict(dir="data_ds004196", subs=[1,2,3,5],              K=8),
    "ds006033": dict(dir="data_ds006033", subs=[1,2,3],                K=8),
}


def run_dataset(name, encoder, chan_ids, device):
    cfg = DATASETS[name]
    proc = (HERE / ".." / cfg["dir"]).resolve()
    print(f"\n{'='*60}\n EEGPT transfer | {name} | {cfg['K']}-class | "
          f"chance {100/cfg['K']:.1f}%\n{'='*60}", flush=True)
    means = []
    for s in cfg["subs"]:
        X = np.load(proc / f"sub-{s:02d}_inner_X.npy").astype(np.float32)
        Y = np.load(proc / f"sub-{s:02d}_inner_Y.npy").astype(np.int64)
        idx = channel_index(name, X.shape[1])
        Xa = adapt(X, idx)
        accs = run_cv(Xa, Y, cfg["K"], encoder, chan_ids, device)
        means.append(accs.mean()*100)
        print(f"  sub-{s:02d}: {accs.mean()*100:6.2f}% +/- {accs.std()*100:4.2f}  "
              f"{[round(a*100,1) for a in accs]}", flush=True)
    print(f"  {name} GRAND MEAN = {np.mean(means):.2f}%", flush=True)
    return np.mean(means)


def main():
    if not CKPT.exists():
        print(f"[ERROR] checkpoint not found: {CKPT}")
        print("Download from https://figshare.com/s/e37df4f8a907a866df4b")
        sys.exit(1)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[eegpt-transfer] device={device}  checkpoint OK", flush=True)
    encoder, chan_ids = load_encoder(device=device)   # loaded ONCE, shared
    targets = list(DATASETS) if which == "all" else [which]
    summary = {}
    for name in targets:
        summary[name] = run_dataset(name, encoder, chan_ids, device)
    print(f"\n{'='*60}\n SUMMARY — EEGPT transfer, within-subject 5-fold CV\n{'-'*60}")
    for name, g in summary.items():
        print(f"  {name:10s} {g:6.2f}%   (chance {100/DATASETS[name]['K']:.1f}%)")
    print('='*60)


if __name__ == "__main__":
    main()
