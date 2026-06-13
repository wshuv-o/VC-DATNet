"""Shared training utilities for the bench scripts:
bandpass / per-trial z-score / CV harness / constants (FS, BANDS, EPOCHS).
Also holds TransNetX (the configurable architecture-search base used during
the sweep that produced the VC-DATNet design).
"""
import os, sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.utils.data import DataLoader, TensorDataset
from scipy.signal import butter, filtfilt
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent

EPOCHS, BATCH, LR, WD = 120, 32, 5e-4, 5e-4
LABEL_SMOOTH, MIXUP_A, SEED, FOLDS, FS = 0.1, 0.3, 0, 5, 256.0
BANDS = [(4, 8), (8, 13), (13, 30), (30, 40)]   # theta / alpha / beta / low-gamma


# ========================= configurable model =========================

class VarPool(nn.Module):
    def __init__(self, k, s):
        super().__init__(); self.k, self.s = k, s

    def forward(self, x):
        w = x.unfold(-1, self.k, self.s)
        return torch.log(torch.clamp(w.var(dim=-1, unbiased=False), 1e-6, 1e6))


class SEBlock(nn.Module):
    """Squeeze-excite channel recalibration over the feature dim."""
    def __init__(self, dim, r=4):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(dim, dim // r), nn.ReLU(inplace=True),
                                nn.Linear(dim // r, dim), nn.Sigmoid())

    def forward(self, x):                       # x: (B, dim, T)
        s = self.fc(x.mean(-1))                 # (B, dim)
        return x * s.unsqueeze(-1)


class MHSA(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.h = h
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        q, k, v = rearrange(self.qkv(x), "b n (three h d) -> three b h n d",
                            three=3, h=self.h)
        a = torch.softmax(torch.einsum("bhqd,bhkd->bhqk", q, k) / q.size(-1)**.5, -1)
        o = rearrange(torch.einsum("bhqk,bhkd->bhqd", a, v), "b h n d -> b n (h d)")
        return self.drop(self.o(o))


class EncoderLayer(nn.Module):
    def __init__(self, d, h, fc_ratio, attn_drop, fc_drop):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = MHSA(d, h, attn_drop)
        self.ff = nn.Sequential(nn.Linear(d, d * fc_ratio), nn.GELU(),
                                nn.Dropout(fc_drop), nn.Linear(d * fc_ratio, d),
                                nn.Dropout(fc_drop))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.ff(self.n2(x))


class CovBranch(nn.Module):
    """Cross-channel covariance on a learned low-dim projection -> tangent-space
    features -> auxiliary logits. Captures spatial covariance TransNet lacks."""
    def __init__(self, in_ch, num_classes, proj=8):
        super().__init__()
        self.proj = nn.Conv1d(in_ch, proj, 1, bias=False)
        self.proj_dim = proj
        feat = proj * (proj + 1) // 2
        self.head = nn.Sequential(nn.LayerNorm(feat), nn.Linear(feat, num_classes))
        idx = torch.triu_indices(proj, proj)
        self.register_buffer("triu_i", idx)

    def forward(self, x):                       # x: (B, C, T)
        z = self.proj(x)                        # (B, proj, T)
        z = z - z.mean(-1, keepdim=True)
        cov = torch.einsum("bpt,bqt->bpq", z, z) / z.size(-1)
        eye = torch.eye(self.proj_dim, device=x.device).unsqueeze(0)
        cov = cov + 1e-4 * eye
        evals, evecs = torch.linalg.eigh(cov)
        logcov = evecs @ torch.diag_embed(torch.log(evals.clamp(min=1e-6))) \
            @ evecs.transpose(-1, -2)
        feat = logcov[:, self.triu_i[0], self.triu_i[1]]
        return self.head(feat)


class TransNetX(nn.Module):
    """TransNet base + toggleable components (see cfg keys)."""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg["embed_dim"]
        nb = cfg["n_bands"]
        C, T = cfg["num_channels"], cfg["num_samples"]

        self.temp = nn.ModuleList(
            nn.Conv2d(nb, d // 4, (1, k), padding=(0, k // 2))
            for k in (15, 25, 51, 65))
        self.bn1 = nn.BatchNorm2d(d)
        self.spatial = nn.Conv2d(d, d, (C, 1))
        self.bn2 = nn.BatchNorm2d(d)
        self.elu = nn.ELU()
        self.se = SEBlock(d) if cfg["se"] else None

        self.avg = nn.AvgPool1d(cfg["pool"], cfg["stride"])
        self.var = VarPool(cfg["pool"], cfg["stride"])
        self.maxp = nn.MaxPool1d(cfg["pool"], cfg["stride"]) if cfg["third_pool"] else None
        n_streams = 3 if cfg["third_pool"] else 2

        L = (T - cfg["pool"]) // cfg["stride"] + 1
        self.drop = nn.Dropout(cfg["stream_drop"])

        def stack():
            return nn.ModuleList(EncoderLayer(d, cfg["heads"], cfg["fc_ratio"],
                                              cfg["attn_drop"], cfg["fc_drop"])
                                 for _ in range(cfg["depth"]))
        if cfg["separate_encoders"]:
            self.enc_a, self.enc_b = stack(), stack()
            self.enc_c = stack() if cfg["third_pool"] else None
        else:
            self.enc = stack()

        self.conv_fuse = nn.Sequential(
            nn.Conv2d(L, L, (n_streams, 1)), nn.BatchNorm2d(L), nn.ELU())
        self.classify = nn.Linear(d * L, cfg["num_classes"])
        self.cov = CovBranch(C, cfg["num_classes"]) if cfg["cov_branch"] else None

    def _encode(self, x, which):
        if self.cfg["separate_encoders"]:
            stk = {"a": self.enc_a, "b": self.enc_b, "c": self.enc_c}[which]
        else:
            stk = self.enc
        for layer in stk:
            x = layer(x)
        return x

    def forward(self, x):                       # x: (B, n_bands, C, T)
        raw = x[:, 0] if x.dim() == 4 else x     # (B, C, T) for cov branch
        h = torch.cat([c(x) for c in self.temp], dim=1)
        h = self.bn1(h)
        h = self.elu(self.bn2(self.spatial(h))).squeeze(2)   # (B, d, T)
        if self.se is not None:
            h = self.se(h)
        streams = [self.avg(h), self.var(h)]
        if self.maxp is not None:
            streams.append(self.maxp(h))
        keys = ["a", "b", "c"]
        z = []
        for s, key in zip(streams, keys):
            s = self.drop(s)
            s = rearrange(s, "b d n -> b n d")
            z.append(self._encode(s, key).unsqueeze(2))
        out = self.conv_fuse(torch.cat(z, dim=2))
        out = self.classify(out.reshape(out.size(0), -1))
        if self.cov is not None:
            out = out + self.cov(raw)
        return out


def base_cfg(C, T, K):
    return dict(num_classes=K, num_samples=T, num_channels=C, embed_dim=32,
                pool=50, stride=15, heads=8, fc_ratio=4, depth=4,
                attn_drop=0.5, fc_drop=0.5, stream_drop=0.5,
                n_bands=1, cov_branch=False, se=False,
                separate_encoders=False, third_pool=False)


# ========================= variant definitions =========================

def variants(C, T, K):
    """Return list of (name, cfg, needs_filterbank)."""
    out = []
    def add(name, **changes):
        cfg = base_cfg(C, T, K); cfg.update(changes)
        out.append((name, cfg, cfg["n_bands"] > 1))
    add("V0_base")
    add("V1_filterbank4", n_bands=4)
    add("V2_cov_branch", cov_branch=True)
    add("V3_squeeze_excite", se=True)
    add("V4_separate_encoders", separate_encoders=True)
    add("V5_depth2", depth=2)
    add("V6_depth6", depth=6)
    add("V7_embed16", embed_dim=16)
    add("V8_embed48", embed_dim=48)
    add("V9_heavy_dropout", attn_drop=0.7, fc_drop=0.7, stream_drop=0.7)
    add("V10_third_maxpool", third_pool=True)
    return out


# ========================= harness =========================

def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True


def bandpass(X, lo, hi, fs, order=4):
    b, a = butter(order, [lo/(0.5*fs), hi/(0.5*fs)], btype="band")
    return filtfilt(b, a, X, axis=-1).astype(np.float32)


def ztrial(X):
    mu = X.mean(-1, keepdims=True); sd = X.std(-1, keepdims=True) + 1e-7
    return ((X - mu) / sd).astype(np.float32)


def mixup(xb, yb, a):
    if a <= 0:
        return xb, yb, None, 1.0
    lam = float(np.random.beta(a, a))
    p = torch.randperm(xb.size(0), device=xb.device)
    return lam*xb + (1-lam)*xb[p], yb, yb[p], lam


def run_fold(net, Xtr, Ytr, Xte, Yte, device):
    tl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr)),
                    batch_size=BATCH, shuffle=True, drop_last=True,
                    pin_memory=device.type == "cuda")
    vl = DataLoader(TensorDataset(torch.from_numpy(Xte), torch.from_numpy(Yte)),
                    batch_size=BATCH*2, pin_memory=device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS*max(1, len(tl)))
    best = 0.0
    for _ in range(EPOCHS):
        net.train()
        for xb, yb in tl:
            xb, yb = xb.to(device), yb.to(device)
            xm, ya, yb2, lam = mixup(xb, yb, MIXUP_A)
            opt.zero_grad(set_to_none=True)
            logit = net(xm)
            loss = (lam*loss_fn(logit, ya) + (1-lam)*loss_fn(logit, yb2)
                    ) if yb2 is not None else loss_fn(logit, ya)
            loss.backward(); opt.step(); sch.step()
        net.eval(); c = n = 0
        with torch.no_grad():
            for xb, yb in vl:
                xb, yb = xb.to(device), yb.to(device)
                c += (net(xb).argmax(1) == yb).sum().item(); n += xb.size(0)
        best = max(best, c / n)
    return best


def cv(make_net, X, Y, device):
    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    accs = []
    for tr, te in skf.split(np.zeros(len(Y)), Y):
        set_seed(SEED)
        net = make_net().to(device)
        accs.append(run_fold(net, X[tr], Y[tr], X[te], Y[te], device))
    return np.array(accs)


def main():
    sub = sys.argv[1] if len(sys.argv) > 1 else "05"
    proc = (HERE / "../data_ds004196").resolve()
    Xr = np.load(proc / f"sub-{sub}_inner_X.npy").astype(np.float32)
    Y = np.load(proc / f"sub-{sub}_inner_Y.npy").astype(np.int64)
    C, T, K = Xr.shape[1], Xr.shape[2], int(Y.max()) + 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[sweep] ds004196 sub-{sub}  X={Xr.shape}  K={K}  device={device}", flush=True)

    # single-band input (B,1,C,T) and 4-band filter-bank input (B,4,C,T)
    X1 = ztrial(bandpass(Xr, 4, 40, FS))[:, None, :, :]
    Xfb = np.stack([ztrial(bandpass(Xr, lo, hi, FS)) for lo, hi in BANDS], axis=1)
    print(f"[sweep] 1-band {X1.shape}  filterbank {Xfb.shape}", flush=True)

    results = []
    for name, cfg, needs_fb in variants(C, T, K):
        X = Xfb if needs_fb else X1
        try:
            accs = cv(lambda c=cfg: TransNetX(c), X, Y, device)
            m, s = accs.mean()*100, accs.std()*100
            np_ = sum(p.numel() for p in TransNetX(cfg).parameters())
            results.append((name, m, s, np_))
            print(f"  {name:22s} {m:6.2f}% +/- {s:4.2f}   "
                  f"folds {[round(a*100,1) for a in accs]}  ({np_/1e3:.0f}K)", flush=True)
        except Exception as e:
            print(f"  {name:22s} FAILED: {e}", flush=True)

    results.sort(key=lambda r: r[1], reverse=True)
    base = next((r[1] for r in results if r[0] == "V0_base"), None)
    print("\n" + "=" * 60)
    print(f" RANKED  |  ds004196 sub-{sub}  8-class  (chance 12.5%)")
    print("-" * 60)
    for name, m, s, np_ in results:
        delta = f"{m-base:+.2f}" if base is not None else "  -  "
        print(f"  {name:22s} {m:6.2f}%  (vs base {delta})")
    print("=" * 60)


if __name__ == "__main__":
    main()
