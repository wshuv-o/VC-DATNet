"""Baseline architecture reimplementations (EEGNet, ShallowConvNet, DeepConvNet,
EEG-TCNet, EEG-Conformer; TransNet imported from bench_transnet) plus a runner
that benchmarks them on BISpeech under the shared pipeline.
"""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from einops import rearrange

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as sw
from common import bandpass, ztrial, cv
from bench_transnet import TransNet

sw.EPOCHS = 120
SUBS = ["01", "02", "03", "05"]


# ============================ baselines ============================

class EEGNet(nn.Module):
    def __init__(self, C, T, K, F1=8, D=2, kern=64, drop=0.5):
        super().__init__()
        F2 = F1 * D
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kern), padding=(0, kern // 2), bias=False),
            nn.BatchNorm2d(F1))
        self.depth = nn.Sequential(
            nn.Conv2d(F1, F2, (C, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(drop))
        self.sep = nn.Sequential(
            nn.Conv2d(F2, F2, (1, 16), padding=(0, 8), groups=F2, bias=False),
            nn.Conv2d(F2, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(drop))
        self.head = nn.LazyLinear(K)

    def forward(self, x):
        x = self.sep(self.depth(self.block1(x.unsqueeze(1))))
        return self.head(x.flatten(1))


class ShallowConvNet(nn.Module):
    def __init__(self, C, T, K, F=40, drop=0.5):
        super().__init__()
        self.temporal = nn.Conv2d(1, F, (1, 25), bias=False)
        self.spatial = nn.Conv2d(F, F, (C, 1), bias=False)
        self.bn = nn.BatchNorm2d(F)
        self.pool = nn.AvgPool2d((1, 75), (1, 15))
        self.drop = nn.Dropout(drop)
        self.head = nn.LazyLinear(K)

    def forward(self, x):
        x = self.bn(self.spatial(self.temporal(x.unsqueeze(1))))
        x = x * x                                  # square
        x = torch.log(torch.clamp(self.pool(x), 1e-6, 1e6))
        return self.head(self.drop(x).flatten(1))


class DeepConvNet(nn.Module):
    def __init__(self, C, T, K, drop=0.5):
        super().__init__()
        def blk(i, o, first=False):
            layers = [nn.Conv2d(i, o, (1, 5), bias=False)]
            if first:
                layers.append(nn.Conv2d(o, o, (C, 1), bias=False))
            layers += [nn.BatchNorm2d(o), nn.ELU(),
                       nn.MaxPool2d((1, 2)), nn.Dropout(drop)]
            return nn.Sequential(*layers)
        self.b1 = blk(1, 25, first=True)
        self.b2 = blk(25, 50)
        self.b3 = blk(50, 100)
        self.b4 = blk(100, 200)
        self.head = nn.LazyLinear(K)

    def forward(self, x):
        x = self.b4(self.b3(self.b2(self.b1(x.unsqueeze(1)))))
        return self.head(x.flatten(1))


class _TCNBlock(nn.Module):
    def __init__(self, ch, k, dil, drop):
        super().__init__()
        pad = (k - 1) * dil
        self.pad = pad
        self.c1 = nn.Conv1d(ch, ch, k, padding=pad, dilation=dil)
        self.c2 = nn.Conv1d(ch, ch, k, padding=pad, dilation=dil)
        self.bn1, self.bn2 = nn.BatchNorm1d(ch), nn.BatchNorm1d(ch)
        self.act = nn.ELU()
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        y = self.drop(self.act(self.bn1(self.c1(x)[..., :x.size(-1)])))
        y = self.drop(self.act(self.bn2(self.c2(y)[..., :x.size(-1)])))
        return self.act(x + y)


class EEGTCNet(nn.Module):
    """EEGNet feature extractor + dilated TCN (Ingolfsson et al. 2020)."""
    def __init__(self, C, T, K, F1=8, D=2, kern=64, tcn_ch=24, drop=0.4):
        super().__init__()
        F2 = F1 * D
        self.eeg = nn.Sequential(
            nn.Conv2d(1, F1, (1, kern), padding=(0, kern // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F2, (C, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(drop))
        self.proj = nn.Conv1d(F2, tcn_ch, 1)
        self.tcn = nn.Sequential(
            _TCNBlock(tcn_ch, 4, 1, drop),
            _TCNBlock(tcn_ch, 4, 2, drop),
            _TCNBlock(tcn_ch, 4, 4, drop))
        self.head = nn.LazyLinear(K)

    def forward(self, x):
        x = self.eeg(x.unsqueeze(1)).squeeze(2)     # (B, F2, T')
        x = self.tcn(self.proj(x))
        return self.head(x[..., -1])                # last-step features


class _ConformerEnc(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, d * 4), nn.GELU(),
                                nn.Dropout(drop), nn.Linear(d * 4, d))

    def forward(self, x):
        r = self.n1(x)
        x = x + self.attn(r, r, r, need_weights=False)[0]
        return x + self.ff(self.n2(x))


class EEGConformer(nn.Module):
    """Shallow-conv patch embedding + Transformer (Song et al. 2023)."""
    def __init__(self, C, T, K, d=40, depth=6, heads=10, drop=0.5):
        super().__init__()
        self.temporal = nn.Conv2d(1, d, (1, 25), (1, 1))
        self.spatial = nn.Conv2d(d, d, (C, 1), (1, 1))
        self.bn = nn.BatchNorm2d(d)
        self.pool = nn.AvgPool2d((1, 75), (1, 15))
        self.proj = nn.Conv2d(d, d, (1, 1))
        self.drop = nn.Dropout(drop)
        self.enc = nn.ModuleList(_ConformerEnc(d, heads, drop) for _ in range(depth))
        self.head = nn.LazyLinear(K)

    def forward(self, x):
        x = self.bn(self.spatial(self.temporal(x.unsqueeze(1))))
        x = x * x
        x = torch.log(torch.clamp(self.pool(x), 1e-6, 1e6))
        x = self.drop(self.proj(x)).squeeze(2)      # (B, d, n_tok)
        x = rearrange(x, "b d n -> b n d")
        for e in self.enc:
            x = e(x)
        return self.head(x.flatten(1))


def make_transnet(C, T, K):
    return TransNet(num_classes=K, num_samples=T, num_channels=C, embed_dim=32,
                    pool_size=50, pool_stride=15, num_heads=8, fc_ratio=4,
                    depth=4, attn_drop=0.5, fc_drop=0.5)


MODELS = {
    "EEGNet":        lambda C, T, K: EEGNet(C, T, K),
    "ShallowConvNet": lambda C, T, K: ShallowConvNet(C, T, K),
    "DeepConvNet":   lambda C, T, K: DeepConvNet(C, T, K),
    "EEG-TCNet":     lambda C, T, K: EEGTCNet(C, T, K),
    "EEG-Conformer": lambda C, T, K: EEGConformer(C, T, K),
    "TransNet (Ma)": make_transnet,
}


def main():
    proc = (HERE / "../data_ds004196").resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[bench] ds004196 8-class | published baselines under our pipeline | "
          f"EPOCHS={sw.EPOCHS} device={device}", flush=True)

    data = {}
    for s in SUBS:
        Xr = np.load(proc / f"sub-{s}_inner_X.npy").astype(np.float32)
        Y = np.load(proc / f"sub-{s}_inner_Y.npy").astype(np.int64)
        Xp = ztrial(bandpass(Xr, 4, 40, sw.FS))
        data[s] = (Xp, Y, Xr.shape[1], Xr.shape[2], int(Y.max()) + 1)

    rows = []
    for name, factory in MODELS.items():
        per = {}
        for s in SUBS:
            Xp, Y, C, T, K = data[s]
            try:
                accs = cv(lambda: factory(C, T, K), Xp, Y, device)
                per[s] = accs.mean() * 100
            except Exception as e:
                per[s] = float("nan")
                print(f"  {name:16s} sub-{s}: FAILED {e}", flush=True)
                continue
            print(f"  {name:16s} sub-{s}: {per[s]:6.2f}%  "
                  f"{[round(a*100,1) for a in accs]}", flush=True)
        vals = [v for v in per.values() if v == v]
        g = float(np.mean(vals)) if vals else float("nan")
        try:
            npar = sum(p.numel() for p in factory(64, 769, 8).parameters())
        except Exception:
            npar = 0
        rows.append((name, g, npar, per))
        print(f"  {name:16s} GRAND = {g:.2f}%   ({npar/1e3:.0f}K params)\n", flush=True)

    rows.sort(key=lambda r: (-r[1] if r[1] == r[1] else 1e9))
    print("=" * 66)
    print(" BASELINES UNDER OUR PIPELINE  |  ds004196 8-class  |  chance 12.5%")
    print("-" * 66)
    for name, g, npar, per in rows:
        print(f"  {name:16s} {g:6.2f}%   ({npar/1e3:5.0f}K)   "
              f"01 {per.get('01', float('nan')):.1f} / 02 {per.get('02', float('nan')):.1f}"
              f" / 03 {per.get('03', float('nan')):.1f} / 05 {per.get('05', float('nan')):.1f}")
    print("=" * 66)


if __name__ == "__main__":
    main()
