"""VC-DATNet variant with toggleable stream modes (dual / mean_only / var_only).
Used by train_ablation.py to test whether the variance stream contributes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# =========================================================================
#  Configuration
# =========================================================================

@dataclass
class DATNetConfig:
    """All architectural hyperparameters (matches Table 5 of the manuscript)."""
    # -- input dimensions (dataset-determined; everything else is shared) --
    in_channels: int = 22
    in_samples: int = 1000
    num_classes: int = 4

    # -- multi-scale temporal Conv2D (Eq. 2-3) --
    temporal_kernels: Tuple[int, ...] = (15, 25, 51, 65)
    filters_per_branch: int = 8        # F_t = 8 * 4 = 32 after concatenation

    # -- dual statistical pooling (Eq. 5-6) --
    pool_window: int = 50
    pool_stride: int = 15
    var_clamp_min: float = 1e-6
    var_clamp_max: float = 1e6

    # -- A1 extension: multi-scale variance pooling --
    # When non-empty, the variance stream becomes a concatenation of windowed
    # log-variances at multiple time scales (each linearly projected back to
    # F filters and resampled to the common token length L). The mean stream
    # stays single-scale at `pool_window`.
    multiscale_var_windows: Tuple[int, ...] = ()

    # -- dual-attention transformer encoder (Eq. 10-13) --
    embed_dim: int = 32                # D
    num_heads: int = 8                 # H, with d_k = D/H = 4
    num_layers: int = 4
    ffn_hidden: int = 128              # 4D

    # -- regularisation --
    stream_dropout: float = 0.6        # applied to pooled streams pre-encoder
    attn_dropout: float = 0.5
    ffn_dropout: float = 0.5

    # -- ABLATION HOOKS: independently disable each statistical stream.
    #   (True, True)   = dual VC-DATNet (default, manuscript headline)
    #   (True, False)  = mean-only ablation  (drop variance branch)
    #   (False, True)  = variance-only ablation (drop mean branch)
    # (False, False) is rejected at construction time.
    use_mean_stream: bool = True
    use_variance_stream: bool = True

    # -- derived quantities --
    @property
    def head_dim(self) -> int:
        if self.embed_dim % self.num_heads != 0:
            raise ValueError("embed_dim must divide num_heads")
        return self.embed_dim // self.num_heads

    @property
    def token_length(self) -> int:
        """L = (T - window) // stride + 1; equals 64 for T=1000, w=50, s=15."""
        return (self.in_samples - self.pool_window) // self.pool_stride + 1


# =========================================================================
#  Building blocks
# =========================================================================

class MultiScaleTemporalConv(nn.Module):
    """Parallel temporal Conv2D branches over kernel widths {15, 25, 51, 65}.

    Input  : (B, 1, C, T)
    Output : (B, F_t, C, T)        F_t = filters_per_branch * |kernels|
    """

    def __init__(self, cfg: DATNetConfig):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Conv2d(
                in_channels=1,
                out_channels=cfg.filters_per_branch,
                kernel_size=(1, k),
                padding=(0, k // 2),
                bias=False,
            )
            for k in cfg.temporal_kernels
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = [b(x) for b in self.branches]
        # Even-sized kernels emit a one-sample tail; crop to the common length.
        t_min = min(o.shape[-1] for o in outs)
        return torch.cat([o[..., :t_min] for o in outs], dim=1)


class SpatialDepthwiseConv(nn.Module):
    """Depthwise spatial conv with kernel (C x 1), BatchNorm, ELU.

    Input  : (B, F, C, T)
    Output : (B, F, 1, T)
    """

    def __init__(self, num_filters: int, in_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels=num_filters,
            out_channels=num_filters,
            kernel_size=(in_channels, 1),
            groups=num_filters,        # depthwise => one kernel per filter
            bias=False,
        )
        self.bn = nn.BatchNorm2d(num_filters)
        self.act = nn.ELU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


def _sliding_windows(x: torch.Tensor, size: int, stride: int) -> torch.Tensor:
    """Return non-overlapping/strided sliding windows along the last dim.
       (..., T)  ->  (..., L, window)
    """
    return x.unfold(dimension=-1, size=size, step=stride)


class DualStatPool(nn.Module):
    """Parallel windowed pooling: P_mu (Eq. 5) and clamped log-variance P_var (Eq. 6).

    Input  : (B, F, 1, T)
    Output : (P_mu, P_var)  each (B, F, L)

    If `cfg.multiscale_var_windows` is non-empty, the variance stream is
    replaced by a multi-scale variant: log-variance computed at multiple
    window sizes in parallel and fused with a 1x1 projection back to F
    channels (A1 extension). The mean stream remains single-scale at
    `pool_window`.
    """

    def __init__(self, cfg: DATNetConfig, num_filters: int):
        super().__init__()
        self.size = cfg.pool_window
        self.step = cfg.pool_stride
        self.lo = cfg.var_clamp_min
        self.hi = cfg.var_clamp_max

        self.multiscale = tuple(cfg.multiscale_var_windows)
        if self.multiscale:
            # Each scale produces (B, F, L_k) windowed log-var. We linearly
            # interpolate each to the common L (from `pool_window`) and fuse
            # the |scales|*F features down to F with a 1x1 conv.
            num_scales = len(self.multiscale)
            self.fuse_var = nn.Conv1d(
                num_filters * num_scales, num_filters, kernel_size=1, bias=False
            )
            self.fuse_bn = nn.BatchNorm1d(num_filters)

    def _logvar(self, x: torch.Tensor, size: int) -> torch.Tensor:
        win = _sliding_windows(x, size, self.step)
        return win.var(dim=-1, unbiased=False).clamp(min=self.lo, max=self.hi).log()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x.squeeze(2)                              # (B, F, T)
        # mean stream: single scale at pool_window
        mu = _sliding_windows(x, self.size, self.step).mean(dim=-1)
        L = mu.shape[-1]

        if not self.multiscale:
            var = self._logvar(x, self.size)
            return mu, var

        # multi-scale variance: compute at each window size, resample to L, fuse
        scaled = []
        for w in self.multiscale:
            v = self._logvar(x, w)                    # (B, F, L_k)
            if v.shape[-1] != L:
                v = F.interpolate(v, size=L, mode="linear", align_corners=False)
            scaled.append(v)
        cat = torch.cat(scaled, dim=1)                # (B, F*S, L)
        var = self.fuse_bn(self.fuse_var(cat))        # (B, F, L)
        return mu, var


class _GateMLP(nn.Module):
    """Two-layer MLP -> sigmoid; used for both temporal and spatial gates."""

    def __init__(self, dim: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(dim // 2, dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class DualAttention(nn.Module):
    """Multi-head self-attention with pre-softmax dual gating on V.

    Two gates are derived asymmetrically (Eq. 10-12):
      - temporal gate g_t : MLP applied to V at full sequence resolution
      - spatial  gate g_s : MLP applied to the sequence-mean V_bar (broadcast)

    Gating V *before* softmax(QK^T/sqrt(d_k)) preserves the attention
    probability simplex (Proposition 1).
    """

    def __init__(self, cfg: DATNetConfig):
        super().__init__()
        D, H, d_k = cfg.embed_dim, cfg.num_heads, cfg.head_dim
        self.num_heads = H
        self.scale = d_k ** -0.5

        # single fused projection -> split into Q, K, V via einops
        self.qkv_proj = nn.Linear(D, 3 * D, bias=False)
        self.out_proj = nn.Linear(D, D, bias=False)

        self.temporal_gate = _GateMLP(D)
        self.spatial_gate = _GateMLP(D)

        self.attn_drop = nn.Dropout(cfg.attn_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, D)
        qkv = self.qkv_proj(x)                                         # (B, N, 3D)
        q, k, v = rearrange(
            qkv, "b n (three h d) -> three b h n d",
            three=3, h=self.num_heads,
        )

        # ----- dual gating applied to V before the softmax aggregation -----
        v_flat = rearrange(v, "b h n d -> b n (h d)")
        g_t = self.temporal_gate(v_flat)                               # (B, N, D)
        g_s = self.spatial_gate(v_flat.mean(dim=1, keepdim=True))      # (B, 1, D)
        # Eq. 12: V_dual = V_temporal + V_spatial = V * (g_t + g_s)
        v_dual = v_flat * (g_t + g_s)
        v = rearrange(v_dual, "b n (h d) -> b h n d", h=self.num_heads)

        # ----- scaled dot-product attention -----
        attn = torch.einsum("bhnd,bhmd->bhnm", q, k) * self.scale
        attn = self.attn_drop(F.softmax(attn, dim=-1))
        out = torch.einsum("bhnm,bhmd->bhnd", attn, v)

        out = rearrange(out, "b h n d -> b n (h d)")
        return self.out_proj(out)


class DualAttentionEncoderLayer(nn.Module):
    """Single Transformer-style encoder layer: pre-norm + DualAttention + FFN.

    Stacking four of these per statistical stream realises Eq. 17-18.
    """

    def __init__(self, cfg: DATNetConfig):
        super().__init__()
        self.norm_attn = nn.LayerNorm(cfg.embed_dim)
        self.attn = DualAttention(cfg)

        self.norm_ffn = nn.LayerNorm(cfg.embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.embed_dim, cfg.ffn_hidden),
            nn.GELU(),
            nn.Dropout(cfg.ffn_dropout),
            nn.Linear(cfg.ffn_hidden, cfg.embed_dim),
            nn.Dropout(cfg.ffn_dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm_attn(x))
        x = x + self.ffn(self.norm_ffn(x))
        return x


class DualAttentionEncoder(nn.Module):
    """N stacked dual-attention encoder layers operating on one stream.

    Input  : (B, F, L)
    Output : (B, L, D)        with D = F
    """

    def __init__(self, cfg: DATNetConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            DualAttentionEncoderLayer(cfg) for _ in range(cfg.num_layers)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)                  # (B, F, L) -> (B, L, F=D)
        for layer in self.layers:
            x = layer(x)
        return x


class ClassifierHead(nn.Module):
    """Fuse the active statistical streams with a small Conv2D, then classify.

    With both streams active (manuscript default), concatenates z_mu and z_var
    along the feature dim and reduces 2D -> D. With only one stream active
    (ablation), takes that single stream's features without concatenation.

    Input  : z_mu (B, L, D) or None, z_var (B, L, D) or None  (at least one)
    Output : y    (B, K)
    """

    def __init__(self, cfg: DATNetConfig):
        super().__init__()
        n_streams = int(cfg.use_mean_stream) + int(cfg.use_variance_stream)
        if n_streams == 0:
            raise ValueError("DATNetConfig: at least one of use_mean_stream / "
                             "use_variance_stream must be True.")
        self._n_streams = n_streams
        in_ch = n_streams * cfg.embed_dim
        out_ch = cfg.embed_dim

        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ELU(inplace=True),
        )
        self.classifier = nn.Linear(out_ch * cfg.token_length, cfg.num_classes)

    def forward(self,
                z_mu: Optional[torch.Tensor],
                z_var: Optional[torch.Tensor]) -> torch.Tensor:
        # gather active streams in (B, L, D) format
        active = [t for t in (z_mu, z_var) if t is not None]
        if len(active) != self._n_streams:
            raise RuntimeError(
                f"ClassifierHead expected {self._n_streams} stream(s), "
                f"got {len(active)}; check use_mean_stream / use_variance_stream."
            )
        # concat along feature dim (no-op for a single stream),
        # reshape into (B, n*D, 1, L) for the 1x1 Conv2D fusion
        z = torch.cat(active, dim=-1) if len(active) > 1 else active[0]
        z = rearrange(z, "b l d -> b d 1 l")
        z = self.fuse(z)
        z = rearrange(z, "b d 1 l -> b (d l)")
        return self.classifier(z)


# =========================================================================
#  Top-level model
# =========================================================================

class DATNet(nn.Module):
    """VC-DATNet: variance-coupled dual-attention Transformer.

    Forward pass realises Definition 1 / Eq. 1:
        f(X) = H( A_mu(P_mu(S(T(X)))), A_var(P_var(S(T(X)))) )
    """

    def __init__(self, cfg: Optional[DATNetConfig] = None, **kwargs):
        super().__init__()
        self.cfg = cfg if cfg is not None else DATNetConfig(**kwargs)
        c = self.cfg
        if not (c.use_mean_stream or c.use_variance_stream):
            raise ValueError("At least one of use_mean_stream / "
                             "use_variance_stream must be True.")

        self.temporal = MultiScaleTemporalConv(c)
        num_filters = c.filters_per_branch * len(c.temporal_kernels)
        self.spatial = SpatialDepthwiseConv(num_filters, c.in_channels)
        self.pool = DualStatPool(c, num_filters)

        # Only instantiate the encoders / dropouts we will actually use,
        # so the ablation models do not waste parameters on dead branches.
        if c.use_mean_stream:
            self.drop_mu = nn.Dropout(c.stream_dropout)
            self.encoder_mu = DualAttentionEncoder(c)
        if c.use_variance_stream:
            self.drop_var = nn.Dropout(c.stream_dropout)
            self.encoder_var = DualAttentionEncoder(c)

        self.head = ClassifierHead(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # accept (B, C, T) or (B, 1, C, T)
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.temporal(x)                  # (B, F, C, T)
        x = self.spatial(x)                   # (B, F, 1, T)
        p_mu, p_var = self.pool(x)            # each (B, F, L)

        if self.cfg.use_mean_stream:
            z_mu = self.encoder_mu(self.drop_mu(p_mu))   # (B, L, D)
        else:
            z_mu = None
        if self.cfg.use_variance_stream:
            z_var = self.encoder_var(self.drop_var(p_var))  # (B, L, D)
        else:
            z_var = None
        return self.head(z_mu, z_var)

    # -- convenience --
    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# =========================================================================
#  Sanity test (run as a script)
# =========================================================================

if __name__ == "__main__":
    presets = [
        ("ToL / BCI IV-2a", DATNetConfig(in_channels=22, num_classes=4)),
        ("BISpeech 4-cls",  DATNetConfig(in_channels=48, num_classes=4)),
        ("BCI IV-2b",       DATNetConfig(in_channels=3,  num_classes=2)),
    ]
    for label, cfg in presets:
        net = DATNet(cfg)
        x = torch.randn(4, cfg.in_channels, cfg.in_samples)
        with torch.no_grad():
            y = net(x)
        print(
            f"{label:18s}  C={cfg.in_channels:2d}  K={cfg.num_classes}  "
            f"L={cfg.token_length:3d}  {tuple(x.shape)} -> {tuple(y.shape)}  "
            f"params={net.parameter_count()/1e3:.1f}K"
        )
