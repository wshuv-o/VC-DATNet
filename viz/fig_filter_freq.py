"""Peak-frequency histogram of VC-DATNet's learned temporal-conv filters,
pooled over best-fold checkpoints. Reads checkpoints/sub-XX_REP/best_fold*.pt
written by train_tol_save_checkpoints.py.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from datnet import DATNet, DATNetConfig

HERE = Path(__file__).resolve().parent
OUT = HERE / "viz_out"
OUT.mkdir(parents=True, exist_ok=True)

FS = 256.0
# Canonical EEG band edges (Hz)
BANDS = [
    ("theta",      4.0,   8.0,  "#fce4a6"),
    ("alpha",      8.0,  13.0,  "#c7e9c0"),
    ("beta",      13.0,  30.0,  "#a6cee3"),
    ("low gamma", 30.0,  40.0,  "#cab2d6"),
]


def collect_best_fold_kernels():
    """Use only the SINGLE best-accuracy fold per checkpoint target. This
    gives the cleanest signal because we use the model that actually
    generalised best, instead of pooling across 5 noisy folds."""
    branches = {32: [], 64: [], 96: [], 128: []}
    ckpt_dirs = sorted([d for d in (HERE / "checkpoints").iterdir() if d.is_dir()])
    n_used = 0
    for d in ckpt_dirs:
        meta_path = d / "meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        best_k = meta["best_fold"]
        ckpt = torch.load(d / f"best_fold{best_k}.pt",
                          map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"]
        for br_idx, ksize in enumerate([32, 64, 96, 128]):
            key = f"temporal.branches.{br_idx}.weight"
            if key not in sd:
                continue
            w = sd[key].squeeze(1).squeeze(1).numpy()  # (F, kernel)
            branches[ksize].append(w)
        n_used += 1
        print(f"  used {d.name} best fold {best_k} (acc {100*meta['best_acc']:.2f}%)")
    out = {k: np.concatenate(v, axis=0) if v else np.zeros((0, k))
           for k, v in branches.items()}
    return out, n_used


def power_spectrum(kernels, fs=FS, n_fft=2048):
    """Power (magnitude squared) of zero-padded kernels. Returns (F, freq_bins)
    and the freq axis. NO peak normalisation -- keep absolute scale so strong
    filters dominate, weak ones contribute less to the mean."""
    pad = np.zeros((kernels.shape[0], n_fft - kernels.shape[1]))
    padded = np.concatenate([kernels, pad], axis=1)
    spec = np.fft.rfft(padded, axis=1)
    power = (np.abs(spec) ** 2).astype(np.float64)
    freqs = np.fft.rfftfreq(n_fft, d=1.0/fs)
    return power, freqs


def smooth(y, win=5):
    if win <= 1: return y
    kernel = np.ones(win) / win
    return np.convolve(y, kernel, mode="same")


def per_filter_peak_freqs(kernels, fs=FS, n_fft=2048, fmin=1.0, fmax=60.0):
    """For each row of (F, kernel_len), zero-pad, FFT, and return the
    frequency (Hz) of the spectrum's argmax inside [fmin, fmax]."""
    power, freqs = power_spectrum(kernels, fs=fs, n_fft=n_fft)
    mask = (freqs >= fmin) & (freqs <= fmax)
    f_in = freqs[mask]
    p_in = power[:, mask]
    return f_in[p_in.argmax(axis=1)]


def main():
    print("Collecting temporal-conv kernels (best fold per target only)...")
    branches, n_targets = collect_best_fold_kernels()
    print(f"  used {n_targets} best-fold checkpoints")
    for k, v in branches.items():
        print(f"  branch k={k}: {v.shape[0]} filters")

    # ---- peak-frequency histogram (stacked by branch) ----
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(9, 4.6))

    branch_colors = {
        32:  "#d62728",   # red    -- shortest kernel
        64:  "#ff7f0e",   # orange
        96:  "#2ca02c",   # green
        128: "#1f77b4",   # blue   -- longest kernel
    }

    # gather peak freqs per branch (in order so stack ordering is deterministic)
    peaks_by_branch, counts_by_branch = {}, {}
    for ksize in [32, 64, 96, 128]:
        kernels = branches.get(ksize, np.zeros((0, ksize)))
        if kernels.size == 0:
            peaks_by_branch[ksize] = np.array([])
            counts_by_branch[ksize] = 0
            continue
        pf = per_filter_peak_freqs(kernels)
        peaks_by_branch[ksize] = pf
        counts_by_branch[ksize] = len(pf)
        print(f"  branch k={ksize}: median peak={np.median(pf):.1f} Hz, "
              f"range=[{pf.min():.1f}, {pf.max():.1f}]")

    # stacked histogram, 1-Hz bins from 1 to 60
    bins = np.arange(1.0, 61.0, 1.0)
    data_list = [peaks_by_branch[k] for k in [32, 64, 96, 128]]
    labels    = [f"{k} samples ($\\approx${k*1000/FS:.0f} ms), n={counts_by_branch[k]}"
                 for k in [32, 64, 96, 128]]
    colors    = [branch_colors[k] for k in [32, 64, 96, 128]]

    n_vals, _, _ = ax.hist(data_list, bins=bins, stacked=True,
                           color=colors, label=labels,
                           edgecolor="white", linewidth=0.5, zorder=3)
    ymax = n_vals[-1].max() if len(n_vals) else 1
    ymax_padding = ymax * 1.22 + 1.0

    # shade canonical EEG bands behind everything
    for name, lo, hi, color in BANDS:
        ax.add_patch(Rectangle((lo, 0), hi-lo, ymax_padding,
                               facecolor=color, alpha=0.45, zorder=0,
                               edgecolor="none"))
        ax.text((lo+hi)/2, ymax_padding * 0.97, name, ha="center", va="top",
                fontsize=9, color="#333", fontweight="semibold")

    # mark the 4-40 Hz training bandpass edges so reviewers can see the
    # >40 Hz tail is outside the data the model was trained on
    for edge in (4.0, 40.0):
        ax.axvline(edge, color="#444", lw=0.9, ls="--", alpha=0.55, zorder=2)
    # bandpass labels just below the x-axis (outside plot area)
    ax.text(4.0, -0.10, "bandpass edge\n(4 Hz)", fontsize=7.5, color="#444",
            ha="center", va="top", transform=ax.get_xaxis_transform(), zorder=4)
    ax.text(40.0, -0.10, "bandpass edge\n(40 Hz)", fontsize=7.5, color="#444",
            ha="center", va="top", transform=ax.get_xaxis_transform(), zorder=4)
    # subtle hatched fill in the >40 Hz tail to flag it as outside the bandpass
    ax.axvspan(40.0, 60.0, facecolor="white", edgecolor="#888",
               alpha=0.0, hatch="////", zorder=1)
    # cover the bands shading in the tail with white so hatch reads cleanly
    ax.axvspan(40.0, 60.0, facecolor="white", alpha=0.55, zorder=1)

    # per-branch median markers at the top
    marker_y = ymax_padding * 0.62
    for ksize in [32, 64, 96, 128]:
        pf = peaks_by_branch[ksize]
        if len(pf) == 0:
            continue
        med = float(np.median(pf))
        ax.plot([med], [marker_y], marker="v",
                color=branch_colors[ksize], markersize=10,
                markeredgecolor="white", markeredgewidth=0.8, zorder=5)
    ax.text(60.0, marker_y, "  branch medians",
            fontsize=8, color="#444", ha="left", va="center", zorder=4)

    ax.set_xlim(0, 60)
    ax.set_ylim(0, ymax_padding)
    ax.set_xlabel("peak frequency (Hz)", fontsize=10)
    ax.set_ylabel("number of learned filters", fontsize=10)
    ax.grid(axis="y", alpha=0.2, lw=0.5)
    ax.legend(
        title="temporal-conv branch (kernel length)",
        loc="upper right", fontsize=9, title_fontsize=9, frameon=False,
    )

    out_png = OUT / "fig_filter_freq.png"
    out_pdf = OUT / "fig_filter_freq.pdf"
    fig.tight_layout()
    fig.savefig(out_png, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nSaved:\n  {out_png}\n  {out_pdf}")


if __name__ == "__main__":
    main()
