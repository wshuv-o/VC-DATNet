"""Class-conditional alpha-band (8-13 Hz) signature per dataset:
sensor-space topomaps + source-space ROI heatmaps. Values are per-subject
z-scored, then pooled. Writes fig_story_{tol,bispeech,ds006033}.{png,pdf}.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.signal import butter, filtfilt
import mne

HERE = Path(__file__).resolve().parent
OUT = HERE / "viz_out"
OUT.mkdir(parents=True, exist_ok=True)

FS = 256.0

# Shared 20 Desikan-Killiany ROI labels (same source-space pipeline for all 3)
ROI_NAMES = [
    "parsoperc-L", "parstri-L", "parsorb-L",
    "supTemp-L", "bankSTS-L", "transTemp-L", "transTemp-R",
    "parsoperc-R", "supTemp-R",
    "preCentr-L", "preCentr-R", "postCentr-L", "postCentr-R",
    "paraCentr-L", "paraCentr-R",
    "supraMarg-L", "supraMarg-R", "infParietal-L",
    "midTemp-L", "midTemp-R",
]

# Dataset registry: (label, sensor_dir, source_dir, subs, montage, class_labels)
DATASETS = [
    ("tol",
     HERE.parent / "tol_experiment" / "data",
     HERE.parent / "tol_experiment" / "data_source",
     [f"{i:02d}" for i in range(1, 11)],
     "biosemi128",
     ["up", "down", "right", "left"]),
    ("bispeech",
     HERE.parent / "tol_experiment" / "data_ds004196",
     HERE.parent / "tol_experiment" / "data_source_ds004196",
     ["01", "02", "03", "05"],
     "biosemi64",
     [f"w{c}" for c in range(8)]),
    ("ds006033",
     HERE.parent / "tol_experiment" / "data_ds006033",
     HERE.parent / "tol_experiment" / "data_source_ds006033",
     ["01", "02", "03"],
     "standard_1020",
     [f"w{c}" for c in range(8)]),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def bandpass(X, lo, hi, fs, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [lo/nyq, hi/nyq], btype="band")
    return filtfilt(b, a, X, axis=-1).astype(np.float32)


def per_subject_log_power(X, lo, hi, fs):
    Xf = bandpass(X, lo, hi, fs)
    p = np.log(np.mean(Xf ** 2, axis=-1) + 1e-12)
    mu = p.mean(axis=0, keepdims=True); sd = p.std(axis=0, keepdims=True) + 1e-9
    return ((p - mu) / sd).astype(np.float32)


def grand_class_means(data_dir, subs, lo=8.0, hi=13.0, fs=FS):
    z_blocks, y_blocks = [], []
    for s in subs:
        fX = data_dir / f"sub-{s}_inner_X.npy"
        fY = data_dir / f"sub-{s}_inner_Y.npy"
        if not fX.exists():
            continue
        X = np.load(fX).astype(np.float32)
        Y = np.load(fY).astype(np.int64)
        z_blocks.append(per_subject_log_power(X, lo, hi, fs))
        y_blocks.append(Y)
    Z = np.concatenate(z_blocks, axis=0)
    Y = np.concatenate(y_blocks, axis=0)
    K = int(Y.max()) + 1
    out = np.stack([Z[Y == c].mean(axis=0) for c in range(K)], axis=0)
    out = out - out.mean(axis=0, keepdims=True)
    return out, K, len(Y)


def make_info(C, montage_name):
    """Build MNE Info with as much montage as possible. Falls back to None
    if the montage doesn't have C channels (we then plot a heatmap)."""
    try:
        montage = mne.channels.make_standard_montage(montage_name)
        if len(montage.ch_names) < C:
            return None
        ch_names = montage.ch_names[:C]
        info = mne.create_info(ch_names=ch_names, sfreq=FS, ch_types="eeg")
        info.set_montage(montage)
        return info
    except Exception:
        return None


def plot_dataset(name, sensor_data, source_data, info, class_labels, n_subjects, n_trials):
    K, C = sensor_data.shape
    _, nROI = source_data.shape
    cmap_div = "RdBu_r"

    # Layout: panel (a) sensor topomaps (1 row for K=4, 2 rows for K=8),
    # panel (b) ONE diverging horizontal-bar chart per class with a shared
    # midline at zero. Each bar = one ROI's per-class deviation from the
    # across-class mean; positive bars extend right, negative bars left.
    if K == 4:
        nrows_top = 1; ncols_top = 4
    else:
        nrows_top = 2; ncols_top = 4
    ncols_bot = K  # one bar-chart column per class

    s_vmax = float(np.percentile(np.abs(sensor_data), 98))
    r_vmax = float(np.percentile(np.abs(source_data), 98))
    norm_s = TwoSlopeNorm(vmin=-s_vmax, vcenter=0, vmax=s_vmax)
    cmap = plt.cm.RdBu_r

    # bar-chart row needs more height per K=8 so the 20 ROI labels stay legible
    bar_row_height = 0.32 * nROI + 1.0   # ~7.4 in for nROI=20
    fig_w = max(13.0, 1.55 * K + 2.5)
    fig_h = 4.0 * nrows_top + bar_row_height
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(
        nrows_top + 1, ncols_bot + 1,
        height_ratios=[1.0] * nrows_top + [bar_row_height / 4.0],
        width_ratios=[1.0] * ncols_bot + [0.04],
        hspace=0.28, wspace=0.16,
    )

    # ---- Top: sensor topomaps (panel a) ----
    # We display topomaps in nrows_top x ncols_top layout but spanning the
    # full ncols_bot grid using slicing.
    top_span = ncols_bot / ncols_top  # number of bar columns per topomap column
    im_s = None
    for c in range(K):
        r = c // ncols_top
        col = c % ncols_top
        col_start = int(col * top_span)
        col_end = int((col + 1) * top_span)
        ax = fig.add_subplot(gs[r, col_start:col_end])
        if info is not None:
            im_s, _ = mne.viz.plot_topomap(
                sensor_data[c], info, axes=ax, show=False,
                cnorm=norm_s, cmap=cmap_div,
                sensors=False, contours=4, outlines="head",
            )
        else:
            im_s = ax.imshow(sensor_data[c:c+1], aspect="auto",
                             cmap=cmap_div, norm=norm_s)
            ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(class_labels[c], fontsize=12, fontweight="semibold", pad=6)

    cax_s = fig.add_subplot(gs[:nrows_top, -1])
    cbar_s = fig.colorbar(im_s, cax=cax_s)
    cbar_s.ax.tick_params(labelsize=8)
    cbar_s.set_label("z-scored α-power\n(class − mean)", fontsize=9, labelpad=10)

    # ---- Bottom (panel b): one diverging horizontal-bar chart per class ----
    y_pos = np.arange(nROI)
    for c in range(K):
        ax = fig.add_subplot(gs[nrows_top, c])
        vals = source_data[c]
        # color each bar by its signed magnitude on the shared diverging scale
        if r_vmax > 0:
            colors = [cmap(0.5 + 0.5 * (v / r_vmax)) for v in vals]
        else:
            colors = [cmap(0.5)] * nROI
        ax.barh(y_pos, vals, color=colors,
                edgecolor="black", linewidth=0.25)
        ax.axvline(0, color="black", lw=0.6, alpha=0.55)
        ax.set_xlim(-r_vmax * 1.15, r_vmax * 1.15)
        ax.invert_yaxis()
        # ROI labels only on the leftmost panel
        if c == 0:
            ax.set_yticks(y_pos)
            ax.set_yticklabels(ROI_NAMES[:nROI], fontsize=8)
            ax.tick_params(axis="y", length=0)
        else:
            ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=7)
        ax.set_title(class_labels[c], fontsize=11, fontweight="semibold", pad=4)
        ax.spines["left"].set_visible(c == 0)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.grid(axis="x", alpha=0.18, lw=0.4)

    # source-side colorbar
    cax_r = fig.add_subplot(gs[nrows_top, -1])
    sm = plt.cm.ScalarMappable(cmap=cmap,
                               norm=TwoSlopeNorm(vmin=-r_vmax, vcenter=0, vmax=r_vmax))
    cbar_r = fig.colorbar(sm, cax=cax_r)
    cbar_r.ax.tick_params(labelsize=8)
    cbar_r.set_label("z-scored α-power\n(class − mean)", fontsize=9, labelpad=10)

    # Panel labels
    fig.text(0.022, 0.965, "(a)", fontsize=14, fontweight="bold")
    bottom_y = (bar_row_height) / fig_h + 0.005
    fig.text(0.022, 1.0 - (4.0 * nrows_top) / fig_h - 0.005,
             "(b)", fontsize=14, fontweight="bold")

    out_png = OUT / f"fig_story_{name}.png"
    out_pdf = OUT / f"fig_story_{name}.pdf"
    fig.savefig(out_png, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved: {out_png.name}")


def main():
    for name, sensor_dir, source_dir, subs, montage_name, class_labels in DATASETS:
        print(f"\n[{name}]  {len(subs)} subjects, montage={montage_name}")
        sensor_data, K_s, n_trials = grand_class_means(sensor_dir, subs)
        source_data, K_r, _ = grand_class_means(source_dir, subs)
        assert K_s == K_r, f"{name}: sensor K={K_s} != source K={K_r}"
        C = sensor_data.shape[1]
        print(f"  sensor C={C}, source ROI={source_data.shape[1]}, K={K_s}, "
              f"total trials={n_trials}")
        info = make_info(C, montage_name)
        if info is None:
            print(f"  warning: {montage_name} doesn't cover {C} channels; "
                  "using heatmap fallback for sensor")
        plot_dataset(name, sensor_data, source_data, info,
                     class_labels, len(subs), n_trials)


if __name__ == "__main__":
    main()
