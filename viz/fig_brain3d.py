"""3D fsaverage cortical renderings of per-class alpha-power on the 20 language
ROIs (PyVista offscreen + nibabel). Writes fig_brain3d_{tol,bispeech,ds006033}.
"""
from __future__ import annotations
from pathlib import Path
import os
import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MNE_3D_OPTION_ANTIALIAS", "0")
# SUBJECTS_DIR: leave to MNE default (or override via env var)

import pyvista as pv
pv.OFF_SCREEN = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.signal import butter, filtfilt
from nibabel.freesurfer.io import read_geometry

import mne

HERE = Path(__file__).resolve().parent
OUT = HERE / "viz_out"
OUT.mkdir(parents=True, exist_ok=True)

FS_DATA = 256.0
SUBJECTS_DIR = Path(os.environ["SUBJECTS_DIR"])
FSAVG = SUBJECTS_DIR / "fsaverage"

# 20 Desikan-Killiany language-network ROIs in our source-space pipeline,
# mapped to MNE/aparc label names.
ROI_TO_APARC = {
    "parsoperc-L":   ("parsopercularis-lh",   "lh"),
    "parstri-L":     ("parstriangularis-lh",  "lh"),
    "parsorb-L":     ("parsorbitalis-lh",     "lh"),
    "supTemp-L":     ("superiortemporal-lh",  "lh"),
    "bankSTS-L":     ("bankssts-lh",          "lh"),
    "transTemp-L":   ("transversetemporal-lh","lh"),
    "transTemp-R":   ("transversetemporal-rh","rh"),
    "parsoperc-R":   ("parsopercularis-rh",   "rh"),
    "supTemp-R":     ("superiortemporal-rh",  "rh"),
    "preCentr-L":    ("precentral-lh",        "lh"),
    "preCentr-R":    ("precentral-rh",        "rh"),
    "postCentr-L":   ("postcentral-lh",       "lh"),
    "postCentr-R":   ("postcentral-rh",       "rh"),
    "paraCentr-L":   ("paracentral-lh",       "lh"),
    "paraCentr-R":   ("paracentral-rh",       "rh"),
    "supraMarg-L":   ("supramarginal-lh",     "lh"),
    "supraMarg-R":   ("supramarginal-rh",     "rh"),
    "infParietal-L": ("inferiorparietal-lh",  "lh"),
    "midTemp-L":     ("middletemporal-lh",    "lh"),
    "midTemp-R":     ("middletemporal-rh",    "rh"),
}
ROI_ORDER = list(ROI_TO_APARC.keys())

DATASETS = [
    ("tol",
     HERE.parent / "tol_experiment" / "data_source",
     [f"{i:02d}" for i in range(1, 11)],
     ["up", "down", "right", "left"]),
    ("bispeech",
     HERE.parent / "tol_experiment" / "data_source_ds004196",
     ["01", "02", "03", "05"],
     [f"w{c}" for c in range(8)]),
    ("ds006033",
     HERE.parent / "tol_experiment" / "data_source_ds006033",
     ["01", "02", "03"],
     [f"w{c}" for c in range(8)]),
]


# ---------- data ----------
def bandpass(X, lo, hi, fs, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [lo/nyq, hi/nyq], btype="band")
    return filtfilt(b, a, X, axis=-1).astype(np.float32)


def per_subject_log_power(X, lo, hi, fs):
    Xf = bandpass(X, lo, hi, fs)
    p = np.log(np.mean(Xf ** 2, axis=-1) + 1e-12)
    mu = p.mean(axis=0, keepdims=True); sd = p.std(axis=0, keepdims=True) + 1e-9
    return ((p - mu) / sd).astype(np.float32)


def grand_class_means(data_dir, subs, lo=8.0, hi=13.0, fs=FS_DATA):
    z_blocks, y_blocks = [], []
    for s in subs:
        fX = data_dir / f"sub-{s}_inner_X.npy"
        if not fX.exists():
            continue
        X = np.load(fX).astype(np.float32)
        Y = np.load(data_dir / f"sub-{s}_inner_Y.npy").astype(np.int64)
        z_blocks.append(per_subject_log_power(X, lo, hi, fs))
        y_blocks.append(Y)
    Z = np.concatenate(z_blocks, axis=0)
    Y = np.concatenate(y_blocks, axis=0)
    K = int(Y.max()) + 1
    out = np.stack([Z[Y == c].mean(axis=0) for c in range(K)], axis=0)
    out = out - out.mean(axis=0, keepdims=True)
    return out


# ---------- brain rendering ----------
def load_hemispheres():
    """Return dict with verts, faces, labels for lh + rh PIAL surfaces.
    Pial preserves the actual brain shape (sulci/gyri visible)."""
    out = {}
    for hemi in ("lh", "rh"):
        verts, faces = read_geometry(str(FSAVG / "surf" / f"{hemi}.pial"))
        faces_pv = np.hstack([np.full((len(faces), 1), 3), faces]).astype(np.int32).ravel()
        out[hemi] = {"verts": verts.astype(np.float32),
                     "faces_pv": faces_pv,
                     "n_verts": len(verts)}
    labels = mne.read_labels_from_annot("fsaverage", parc="aparc", verbose="ERROR")
    label_lookup = {lbl.name: lbl for lbl in labels}
    return out, label_lookup


def make_vertex_values(label_lookup, hemi, values_per_roi, default=0.0):
    """Return a vertex-length array with each ROI's value broadcast to its
    vertices on this hemisphere. Default 0.0 (uncoloured grey)."""
    n_verts = HEMI[hemi]["n_verts"]
    out = np.full(n_verts, default, dtype=np.float32)
    for roi_name, value in values_per_roi.items():
        aparc_name, roi_hemi = ROI_TO_APARC[roi_name]
        if roi_hemi != hemi:
            continue
        lbl = label_lookup.get(aparc_name)
        if lbl is None:
            continue
        out[lbl.vertices] = value
    return out


def _render_one_hemisphere(hemi, roi_values_one_class, vmax, label_lookup):
    """Render a single hemisphere from a lateral view; return RGB image."""
    h = HEMI[hemi]
    mesh = pv.PolyData(h["verts"], h["faces_pv"])
    vals = make_vertex_values(label_lookup, hemi, roi_values_one_class)
    mesh["color_idx"] = vals

    plotter = pv.Plotter(off_screen=True, window_size=(800, 700),
                         lighting="three lights")
    plotter.background_color = "white"
    plotter.add_mesh(
        mesh, scalars="color_idx",
        cmap="RdBu_r", clim=(-vmax, vmax),
        smooth_shading=True, show_scalar_bar=False,
        nan_color="#cccccc",
        ambient=0.30, diffuse=0.65, specular=0.10, specular_power=12,
    )

    # Pial surface uses RAS coords: brain spans ~ x[-75,75], y[-110,80], z[-55,80].
    # For LH lateral view: look from -X with anterior (+Y) on the right.
    # For RH lateral view: look from +X with anterior (+Y) on the left.
    dist = 400.0
    if hemi == "lh":
        plotter.camera_position = [(-dist, 0, 10), (0, 0, 10), (0, 0, 1)]
    else:
        plotter.camera_position = [( dist, 0, 10), (0, 0, 10), (0, 0, 1)]
    plotter.camera.zoom(1.45)
    img = np.array(plotter.screenshot(transparent_background=False))
    plotter.close()
    return img


def render_brain(roi_values_one_class, vmax, label_lookup):
    """Render LH lateral + RH lateral via two independent screenshots,
    then composite side by side."""
    lh_img = _render_one_hemisphere("lh", roi_values_one_class, vmax, label_lookup)
    rh_img = _render_one_hemisphere("rh", roi_values_one_class, vmax, label_lookup)
    # crop white margins for tighter composite
    def crop_white(img, thr=250):
        mask = (img[..., :3] < thr).any(axis=-1)
        if not mask.any():
            return img
        ys, xs = np.where(mask)
        return img[ys.min():ys.max()+1, xs.min():xs.max()+1]
    lh_img = crop_white(lh_img)
    rh_img = crop_white(rh_img)
    # pad to common height
    H = max(lh_img.shape[0], rh_img.shape[0])
    def pad_to(img, H):
        h = img.shape[0]
        if h == H: return img
        top = (H - h) // 2; bot = H - h - top
        return np.pad(img, ((top, bot), (0, 0), (0, 0)),
                      mode="constant", constant_values=255)
    lh_img = pad_to(lh_img, H); rh_img = pad_to(rh_img, H)
    # add 10px white gap between hemispheres
    gap = np.full((H, 18, lh_img.shape[2]), 255, dtype=np.uint8)
    composite = np.concatenate([lh_img, gap, rh_img], axis=1)
    return composite


# ---------- figure assembly ----------
def plot_dataset(name, source_data, class_labels, label_lookup):
    K, nROI = source_data.shape
    assert nROI == len(ROI_ORDER), f"source has {nROI} ROIs, expected {len(ROI_ORDER)}"

    r_vmax = float(np.percentile(np.abs(source_data), 98))

    # render one brain image per class
    print(f"  rendering {K} brain panels...")
    brain_imgs = []
    for c in range(K):
        roi_dict = dict(zip(ROI_ORDER, source_data[c]))
        img = render_brain(roi_dict, r_vmax, label_lookup)
        brain_imgs.append(img)
        print(f"    class {c} ({class_labels[c]}): rendered ({img.shape[1]}x{img.shape[0]})")

    # single-row layout always: each class gets one column. This keeps the
    # aspect ratio uniform across datasets (K=4 -> 4 cols, K=8 -> 8 cols)
    # so the combined paper figure stacks cleanly without one dataset being
    # twice as tall as another.
    nrows, ncols = 1, K
    fig_w = 1.6 * K + 0.6
    fig_h = 2.6
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(nrows, ncols + 1,
                          width_ratios=[1.0] * ncols + [0.035],
                          wspace=0.04)

    for c in range(K):
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(brain_imgs[c])
        ax.set_title(class_labels[c], fontsize=10, fontweight="semibold", pad=3)
        ax.axis("off")

    # colorbar
    cax = fig.add_subplot(gs[:, -1])
    sm = plt.cm.ScalarMappable(
        cmap=plt.cm.RdBu_r,
        norm=TwoSlopeNorm(vmin=-r_vmax, vcenter=0, vmax=r_vmax),
    )
    cbar = fig.colorbar(sm, cax=cax)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_label("z α-power\n(class − mean)", fontsize=8, labelpad=6)

    out_png = OUT / f"fig_brain3d_{name}.png"
    out_pdf = OUT / f"fig_brain3d_{name}.pdf"
    fig.savefig(out_png, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved: {out_png.name}")


# globals populated in main()
HEMI = None


def main():
    global HEMI
    print("loading fsaverage surfaces + aparc labels...")
    HEMI, label_lookup = load_hemispheres()
    print(f"  lh verts: {HEMI['lh']['n_verts']}, rh verts: {HEMI['rh']['n_verts']}")

    for name, data_dir, subs, class_labels in DATASETS:
        print(f"\n[{name}]")
        if not data_dir.exists():
            print(f"  skip: {data_dir} missing")
            continue
        source_data = grand_class_means(data_dir, subs)
        plot_dataset(name, source_data, class_labels, label_lookup)


if __name__ == "__main__":
    main()
