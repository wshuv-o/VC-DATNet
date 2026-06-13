"""ds003626 (ToL) source localization: sLORETA inverse on fsaverage template,
restrict to 20 Desikan-Killiany language-network ROIs.
Output: (B, n_rois, T) tensor per subject.
"""
from __future__ import annotations
import os
import argparse, json
from pathlib import Path

# MNE data dir respects MNE_DATA env var; fsaverage will be downloaded there.

import numpy as np
import mne
from mne.minimum_norm import make_inverse_operator, apply_inverse_epochs


import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from language_rois import LANGUAGE_ROIS


def setup_fsaverage():
    """Get fsaverage subjects_dir, downloading via MNE's defaults if needed."""
    fs_dir = Path(mne.datasets.fetch_fsaverage(verbose=True))
    return str(fs_dir.parent), "fsaverage"


def build_forward_solution(epochs, subjects_dir, subject="fsaverage"):
    """Build the forward solution (lead-field matrix) once."""
    src_file = Path(subjects_dir) / subject / "bem" / f"{subject}-ico-5-src.fif"
    bem_file = Path(subjects_dir) / subject / "bem" / f"{subject}-5120-5120-5120-bem-sol.fif"
    trans = "fsaverage"
    print(f"[fwd] computing forward solution (this may take 1-2 min) ...")
    fwd = mne.make_forward_solution(
        epochs.info, trans=trans, src=str(src_file), bem=str(bem_file),
        eeg=True, meg=False, n_jobs=1, verbose="ERROR",
    )
    return fwd


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--bids_root", default=os.environ.get("DS003626_DIR", "./data/ds003626"))
    p.add_argument("--out_dir", default=str((here / "../data_source").resolve()))
    p.add_argument("--subject", type=int, required=True)
    p.add_argument("--condition", type=int, default=1, help="0=Pron, 1=Inner, 2=Vis")
    p.add_argument("--tmin", type=float, default=1.0)
    p.add_argument("--tmax", type=float, default=3.5)
    p.add_argument("--method", default="sLORETA", choices=["sLORETA", "dSPM", "MNE"])
    p.add_argument("--snr", type=float, default=3.0,
                   help="signal-to-noise ratio for inverse (default 3.0)")
    args = p.parse_args()

    cond_name = {0: "pron", 1: "inner", 2: "vis"}[args.condition]
    deriv = Path(args.bids_root) / "derivatives"
    sub = f"sub-{args.subject:02d}"
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    print(f"[setup] fsaverage ...")
    subjects_dir, fs_subject = setup_fsaverage()

    # ---- collect epochs across all 3 sessions ----
    print(f"[load] {sub} sessions ...")
    epochs_list, ev_list = [], []
    for ses in (1, 2, 3):
        f_epo = deriv / sub / f"ses-{ses:02d}" / f"{sub}_ses-{ses:02d}_eeg-epo.fif"
        f_evt = deriv / sub / f"ses-{ses:02d}" / f"{sub}_ses-{ses:02d}_events.dat"
        if not (f_epo.exists() and f_evt.exists()):
            continue
        ep = mne.read_epochs(f_epo, preload=False, verbose="ERROR")
        ev = np.load(f_evt, allow_pickle=True)
        sel = np.where(ev[:, 2] == args.condition)[0]
        if len(sel) == 0: continue
        Y = ev[sel, 1].astype(np.int64)
        # crop to action window and load only selected epochs
        times = ep.times
        i0 = int(np.searchsorted(times, args.tmin))
        i1 = int(np.searchsorted(times, args.tmax, side="right"))
        Xs = []
        for i in sel:
            x = ep.get_data(item=[int(i)])[0, :, i0:i1].astype(np.float32)
            Xs.append(x)
        # Make a fresh Epochs object for source localization (need full info)
        X_ses = np.stack(Xs, axis=0)
        epochs_list.append(X_ses)
        ev_list.append(Y)
        info_ref = ep.info if not epochs_list[:-1] else info_ref
        print(f"  ses-{ses:02d}: {X_ses.shape}  classes={np.bincount(Y).tolist()}")

    if not epochs_list:
        raise SystemExit("no epochs found")
    X_sensor = np.concatenate(epochs_list, axis=0)
    Y = np.concatenate(ev_list, axis=0)
    print(f"[load] total: X={X_sensor.shape}  Y={np.bincount(Y).tolist()}")

    # ---- build proper Epochs object with biosemi128 montage ----
    print(f"[setup] biosemi128 montage ...")
    ch_names = [f"{letter}{i}" for letter in "ABCD" for i in range(1, 33)]
    info = mne.create_info(ch_names, sfreq=ep.info["sfreq"], ch_types="eeg", verbose="ERROR")
    montage = mne.channels.make_standard_montage("biosemi128")
    info.set_montage(montage, verbose="ERROR")

    # Build Epochs object directly from numpy arrays
    n_trials = X_sensor.shape[0]
    events = np.column_stack([
        np.arange(n_trials) * (X_sensor.shape[2] + 100),  # fake sample positions
        np.zeros(n_trials, dtype=int),
        Y.astype(int) + 1,
    ])
    epochs = mne.EpochsArray(
        X_sensor, info, events=events, event_id={f"cls{c}": c+1 for c in np.unique(Y)},
        tmin=args.tmin, verbose="ERROR",
    )
    epochs.set_eeg_reference("average", projection=True, verbose="ERROR")

    # ---- compute forward model (lead-field) ----
    fwd = build_forward_solution(epochs, subjects_dir, fs_subject)

    # ---- noise covariance from epoch baseline (rough; better: use real baseline epochs) ----
    print(f"[noise_cov] computing from epoch data ...")
    # use first 0.5s of each trial as "noise" (pre-action interval; we cropped to 1.0-3.5s so
    # this is the beginning of the inner-speech action - not ideal but workable)
    # better: use ad_hoc covariance, which is identity-scaled
    noise_cov = mne.make_ad_hoc_cov(epochs.info, verbose="ERROR")

    # ---- build inverse operator ----
    print(f"[inv_op] building inverse operator ...")
    inv_op = make_inverse_operator(epochs.info, fwd, noise_cov, loose=0.2, depth=0.8, verbose="ERROR")

    # ---- apply inverse + extract ROI time courses ----
    print(f"[inv] applying {args.method} inverse + ROI extraction ...")
    lambda2 = 1.0 / args.snr ** 2
    labels = []
    valid_rois = []
    for roi in LANGUAGE_ROIS:
        try:
            label = mne.read_labels_from_annot(
                fs_subject, parc="aparc", regexp=f"^{roi}$",
                subjects_dir=subjects_dir, verbose="ERROR",
            )
            if label:
                labels.append(label[0]); valid_rois.append(roi)
        except Exception as e:
            print(f"  skip {roi}: {e}")
    print(f"  {len(valid_rois)} ROIs: {valid_rois}")

    src = inv_op["src"]
    # apply inverse as a GENERATOR to stream one source estimate at a time
    # then immediately extract ROI time courses to save memory
    stc_gen = apply_inverse_epochs(
        epochs, inv_op, lambda2=lambda2, method=args.method,
        verbose="ERROR", return_generator=True,
    )
    print(f"[label_tc] streaming inverse + extracting ROI time courses ...")
    n_trials = len(epochs)
    n_rois = len(labels)
    X_src = None
    for i, stc in enumerate(stc_gen):
        tcs = mne.extract_label_time_course(
            stc, labels, src, mode="mean", verbose="ERROR"
        )
        if X_src is None:
            X_src = np.zeros((n_trials, n_rois, tcs.shape[1]), dtype=np.float32)
        X_src[i] = tcs.astype(np.float32)
        # free the per-epoch source estimate immediately
        del stc, tcs
        if (i + 1) % 25 == 0:
            print(f"    {i+1}/{n_trials}")

    print(f"[final] X_src={X_src.shape}  Y={np.bincount(Y).tolist()}  "
          f"|X|.mean={np.abs(X_src).mean():.4f}")

    np.save(out / f"sub-{args.subject:02d}_{cond_name}_X.npy", X_src)
    np.save(out / f"sub-{args.subject:02d}_{cond_name}_Y.npy", Y)
    (out / f"sub-{args.subject:02d}_{cond_name}_meta.json").write_text(json.dumps({
        "subject": args.subject, "condition": cond_name,
        "method": args.method, "snr": args.snr,
        "rois": valid_rois,
        "tmin": args.tmin, "tmax": args.tmax,
        "n_trials": int(X_src.shape[0]),
        "n_rois": int(X_src.shape[1]),
        "n_samples": int(X_src.shape[2]),
    }, indent=2))
    print(f"[done] -> {out}/sub-{args.subject:02d}_{cond_name}_*.npy")


if __name__ == "__main__":
    main()
