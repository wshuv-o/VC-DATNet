"""ds006033 (SyncSpeech) source localization (BrainCap MR 10-20 montage):
sLORETA on fsaverage -> 20 Desikan-Killiany language-network ROIs.
Channel names read from the .vhdr (ECG dropped) to match the preprocessed array.
"""
from __future__ import annotations
import os
import argparse, json, sys
from pathlib import Path

import numpy as np
import mne
from mne.minimum_norm import make_inverse_operator, apply_inverse_epochs

# MNE data dir respects MNE_DATA env var; fsaverage will be downloaded there.

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from language_rois import LANGUAGE_ROIS


def setup_fsaverage():
    fs_dir = Path(mne.datasets.fetch_fsaverage(verbose="ERROR"))
    return str(fs_dir.parent), "fsaverage"


def get_eeg_ch_names(bids_root: Path, subject: str):
    """Read EEG channel names from the .vhdr in recording order, ECG dropped.

    Matches prep_ds006033_eeg.py: it loads via read_raw_brainvision then
    drop_channels(['ECG']), which preserves original order minus ECG.
    """
    vhdr = (bids_root / subject / "ses-02" / "eeg"
            / f"{subject}_ses-02_task-innerspeech_eeg.vhdr")
    raw = mne.io.read_raw_brainvision(str(vhdr), preload=False, verbose="ERROR")
    drop = [c for c in raw.ch_names if c.upper() in ("ECG", "EKG")]
    raw.drop_channels(drop)
    return list(raw.ch_names)


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--proc_dir", default=str((here / "../data_ds006033").resolve()))
    p.add_argument("--out_dir", default=str((here / "../data_source_ds006033").resolve()))
    p.add_argument("--bids_root", default=os.environ.get("DS006033_DIR", "./data/ds006033"))
    p.add_argument("--subject", type=int, required=True)
    p.add_argument("--fs", type=float, default=256.0)
    p.add_argument("--method", default="sLORETA", choices=["sLORETA", "dSPM", "MNE"])
    p.add_argument("--snr", type=float, default=3.0)
    args = p.parse_args()

    proc = Path(args.proc_dir); out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    sub = f"sub-{args.subject:02d}"

    X = np.load(proc / f"{sub}_inner_X.npy").astype(np.float32)  # (N, 63, T) uV
    Y = np.load(proc / f"{sub}_inner_Y.npy")
    print(f"[load] {sub}: X={X.shape}  Y bincount={np.bincount(Y, minlength=8).tolist()}")

    print(f"[setup] fsaverage ...")
    subjects_dir, fs_subject = setup_fsaverage()

    # Channel names in recording order (ECG dropped) -> standard_1020 positions
    ch_names = get_eeg_ch_names(Path(args.bids_root), sub)
    assert len(ch_names) == X.shape[1], (
        f"channel mismatch: vhdr has {len(ch_names)}, X has {X.shape[1]}")
    print(f"  {len(ch_names)} EEG channels: first 5 = {ch_names[:5]}")

    montage = mne.channels.make_standard_montage("standard_1020")
    info = mne.create_info(ch_names, sfreq=args.fs, ch_types="eeg", verbose="ERROR")
    info.set_montage(montage, on_missing="warn", verbose="ERROR")

    # Convert input data from uV back to V for MNE source localization
    X_volts = (X * 1e-6).astype(np.float64)

    n_trials = X_volts.shape[0]
    events = np.column_stack([
        np.arange(n_trials) * (X_volts.shape[2] + 100),
        np.zeros(n_trials, dtype=int),
        Y.astype(int) + 1,
    ])
    epochs = mne.EpochsArray(
        X_volts, info, events=events, event_id={f"cls{c}": c+1 for c in np.unique(Y)},
        tmin=0.0, verbose="ERROR",
    )
    epochs.set_eeg_reference("average", projection=True, verbose="ERROR")

    src_file = Path(subjects_dir) / fs_subject / "bem" / f"{fs_subject}-ico-5-src.fif"
    bem_file = Path(subjects_dir) / fs_subject / "bem" / f"{fs_subject}-5120-5120-5120-bem-sol.fif"
    print(f"[fwd] computing forward solution ...")
    fwd = mne.make_forward_solution(
        epochs.info, trans="fsaverage", src=str(src_file), bem=str(bem_file),
        eeg=True, meg=False, n_jobs=1, verbose="ERROR",
    )
    noise_cov = mne.make_ad_hoc_cov(epochs.info, verbose="ERROR")
    inv_op = make_inverse_operator(epochs.info, fwd, noise_cov,
                                   loose=0.2, depth=0.8, verbose="ERROR")

    lambda2 = 1.0 / args.snr ** 2
    labels, valid_rois = [], []
    for roi in LANGUAGE_ROIS:
        try:
            lbl = mne.read_labels_from_annot(
                fs_subject, parc="aparc", regexp=f"^{roi}$",
                subjects_dir=subjects_dir, verbose="ERROR",
            )
            if lbl: labels.append(lbl[0]); valid_rois.append(roi)
        except Exception:
            pass
    print(f"[label] {len(valid_rois)} ROIs valid")

    src = inv_op["src"]
    stc_gen = apply_inverse_epochs(
        epochs, inv_op, lambda2=lambda2, method=args.method,
        verbose="ERROR", return_generator=True,
    )
    print(f"[inv] streaming inverse + ROI extraction ...")
    X_src = None
    for i, stc in enumerate(stc_gen):
        tcs = mne.extract_label_time_course(
            stc, labels, src, mode="mean", verbose="ERROR")
        if X_src is None:
            X_src = np.zeros((n_trials, len(labels), tcs.shape[1]), dtype=np.float32)
        X_src[i] = tcs.astype(np.float32)
        del stc, tcs
        if (i + 1) % 50 == 0: print(f"    {i+1}/{n_trials}")

    print(f"[final] X_src={X_src.shape}  Y bincount={np.bincount(Y, minlength=8).tolist()}  "
          f"|X|.mean={np.abs(X_src).mean():.4f}")
    np.save(out / f"{sub}_inner_X.npy", X_src)
    np.save(out / f"{sub}_inner_Y.npy", Y)
    (out / f"{sub}_inner_meta.json").write_text(json.dumps({
        "subject": args.subject, "dataset": "ds006033",
        "method": args.method, "snr": args.snr,
        "rois": valid_rois, "n_rois": int(X_src.shape[1]),
        "n_trials": int(X_src.shape[0]), "n_samples": int(X_src.shape[2]),
    }, indent=2))
    print(f"[done] -> {out}/{sub}_inner_*.npy")


if __name__ == "__main__":
    main()
