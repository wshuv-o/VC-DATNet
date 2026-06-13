"""ds004196 (BISpeech) sensor preprocessing: bandpass 4-40 Hz, notch 50 Hz,
common-average reference, resample to 256 Hz, epoch [0.5, 3.5 s] -> (X, Y) .npy.
"""
from __future__ import annotations
import os
import argparse, json
from pathlib import Path

import numpy as np
import mne
import pandas as pd

WORDS = ["child", "daughter", "father", "wife", "three", "four", "six", "ten"]
WORD2ID = {w: i for i, w in enumerate(WORDS)}


def find_eeg(bids_root: Path, subject: str):
    """Return (.bdf path, events.tsv path) for subject's ses-EEG."""
    base = bids_root / subject / "ses-EEG" / "eeg"
    bdf = next(base.glob(f"{subject}_ses-EEG_task-inner_eeg.bdf"))
    ev  = next(base.glob(f"{subject}_ses-EEG_task-inner_events.tsv"))
    return bdf, ev


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--bids_root", default=os.environ.get("DS004196_DIR", "./data/ds004196"))
    p.add_argument("--out_dir", default=str((here / "../data_ds004196").resolve()))
    p.add_argument("--subject", required=True, help="sub-01 sub-02 sub-03 sub-05")
    p.add_argument("--fs_target", type=float, default=256.0)
    p.add_argument("--bp_lo", type=float, default=4.0)
    p.add_argument("--bp_hi", type=float, default=40.0)
    p.add_argument("--notch", type=float, default=50.0)
    p.add_argument("--tmin", type=float, default=0.5,
                   help="seconds after word-onset to start action window")
    p.add_argument("--tmax", type=float, default=3.5,
                   help="seconds after word-onset to end action window")
    args = p.parse_args()

    bids = Path(args.bids_root)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    bdf_path, ev_path = find_eeg(bids, args.subject)
    print(f"[load] {bdf_path.name}")
    raw = mne.io.read_raw_bdf(str(bdf_path), preload=True, verbose="ERROR")
    print(f"  raw: {len(raw.ch_names)} ch, {raw.info['sfreq']} Hz, "
          f"{raw.n_times / raw.info['sfreq']:.1f} s")

    # Keep only EEG channels (BioSemi BDF has EOG/Status appended)
    eeg_chs = [c for c in raw.ch_names
               if not c.startswith("EXG") and not c.lower().startswith("eog")
               and c.lower() != "status"]
    raw.pick_channels(eeg_chs)
    print(f"  -> {len(raw.ch_names)} EEG channels kept")

    # Filter chain
    raw.notch_filter(args.notch, verbose="ERROR")
    raw.filter(args.bp_lo, args.bp_hi, fir_design="firwin", verbose="ERROR")
    # CAR (replace Cz reference)
    raw.set_eeg_reference("average", projection=False, verbose="ERROR")
    # Resample
    raw.resample(args.fs_target, verbose="ERROR")
    fs = raw.info["sfreq"]
    print(f"  -> resampled to {fs} Hz, {raw.n_times} samples")

    # Read events.tsv
    ev_df = pd.read_csv(ev_path, sep="\t")
    print(f"  events: {len(ev_df)} rows  columns={list(ev_df.columns)}")

    # Detect onset units. BIDS standard is seconds but ds004196 appears to use
    # samples or milliseconds. Heuristic: if max onset > recording duration in
    # seconds, must be ms or samples.
    rec_dur_s = raw.n_times / fs
    max_onset = float(ev_df["onset"].max())
    if max_onset > rec_dur_s * 2:
        # Either ms or samples. Compare to recording length in those units.
        if max_onset < rec_dur_s * 1000 * 2:
            unit = "ms"; onset_sec = ev_df["onset"].to_numpy() / 1000.0
        else:
            unit = "samples"; onset_sec = ev_df["onset"].to_numpy() / 512.0
    else:
        unit = "seconds"; onset_sec = ev_df["onset"].to_numpy()
    print(f"  events onset unit detected: {unit}  (max={max_onset:.0f} -> {onset_sec.max():.1f}s)")

    # Filter to valid 8 words + map to integer labels
    mask = ev_df["trial_type"].isin(WORDS)
    if not mask.all():
        bad = ev_df.loc[~mask, "trial_type"].unique().tolist()
        print(f"  warning: skipping non-word trial_types: {bad}")
    ev_df = ev_df.loc[mask].reset_index(drop=True)
    onset_sec = onset_sec[mask.to_numpy()]
    labels = ev_df["trial_type"].map(WORD2ID).to_numpy(dtype=np.int64)

    print(f"  trials per class:")
    for w, i in WORD2ID.items():
        n = int((labels == i).sum())
        print(f"    {i} {w:10s}: {n}")

    # Build MNE events array (sample, prev, code)
    sample_ix = (onset_sec * fs).astype(np.int64)
    mne_events = np.stack([sample_ix, np.zeros_like(sample_ix), labels + 1], axis=1)

    event_id = {w: i + 1 for w, i in WORD2ID.items()}
    epochs = mne.Epochs(raw, mne_events, event_id=event_id,
                        tmin=args.tmin, tmax=args.tmax,
                        baseline=None, preload=True,
                        reject=None, verbose="ERROR")

    X = epochs.get_data().astype(np.float32) * 1e6   # volts -> uV
    Y = (epochs.events[:, 2] - 1).astype(np.int64)
    print(f"[final] X={X.shape}  Y bincount={np.bincount(Y, minlength=8).tolist()}  "
          f"|X|.mean={np.abs(X).mean():.2f} uV")

    sub = args.subject  # e.g. "sub-01"
    np.save(out / f"{sub}_inner_X.npy", X)
    np.save(out / f"{sub}_inner_Y.npy", Y)
    (out / f"{sub}_inner_meta.json").write_text(json.dumps({
        "subject": sub, "dataset": "ds004196",
        "fs": fs, "tmin": args.tmin, "tmax": args.tmax,
        "bp_lo": args.bp_lo, "bp_hi": args.bp_hi, "notch": args.notch,
        "words": WORDS,
        "n_trials": int(X.shape[0]),
        "n_channels": int(X.shape[1]),
        "n_samples": int(X.shape[2]),
    }, indent=2))
    print(f"[done] -> {out}/{sub}_inner_(X|Y|meta).npy")


if __name__ == "__main__":
    main()
