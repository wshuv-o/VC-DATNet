"""ds003626 (ToL): load Nieto's preprocessed derivatives (_eeg-epo.fif + events.dat)
into sub-XX_inner_X.npy (N, 128, T) and sub-XX_inner_Y.npy (N,).
"""
from __future__ import annotations
import os
import argparse, json
from pathlib import Path

import numpy as np
import mne


def load_one_session(deriv_dir: Path, subj: int, ses: int,
                     condition: int, tmin_s: float, tmax_s: float):
    sub = f"sub-{subj:02d}"
    f_epo = deriv_dir / sub / f"ses-{ses:02d}" / f"{sub}_ses-{ses:02d}_eeg-epo.fif"
    f_evt = deriv_dir / sub / f"ses-{ses:02d}" / f"{sub}_ses-{ses:02d}_events.dat"
    if not f_epo.exists() or not f_evt.exists():
        print(f"  ses-{ses:02d}: missing files, skipping")
        return None, None
    epochs = mne.read_epochs(f_epo, preload=False, verbose="ERROR")
    ev = np.load(f_evt, allow_pickle=True)            # (N, 4)
    n_e = len(epochs)
    n_v = len(ev)
    if n_e != n_v:
        print(f"  ses-{ses:02d}: epochs={n_e} != events={n_v}")
        n = min(n_e, n_v)
        epochs = epochs[:n]; ev = ev[:n]
    sel = np.where(ev[:, 2] == condition)[0]
    if len(sel) == 0:
        return None, None
    Y = ev[sel, 1].astype(np.int64)
    # crop + load only the selected indices, one at a time (workaround for fif preload bug)
    # crop in time-index space (avoids the preload bug)
    times = epochs.times
    i0 = int(np.searchsorted(times, tmin_s))
    i1 = int(np.searchsorted(times, tmax_s, side="right"))
    Xs = []
    for i in sel:
        x = epochs.get_data(item=[int(i)])[0, :, i0:i1].astype(np.float32)
        Xs.append(x)
    X = np.stack(Xs, axis=0)
    return X, Y


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--bids_root", default=os.environ.get("DS003626_DIR", "./data/ds003626"),
                   help="OpenNeuro ds003626 download root (must contain derivatives/)")
    p.add_argument("--out_dir", default=str((here / "../data").resolve()),
                   help="where to write sub-NN_inner_(X|Y).npy")
    p.add_argument("--subject", type=int, required=True)
    p.add_argument("--condition", type=int, default=1,
                   help="0=Pron, 1=Inner, 2=Vis")
    p.add_argument("--tmin", type=float, default=1.0,
                   help="action interval start, seconds after cue")
    p.add_argument("--tmax", type=float, default=3.5,
                   help="action interval end")
    args = p.parse_args()

    deriv = Path(args.bids_root) / "derivatives"
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    Xs, Ys = [], []
    for ses in (1, 2, 3):
        Xi, Yi = load_one_session(deriv, args.subject, ses,
                                  args.condition, args.tmin, args.tmax)
        if Xi is None: continue
        print(f"  ses-{ses:02d}: X={Xi.shape}  Y counts={np.bincount(Yi, minlength=4).tolist()}")
        Xs.append(Xi); Ys.append(Yi)
    if not Xs:
        raise SystemExit("no trials found for this condition")
    X = np.concatenate(Xs, axis=0)
    Y = np.concatenate(Ys, axis=0)
    X = (X * 1e6).astype(np.float32)                  # volts -> uV
    print(f"[final] X={X.shape}  Y dist={np.bincount(Y, minlength=4).tolist()}  "
          f"|X|.mean={np.abs(X).mean():.2f} uV  X.std={X.std():.2f}")

    cond_name = {0: "pron", 1: "inner", 2: "vis"}[args.condition]
    np.save(out / f"sub-{args.subject:02d}_{cond_name}_X.npy", X)
    np.save(out / f"sub-{args.subject:02d}_{cond_name}_Y.npy", Y)
    (out / f"sub-{args.subject:02d}_{cond_name}_meta.json").write_text(json.dumps(dict(
        subject=args.subject, condition=cond_name,
        tmin=args.tmin, tmax=args.tmax,
        n_trials=int(X.shape[0]), n_channels=int(X.shape[1]),
        n_samples=int(X.shape[2]),
    ), indent=2))
    print(f"[done] -> {out}/sub-{args.subject:02d}_{cond_name}_*.npy")


if __name__ == "__main__":
    main()
