"""CTNet, MSVTNet, EEGNeX, CBraMod across the 3 datasets, sensor + source.
Models imported from braindecode. CBraMod crops T to a multiple of its
patch_size=200 (see CBRAMOD_T below); other models use the full T.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import sys, csv, time, traceback
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as sw
from common import bandpass, ztrial, cv
from braindecode.models import CTNet, MSVTNet, EEGNeX, CBraMod

sw.EPOCHS = 120

# CBraMod requires n_times divisible by patch_size=200 — choose per-dataset T
# (the largest multiple-of-200 that fits the recording window).
CBRAMOD_T = {
    "ds003626": 600,   # crop from 641
    "ds004196": 600,   # crop from 769
    "ds006033": 400,   # crop from 487
}


def make_ctnet(C, T, K):
    return CTNet(n_chans=C, n_outputs=K, n_times=T)


def make_msvt(C, T, K):
    return MSVTNet(n_chans=C, n_outputs=K, n_times=T)


def make_eegnex(C, T, K):
    return EEGNeX(n_chans=C, n_outputs=K, n_times=T)


def make_cbramod(C, T, K):
    return CBraMod(n_chans=C, n_outputs=K, n_times=T, sfreq=256)


MODELS = {
    "CTNet":    (make_ctnet,    False),
    "MSVTNet":  (make_msvt,     False),
    "EEGNeX":   (make_eegnex,   False),
    "CBraMod":  (make_cbramod,  True),   # True == crop T to CBRAMOD_T[ds]
}

DATASETS = [
    ("ds003626", HERE / "../data",
                 HERE / "../data_source",
                 [f"{i:02d}" for i in range(1, 11)]),
    ("ds004196", HERE / "../data_ds004196",
                 HERE / "../data_source_ds004196",
                 ["01", "02", "03", "05"]),
    ("ds006033", HERE / "../data_ds006033",
                 HERE / "../data_source_ds006033",
                 ["01", "02", "03"]),
]


def load_xy(folder, sub):
    X = np.load(Path(folder) / f"sub-{sub}_inner_X.npy").astype(np.float32)
    Y = np.load(Path(folder) / f"sub-{sub}_inner_Y.npy").astype(np.int64)
    return X, Y


def main():
    results_dir = (HERE / "../results").resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    out_csv = results_dir / "bench_ctnet_msvtnet_eegnex.csv"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[bench-recent-2024] starting on {device}, EPOCHS={sw.EPOCHS}",
          flush=True)
    if device.type == "cuda":
        print(f"  device: {torch.cuda.get_device_name(0)}  "
              f"({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)",
              flush=True)
    t_start = time.time()

    n_total = sum(len(subs) for _, _, _, subs in DATASETS) * 2 * len(MODELS)
    n_done = 0

    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "representation", "model", "subject",
                    "C", "T", "K", "cv_mean", "cv_std", "best_fold",
                    "fold1", "fold2", "fold3", "fold4", "fold5",
                    "wall_min"])
        f.flush()

        for ds_name, sensor_dir, source_dir, subs in DATASETS:
            for rep, ddir in [("sensor", sensor_dir), ("source", source_dir)]:
                for sub in subs:
                    try:
                        X_raw, Y = load_xy(ddir, sub)
                    except FileNotFoundError:
                        print(f"[skip] {ds_name} {rep} sub-{sub}: missing data",
                              flush=True)
                        continue
                    # standard preprocessing
                    Xp_full = ztrial(bandpass(X_raw, 4, 40, sw.FS))
                    C, T_full = X_raw.shape[1], X_raw.shape[2]
                    K = int(Y.max()) + 1

                    for model_name, (factory, needs_crop) in MODELS.items():
                        # CBraMod needs T cropped to a multiple of patch_size
                        if needs_crop:
                            T_use = CBRAMOD_T[ds_name]
                            Xp = Xp_full[..., :T_use].copy()
                            T = T_use
                        else:
                            Xp = Xp_full
                            T = T_full

                        n_done += 1
                        t0 = time.time()
                        print(f"\n[{n_done}/{n_total}] {ds_name} {rep:6s} "
                              f"{model_name:10s} sub-{sub}  "
                              f"C={C} T={T} K={K}", flush=True)
                        try:
                            if device.type == "cuda":
                                torch.cuda.empty_cache()
                            accs = cv(lambda: factory(C, T, K), Xp, Y, device)
                            mean = float(accs.mean())
                            std = float(accs.std())
                            best = float(accs.max())
                            per = [round(float(a), 4) for a in accs]
                            wall = (time.time() - t0) / 60.0
                            print(f"   -> mean={mean*100:.2f}%  best={best*100:.2f}%  "
                                  f"per-fold={[round(a*100,1) for a in accs]}  "
                                  f"wall={wall:.1f}min", flush=True)
                            w.writerow([ds_name, rep, model_name, sub,
                                        C, T, K, round(mean, 4), round(std, 4),
                                        round(best, 4), *per, round(wall, 2)])
                            f.flush()
                        except Exception as e:
                            wall = (time.time() - t0) / 60.0
                            print(f"   FAILED: {e}  (wall={wall:.1f}min)",
                                  flush=True)
                            traceback.print_exc()
                            w.writerow([ds_name, rep, model_name, sub,
                                        C, T, K, "FAIL", "FAIL", "FAIL",
                                        "", "", "", "", "", round(wall, 2)])
                            f.flush()

    elapsed = (time.time() - t_start) / 60.0
    print(f"\n[bench-recent-2024] ALL DONE in {elapsed:.1f} minutes  "
          f"({elapsed/60:.2f} h)", flush=True)
    print(f"CSV: {out_csv}", flush=True)


if __name__ == "__main__":
    main()
