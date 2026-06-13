"""ShallowConvNet, DeepConvNet, EEG-TCNet across the 3 datasets, sensor + source.
Models imported from braindecode (ShallowFBCSPNet, Deep4Net, EEGTCNet).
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
from braindecode.models import ShallowFBCSPNet, Deep4Net, EEGTCNet

sw.EPOCHS = 120


def make_shallow(C, T, K):
    return ShallowFBCSPNet(n_chans=C, n_outputs=K, n_times=T)


def make_deep(C, T, K):
    return Deep4Net(n_chans=C, n_outputs=K, n_times=T)


def make_tcnet(C, T, K):
    return EEGTCNet(n_chans=C, n_outputs=K, n_times=T)


MODELS = {
    "ShallowConvNet": make_shallow,    # braindecode.ShallowFBCSPNet
    "DeepConvNet":    make_deep,       # braindecode.Deep4Net
    "EEG-TCNet":      make_tcnet,      # braindecode.EEGTCNet
}

# (dataset_name, sensor_dir, source_dir, subjects)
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
    out_csv = results_dir / "bench_shallow_deep_tcnet.csv"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[bench-three-extra] starting on {device}, EPOCHS={sw.EPOCHS}",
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
                    Xp = ztrial(bandpass(X_raw, 4, 40, sw.FS))
                    C, T = X_raw.shape[1], X_raw.shape[2]
                    K = int(Y.max()) + 1

                    for model_name, factory in MODELS.items():
                        n_done += 1
                        t0 = time.time()
                        print(f"\n[{n_done}/{n_total}] {ds_name} {rep:6s} "
                              f"{model_name:14s} sub-{sub}  "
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
    print(f"\n[bench-three-extra] ALL DONE in {elapsed:.1f} minutes  "
          f"({elapsed/60:.2f} h)", flush=True)
    print(f"CSV: {out_csv}", flush=True)


if __name__ == "__main__":
    main()
