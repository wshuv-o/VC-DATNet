"""VC-DATNet single-condition on all 10 ToL subjects, sensor + source.
Apples-to-apples with the other bench models (no multi-task pretrain).
Produces the dagger row in the manuscript Table 11.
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
from datnet import DATNet, DATNetConfig

sw.EPOCHS = 120

# Manuscript defaults
DATNET_KWARGS = dict(
    temporal_kernels=(32, 64, 96, 128),
    filters_per_branch=8,
    pool_window=64,
    pool_stride=16,
    embed_dim=32,
    num_heads=8,
    num_layers=4,
    ffn_hidden=128,
    stream_dropout=0.6,
    attn_dropout=0.5,
    ffn_dropout=0.5,
)


def make_datnet(C, T, K):
    cfg = DATNetConfig(in_channels=C, in_samples=T, num_classes=K,
                       **DATNET_KWARGS)
    return DATNet(cfg)


DATASET = ("ds003626", HERE / "../data",
                       HERE / "../data_source",
                       [f"{i:02d}" for i in range(1, 11)])


def load_xy(folder, sub):
    X = np.load(Path(folder) / f"sub-{sub}_inner_X.npy").astype(np.float32)
    Y = np.load(Path(folder) / f"sub-{sub}_inner_Y.npy").astype(np.int64)
    return X, Y


def main():
    results_dir = (HERE / "../results").resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    out_csv = results_dir / "bench_vcdatnet_tol.csv"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[bench-vc-datnet-singlecond-tol] starting on {device}, "
          f"EPOCHS={sw.EPOCHS}", flush=True)
    if device.type == "cuda":
        print(f"  device: {torch.cuda.get_device_name(0)}  "
              f"({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)",
              flush=True)
    t_start = time.time()

    ds_name, sensor_dir, source_dir, subs = DATASET
    n_total = 2 * len(subs)
    n_done = 0

    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "representation", "model", "subject",
                    "C", "T", "K", "cv_mean", "cv_std", "best_fold",
                    "fold1", "fold2", "fold3", "fold4", "fold5",
                    "wall_min"])
        f.flush()

        for rep, ddir in [("sensor", sensor_dir), ("source", source_dir)]:
            for sub in subs:
                n_done += 1
                t0 = time.time()
                try:
                    X_raw, Y = load_xy(ddir, sub)
                except FileNotFoundError:
                    print(f"[skip] {ds_name} {rep} sub-{sub}: missing data",
                          flush=True)
                    continue
                Xp = ztrial(bandpass(X_raw, 4, 40, sw.FS))
                C, T = X_raw.shape[1], X_raw.shape[2]
                K = int(Y.max()) + 1

                print(f"\n[{n_done}/{n_total}] {ds_name} {rep:6s} "
                      f"VC-DATNet-singlecond sub-{sub}  "
                      f"C={C} T={T} K={K}", flush=True)
                try:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    accs = cv(lambda: make_datnet(C, T, K), Xp, Y, device)
                    mean = float(accs.mean())
                    std = float(accs.std())
                    best = float(accs.max())
                    per = [round(float(a), 4) for a in accs]
                    wall = (time.time() - t0) / 60.0
                    print(f"   -> mean={mean*100:.2f}%  best={best*100:.2f}%  "
                          f"per-fold={[round(a*100,1) for a in accs]}  "
                          f"wall={wall:.1f}min", flush=True)
                    w.writerow([ds_name, rep, "VC-DATNet (single-cond)", sub,
                                C, T, K, round(mean, 4), round(std, 4),
                                round(best, 4), *per, round(wall, 2)])
                    f.flush()
                except Exception as e:
                    wall = (time.time() - t0) / 60.0
                    print(f"   FAILED: {e}  (wall={wall:.1f}min)", flush=True)
                    traceback.print_exc()
                    w.writerow([ds_name, rep, "VC-DATNet (single-cond)", sub,
                                C, T, K, "FAIL", "FAIL", "FAIL",
                                "", "", "", "", "", round(wall, 2)])
                    f.flush()

    elapsed = (time.time() - t_start) / 60.0
    print(f"\n[bench-vc-datnet-singlecond-tol] ALL DONE in {elapsed:.1f} min  "
          f"({elapsed/60:.2f} h)", flush=True)
    print(f"CSV: {out_csv}", flush=True)


if __name__ == "__main__":
    main()
