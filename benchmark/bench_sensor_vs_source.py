"""EEGNet, EEG-Conformer, Ma TransNet on BISpeech + SyncSpeech, sensor + source.
Produces the sensor-vs-source comparison block of the manuscript.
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
from baselines import EEGNet, EEGConformer
from bench_transnet import TransNet

sw.EPOCHS = 120


def make_transnet(C, T, K):
    return TransNet(num_classes=K, num_samples=T, num_channels=C, embed_dim=32,
                    pool_size=50, pool_stride=15, num_heads=8, fc_ratio=4,
                    depth=4, attn_drop=0.5, fc_drop=0.5)


MODELS = {
    "EEGNet":        lambda C, T, K: EEGNet(C, T, K),
    "EEG-Conformer": lambda C, T, K: EEGConformer(C, T, K),
    "TransNet (Ma)": make_transnet,
}

DATASETS = [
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
    logs_dir = (HERE / "../logs").resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    out_csv = results_dir / "bench_sensor_vs_source.csv"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[bench-two-regime] starting on {device}, EPOCHS={sw.EPOCHS}", flush=True)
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
                            torch.cuda.empty_cache() if device.type == "cuda" else None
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
    print(f"\n[bench-two-regime] ALL DONE in {elapsed:.1f} minutes  "
          f"({elapsed/60:.2f} h)", flush=True)
    print(f"CSV: {out_csv}", flush=True)

    # ------ summary print ------
    print("\n" + "=" * 78)
    print(" SUMMARY  |  3 baselines x (ds004196 8-class + ds006033 8-class) "
          "x sensor + source")
    print("-" * 78)
    rows = []
    with out_csv.open("r") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    for ds in ("ds004196", "ds006033"):
        for model in MODELS:
            sens = [float(r["cv_mean"]) for r in rows
                    if r["dataset"] == ds and r["representation"] == "sensor"
                    and r["model"] == model and r["cv_mean"] != "FAIL"]
            src = [float(r["cv_mean"]) for r in rows
                   if r["dataset"] == ds and r["representation"] == "source"
                   and r["model"] == model and r["cv_mean"] != "FAIL"]
            hyb = []
            for r_sen in [r for r in rows if r["dataset"] == ds and
                          r["representation"] == "sensor" and r["model"] == model
                          and r["cv_mean"] != "FAIL"]:
                sub = r_sen["subject"]
                r_src = [r for r in rows if r["dataset"] == ds and
                         r["representation"] == "source" and r["model"] == model
                         and r["subject"] == sub and r["cv_mean"] != "FAIL"]
                if r_src:
                    hyb.append(max(float(r_sen["cv_mean"]),
                                   float(r_src[0]["cv_mean"])))
                else:
                    hyb.append(float(r_sen["cv_mean"]))
            sens_m = np.mean(sens) * 100 if sens else float("nan")
            src_m = np.mean(src) * 100 if src else float("nan")
            hyb_m = np.mean(hyb) * 100 if hyb else float("nan")
            print(f"  {ds:9s}  {model:14s}  "
                  f"sensor {sens_m:5.2f}%  source {src_m:5.2f}%  "
                  f"hybrid {hyb_m:5.2f}%")
    print("=" * 78)


if __name__ == "__main__":
    main()
