"""Build 4-class subsets of ds004196:
   social      : child(0), daughter(1), father(2), wife(3)
   numerical   : three(4), four(5), six(6), ten(7)

For each subset we keep only those trials and re-label 0..3.
"""
import json
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAIRS = [
    # (orig_data, dst_data, label_filter, label_offset, task_name, words)
    (HERE/"../data_ds004196",        HERE/"../data_ds004196_social",        [0,1,2,3], 0, "4class_social",    ["child","daughter","father","wife"]),
    (HERE/"../data_ds004196",        HERE/"../data_ds004196_numerical",     [4,5,6,7], 4, "4class_numerical", ["three","four","six","ten"]),
    (HERE/"../data_source_ds004196", HERE/"../data_source_ds004196_social", [0,1,2,3], 0, "4class_social",    ["child","daughter","father","wife"]),
    (HERE/"../data_source_ds004196", HERE/"../data_source_ds004196_numerical", [4,5,6,7], 4, "4class_numerical", ["three","four","six","ten"]),
]

for src, dst, keep, offset, task, words in PAIRS:
    src = src.resolve(); dst = dst.resolve()
    dst.mkdir(parents=True, exist_ok=True)
    for sub in ["sub-01", "sub-02", "sub-03", "sub-05"]:
        X = np.load(src / f"{sub}_inner_X.npy")
        Y = np.load(src / f"{sub}_inner_Y.npy")
        mask = np.isin(Y, keep)
        X_s = X[mask]
        Y_s = (Y[mask] - offset).astype(np.int64)
        np.save(dst / f"{sub}_inner_X.npy", X_s)
        np.save(dst / f"{sub}_inner_Y.npy", Y_s)
        meta = json.loads((src / f"{sub}_inner_meta.json").read_text())
        meta["task"] = task
        meta["classes"] = words
        meta["n_trials"] = int(X_s.shape[0])
        (dst / f"{sub}_inner_meta.json").write_text(json.dumps(meta, indent=2))
        print(f"  {sub}  {src.name}/ -> {dst.name}/  X={X_s.shape}  Y bincount={np.bincount(Y_s, minlength=4).tolist()}")
    print()
