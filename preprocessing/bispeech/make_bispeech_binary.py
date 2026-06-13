"""Re-label BISpeech 8-class data as binary: 0=social (child/daughter/father/wife),
1=numerical (three/four/six/ten). Sensor and source variants both produced.
"""
import json
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRCS = [
    (HERE / "../data_ds004196").resolve(),
    (HERE / "../data_source_ds004196").resolve(),
]
DSTS = [
    (HERE / "../data_ds004196_binary").resolve(),
    (HERE / "../data_source_ds004196_binary").resolve(),
]

for src, dst in zip(SRCS, DSTS):
    dst.mkdir(parents=True, exist_ok=True)
    for sub in ["sub-01", "sub-02", "sub-03", "sub-05"]:
        X = np.load(src / f"{sub}_inner_X.npy")
        Y = np.load(src / f"{sub}_inner_Y.npy")
        Y_bin = (Y >= 4).astype(np.int64)
        np.save(dst / f"{sub}_inner_X.npy", X)
        np.save(dst / f"{sub}_inner_Y.npy", Y_bin)
        meta = json.loads((src / f"{sub}_inner_meta.json").read_text())
        meta["task"] = "binary_social_vs_numerical"
        meta["classes"] = ["social", "numerical"]
        meta["original_words_social"] = ["child", "daughter", "father", "wife"]
        meta["original_words_numerical"] = ["three", "four", "six", "ten"]
        (dst / f"{sub}_inner_meta.json").write_text(json.dumps(meta, indent=2))
        print(f"  {sub}  {src.name}/ -> {dst.name}/  Y bincount={np.bincount(Y_bin).tolist()}")
    print()
