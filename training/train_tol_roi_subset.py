"""Subset ToL to language-network channels and rerun VC-DATNet single-condition.
Produces the channel-subset row (block b) of the ToL per-subject table.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "preprocessing" / "tol"))
from biosemi128_rois import biosemi128_channel_names, make_roi_index_map, LANGUAGE_GROUPS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--proc_dir", default=str((HERE / "../data").resolve()))
    p.add_argument("--subject", type=int, default=1)
    p.add_argument("--condition", default="inner")
    p.add_argument("--rois", nargs="+", default=None,
                   help="ROI names to keep, e.g. BROCA_L WERNICKE_L PREMOTOR_BIL. "
                        "If omitted, keep all LANGUAGE_GROUPS (~38 channels).")
    p.add_argument("--out_dir", default=str((HERE / "../data_roi").resolve()))
    args = p.parse_args()

    chs = biosemi128_channel_names()
    if args.rois:
        groups = {r: LANGUAGE_GROUPS[r] for r in args.rois if r in LANGUAGE_GROUPS}
    else:
        groups = LANGUAGE_GROUPS
    roi_map = make_roi_index_map(chs, groups)

    keep_ix = sorted(set(ix for ixs in roi_map.values() for ix in ixs if "OTHER" not in roi_map or ixs is not roi_map.get("OTHER")))
    # remove OTHER explicitly
    keep_ix = sorted({ix for r, ixs in roi_map.items() if r != "OTHER" for ix in ixs})
    print(f"[roi] keeping {len(keep_ix)} of 128 channels from ROIs: {list(groups.keys())}")
    print(f"[roi] channels: {[chs[i] for i in keep_ix]}")

    src = Path(args.proc_dir)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    X = np.load(src / f"sub-{args.subject:02d}_{args.condition}_X.npy")
    Y = np.load(src / f"sub-{args.subject:02d}_{args.condition}_Y.npy")
    X_sub = X[:, keep_ix, :].astype(np.float32)
    print(f"[data] X: {X.shape} -> {X_sub.shape}")

    np.save(out / f"sub-{args.subject:02d}_{args.condition}_X.npy", X_sub)
    np.save(out / f"sub-{args.subject:02d}_{args.condition}_Y.npy", Y)
    import json
    (out / f"sub-{args.subject:02d}_{args.condition}_meta.json").write_text(json.dumps({
        "subject": args.subject, "condition": args.condition,
        "rois": list(groups.keys()),
        "kept_channels": [chs[i] for i in keep_ix],
        "n_trials": int(X_sub.shape[0]),
        "n_channels": int(X_sub.shape[1]),
        "n_samples": int(X_sub.shape[2]),
    }, indent=2))
    print(f"[done] -> {out}/sub-{args.subject:02d}_{args.condition}_X.npy")


if __name__ == "__main__":
    main()
