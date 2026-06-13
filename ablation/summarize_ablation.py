"""Summarize the CSV from train_ablation.py: per-subject means, grand means,
and dual-vs-{mean_only,var_only} deltas.

Usage:  python summarize_ablation.py results.csv
"""
from __future__ import annotations
import csv
import sys
from collections import defaultdict
from pathlib import Path


def main():
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(1)
    path = Path(sys.argv[1])
    if not path.exists():
        print(f"Not found: {path}"); sys.exit(1)

    # (dataset, rep, subject, mode) -> list of fold accuracies
    rows: dict[tuple, list[float]] = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["dataset"], r["rep"], r["subject"], r["mode"])
            rows[key].append(float(r["best_test_acc"]))

    # per-subject mean across folds
    subj_mean: dict[tuple, float] = {}
    for key, accs in rows.items():
        subj_mean[key] = sum(accs) / len(accs)

    # group: (dataset, rep, mode) -> list of subject means
    grouped: dict[tuple, list[tuple[str, float]]] = defaultdict(list)
    for (ds, rep, sub, mode), m in subj_mean.items():
        grouped[(ds, rep, mode)].append((sub, m))

    # Print per-subject + grand mean
    print(f"\n{'='*72}")
    print(f"Per-subject mean (best test acc across {len(next(iter(rows.values())))}-fold CV)")
    print(f"{'='*72}\n")
    ds_rep_modes = sorted({(ds, rep) for (ds, rep, _) in grouped.keys()})
    for ds, rep in ds_rep_modes:
        print(f"[{ds} {rep}]")
        subjects = sorted({sub for (d, r, sub, _) in subj_mean if d == ds and r == rep})
        modes = ["dual", "mean_only", "var_only"]
        header = "  " + "sub".ljust(6) + "".join(m.ljust(14) for m in modes)
        print(header)
        for sub in subjects:
            line = "  " + sub.ljust(6)
            for mode in modes:
                key = (ds, rep, sub, mode)
                if key in subj_mean:
                    line += f"{subj_mean[key]*100:6.2f}%       "
                else:
                    line += "  --          "
            print(line)

        # grand mean
        line = "  " + "MEAN".ljust(6)
        for mode in modes:
            vals = [m for s, m in grouped.get((ds, rep, mode), [])]
            if vals:
                line += f"{(sum(vals)/len(vals))*100:6.2f}%       "
            else:
                line += "  --          "
        print(line)
        print()

    # Ablation deltas (dual minus mean_only, dual minus var_only)
    print(f"{'='*72}")
    print("Ablation deltas (percentage points, dual minus ablated)")
    print(f"{'='*72}\n")
    for ds, rep in ds_rep_modes:
        dual_means = {sub: m for sub, m in grouped.get((ds, rep, "dual"), [])}
        mean_means = {sub: m for sub, m in grouped.get((ds, rep, "mean_only"), [])}
        var_means  = {sub: m for sub, m in grouped.get((ds, rep, "var_only"), [])}

        common_m = sorted(set(dual_means) & set(mean_means))
        common_v = sorted(set(dual_means) & set(var_means))

        print(f"[{ds} {rep}]")
        if common_m:
            deltas_m = [(dual_means[s] - mean_means[s]) * 100 for s in common_m]
            mean_d = sum(deltas_m) / len(deltas_m)
            n_pos = sum(1 for d in deltas_m if d > 0)
            print(f"  dual - mean_only:  mean delta = {mean_d:+.2f} pp over {len(common_m)} subj"
                  f"  ({n_pos}/{len(common_m)} dual wins)")
        if common_v:
            deltas_v = [(dual_means[s] - var_means[s]) * 100 for s in common_v]
            mean_d = sum(deltas_v) / len(deltas_v)
            n_pos = sum(1 for d in deltas_v if d > 0)
            print(f"  dual - var_only:   mean delta = {mean_d:+.2f} pp over {len(common_v)} subj"
                  f"  ({n_pos}/{len(common_v)} dual wins)")
        print()


if __name__ == "__main__":
    main()
