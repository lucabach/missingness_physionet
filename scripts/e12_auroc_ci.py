"""E12 addendum: 95% paired patient interval for the AUROC change under thinning (sepsis).

    python scripts/e12_auroc_ci.py [--outputs outputs] [--n-boot 1000]

E12 reported the AUROC change as a point estimate. Same runs, rows and resamples as
`e12_metrics.py`: pre-onset hours of hospital-1 test patients, recorded against thinned (only m
and delta, thinning draws 0-2), mean of training seeds 0-2; the bootstrap resamples patients
(the same patients for every model, seed and draw). Writes
results/metrics_beyond_auroc/sepsis_auroc_changes.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from missingness.paths import OUTPUT_DIR

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e12_metrics as e12  # noqa: E402

MODELS = ("gru", "grud", "odernn", "transformer", "tcn")


def weighted_auroc(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> np.ndarray:
    """AUROC of each row of weights w (n_boot, n): Mann-Whitney with tied scores counted 1/2."""
    order = np.argsort(p, kind="stable")
    p, y, w = p[order], y[order], w[:, order]
    pos, neg = w * (y > 0), w * (y == 0)
    _, start, counts = np.unique(p, return_index=True, return_counts=True)
    neg_below = np.cumsum(neg, axis=1) - neg  # negatives strictly before in sorted order
    # within a tie group, negatives before the group plus half the group's negatives
    grp = np.repeat(np.arange(len(start)), counts)
    gneg = np.add.reduceat(neg, start, axis=1)
    first = neg_below[:, start]
    credit = first[:, grp] + 0.5 * gneg[:, grp]
    return (pos * credit).sum(axis=1) / (pos.sum(axis=1) * neg.sum(axis=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outputs", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    rows = []
    for model in MODELS:
        clean_auc, thin_auc, point_c, point_t = [], [], [], []
        for k in e12.SEEDS:
            run = args.outputs / f"physionet2019_{model}_all_seed{k}"
            clean = e12.find_pred(run, "test_hospital1", None)
            keep = e12.scored_rows(clean, "sepsis")
            pid = clean["patient_id"].to_numpy()[keep]
            ids, inv = np.unique(pid, return_inverse=True)
            w = e12.boot_weights(len(ids), args.n_boot)[:, inv]
            y = clean["label"].to_numpy()[keep]
            ones = np.ones((1, len(y)))
            clean_auc.append(weighted_auroc(y, clean["score"].to_numpy()[keep], w))
            point_c.append(weighted_auroc(y, clean["score"].to_numpy()[keep], ones)[0])
            draws, pdraws = [], []
            for d in e12.DRAWS:
                thin = e12.find_pred(run, "test_hospital1_thinned", f"thin_chpattern_seed{d}")
                draws.append(weighted_auroc(y, thin["score"].to_numpy()[keep], w))
                pdraws.append(weighted_auroc(y, thin["score"].to_numpy()[keep], ones)[0])
            thin_auc.append(np.mean(draws, axis=0))
            point_t.append(np.mean(pdraws))
        diff = np.mean(thin_auc, axis=0) - np.mean(clean_auc, axis=0)
        lo, hi = np.quantile(diff, [0.025, 0.975])
        c, t = np.mean(point_c), np.mean(point_t)
        rows.append({"model": model, "clean": c, "thinned": t, "change": t - c, "lo": lo, "hi": hi})
        print(rows[-1])
    out = e12.OUT / "sepsis_auroc_changes.csv"
    pd.DataFrame(rows).round(5).to_csv(out, index=False)
    print(out)


if __name__ == "__main__":
    main()
