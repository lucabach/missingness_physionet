"""Odds shift under random removal: how far predicted log-odds of death fall (mortality).

O(run) = mean over test patients of logit(p_clean) − logit(p_removed). The lead statistic is
L = O(model) − O(reference), seeds averaged, with a paired patient bootstrap. The rule for
reading it was fixed before computing it: docs/plans/2026-12-02/11-00-CalibrateRemovalCheck/.

    python scripts/odds_shift.py --out results/rq2_redesign/odds_shift.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from missingness.paths import OUTPUT_DIR, REPO_ROOT

PAIRS = {
    "ff_all-ff_values": ("all", "values"),
    "ff_all-snap_values": ("all", "values_snapshot"),
    "addback_all-snap_values": ("all_snapshot-addback", "values_snapshot"),
}
SETTINGS = [f"random_p{p}_seed0" for p in (0.05, 0.1, 0.15)] + [
    f"random_hours_p{p}_seed0" for p in (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5)
]
EPS = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def shift(run: Path, tag: str) -> pd.DataFrame:
    """Per-patient logit(clean) − logit(removed) with the label, sorted by patient."""
    clean = pd.read_parquet(run / "predictions" / "test.parquet")
    removed = pd.read_parquet(run / "perturbed" / tag / "test.parquet")
    clean, removed = (d.sort_values("patient_id").reset_index(drop=True) for d in (clean, removed))
    assert clean["patient_id"].equals(removed["patient_id"])
    out = clean[["patient_id", "label"]].copy()
    out["d"] = logit(clean["score"].to_numpy()) - logit(removed["score"].to_numpy())
    return out


def boot(values: np.ndarray, n_boot: int, seed: int = 0) -> tuple[float, float, float]:
    """Mean of per-patient values with a percentile interval over resampled patients."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), (n_boot, len(values)))
    draws = values[idx].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(values.mean()), float(lo), float(hi)


def rows(outputs: Path, models: list[str], n_boot: int) -> list[dict]:
    out = []
    for model in models:
        for tag in SETTINGS:
            per_view = {}
            for view in {v for pair in PAIRS.values() for v in pair}:
                runs = [outputs / f"physionet2012_{model}_{view}_seed{s}" for s in range(3)]
                frames = [shift(r, tag) for r in runs]
                d = np.mean([f["d"].to_numpy() for f in frames], axis=0)
                per_view[view] = (d, frames[0]["label"].to_numpy())
            for view, (d, y) in per_view.items():
                for grp, keep in [("all", y >= 0), ("died", y == 1), ("survived", y == 0)]:
                    v, lo, hi = boot(d[keep], n_boot)
                    out.append(
                        dict(
                            model=model,
                            setting=tag,
                            stat="O",
                            what=view,
                            group=grp,
                            value=v,
                            lo=lo,
                            hi=hi,
                        )
                    )
            for name, (a, b) in PAIRS.items():
                (da, y), (db, _) = per_view[a], per_view[b]
                for grp, keep in [("all", y >= 0), ("died", y == 1), ("survived", y == 0)]:
                    v, lo, hi = boot(da[keep] - db[keep], n_boot)
                    out.append(
                        dict(
                            model=model,
                            setting=tag,
                            stat="L",
                            what=name,
                            group=grp,
                            value=v,
                            lo=lo,
                            hi=hi,
                        )
                    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outputs", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "odds_shift.csv")
    ap.add_argument("--models", nargs="+", default=["gru", "grud", "odernn"])
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    table = pd.DataFrame(rows(args.outputs, args.models, args.n_boot)).round(4)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"{len(table)} rows -> {args.out}")


if __name__ == "__main__":
    main()
