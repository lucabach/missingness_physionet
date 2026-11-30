"""Two checks of the removal calibration (L3) that need no trained model. Mortality only.

    python scripts/planted_trace.py      # -> results/removal_calibration/

1. ``planted_trace.csv``: does a planted rule leave a deletion trace? A logistic regression sees
   either the trace (panels broken up, empty hours) or the habit (busy-hour counts) of the planted
   records; a rule is usable if only the habit tells the outcome. Fitted on train, scored on test.
2. ``arm_overlap.csv``: what share of the values that each arm of the removal check removes lies
   in busy hours. The closer the random arm is to 1, the less the two arms differ.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from missingness.config import load_config
from missingness.experiment import load_data
from missingness.paths import CONFIG_DIR, REPO_ROOT
from missingness.perturb import paired_removal, planted_busy_removal
from missingness.perturb.planted import BUSY_UNITS

STRENGTHS = (1.0, 1.1, 1.25, 1.5, 2.0)
OUT = REPO_ROOT / "results" / "removal_calibration"


def mask(r) -> np.ndarray:
    return ~np.isnan(r.values)


def busy(m: np.ndarray) -> np.ndarray:
    counts = m.sum(axis=1)
    return counts > int(np.floor(np.median(counts)))


def panels(records) -> tuple[np.ndarray, np.ndarray]:
    """Pairs (i, j) where j is measured in at least 90% of the hours that have i."""
    co = sum(mask(r).astype(float).T @ mask(r).astype(float) for r in records)
    n = np.diag(co)
    ok = (co / np.maximum(n, 1)[:, None] >= 0.9) & (n > 2000)[:, None] & ~np.eye(len(n), dtype=bool)
    return np.nonzero(ok)


def features(records, i, j) -> dict[str, np.ndarray]:
    trace, habit = [], []
    for r in records:
        m = mask(r)
        counts, b = m.sum(axis=1), busy(m)
        broken, seen = (m[:, i] & ~m[:, j]).sum(), m[:, i].sum()
        trace.append([broken, broken / max(seen, 1), (counts == 0).sum()])
        extras = (counts - int(np.floor(np.median(counts)))).clip(0).sum()
        habit.append([b.sum(), counts[b].sum(), counts.sum(), extras])
    return {"trace": np.array(trace, dtype=float), "habit": np.array(habit, dtype=float)}


def main() -> None:
    data = load_data(load_config(CONFIG_DIR / "experiment" / "mortality_gru.yaml", []), False)
    train, test = data["train"], data["test"]
    i, j = panels(train)
    y_train, y = (np.array([int(r.stay_label) for r in s]) for s in (train, test))
    rows = []
    for rule, unit in BUSY_UNITS.items():
        for s in STRENGTHS:
            fit = features(planted_busy_removal(train, 0.8, 0.8 / s, unit, seed=0), i, j)
            new = features(planted_busy_removal(test, 0.8, 0.8 / s, unit, seed=2), i, j)
            row = {"rule": rule, "strength": s}
            for k in fit:
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
                p = clf.fit(fit[k], y_train).predict_proba(new[k])[:, 1]
                row[f"{k}_auroc"] = round(float(roc_auc_score(y, p)), 3)
            rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "planted_trace.csv", index=False)

    rows = []
    for p, hours in [(x, False) for x in (0.05, 0.1, 0.15)] + [(x, True) for x in (0.2, 0.25, 0.3)]:
        rand, state, achieved = paired_removal(test, p, seed=0, whole_hours=hours)
        row = {"rule": "whole_hours" if hours else "extras", "p": p, "removed": round(achieved, 3)}
        for arm, recs in (("state", state), ("random", rand)):
            gone = [(mask(o) & ~mask(n), busy(mask(o))) for o, n in zip(test, recs, strict=True)]
            share = sum(g[b].sum() for g, b in gone) / sum(g.sum() for g, _ in gone)
            row[f"{arm}_in_busy_hours"] = round(float(share), 3)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "arm_overlap.csv", index=False)


if __name__ == "__main__":
    main()
