"""Why removal leaves a planted habit in place (L3, plan section 9): counts, no trained model.

    python scripts/draw_counts.py     # -> results/removal_calibration/draw_counts.csv

A draw = everything non-routine (seen in at most half of the patient's measured hours) in one busy
hour. On the planted test set (``busy_draws``, strength 2) the number of draws per stay tells the
outcome (AUROC). The table shows how that number survives removing a share of every patient's
draws, a cap on draws per patient, and switching the habit off. It also shows what the two arms of
the removal check take on the real test set: how many of the removed values the calm hours could
have supplied, and how many draws the state-dependent arm removes completely.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from missingness.config import load_config
from missingness.experiment import load_data
from missingness.paths import CONFIG_DIR, REPO_ROOT
from missingness.perturb import paired_removal, planted_busy_off, planted_busy_removal

OUT = REPO_ROOT / "results" / "removal_calibration"
Q1, STRENGTH = 0.8, 2.0


def mask(r) -> np.ndarray:
    return ~np.isnan(r.values)


def draws(m: np.ndarray) -> np.ndarray:
    """(T, D) mask of the measurements that belong to draws."""
    c = m.sum(axis=1)
    busy = c > int(np.floor(np.median(c)))
    routine = m[c > 0].mean(axis=0) > 0.5 if c.any() else np.zeros(m.shape[1], bool)
    d = m & ~routine
    d[~busy] = False
    return d


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    cfg = load_config(CONFIG_DIR / "experiment" / "mortality_gru.yaml", [])
    test = load_data(cfg, False)["test"]
    y = np.array([int(r.stay_label) for r in test])
    on = planted_busy_removal(test, Q1, Q1 / STRENGTH, "draws", seed=2)
    off = planted_busy_off(test, Q1, Q1 / STRENGTH, "draws", seed=2)
    total = sum(mask(r).sum() for r in on)
    rng = np.random.default_rng(0)
    rows = []

    def add(condition: str, parts: list[np.ndarray], removed_share: float) -> None:
        n_draws = np.array([d.any(axis=1).sum() for d in parts])
        rows.append(
            {"condition": condition, "auroc_of_draw_count": round(roc_auc_score(y, n_draws), 3)}
            | {
                "auroc_of_draw_values": round(
                    roc_auc_score(y, np.array([d.sum() for d in parts])), 3
                )
            }
            | {"share_of_values_removed": round(removed_share, 3)}
            | {"draws_per_stay_died": round(n_draws[y == 1].mean(), 1)}
            | {"draws_per_stay_survived": round(n_draws[y == 0].mean(), 1)}
        )

    base = [draws(mask(r)) for r in on]
    add("habit on, nothing removed", base, 0.0)
    add("habit switched off", [draws(mask(r)) for r in off], 0.0)

    def remove(d: np.ndarray, n: int) -> tuple[np.ndarray, int]:
        hours = np.flatnonzero(d.any(axis=1))
        gone = rng.choice(hours, size=min(n, len(hours)), replace=False)
        e = d.copy()
        e[gone] = False
        return e, int(d[gone].sum())

    for f in (0.1, 0.25, 0.5, 0.75, 0.9):
        parts, lost = [], 0
        for d in base:
            e, k = remove(d, int(round(f * d.any(axis=1).sum())))
            parts.append(e)
            lost += k
        add(f"{f:.0%} of each patient's draws removed", parts, lost / total)
    for cap in (3, 6, 10):
        parts, lost = [], 0
        for d in base:
            e, k = remove(d, max(0, int(d.any(axis=1).sum()) - cap))
            parts.append(e)
            lost += k
        add(f"at most {cap} draws kept per patient", parts, lost / total)
    pd.DataFrame(rows).to_csv(OUT / "draw_counts.csv", index=False)

    rows = []
    for p, hours in ((0.1, False), (0.3, True)):
        _, state, _ = paired_removal(test, p, seed=0, whole_hours=hours)
        need = ok = lab_need = lab_ok = full = part = none = 0
        for r, s in zip(test, state, strict=True):
            m = mask(r)
            gone = m & ~mask(s)
            c = m.sum(axis=1)
            busy = c > int(np.floor(np.median(c)))
            routine = m[c > 0].mean(axis=0) > 0.5 if c.any() else np.zeros(m.shape[1], bool)
            n, av = gone.sum(axis=0), m[~busy].sum(axis=0)
            need, ok = need + n.sum(), ok + np.minimum(n, av).sum()
            lab_need += n[~routine].sum()
            lab_ok += np.minimum(n, av)[~routine].sum()
            d = draws(m)
            for t in np.flatnonzero(d.any(axis=1)):
                k, tot = (gone[t] & d[t]).sum(), d[t].sum()
                full, part, none = full + (k == tot), part + (0 < k < tot), none + (k == 0)
        n_draws = full + part + none
        rows.append(
            {"removal": "whole hours" if hours else "extras", "p": p}
            | {"matchable_from_calm_hours": round(ok / need, 3)}
            | {"non_routine_matchable": round(lab_ok / lab_need, 3)}
            | {"draws_removed_fully": round(full / n_draws, 3)}
            | {"draws_removed_partly": round(part / n_draws, 3)}
            | {"draws_untouched": round(none / n_draws, 3)}
        )
    pd.DataFrame(rows).to_csv(OUT / "draw_removal_arms.csv", index=False)


if __name__ == "__main__":
    main()
