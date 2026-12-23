"""Metrics beyond AUROC (E12): are the risk numbers right, and how good are the alarms.

AUROC only scores the order of the predictions. These score the numbers themselves
(calibration, Brier, log loss), the decisions taken at a fixed threshold (sensitivity, PPV,
alarm rate), and the two challenges' own scores: the PhysioNet 2019 utility (Reyna et al.
2020) and the PhysioNet 2012 Event 1 and Event 2 scores (Silva et al. 2012).

Every function takes plain arrays; patient bootstraps are done by the caller.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-6

# Utility parameters of the PhysioNet 2019 challenge (evaluate_sepsis_score.py,
# github.com/physionetchallenges/evaluation-2019).
DT_EARLY, DT_OPTIMAL, DT_LATE = -12, -6, 3.0
MAX_U_TP, MIN_U_FN, U_FP, U_TN = 1.0, -2.0, -0.05, 0.0


def oe_ratio(y: np.ndarray, p: np.ndarray) -> float:
    """Observed positives / expected positives (sum of predicted risks). 1 = calibrated on
    average; above 1 the model under-predicts."""
    return float(np.sum(y) / max(np.sum(p), EPS))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    """Mean squared error of the predicted probability."""
    return float(np.mean((p - y) ** 2))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    """Mean negative log-likelihood of the labels."""
    q = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def calibration_slope(y: np.ndarray, p: np.ndarray, n_iter: int = 50) -> float:
    """Slope b of the logistic recalibration logit P(y=1) = a + b * logit(p).

    1 is ideal; below 1 the predictions are too extreme, above 1 too timid. Fitted by Newton's
    method (two parameters, so no extra dependency is needed).
    """
    q = np.clip(p, EPS, 1 - EPS)
    x = np.log(q / (1 - q))
    design = np.column_stack([np.ones_like(x), x])
    w = np.array([0.0, 1.0])
    for _ in range(n_iter):
        mu = 1 / (1 + np.exp(-(design @ w)))
        grad = design.T @ (y - mu)
        hess = (design * (mu * (1 - mu))[:, None]).T @ design + 1e-9 * np.eye(2)
        step = np.linalg.solve(hess, grad)
        w = w + step
        if np.max(np.abs(step)) < 1e-8:
            break
    return float(w[1])


def threshold_for_sensitivity(y: np.ndarray, p: np.ndarray, sensitivity: float) -> float:
    """Score at or above which ``sensitivity`` of the positives lie."""
    return float(np.quantile(p[y > 0], 1 - sensitivity))


def alarm_counts(y: np.ndarray, p: np.ndarray, tau: float) -> dict[str, float]:
    """Counts at threshold tau: positives, true alarms, alarms, rows."""
    flag = p >= tau
    pos = y > 0
    return {"pos": float(pos.sum()), "tp": float((flag & pos).sum()),
            "flag": float(flag.sum()), "n": float(len(y))}  # fmt: skip


def alarm_metrics(y: np.ndarray, p: np.ndarray, tau: float) -> dict[str, float]:
    """Sensitivity, PPV (share of alarms that are positive) and alarm rate at tau."""
    c = alarm_counts(y, p, tau)
    return {
        "sensitivity": c["tp"] / max(c["pos"], EPS),
        "ppv": c["tp"] / c["flag"] if c["flag"] else float("nan"),
        "alarm_rate": c["flag"] / max(c["n"], EPS),
    }


def event1_score(y: np.ndarray, p: np.ndarray, tau: float) -> float:
    """PhysioNet 2012 Event 1: min(sensitivity, positive predictivity) at threshold tau."""
    m = alarm_metrics(y, p, tau)
    return float(min(m["sensitivity"], np.nan_to_num(m["ppv"])))


def best_event1_threshold(y: np.ndarray, p: np.ndarray, n_grid: int = 200) -> float:
    """Threshold that maximises Event 1 (chosen on validation data, then fixed)."""
    grid = np.unique(np.quantile(p, np.linspace(0.5, 0.995, n_grid)))
    scores = [event1_score(y, p, t) for t in grid]
    return float(grid[int(np.argmax(scores))])


def hosmer_lemeshow_h(y: np.ndarray, p: np.ndarray, n_groups: int = 10) -> float:
    """PhysioNet 2012 Event 2: Hosmer-Lemeshow H over risk deciles, with the challenge's
    +0.001 in the denominator. Lower is better."""
    order = np.argsort(p, kind="stable")
    h = 0.0
    for idx in np.array_split(order, n_groups):
        n_g = len(idx)
        if n_g == 0:
            continue
        o_g, e_g, pi_g = y[idx].sum(), p[idx].sum(), p[idx].mean()
        h += (o_g - e_g) ** 2 / (n_g * pi_g * (1 - pi_g) + 0.001)
    return float(h)


def utility_per_hour(labels: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """PhysioNet 2019 utility of each hour of one patient (labels and binary predictions in
    hour order). Vectorised copy of ``compute_prediction_utility`` of the official scorer."""
    n = len(labels)
    t = np.arange(n, dtype=float)
    u = np.zeros(n)
    if np.any(labels):
        t_sepsis = float(np.argmax(labels) - DT_OPTIMAL)
        m1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY)
        b1 = -m1 * DT_EARLY
        m2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL)
        b2 = -m2 * DT_LATE
        m3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL)
        b3 = -m3 * DT_OPTIMAL
        rel = t - t_sepsis
        early = t <= t_sepsis + DT_OPTIMAL
        late = (~early) & (t <= t_sepsis + DT_LATE)
        tp = pred.astype(bool)
        u[tp & early] = np.maximum(m1 * rel[tp & early] + b1, U_FP)
        u[tp & late] = m2 * rel[tp & late] + b2
        u[~tp & late] = m3 * rel[~tp & late] + b3
    else:
        u[pred.astype(bool)] = U_FP
        u[~pred.astype(bool)] = U_TN
    return u


def utility_parts(
    pids: np.ndarray, hours: np.ndarray, labels: np.ndarray, pred: np.ndarray
) -> dict[str, np.ndarray]:
    """Per patient: observed, best and no-alarm utility (arrays in the order of
    ``np.unique(pids)``), so a caller can resample patients and normalise."""
    order = np.lexsort((hours, pids))
    pids, labels, pred = pids[order], labels[order], pred[order]
    uniq, start = np.unique(pids, return_index=True)
    bounds = list(start[1:]) + [len(pids)]
    obs, best, none = (np.zeros(len(uniq)) for _ in range(3))
    for i, (a, b) in enumerate(zip(start, bounds, strict=True)):
        lab = labels[a:b]
        n = b - a
        best_pred = np.zeros(n)
        if np.any(lab):
            ts = int(np.argmax(lab) - DT_OPTIMAL)
            best_pred[max(0, ts + DT_EARLY) : min(ts + int(DT_LATE) + 1, n)] = 1
        obs[i] = utility_per_hour(lab, pred[a:b]).sum()
        best[i] = utility_per_hour(lab, best_pred).sum()
        none[i] = utility_per_hour(lab, np.zeros(n)).sum()
    return {"patient_id": uniq, "obs": obs, "best": best, "none": none}


def normalized_utility(parts: dict[str, np.ndarray], idx: np.ndarray | None = None) -> float:
    """(U - U_none) / (U_best - U_none), summed over the (resampled) patients ``idx``."""
    sel = slice(None) if idx is None else idx
    obs, best, none = (parts[k][sel].sum() for k in ("obs", "best", "none"))
    return float((obs - none) / (best - none))


def best_utility_threshold(
    pids: np.ndarray, hours: np.ndarray, labels: np.ndarray, p: np.ndarray, n_grid: int = 60
) -> float:
    """Threshold that maximises the normalised utility (chosen on validation data)."""
    grid = np.unique(np.quantile(p, np.linspace(0.5, 0.999, n_grid)))
    scores = [
        normalized_utility(utility_parts(pids, hours, labels, (p >= t).astype(float))) for t in grid
    ]
    return float(grid[int(np.argmax(scores))])
