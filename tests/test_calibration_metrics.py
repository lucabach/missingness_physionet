"""E12 metrics beyond AUROC: calibration, alarms, challenge scores."""

import numpy as np

from missingness.eval.calibration import (
    alarm_metrics,
    best_event1_threshold,
    brier,
    calibration_slope,
    event1_score,
    hosmer_lemeshow_h,
    normalized_utility,
    oe_ratio,
    threshold_for_sensitivity,
    utility_parts,
    utility_per_hour,
)


def _calibrated(n=20000, scale=1.0, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float)
    return y, 1 / (1 + np.exp(-scale * z))


def test_calibrated_model_has_oe_and_slope_near_one():
    y, p = _calibrated()
    assert abs(oe_ratio(y, p) - 1) < 0.03
    assert abs(calibration_slope(y, p) - 1) < 0.06


def test_overconfident_model_has_slope_below_one_and_halved_risk_raises_oe():
    y, p = _calibrated(scale=2.0)
    assert calibration_slope(y, p) < 0.6
    y, p = _calibrated()
    assert oe_ratio(y, p / 2) > 1.8


def test_brier_and_hl_are_zero_for_a_perfect_split():
    y = np.array([0, 0, 1, 1], dtype=float)
    assert brier(y, y) == 0.0
    y, p = _calibrated(n=4000)
    assert hosmer_lemeshow_h(y, p) < hosmer_lemeshow_h(y, np.clip(p * 1.5, 0, 0.99))


def test_alarm_metrics_and_event1():
    y = np.array([1, 1, 0, 0, 0], dtype=float)
    p = np.array([0.9, 0.4, 0.8, 0.1, 0.2])
    m = alarm_metrics(y, p, 0.5)
    assert m["sensitivity"] == 0.5 and m["ppv"] == 0.5 and m["alarm_rate"] == 0.4
    assert event1_score(y, p, 0.5) == 0.5
    assert threshold_for_sensitivity(y, p, 1.0) == 0.4
    assert event1_score(y, p, best_event1_threshold(y, p)) >= 0.5


def test_utility_rewards_early_alarms_and_penalises_false_ones():
    lab = np.zeros(30)
    lab[20:] = 1  # first positive label at 20 -> t_sepsis = 26
    early = np.zeros(30)
    early[16:] = 1
    assert utility_per_hour(lab, early).sum() > 0
    miss = np.zeros(30)
    assert utility_per_hour(lab, miss).sum() < 0  # late misses cost up to -2 per hour
    healthy = np.zeros(10)
    assert utility_per_hour(healthy, np.ones(10)).sum() == -0.5


def test_normalized_utility_is_one_for_the_best_and_zero_for_no_alarms():
    pids = np.repeat(["a", "b"], 30)
    hours = np.tile(np.arange(30), 2)
    labels = np.r_[np.zeros(20), np.ones(10), np.zeros(30)]
    parts = utility_parts(pids, hours, labels, np.zeros(60))
    assert normalized_utility(parts) == 0.0
    best = np.zeros(60)
    best[14:30] = 1  # t_sepsis 26: from t_sepsis - 12 to t_sepsis + 3
    assert abs(normalized_utility(utility_parts(pids, hours, labels, best)) - 1) < 1e-12
