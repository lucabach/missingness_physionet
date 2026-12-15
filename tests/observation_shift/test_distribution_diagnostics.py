"""Checks on synthetic stays; no dataset or model training required."""

import runpy

import numpy as np

from missingness.config import load_config
from missingness.data.synthetic import make_synthetic
from missingness.paths import CONFIG_DIR, REPO_ROOT
from missingness.perturb import measurement_rates

diagnostics = runpy.run_path(
    str(REPO_ROOT / "scripts" / "observation_shift" / "distribution_diagnostics.py")
)


def test_patient_counts_keep_all_hours_and_use_the_correct_pair_denominators():
    variables = load_config(CONFIG_DIR / "experiment" / "sepsis_gru.yaml")["data"]["variables"]
    records = make_synthetic(n_patients=2, n_vars=len(variables))
    counts = diagnostics["patient_counts"](records, variables).sum(axis=0)
    numerator, denominator = counts
    mask = np.concatenate([~np.isnan(record.values) for record in records])
    n_vars = len(variables)
    np.testing.assert_allclose(
        numerator[:n_vars] / denominator[:n_vars], measurement_rates(records)
    )
    np.testing.assert_array_equal(
        numerator[n_vars : 2 * n_vars + 1], np.bincount(mask.sum(axis=1), minlength=n_vars + 1)
    )
    hgb, hct = mask[:, variables.index("Hgb")], mask[:, variables.index("Hct")]
    both = (hgb & hct).sum()
    np.testing.assert_array_equal(numerator[-9:-6], [both, both, both])
    np.testing.assert_array_equal(denominator[-9:-6], [len(mask), hgb.sum(), hct.sum()])


def test_seed_range_is_not_a_patient_interval():
    samples = [np.array([[[1], [1]], [[kept], [3]]]) for kept in (0, 1, 2)]
    weights = np.array([[2, 0], [0, 2]])
    row = diagnostics["summarize"](samples, weights).iloc[0]
    np.testing.assert_allclose(row[["seed_min", "estimate", "seed_max"]], [0.25, 0.5, 0.75])
    np.testing.assert_allclose(
        row[["patient_ci_low", "patient_ci_high"]], np.quantile([1, 1 / 3], [0.025, 0.975])
    )
