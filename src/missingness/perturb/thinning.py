"""Removal-only thinning to match feasible per-variable observation rates.

For each variable, rate = observed values per patient-hour. Where the source hospital
measures more than the target, each observation is kept with probability
target_rate / source_rate; where it measures less, nothing can be done (thinning only
removes) and the variable is left unchanged. The rule matches marginal rates in
expectation; it does not match the joint observation pattern.
"""

from __future__ import annotations

import numpy as np

from missingness.data.records import PatientRecord


def measurement_rates(records: list[PatientRecord]) -> np.ndarray:
    """Pool patient-hours to estimate one observation rate per variable, shape (D,)."""
    obs = np.concatenate([~np.isnan(r.values) for r in records], axis=0)
    return obs.mean(axis=0)


def thin_to_rates(
    records: list[PatientRecord], target_rates: np.ndarray, seed: int = 0
) -> list[PatientRecord]:
    """Historical test-time API: fit on the records being thinned, then apply."""
    return apply_keep_probabilities(
        records, fit_keep_probabilities(measurement_rates(records), target_rates), seed
    )


def fit_keep_probabilities(source_rates: np.ndarray, target_rates: np.ndarray) -> np.ndarray:
    """Fit relative availability (Zhou et al., AISTATS 2023, Algorithm 1).

    Only the marginals that can be reached by deletion are matched in expectation.
    """
    return np.where(
        source_rates > target_rates, target_rates / np.maximum(source_rates, 1e-12), 1.0
    )


def apply_keep_probabilities(
    records: list[PatientRecord], keep_prob: np.ndarray, seed: int = 0
) -> list[PatientRecord]:
    """Remove observations using frozen per-variable probabilities, without refitting."""
    rng = np.random.default_rng(seed)
    out = []
    for r in records:
        # Draw for every cell in record order to preserve the historical seeded masks.
        drop = (~np.isnan(r.values)) & (rng.random(r.values.shape) > keep_prob)
        v = r.values.copy()
        v[drop] = np.nan
        out.append(r.with_values(v))
    return out
