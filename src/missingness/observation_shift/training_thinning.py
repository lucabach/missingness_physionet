"""Fit a removal-only policy on training masks and freeze it for application."""

from __future__ import annotations

import numpy as np
import pandas as pd

from missingness.data.records import PatientRecord
from missingness.data.splits import load_splits
from missingness.paths import PROCESSED_DIR
from missingness.perturb.thinning import fit_keep_probabilities, measurement_rates


def fit_training_thinning(cfg: dict, source: list[PatientRecord]) -> dict:
    """Fit with hospital-1 train records and a label-free hospital-2 train projection.

    Zhou et al., AISTATS 2023, Algorithm 1 (PMLR 206:9577–9606) motivates the
    relative availability rule. Its exact adjustment requires an invariant complete
    feature/label distribution and ordered, independent missingness. Here the rule
    targets feasible marginal rates only, not the joint mask or clinical process.
    """
    # Resolve the calibration settings and reject patients outside the source training cohort.
    data = cfg["data"]
    thinning_options = cfg["training_thinning"]
    condition = thinning_options["condition"]
    dataset = data["name"]
    split_seed = cfg.get("split_seed", 0)
    max_hour = data["max_hour"]
    variables = data["variables"]

    training_ids = set(load_splits(dataset, split_seed)["train"])
    if not source or any(
        r.source != "hospital1" or r.patient_id not in training_ids for r in source
    ):
        raise ValueError("Thinning source must contain only hospital-1 training patients")

    # Read only eligible hospital-2 training rows. Measurement columns become masks
    # through their null status; outcome labels are never read for this fit.
    target_training_rows = pd.read_parquet(
        PROCESSED_DIR / dataset / "timeseries.parquet",
        columns=["patient_id", *variables],
        filters=[
            ("patient_id", "in", sorted(training_ids)),
            ("source", "==", "hospital2"),
            ("hour", "<=", max_hour),
        ],
    )
    if target_training_rows.empty:
        raise ValueError("Thinning calibration needs hospital-2 training patient-hours")

    # Use pooled patient-hour denominators at both hospitals. A nonempty source cohort
    # still needs at least one observation to define the uniform removal budget.
    source_rates = measurement_rates(source)
    if not source_rates.sum():
        raise ValueError("Thinning budget calibration needs observed hospital-1 training cells")
    target_rates = target_training_rows[variables].notna().mean().to_numpy()

    # Weight marginal retention by source availability so the uniform arm keeps the
    # same expected number of measurements, not the same number of variables.
    marginal_keep = fit_keep_probabilities(source_rates, target_rates)
    uniform_keep = np.dot(source_rates, marginal_keep) / source_rates.sum()
    training_keep = {
        "recorded": np.ones_like(marginal_keep),
        "uniform": np.full_like(marginal_keep, uniform_keep),
        "marginal": marginal_keep,
    }[condition]

    # Save the fit cohorts and both policies: training uses the selected arm, whereas
    # the common test stress condition always uses the frozen marginal probabilities.
    return {
        "condition": condition,
        "seed": thinning_options.get("seed", 0),
        "test_seed": thinning_options.get("test_seed", 0),
        "reference": "https://proceedings.mlr.press/v206/zhou23b.html (Algorithm 1)",
        "dataset": dataset,
        "split": "train",
        "split_seed": split_seed,
        "max_hour": max_hour,
        "source": {
            "hospital": "hospital1",
            "patients": len(source),
            "patient_hours": sum(len(r.hours) for r in source),
            "rates": source_rates.tolist(),
        },
        "target": {
            "hospital": "hospital2",
            "patients": int(target_training_rows["patient_id"].nunique()),
            "patient_hours": len(target_training_rows),
            "rates": target_rates.tolist(),
        },
        "variables": variables,
        "train_keep_probabilities": training_keep.tolist(),
        "marginal_keep_probabilities": marginal_keep.tolist(),
        "expected_train_removal_fraction": float(
            np.dot(source_rates, 1 - training_keep) / source_rates.sum()
        ),
    }
