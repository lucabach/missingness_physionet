"""Audit saved observation-shift runs and print aggregates; never load a model or write outputs."""

import hashlib
import json

import numpy as np
import pandas as pd
import yaml
from compare_training_conditions import compare, load_predictions, load_runs

from missingness.data.preprocessing import Normalizer
from missingness.data.splits import load_splits
from missingness.eval.metrics import METRICS
from missingness.experiment import eval_subsets, load_data
from missingness.observation_shift.training_thinning import fit_training_thinning
from missingness.paths import REPO_ROOT
from missingness.perturb.thinning import apply_keep_probabilities, measurement_rates

REVISION = "c2d0872969f4a9bb6c89ec1ea0ca3af5ce449823"
OUTPUTS = REPO_ROOT / "outputs/observation_shift_training"
RESULT = REPO_ROOT / "results/observation_shift/training_conditions.csv"


def require(ok: bool, message: str) -> None:
    """Fail an audit check even if Python is run with optimizations."""
    if not ok:
        raise ValueError(message)


def main() -> None:
    # Read only the nine archived runs and their original processed input.
    runs, test_seed = load_runs(OUTPUTS)
    reference = runs["recorded", 0]
    config = yaml.safe_load((reference / "config.yaml").read_text())
    require(config["git_commit"] == REVISION, "Unexpected training revision")
    require(
        config["data"]["name"] == "physionet2019"
        and config["model"]["name"] == "gru"
        and config["inputs"] == "all"
        and config["split_seed"] == test_seed == config["training_thinning"]["seed"] == 0
        and config["data"]["max_hour"] == 59
        and config["eval"]["test"],
        "Unexpected scientific protocol",
    )
    table_path = REPO_ROOT / "data/processed/physionet2019/timeseries.parquet"
    print(f"Processed parquet SHA-256: {hashlib.sha256(table_path.read_bytes()).hexdigest()}")
    sets = load_data(config)
    splits = load_splits("physionet2019", config["split_seed"])
    split_ids = [patient for group in splits.values() for patient in group]
    require(len(split_ids) == len(set(split_ids)), "Patient overlap or duplicates in split")
    source = sets["train"]
    normalizer = json.loads((reference / "normalizer.json").read_text())
    require(Normalizer.fit(source).to_dict() == normalizer, "Recorded H1 normalizer differs")
    print(f"H1 validation patients: {len(sets['val'])}")

    # Check held-out identities against the original records, not only against other arms.
    identity = {}
    for hospital in ("hospital1", "hospital2"):
        test_set = f"test_{hospital}"
        identity[test_set] = pd.concat(
            [
                pd.DataFrame({"patient_id": r.patient_id, "hour": r.hours, "label": r.labels})
                for r in sets[test_set]
            ],
            ignore_index=True,
        ).sort_values(["patient_id", "hour"], ignore_index=True)
        frame = identity[test_set]
        keep = eval_subsets(frame, "hourly")["pre_onset"]
        print(
            f"{test_set}: {frame.patient_id.nunique()} patients, {len(frame)} hours; "
            f"pre-onset {frame.loc[keep, 'patient_id'].nunique()} patients, "
            f"{keep.sum()} hours, {frame.loc[keep, 'label'].sum()} positive hours"
        )
    identity[f"test_hospital1_frozen_thin_seed{test_seed}"] = identity["test_hospital1"]

    # Refit on the eligible masks and reconstruct each deterministic training intervention.
    # The same condition and thinning seed give the same mask for all three model seeds.
    observed_before = sum(record.n_observed for record in source)
    actual_rates = {}
    budgets = []
    for (condition, seed), run in sorted(runs.items()):
        saved = yaml.safe_load((run / "config.yaml").read_text())
        policy = saved["training_thinning"]
        if seed == 0:
            fitted = fit_training_thinning(saved, source)
            keep = np.asarray(fitted["train_keep_probabilities"])
            records = apply_keep_probabilities(source, keep, policy["seed"])
            actual_rates[condition] = measurement_rates(records)
            observed_after = sum(record.n_observed for record in records)
            replayed = {
                **fitted,
                "train_observed_before": observed_before,
                "train_observed_after": observed_after,
                "realized_train_removal_fraction": (observed_before - observed_after)
                / observed_before,
            }
        require(policy == replayed, f"Replayed fit or deletion counts differ: {run.name}")
        metrics = json.loads((run / "metrics.json").read_text())
        budgets.append(
            {
                "condition": condition,
                "seed": seed,
                "before": policy["train_observed_before"],
                "after": policy["train_observed_after"],
                "expected_pct": 100 * policy["expected_train_removal_fraction"],
                "realized_pct": 100 * policy["realized_train_removal_fraction"],
                "epochs": metrics["epochs"],
                "val_auroc": metrics["val_auroc"],
            }
        )
        for test_set, expected_rows in identity.items():
            predictions = load_predictions(run, test_set)
            pd.testing.assert_frame_equal(
                predictions[list(expected_rows)], expected_rows, check_dtype=False
            )
            for subset, include in eval_subsets(predictions, "hourly").items():
                frame = predictions.loc[include]
                for metric, score in METRICS.items():
                    np.testing.assert_allclose(
                        score(frame.label, frame.score),
                        metrics[test_set][f"{subset}/{metric}"]["value"],
                        atol=1e-12,
                        rtol=0,
                        err_msg=f"{run.name}: {test_set}/{subset}/{metric}",
                    )
    print(pd.DataFrame(budgets).to_string(index=False))
    policy = config["training_thinning"]
    source_rates = np.asarray(policy["source"]["rates"])
    target_rates = np.asarray(policy["target"]["rates"])
    rates = pd.DataFrame(
        {
            "H1_recorded": source_rates,
            "H1_uniform_replay": actual_rates["uniform"],
            "H1_marginal_expected": source_rates * policy["marginal_keep_probabilities"],
            "H1_marginal_replay": actual_rates["marginal"],
            "H2_train": target_rates,
        },
        index=policy["variables"],
    )
    print("Rates per patient-hour (%):")
    print((100 * rates).to_string(float_format="{:.5f}".format))
    print("Mean absolute gap to H2 (percentage points):")
    print((100 * rates.sub(rates["H2_train"], axis=0).abs().mean()).to_string())
    print(f"Variables with H1 > H2: {(source_rates > target_rates).sum()}")

    # Reuse the published comparison implementation on saved predictions; do not write a CSV.
    print("Recomputing the 18 comparison rows from saved predictions ...", flush=True)
    pd.testing.assert_frame_equal(
        compare(OUTPUTS, n_boot=1000), pd.read_csv(RESULT), atol=1e-12, rtol=0
    )
    print("Verified all saved test point metrics and the full comparison CSV.")


if __name__ == "__main__":
    main()
