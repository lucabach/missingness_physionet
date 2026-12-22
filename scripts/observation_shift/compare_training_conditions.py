"""Compare training-thinning conditions using saved, patient-aligned sepsis predictions.

Run from the repository root:
    python scripts/observation_shift/compare_training_conditions.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from missingness.eval.metrics import METRICS, bootstrap_contrast
from missingness.experiment import eval_subsets
from missingness.paths import REPO_ROOT

SEEDS = (0, 1, 2)
CONTRASTS = (("marginal", "recorded"), ("marginal", "uniform"), ("uniform", "recorded"))
TRAINING_ONLY_POLICY_KEYS = {
    "condition",
    "train_keep_probabilities",
    "expected_train_removal_fraction",
    "train_observed_before",
    "train_observed_after",
    "realized_train_removal_fraction",
}


def load_runs(outputs: Path) -> tuple[dict[tuple[str, int], Path], int]:
    """Index the nine runs and check their shared protocol and fitted normalizer."""
    expected = {
        (condition, seed) for condition in ("recorded", "uniform", "marginal") for seed in SEEDS
    }
    runs = {}
    reference = None
    for config_path in sorted(outputs.glob("*/config.yaml")):
        run = config_path.parent
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        policy = config["training_thinning"]
        key = (policy["condition"], config["seed"])
        if type(config["seed"]) is not int or key not in expected or key in runs:
            raise ValueError(f"{run}: unexpected or duplicate condition and model seed {key}")
        if not (run / "metrics.json").is_file():
            raise ValueError(f"{run}: run did not finish")

        # Shared settings include the data/split, architecture, validation and optimizer
        # settings. Only the model seed, run name and arm-specific deletion fields vary.
        protocol = {
            k: v for k, v in config.items() if k not in {"seed", "run_name", "training_thinning"}
        }
        frozen_policy = {k: v for k, v in policy.items() if k not in TRAINING_ONLY_POLICY_KEYS}
        keep = np.asarray(policy["marginal_keep_probabilities"], dtype=float)
        if (
            keep.shape != (len(config["data"]["variables"]),)
            or not np.all(np.isfinite(keep) & (keep >= 0) & (keep <= 1))
            or type(policy["test_seed"]) is not int
        ):
            raise ValueError(f"{run}: invalid frozen test-thinning policy")
        normalizer = json.loads((run / "normalizer.json").read_text(encoding="utf-8"))
        settings = (protocol, frozen_policy, normalizer)
        if reference is None:
            reference = settings
        elif settings != reference:
            raise ValueError(f"{run}: protocol, frozen policy or fitted normalizer differs")
        runs[key] = run

    if missing := expected - runs.keys():
        raise ValueError(f"{outputs}: missing runs for {sorted(missing)}")
    return runs, reference[1]["test_seed"]


def load_predictions(run: Path, test_set: str) -> pd.DataFrame:
    """Read and sort exactly one prediction per patient-hour."""
    path = run / "predictions" / f"{test_set}.parquet"
    frame = pd.read_parquet(path, columns=["patient_id", "hour", "label", "score"])
    if (
        frame.empty
        or frame[["patient_id", "hour"]].isna().any().any()
        or frame.duplicated(["patient_id", "hour"]).any()
        or not frame["label"].isin([0, 1]).all()
        or not np.isfinite(frame["score"]).all()
    ):
        raise ValueError(f"{path}: empty, duplicate or invalid patient-hour predictions")
    return frame.sort_values(["patient_id", "hour"]).reset_index(drop=True)


def compare(outputs: Path, n_boot: int = 1000) -> pd.DataFrame:
    """Summarize paired, pre-onset differences for the three training contrasts."""
    runs, test_seed = load_runs(outputs)
    test_sets = ("test_hospital2", "test_hospital1", f"test_hospital1_frozen_thin_seed{test_seed}")
    identity_columns = ["patient_id", "hour", "label"]
    rows = []
    hospital1_identity = None
    for test_set in test_sets:
        # Check complete rows before applying the pre-onset filter. The frozen and
        # recorded hospital-1 conditions must be on the same patients and hours too.
        frames = {key: load_predictions(run, test_set) for key, run in runs.items()}
        reference = frames["recorded", 0]
        identity = reference[identity_columns]
        for key, frame in frames.items():
            if not frame[identity_columns].equals(identity):
                raise ValueError(f"{runs[key]}: patient/hour/label alignment failed for {test_set}")
        if test_set == "test_hospital1":
            hospital1_identity = identity
        if test_set == test_sets[2] and not identity.equals(hospital1_identity):
            raise ValueError("Frozen hospital-1 predictions do not match recorded hospital-1 rows")
        pre_onset = eval_subsets(reference, "hourly")["pre_onset"]
        labels = reference.loc[pre_onset, "label"].to_numpy()
        patients = reference.loc[pre_onset, "patient_id"].to_numpy()
        if np.unique(labels).size != 2:
            raise ValueError(f"{test_set}: pre-onset metrics need both label classes")
        scores = {key: frame.loc[pre_onset, "score"].to_numpy() for key, frame in frames.items()}

        # One contrast over all six score vectors uses the same patient resample for
        # every arm and model seed. Average metrics, not prediction scores.
        for metric, score_metric in METRICS.items():
            values = {key: score_metric(labels, score) for key, score in scores.items()}
            for first, second in CONTRASTS:
                first_values = {f"first_seed_{seed}": values[first, seed] for seed in SEEDS}
                second_values = {f"second_seed_{seed}": values[second, seed] for seed in SEEDS}
                seed_differences = {
                    f"seed_{seed}": values[first, seed] - values[second, seed] for seed in SEEDS
                }
                contrast = bootstrap_contrast(
                    labels,
                    [scores[arm, seed] for arm in (first, second) for seed in SEEDS],
                    [sign / len(SEEDS) for sign in (1, -1) for _ in SEEDS],
                    patients,
                    metric=metric,
                    n_boot=n_boot,
                    seed=0,
                )
                rows.append(
                    {
                        "outcome_role": "primary"
                        if test_set == "test_hospital2" and metric == "auroc"
                        else "secondary",
                        "test_set": test_set,
                        "subset": "pre_onset",
                        "metric": metric,
                        "comparison": f"{first}_minus_{second}",
                        "first_condition": first,
                        "second_condition": second,
                        # Report absolute seed metrics and their means, not ensemble scores.
                        **first_values,
                        "first_mean": sum(first_values.values()) / len(SEEDS),
                        **second_values,
                        "second_mean": sum(second_values.values()) / len(SEEDS),
                        **seed_differences,
                        "mean_difference": contrast["value"],
                        "ci95_low": contrast["lo"],
                        "ci95_high": contrast["hi"],
                        "valid_bootstrap_draws": contrast["n_boot"],
                        "ci_scope": (
                            "patient bootstrap conditional on fitted models "
                            "and thinning realizations"
                        ),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--outputs", type=Path, default=REPO_ROOT / "outputs/observation_shift_training"
    )
    parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "results/observation_shift/training_conditions.csv"
    )
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    if args.n_boot < 1:
        parser.error("--n-boot must be positive")

    # Validate and finish all comparisons before reserving a new aggregate CSV.
    try:
        table = compare(args.outputs, args.n_boot)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8", newline="") as output:
            table.to_csv(output, index=False)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"{len(table)} contrasts -> {args.out}")


if __name__ == "__main__":
    main()
