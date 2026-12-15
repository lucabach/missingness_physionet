"""Check the comparison on small prediction exports without training models."""

import runpy

import numpy as np
import pandas as pd
import pytest
import yaml

from missingness.eval.metrics import bootstrap_contrast
from missingness.paths import REPO_ROOT

comparison = runpy.run_path(
    str(REPO_ROOT / "scripts/observation_shift/compare_training_conditions.py")
)
TEST_SETS = ("test_hospital1", "test_hospital1_frozen_thin_seed0", "test_hospital2")


@pytest.fixture
def runs(tmp_path):
    outputs = tmp_path / "runs"
    for index, condition in enumerate(("recorded", "uniform", "marginal")):
        for seed in range(3):
            # Folder names carry no part of the experimental identity.
            run = outputs / str(3 * index + seed)
            (run / "predictions").mkdir(parents=True)
            config = {
                "seed": seed,
                "data": {"name": "physionet2019", "max_hour": 59, "variables": ["HR"]},
                "split_seed": 0,
                "model": {"name": "gru"},
                "train": {"patience": 5},
                "training_thinning": {
                    "condition": condition,
                    "seed": 0,
                    "test_seed": 0,
                    "marginal_keep_probabilities": [0.5],
                },
            }
            (run / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
            (run / "normalizer.json").write_text('{"mean":[0.0]}', encoding="utf-8")
            (run / "metrics.json").write_text("{}", encoding="utf-8")
            rankings = {
                "recorded": [4, 3, 2, 1],
                "uniform": [3, 1, 4, 2],
                "marginal": [1, 2, 3, 4] if seed != 2 else [3, 1, 4, 2],
            }
            frame = pd.DataFrame(
                {
                    "patient_id": ["a", "b", "c", "d"],
                    "hour": 0,
                    "label": [0, 0, 1, 1],
                    "score": rankings[condition],
                }
            )
            for test_set in TEST_SETS:
                frame.sample(frac=1, random_state=index + seed).to_parquet(
                    run / "predictions" / f"{test_set}.parquet", index=False
                )
    return outputs


def test_comparison_cli_and_known_seed_contrasts(runs, tmp_path, monkeypatch):
    out = tmp_path / "comparison.csv"
    monkeypatch.setattr(
        "sys.argv", ["compare", "--outputs", str(runs), "--out", str(out), "--n-boot", "30"]
    )
    comparison["main"]()
    table = pd.read_csv(out)
    assert len(table) == 18
    assert set(table["test_set"]) == set(TEST_SETS)
    primary = table.query("outcome_role == 'primary'").set_index("comparison")
    assert len(primary) == 3 and primary["metric"].eq("auroc").all()
    assert primary["test_set"].eq("test_hospital2").all()
    assert table["outcome_role"].eq("secondary").sum() == 15

    expected_scores = {
        "auroc": {"recorded": [0, 0, 0], "uniform": [0.75] * 3, "marginal": [1, 1, 0.75]},
        "auprc": {
            "recorded": [5 / 12] * 3,
            "uniform": [5 / 6] * 3,
            "marginal": [1, 1, 5 / 6],
        },
    }
    for row in table.itertuples(index=False):
        first, second = row.comparison.split("_minus_")
        assert (row.first_condition, row.second_condition) == (first, second)
        for side, condition in (("first", first), ("second", second)):
            expected = expected_scores[row.metric][condition]
            scores = [getattr(row, f"{side}_seed_{seed}") for seed in range(3)]
            assert scores == pytest.approx(expected)
            assert getattr(row, f"{side}_mean") == pytest.approx(sum(expected) / 3)
        for seed in range(3):
            difference = getattr(row, f"first_seed_{seed}") - getattr(row, f"second_seed_{seed}")
            assert difference == pytest.approx(getattr(row, f"seed_{seed}"))
        assert row.first_mean - row.second_mean == pytest.approx(row.mean_difference)

    for contrast, expected in {
        "marginal_minus_recorded": [1, 1, 0.75],
        "marginal_minus_uniform": [0.25, 0.25, 0],
        "uniform_minus_recorded": [0.75, 0.75, 0.75],
    }.items():
        row = primary.loc[contrast]
        assert row[["seed_0", "seed_1", "seed_2"]].tolist() == pytest.approx(expected)
        assert row["mean_difference"] == pytest.approx(sum(expected) / 3)
    auprc = table.query("test_set == 'test_hospital2' and metric == 'auprc'").set_index(
        "comparison"
    )
    assert auprc.loc["marginal_minus_recorded", "seed_0"] == pytest.approx(7 / 12)
    assert auprc.loc["marginal_minus_recorded", "seed_2"] == pytest.approx(5 / 12)
    assert auprc.loc["marginal_minus_recorded", "mean_difference"] == pytest.approx(19 / 36)
    assert table["ci_scope"].str.contains("conditional on fitted models").all()
    assert table["ci95_low"].le(table["ci95_high"]).all()

    # Verify the interval uses one patient draw for all six model predictions.
    marginal_scores = ([1, 2, 3, 4], [1, 2, 3, 4], [3, 1, 4, 2])
    recorded_scores = ([4, 3, 2, 1],) * 3
    scores = [np.array(s) for s in (*marginal_scores, *recorded_scores)]
    expected = bootstrap_contrast(
        np.array([0, 0, 1, 1]),
        scores,
        [1 / 3] * 3 + [-1 / 3] * 3,
        np.array(["a", "b", "c", "d"]),
        n_boot=30,
        seed=0,
    )
    row = primary.loc["marginal_minus_recorded"]
    assert row[["ci95_low", "ci95_high"]].tolist() == pytest.approx(
        [expected["lo"], expected["hi"]]
    )
    assert row["valid_bootstrap_draws"] == expected["n_boot"]

    previous = out.read_bytes()
    with pytest.raises(SystemExit, match="2"):
        comparison["main"]()
    assert out.read_bytes() == previous


def test_rejects_incomplete_and_duplicate_runs(runs):
    config = runs / "0" / "config.yaml"
    original = config.read_text()
    config.unlink()
    with pytest.raises(ValueError, match="missing runs"):
        comparison["load_runs"](runs)
    config.write_text((runs / "1" / "config.yaml").read_text())
    with pytest.raises(ValueError, match="duplicate condition and model seed"):
        comparison["load_runs"](runs)
    config.write_text(original)


@pytest.mark.parametrize("changes", ["missing", "duplicate", "label"])
def test_rejects_misaligned_predictions(runs, changes):
    path = runs / "8" / "predictions" / "test_hospital2.parquet"
    frame = pd.read_parquet(path)
    if changes == "missing":
        frame = frame.iloc[1:]
    elif changes == "duplicate":
        frame = pd.concat([frame, frame.iloc[:1]])
    else:
        frame.loc[0, "label"] = 1 - frame.loc[0, "label"]
    frame.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="alignment failed|duplicate"):
        comparison["compare"](runs, n_boot=10)


def test_rejects_conflicting_frozen_policy(runs):
    path = runs / "8" / "config.yaml"
    config = yaml.safe_load(path.read_text())
    config["training_thinning"]["marginal_keep_probabilities"] = [0.6]
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="frozen policy"):
        comparison["load_runs"](runs)
