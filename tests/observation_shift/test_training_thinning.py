"""Training thinning tests exercise the sepsis pipeline with tiny synthetic cohorts."""

import json
import runpy
from dataclasses import replace
from functools import partial

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from missingness import experiment, paths, train
from missingness.config import load_config
from missingness.data import splits
from missingness.data.preprocessing import Normalizer, featurize
from missingness.data.records import PatientRecord, load_processed, records_to_frame
from missingness.data.synthetic import make_synthetic
from missingness.evaluate import perturb_sets
from missingness.observation_shift import training_thinning
from missingness.perturb import check_only_removed, measurement_rates, thin_to_rates
from missingness.perturb.thinning import apply_keep_probabilities


@pytest.fixture
def sepsis_training_data(tmp_path, monkeypatch):
    # Run the sepsis pipeline on a tiny synthetic data set for one epoch only.
    cfg = load_config(
        paths.CONFIG_DIR / "experiment" / "sepsis_gru.yaml",
        ["train.epochs=1", "model.hidden_size=4", "eval.test=false"],
    )
    data = cfg["data"]
    records = make_synthetic(
        n_patients=16, n_vars=len(data["variables"]), n_static=len(data["static"])
    )
    hours = records[1].hours.copy()
    hours[-1] = 60  # Must not contribute to target rates.
    records[1] = replace(records[1], hours=hours)
    # Give the tiny validation cohort both classes independently of the synthetic seed.
    labels = np.zeros_like(records[8].labels)
    labels[-1] = 1
    records[8] = replace(records[8], labels=labels)

    # Use temporary split and Parquet files so the production loaders remain in the test.
    memberships = {
        "train": [r.patient_id for r in records[:8]],
        "val": [r.patient_id for r in records[8:12]],
        "test": [r.patient_id for r in records[12:]],
    }
    root = tmp_path / "processed"
    table = root / "physionet2019" / "timeseries.parquet"
    table.parent.mkdir(parents=True)
    records_to_frame(records, data["variables"], data["static"]).to_parquet(table, index=False)
    (tmp_path / "physionet2019_seed0.json").write_text(json.dumps(memberships))
    monkeypatch.setattr(splits, "SPLITS_DIR", tmp_path)
    monkeypatch.setattr(training_thinning, "PROCESSED_DIR", root)
    monkeypatch.setattr(experiment, "load_processed", partial(load_processed, root=root))
    monkeypatch.setattr(train, "OUTPUT_DIR", tmp_path / "runs")
    return cfg, table, memberships


def test_fit_uses_only_training_masks_and_matches_expected_budgets(sepsis_training_data):
    # Fit with the normal source loader, then derive the expected target rates from raw rows.
    cfg, table, memberships = sepsis_training_data
    cfg["training_thinning"] = {"condition": "marginal", "seed": 0}
    source = experiment.load_data(cfg)["train"]
    fit = training_thinning.fit_training_thinning
    marginal = fit(cfg, source)

    frame = pd.read_parquet(table)
    h2_train = frame["source"].eq("hospital2") & frame["patient_id"].isin(memberships["train"])
    eligible = h2_train & frame["hour"].le(59)
    columns = cfg["data"]["variables"]
    np.testing.assert_array_equal(
        marginal["target"]["rates"], frame.loc[eligible, columns].notna().mean()
    )
    assert marginal["target"]["patient_hours"] == eligible.sum()

    # Rewrite only the synthetic fixture. Change both hospitals' held-out masks, the
    # target train outcomes, and the cutoff row; none may affect the policy.
    frame.loc[~frame["patient_id"].isin(memberships["train"]) | (h2_train & ~eligible), columns] = 0
    frame.loc[h2_train, "label"] = 1 - frame.loc[h2_train, "label"]
    frame.to_parquet(table, index=False)
    changed = experiment.load_data(cfg)
    assert fit(cfg, changed["train"]) == marginal
    with pytest.raises(ValueError, match="training patients"):
        fit(cfg, source + changed["val"])

    # The uniform and marginal policies must have the same expected removal budget.
    cfg["training_thinning"]["condition"] = "uniform"
    uniform = fit(cfg, source)
    probs = np.asarray(uniform["train_keep_probabilities"])
    assert np.all(probs == probs[0])
    assert uniform["expected_train_removal_fraction"] == pytest.approx(
        marginal["expected_train_removal_fraction"]
    )
    assert uniform["marginal_keep_probabilities"] == marginal["marginal_keep_probabilities"]
    source_rates, target_rates = marginal["source"]["rates"], marginal["target"]["rates"]
    np.testing.assert_allclose(
        np.asarray(source_rates) * marginal["train_keep_probabilities"],
        np.minimum(source_rates, target_rates),
    )


def test_fixed_policy_keeps_records_intact_and_recomputes_features():
    record = PatientRecord(
        "patient",
        "hospital1",
        np.array([0, 1, 3, 5]),
        np.array([[10.0], [20.0], [30.0], [40.0]]),
        np.array([np.nan]),
        np.array([0, 0, 1, 1]),
    )
    keep = np.array([0.7])
    thinned = apply_keep_probabilities([record], keep, seed=3)
    check_only_removed([record], thinned)
    assert thinned[0].source == record.source
    np.testing.assert_array_equal(
        thinned[0].values, apply_keep_probabilities([record], keep, seed=3)[0].values
    )
    assert not np.isnan(record.values).any()
    norm = Normalizer(np.zeros(1), np.ones(1), np.zeros(1), np.ones(1))
    features = featurize(thinned[0], norm)
    np.testing.assert_array_equal(features["m"][:, 0], [1, 1, 0, 1])
    np.testing.assert_array_equal(features["x"][:, 0], [10, 20, 20, 40])
    np.testing.assert_array_equal(features["delta"][:, 0], [0, 1, 2, 4])
    # Appending a different distribution cannot change the probabilities applied to the stay.
    extra = record.with_values(np.full_like(record.values, np.nan))
    np.testing.assert_array_equal(
        apply_keep_probabilities([record, extra], keep, seed=3)[0].values, thinned[0].values
    )


def test_historical_thinning_keeps_its_original_rng_and_test_rate_behavior(records):
    source = [r for r in records if r.source == "hospital1"]
    target = [r for r in records if r.source == "hospital2"]
    a, b = measurement_rates(source), measurement_rates(target)
    keep = np.where(a > b, b / np.maximum(a, 1e-12), 1.0)
    rng = np.random.default_rng(2)
    expected = [
        np.where((~np.isnan(r.values)) & (rng.random(r.values.shape) > keep), np.nan, r.values)
        for r in source
    ]
    legacy, _ = perturb_sets(
        {}, {"test_hospital1": source, "test_hospital2": target}, None, "thin", None, 2
    )
    for direct, via_eval, old in zip(
        thin_to_rates(source, b, 2), legacy["test_hospital1_thinned"], expected, strict=True
    ):
        np.testing.assert_array_equal(direct.values, old)
        np.testing.assert_array_equal(via_eval.values, old)


@pytest.mark.parametrize("condition", ["recorded", "uniform", "marginal"])
@pytest.mark.parametrize("design", ["augment", "consistency"])
def test_training_thinning_rejects_other_training_designs(condition, design, tmp_path, monkeypatch):
    cfg = load_config(
        paths.CONFIG_DIR / "experiment" / "sepsis_gru.yaml",
        [f"training_thinning.condition={condition}"],
    )
    assert train.run_name(cfg) == f"physionet2019_gru_all_thinning-{condition}-thin0_seed0"
    cfg["run_name"] = "custom"
    assert train.run_name(cfg) == f"custom_thinning-{condition}-thin0_seed0"
    cfg["train"][design] = {"p_max": 0.3, "weight": 1}
    monkeypatch.setattr(train, "OUTPUT_DIR", tmp_path)

    # Even the recorded comparison arm cannot use E8/E10 or claim an existing run name.
    error = "training_thinning cannot be combined"
    with pytest.raises(ValueError, match=error):
        train.run_name(cfg)
    with pytest.raises(ValueError, match=error):
        train.train(cfg)
    assert not list(tmp_path.iterdir())


def test_training_thinning_validation_only_and_legacy_compatibility(
    sepsis_training_data, monkeypatch
):
    # Use unmodified training and validation records as the reference for every arm.
    cfg, _, _ = sepsis_training_data
    recorded = experiment.load_data(cfg)
    norm = Normalizer.fit(recorded["train"]).to_dict()
    assert train.run_name(cfg) == "physionet2019_gru_all_seed0"
    real_fit = train.fit_training_thinning
    real_predict = train.predict
    real_make_loader = train.make_loader
    real_build = train.build_model
    validations = []
    policy_fits = []
    training_inputs = []
    initial_parameters = []

    # Observe the real training and validation paths rather than replacing model behavior.
    def validation(model, records, normalizer, *args, **kwargs):
        check_only_removed(recorded["val"], records)
        for original, actual in zip(recorded["val"], records, strict=True):
            np.testing.assert_array_equal(original.values, actual.values)
        assert normalizer.to_dict() == norm
        validations.append(len(records))
        return real_predict(model, records, normalizer, *args, **kwargs)

    def fit(cfg, source):
        policy_fits.append(cfg["training_thinning"]["condition"])
        return real_fit(cfg, source)

    def make_loader(records, normalizer, *args, **kwargs):
        check_only_removed(recorded["train"], records)
        assert normalizer.to_dict() == norm
        training_inputs.append(records)
        return real_make_loader(records, normalizer, *args, **kwargs)

    def unexpected_test_score(*args, **kwargs):
        pytest.fail("test scoring is disabled in the smoke test")

    def build(*args, **kwargs):
        model = real_build(*args, **kwargs)
        initial_parameters.append(
            {key: tensor.clone() for key, tensor in model.state_dict().items()}
        )
        return model

    # Run the legacy entry point and all three training conditions without test scoring.
    monkeypatch.setattr(train, "predict", validation)
    monkeypatch.setattr(train, "fit_training_thinning", fit)
    monkeypatch.setattr(train, "make_loader", make_loader)
    monkeypatch.setattr(train, "build_model", build)
    monkeypatch.setattr(train, "score_predictions", unexpected_test_score)
    frozen = []
    for condition in (None, "recorded", "uniform", "marginal"):
        run_cfg = cfg | {"training_thinning": {"condition": condition} if condition else None}
        run_dir = train.OUTPUT_DIR / train.run_name(run_cfg)
        metrics = train.train(run_cfg)

        # Check that the saved policy and normalizer describe the actual model inputs.
        assert set(metrics) == {"val_auroc", "epochs"}
        assert metrics["epochs"] == 1
        assert (run_dir / "model.pt").is_file()
        assert not list((run_dir / "predictions").iterdir())
        assert json.loads((run_dir / "normalizer.json").read_text()) == norm
        saved = yaml.safe_load((run_dir / "config.yaml").read_text())
        keep = saved["training_thinning"]["train_keep_probabilities"] if condition else None
        expected = (
            recorded["train"]
            if keep is None
            else apply_keep_probabilities(recorded["train"], np.asarray(keep), seed=0)
        )
        for actual, want in zip(training_inputs[-1], expected, strict=True):
            np.testing.assert_array_equal(actual.values, want.values)

        # An attempted rerun must not touch the already saved checkpoint.
        if condition:
            policy = saved["training_thinning"]
            frozen.append(policy["marginal_keep_probabilities"])
            before_count = sum(record.n_observed for record in recorded["train"])
            after_count = sum(record.n_observed for record in training_inputs[-1])
            assert policy["train_observed_before"] == before_count
            assert policy["train_observed_after"] == after_count
            assert (
                policy["realized_train_removal_fraction"]
                == (before_count - after_count) / before_count
            )
            if condition == "recorded":
                assert policy["realized_train_removal_fraction"] == 0
            before = (run_dir / "model.pt").read_bytes()
            with pytest.raises(FileExistsError):
                train.train(run_cfg)
            assert (run_dir / "model.pt").read_bytes() == before
        else:
            assert saved["training_thinning"] is None

    # Confirm shared calibration and validation, and that all runs are visible to the collector.
    assert frozen[0] == frozen[1] == frozen[2]
    assert policy_fits == ["recorded", "uniform", "marginal"]
    assert validations == [len(recorded["val"])] * 4
    for state in initial_parameters[1:]:
        torch.testing.assert_close(state, initial_parameters[0], rtol=0, atol=0)
    collect = runpy.run_path(str(paths.REPO_ROOT / "scripts" / "collect_results.py"))["collect"]
    assert len(collect(train.OUTPUT_DIR)) == 4


def test_training_thinning_exports_recorded_and_frozen_test_conditions(
    sepsis_training_data, monkeypatch
):
    cfg, _, _ = sepsis_training_data
    # The uniform training arm must still use the marginal policy for the stress test.
    cfg["training_thinning"] = {"condition": "uniform", "seed": 0, "test_seed": 1}
    cfg["eval"]["test"] = True
    recorded = experiment.load_data(cfg)
    keep = training_thinning.fit_training_thinning(cfg, recorded["train"])[
        "marginal_keep_probabilities"
    ]
    frozen_key = "test_hospital1_frozen_thin_seed1"
    test_sets = {
        "test_hospital1": recorded["test_hospital1"],
        "test_hospital2": recorded["test_hospital2"],
        frozen_key: apply_keep_probabilities(recorded["test_hospital1"], np.asarray(keep), seed=1),
    }
    calls = iter([recorded["val"], *test_sets.values()])
    actual_predict = train.predict

    # Compare actual prediction inputs with the recorded or independently thinned records.
    def predict(model, records, *args, **kwargs):
        expected = next(calls)
        check_only_removed(expected, records)
        for actual, want in zip(records, expected, strict=True):
            np.testing.assert_array_equal(actual.values, want.values)
        return actual_predict(model, records, *args, **kwargs)

    # Stub the metric to isolate prediction export and result collection from metric computation.
    monkeypatch.setattr(train, "predict", predict)
    monkeypatch.setattr(
        train, "score_predictions", lambda *args, **kwargs: {"pre_onset/auroc": {"value": 0.5}}
    )
    metrics = train.train(cfg)

    # All three conditions must reach both the prediction directory and the collector.
    assert set(metrics) == {"val_auroc", "epochs", *test_sets}
    run_dir = train.OUTPUT_DIR / train.run_name(cfg)
    assert {path.stem for path in (run_dir / "predictions").glob("*.parquet")} == set(test_sets)
    collect = runpy.run_path(str(paths.REPO_ROOT / "scripts" / "collect_results.py"))["collect"]
    assert set(collect(train.OUTPUT_DIR)["test_set"]) == set(test_sets)
