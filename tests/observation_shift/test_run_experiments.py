"""Exercise the launcher on temporary outputs without starting training."""

import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
import torch
import yaml

from missingness.models import build_model

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path("scripts/observation_shift/run_experiments.py")
EXPERIMENT = Path("configs/experiment/sepsis_gru.yaml")
OUTPUTS = Path("outputs/observation_shift_training")
REVISION = "a" * 40
TEST_SETS = ("test_hospital1", "test_hospital2", "test_hospital1_frozen_thin_seed0")


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str((ROOT / SCRIPT).parent))
    main = runpy.run_path(str(ROOT / SCRIPT))["main"]
    # Resolve the real tuned configuration, but keep every run output in tmp_path.
    (tmp_path / EXPERIMENT).parent.mkdir(parents=True)
    shutil.copyfile(ROOT / EXPERIMENT, tmp_path / EXPERIMENT)
    data = tmp_path / "data/processed/physionet2019/timeseries.parquet"
    data.parent.mkdir(parents=True)
    data.touch()
    scope = main.__globals__
    monkeypatch.setitem(scope, "ROOT", tmp_path)
    monkeypatch.setitem(scope, "git_revision", Mock(return_value=(REVISION, False)))
    return scope


def save_run(path, config, revision=REVISION):
    """Write the same artifact types and schema as a completed training run."""
    n_vars = len(config["data"]["variables"])
    n_static = len(config["data"]["static"])
    options = config["training_thinning"]
    recorded = options["condition"] == "recorded"
    policy = {
        **options,
        "dataset": "physionet2019",
        "split": "train",
        "split_seed": 0,
        "max_hour": 59,
        "source": {"hospital": "hospital1"},
        "target": {"hospital": "hospital2"},
        "variables": config["data"]["variables"],
        "marginal_keep_probabilities": [0.8] * n_vars,
        "train_keep_probabilities": [1.0 if recorded else 0.8] * n_vars,
        "expected_train_removal_fraction": 0.0 if recorded else 0.2,
        "train_observed_before": 100,
        "train_observed_after": 100 if recorded else 80,
        "realized_train_removal_fraction": 0.0 if recorded else 0.2,
    }
    (path / "predictions").mkdir(parents=True)
    (path / "config.yaml").write_text(
        yaml.safe_dump({**config, "git_commit": revision, "training_thinning": policy}),
        encoding="utf-8",
    )
    (path / "normalizer.json").write_text(
        json.dumps(
            {
                "mean": [0.0] * n_vars,
                "std": [1.0] * n_vars,
                "static_mean": [0.0] * n_static,
                "static_std": [1.0] * n_static,
            }
        ),
        encoding="utf-8",
    )
    torch.save(
        build_model(config["model"], n_vars, n_static, config["inputs"]).state_dict(),
        path / "model.pt",
    )
    scores = {
        f"{subset}/{metric}": {"value": 1.0, "lo": 1.0, "hi": 1.0, "n_boot": 10}
        for subset in ("all", "pre_onset", "pre_onset_excl_positive_at_start")
        for metric in ("auroc", "auprc")
    }
    predictions = pd.DataFrame(
        {"patient_id": [1, 2], "hour": [0, 0], "label": [0, 1], "score": [0.2, 0.8]}
    )
    for test_set in TEST_SETS:
        predictions.to_parquet(path / "predictions" / f"{test_set}.parquet", index=False)
    (path / "metrics.json").write_text(
        json.dumps({"epochs": 1, "val_auroc": 0.8, **dict.fromkeys(TEST_SETS, scores)}),
        encoding="utf-8",
    )


def test_plan_prints_exact_matrix_without_writing(launcher, tmp_path, monkeypatch, capsys):
    child = Mock()
    monkeypatch.setattr(subprocess, "run", child)
    initial_files = sorted(tmp_path.rglob("*"))
    assert launcher["main"](["plan"]) == 0
    output = capsys.readouterr().out
    assert f"Git revision: {REVISION}" in output
    prefix = "physionet2019_gru_all_thinning-"
    names = [line for line in output.splitlines() if line.startswith(prefix)]
    assert names == [
        f"{prefix}{condition}-thin0_seed{seed}"
        for condition in ("recorded", "uniform", "marginal")
        for seed in range(3)
    ]
    for name in names:
        assert str(tmp_path / OUTPUTS / name) in output
    first_config = json.loads(output.split("model seed):\n")[1])
    assert first_config["seed"] == first_config["split_seed"] == 0
    assert first_config["model"]["name"] == "gru"
    assert first_config["model"]["hidden_size"] == 64
    assert first_config["eval"]["test"] is True
    assert first_config["training_thinning"] == {"condition": "recorded", "seed": 0, "test_seed": 0}
    assert sorted(tmp_path.rglob("*")) == initial_files
    child.assert_not_called()


def test_resume_and_compare(launcher, tmp_path, monkeypatch, capsys):
    runs = launcher["experiment_matrix"](tmp_path)
    existing, _, config = runs[0]
    save_run(existing, config)
    original_metrics = (existing / "metrics.json").read_bytes()
    pending = iter(runs[1:])

    def launch_training(command, *, cwd, env, check):
        path, overrides, config = next(pending)
        assert command == [
            sys.executable,
            "-u",
            "-m",
            "missingness.train",
            str(EXPERIMENT),
            *overrides,
        ]
        assert cwd == tmp_path and check is True
        assert env["MISSINGNESS_DATA_DIR"] == str(tmp_path / "data")
        assert env["MISSINGNESS_OUTPUT_DIR"] == str(tmp_path / OUTPUTS)
        assert config["training_thinning"]["seed"] == config["training_thinning"]["test_seed"] == 0
        assert config["split_seed"] == 0 and config["eval"]["test"] is True
        save_run(path, config)

    child = Mock(side_effect=launch_training)
    monkeypatch.setattr(subprocess, "run", child)
    assert launcher["main"](["train"]) == 0
    assert child.call_count == 8
    assert (existing / "metrics.json").read_bytes() == original_metrics
    assert "8 trained, 1 skipped" in capsys.readouterr().out
    child.reset_mock(side_effect=True)
    assert launcher["main"](["train"]) == 0
    child.assert_not_called()
    assert "0 trained, 9 skipped" in capsys.readouterr().out

    assert launcher["main"](["compare"]) == 0
    child.assert_called_once_with(
        [
            sys.executable,
            str(SCRIPT.with_name("compare_training_conditions.py")),
            "--outputs",
            str(tmp_path / OUTPUTS),
            "--out",
            str(tmp_path / "results/observation_shift/training_conditions.csv"),
            "--n-boot",
            "1000",
        ],
        cwd=tmp_path,
        check=True,
    )


@pytest.mark.parametrize(
    ("problem", "error"),
    [
        ("revision", "incompatible Git revision"),
        ("config", "saved configuration does not match"),
        ("predictions", "test_hospital2.parquet"),
        ("checkpoint", "model.pt"),
        ("normalizer", "invalid normalizer"),
        ("metrics", "invalid completed training metrics"),
    ],
    ids=("rev", "cfg", "pred", "ckpt", "norm", "metrics"),
)
def test_bad_run(launcher, tmp_path, monkeypatch, capsys, problem, error):
    # An invalid last run must stop the batch before any earlier missing run is launched.
    path, _, config = launcher["experiment_matrix"](tmp_path)[-1]
    wrong_config = {**config, "split_seed": 1} if problem == "config" else config
    save_run(path, wrong_config, revision="b" * 40 if problem == "revision" else REVISION)
    if problem == "predictions":
        (path / "predictions/test_hospital2.parquet").unlink()
    elif problem == "checkpoint":
        (path / "model.pt").unlink()
    elif problem == "normalizer":
        (path / "normalizer.json").write_text('{"mean": [], "std": []}')
    elif problem == "metrics":
        (path / "metrics.json").write_text('{"epochs": 0, "val_auroc": 0.8}')
    child = Mock()
    monkeypatch.setattr(subprocess, "run", child)
    with pytest.raises(SystemExit, match="2"):
        launcher["main"](["train"])
    assert error in capsys.readouterr().err
    assert path.is_dir()
    child.assert_not_called()


@pytest.mark.parametrize(("revision", "dirty"), [("unknown", False), (REVISION, True)])
def test_train_rejects_unverifiable_provenance(launcher, monkeypatch, capsys, revision, dirty):
    launcher["git_revision"].return_value = revision, dirty
    child = Mock()
    monkeypatch.setattr(subprocess, "run", child)
    with pytest.raises(SystemExit, match="2"):
        launcher["main"](["train"])
    assert "known, clean Git revision" in capsys.readouterr().err
    child.assert_not_called()


def test_compare_requires_complete_matrix_and_training_propagates_failure(
    launcher, monkeypatch, capsys
):
    child = Mock(side_effect=subprocess.CalledProcessError(17, "train"))
    monkeypatch.setattr(subprocess, "run", child)
    with pytest.raises(SystemExit, match="2"):
        launcher["main"](["compare"])
    assert "incomplete or incompatible run" in capsys.readouterr().err
    child.assert_not_called()
    assert launcher["main"](["train"]) == 17
    assert child.call_count == 1
    assert "child exited with status 17" in capsys.readouterr().err
