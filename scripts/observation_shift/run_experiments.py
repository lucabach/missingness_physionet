"""Plan, train, or compare the fixed nine-run sepsis observation-shift experiment."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from pickle import UnpicklingError

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = Path("configs/experiment/sepsis_gru.yaml")
OUTPUTS = Path("outputs/observation_shift_training")
RESULT = Path("results/observation_shift/training_conditions.csv")
COMPARISON = Path("scripts/observation_shift/compare_training_conditions.py")
GIT_SHA = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


def experiment_matrix(root: Path) -> list[tuple[Path, list[str], dict]]:
    """Resolve each config with the same overrides that the training CLI will receive."""
    from missingness.config import load_config
    from missingness.train import run_name

    runs = []
    for condition in ("recorded", "uniform", "marginal"):
        for seed in (0, 1, 2):
            overrides = [
                "model.name=gru",
                "inputs=all",
                "split_seed=0",
                f"seed={seed}",
                f"training_thinning.condition={condition}",
                "training_thinning.seed=0",
                "training_thinning.test_seed=0",
                "eval.test=true",
            ]
            config = load_config(root / EXPERIMENT, overrides)
            runs.append((root / OUTPUTS / run_name(config), overrides, config))
    return runs


def git_revision(root: Path) -> tuple[str, bool]:
    """Read provenance without refreshing the Git index on disk."""
    try:
        git = ["git", "--no-optional-locks"]
        revision = subprocess.run(
            [*git, "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip()
        status = subprocess.run(
            [*git, "status", "--porcelain", "--untracked-files=normal"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return "unknown", False
    return (revision if GIT_SHA.fullmatch(revision) else "unknown"), bool(status)


def validate_run(run: Path, config: dict, revision: str | None) -> tuple[str, dict, dict]:
    """Check saved provenance, protocol and artifacts before accepting a completed run."""
    import torch
    import yaml
    from compare_training_conditions import TRAINING_ONLY_POLICY_KEYS, load_predictions

    from missingness.eval.metrics import METRICS
    from missingness.models import build_model

    try:
        saved = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        saved_revision = saved.pop("git_commit")
        if not GIT_SHA.fullmatch(saved_revision) or (
            revision is not None and saved_revision != revision
        ):
            raise ValueError(f"incompatible Git revision: {saved_revision}; expected {revision}")

        policy = saved["training_thinning"]
        requested = config["training_thinning"]
        # Training replaces the requested options with a resolved policy and budget metadata.
        saved["training_thinning"] = {key: policy[key] for key in requested}
        if saved != config:
            raise ValueError("saved configuration does not match the requested protocol")
        n_vars = len(config["data"]["variables"])
        n_static = len(config["data"]["static"])
        if (
            policy["dataset"] != config["data"]["name"]
            or policy["split"] != "train"
            or policy["split_seed"] != config["split_seed"]
            or policy["max_hour"] != config["data"]["max_hour"]
            or policy["source"]["hospital"] != "hospital1"
            or policy["target"]["hospital"] != "hospital2"
            or policy["variables"] != config["data"]["variables"]
        ):
            raise ValueError("incompatible thinning-policy calibration metadata")
        for key in ("marginal_keep_probabilities", "train_keep_probabilities"):
            probabilities = policy[key]
            if len(probabilities) != n_vars or not all(0 <= p <= 1 for p in probabilities):
                raise ValueError(f"invalid {key}")
        before, after = policy["train_observed_before"], policy["train_observed_after"]
        if (
            type(before) is not int
            or type(after) is not int
            or not 0 <= after <= before
            or before == 0
            or not 0 <= policy["expected_train_removal_fraction"] <= 1
            or not math.isclose(
                policy["realized_train_removal_fraction"], (before - after) / before
            )
            or (requested["condition"] == "recorded" and before != after)
        ):
            raise ValueError("invalid realized training-deletion budget")

        # Metrics are written last. Also check each artifact rather than treating it as a sentinel.
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        if (
            type(metrics["epochs"]) is not int
            or not 1 <= metrics["epochs"] <= config["train"]["epochs"]
            or not 0 <= metrics["val_auroc"] <= 1
        ):
            raise ValueError("invalid completed training metrics")
        test_seed = requested["test_seed"]
        for test_set in (
            "test_hospital1",
            "test_hospital2",
            f"test_hospital1_frozen_thin_seed{test_seed}",
        ):
            for subset in ("all", "pre_onset", "pre_onset_excl_positive_at_start"):
                for metric in METRICS:
                    result = metrics[test_set][f"{subset}/{metric}"]
                    if (
                        not -1e-12 <= result["value"] <= 1 + 1e-12
                        or not -1e-12 <= result["lo"] <= result["hi"] <= 1 + 1e-12
                        or not 1 <= result["n_boot"] <= config["eval"]["n_boot"]
                    ):
                        raise ValueError(f"invalid {test_set} {subset}/{metric} metrics")
            if not load_predictions(run, test_set)["score"].between(0, 1).all():
                raise ValueError(f"invalid probabilities in {test_set} predictions")

        normalizer = json.loads((run / "normalizer.json").read_text(encoding="utf-8"))
        for prefix, size in (("", n_vars), ("static_", n_static)):
            mean, std = normalizer[f"{prefix}mean"], normalizer[f"{prefix}std"]
            if (
                len(mean) != size
                or len(std) != size
                or not all(math.isfinite(x) for x in mean)
                or not all(math.isfinite(x) and x > 0 for x in std)
            ):
                raise ValueError("invalid normalizer")

        model = build_model(config["model"], n_vars, n_static, config["inputs"])
        state = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        if not all(torch.isfinite(tensor).all() for tensor in state.values()):
            raise ValueError("checkpoint contains non-finite parameters")
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        EOFError,
        AttributeError,
        UnpicklingError,
        yaml.YAMLError,
    ) as exc:
        raise ValueError(f"{run}: incomplete or incompatible run: {exc}") from exc

    common_policy = {k: v for k, v in policy.items() if k not in TRAINING_ONLY_POLICY_KEYS}
    return saved_revision, common_policy, normalizer


def main(argv: list[str] | None = None) -> int:
    """Run one phase; never replace or repair existing outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="phase", required=True)
    subparsers.add_parser("plan", help="show the resolved matrix without writing files")
    subparsers.add_parser("train", help="train missing runs sequentially")
    subparsers.add_parser("compare", help="compare the nine completed runs")
    args = parser.parse_args(argv)
    runs = experiment_matrix(ROOT)
    if args.phase == "plan":
        revision, dirty = git_revision(ROOT)
        print(f"Git revision: {revision}{'-dirty' if dirty else ''}")
        print(f"Experiment: {EXPERIMENT}\nData: {ROOT / 'data'}\nComparison: {ROOT / RESULT}")
        for path, overrides, _ in runs:
            print(f"{path.name}\n  Output: {path}\n  Overrides: {' '.join(overrides)}")
        print("Resolved configuration (first run; other runs vary by condition and model seed):")
        print(json.dumps(runs[0][2], indent=2))
        return 0

    revision = None
    if args.phase == "train":
        revision, dirty = git_revision(ROOT)
        if revision == "unknown" or dirty:
            parser.error(
                f"training requires a known, clean Git revision; got {revision}"
                f"{'-dirty' if dirty else ''}"
            )
        data = ROOT / "data/processed/physionet2019/timeseries.parquet"
        if not data.is_file():
            parser.error(f"required processed data does not exist: {data}")

    completed = set()
    reference = None
    try:
        # Check every existing run before starting any new training.
        for path, _, config in runs:
            if args.phase == "compare" or path.exists() or path.is_symlink():
                artifacts = validate_run(path, config, revision)
                if reference is not None and artifacts != reference:
                    raise ValueError(f"{path}: runs disagree on Git revision, policy or normalizer")
                reference = artifacts
                completed.add(path)

        if args.phase == "compare":
            command = [
                sys.executable,
                str(COMPARISON),
                "--outputs",
                str(ROOT / OUTPUTS),
                "--out",
                str(ROOT / RESULT),
                "--n-boot",
                "1000",
            ]
            subprocess.run(command, cwd=ROOT, check=True)
            return 0

        env = os.environ | {
            "MISSINGNESS_DATA_DIR": str(ROOT / "data"),
            "MISSINGNESS_OUTPUT_DIR": str(ROOT / OUTPUTS),
        }
        started = time.monotonic()
        trained = 0
        for path, overrides, config in runs:
            if path in completed:
                print(f"Skip complete run: {path.name}", flush=True)
                continue
            print(f"Train: {path.name}", flush=True)
            command = [sys.executable, "-u", "-m", "missingness.train", str(EXPERIMENT), *overrides]
            subprocess.run(command, cwd=ROOT, env=env, check=True)
            artifacts = validate_run(path, config, revision)
            if reference is not None and artifacts != reference:
                raise ValueError(f"{path}: runs disagree on Git revision, policy or normalizer")
            reference = artifacts
            trained += 1
        elapsed = time.monotonic() - started
        print(f"Finished: {trained} trained, {len(completed)} skipped ({elapsed:.1f}s).")
        return 0
    except subprocess.CalledProcessError as exc:
        print(f"{args.phase} stopped: child exited with status {exc.returncode}", file=sys.stderr)
        return exc.returncode if exc.returncode > 0 else 128 - exc.returncode
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    # Importing the project for a plan should not create bytecode files.
    sys.dont_write_bytecode = True
    raise SystemExit(main())
