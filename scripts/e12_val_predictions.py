"""E12: write the validation predictions of a trained run (thresholds are set on these).

    python scripts/e12_val_predictions.py outputs/<run> [outputs/<run> ...]

Writes outputs/<run>/predictions/val.parquet (skipped if it exists). The thresholds of E12
(alarm at 80% sensitivity, best utility, best Event 1) are chosen on the hospital-1
validation set, never on a test set (plan 2026-12-23/21-30-MetricsBeyondAuroc).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from missingness.data.preprocessing import Normalizer
from missingness.data.views import feature_kwargs
from missingness.experiment import load_data, predict, with_pattern_drop
from missingness.models import build_model
from missingness.utils import get_device


def write_val(run_dir: Path) -> Path:
    """Predict the run's validation records with its saved checkpoint."""
    out = run_dir / "predictions" / "val.parquet"
    if out.exists():
        return out
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    device = get_device()
    norm = Normalizer.from_dict(json.loads((run_dir / "normalizer.json").read_text()))
    model = build_model(cfg["model"], len(norm.mean), len(norm.static_mean), cfg["inputs"])
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device, weights_only=True))
    model = with_pattern_drop(model.to(device), cfg)
    sets = load_data(cfg)
    pred = predict(
        model, sets["val"], norm, cfg["data"]["task"], device, features=feature_kwargs(cfg)
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", type=Path, nargs="+")
    for run in ap.parse_args().runs:
        print(write_val(run))


if __name__ == "__main__":
    main()
