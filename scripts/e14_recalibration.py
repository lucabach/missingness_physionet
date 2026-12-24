"""E14: does a simple fix undo the alarm and calibration loss under thinning? (N2)

    python scripts/e14_recalibration.py predict outputs/physionet2019_*_all_seed[0-2]
    python scripts/e14_recalibration.py score [--outputs outputs]

``predict`` writes, per run, the hospital-1 validation set thinned to hospital-2 rates (the same
target rates as the thinned test set, thinning seeds 0-2), with clean values and only m and
delta thinned (channel pattern): predictions/val_thinned_chpattern_seed<t>.parquet.

``score`` compares, on the thinned hospital-1 test set, three ways to set the alarm:
- ``none``: the clean-validation threshold (80% sensitivity), as in E12;
- ``label_free``: the threshold that gives the thinned validation set the clean validation
  set's alarm rate (needs only unlabelled records at the new rates);
- ``recalibrated``: logistic recalibration (intercept and slope on the logit) fitted on the
  thinned validation set with its labels, then the clean-validation threshold.
Everything is fitted on validation data; the test set only scores. Rules E14.1-E14.3 in plan
`docs/plans/2026-12-24/12-40-ArchitectureEvidenceAndRecalibration/plan.md`.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression

from missingness.data.preprocessing import Normalizer
from missingness.data.views import feature_kwargs
from missingness.experiment import load_data, predict, with_pattern_drop
from missingness.models import build_model
from missingness.paths import OUTPUT_DIR, REPO_ROOT
from missingness.perturb import check_only_removed, measurement_rates, thin_to_rates
from missingness.utils import get_device

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e12_metrics as e12  # noqa: E402

MODELS = ("gru", "grud", "odernn", "transformer", "tcn")
SEEDS = (0, 1, 2)
THIN_SEEDS = (0, 1, 2)
FIXES = ("clean", "none", "label_free", "recalibrated")
OUT = REPO_ROOT / "results" / "recalibration"
EPS = 1e-6


def val_thinned_name(t: int) -> str:
    return f"val_thinned_chpattern_seed{t}.parquet"


def write_val_thinned(run: Path) -> None:
    """Thinned validation predictions of one run (skipped where they exist)."""
    todo = [t for t in THIN_SEEDS if not (run / "predictions" / val_thinned_name(t)).exists()]
    if not todo:
        return
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    device = get_device()
    norm = Normalizer.from_dict(json.loads((run / "normalizer.json").read_text()))
    model = build_model(cfg["model"], len(norm.mean), len(norm.static_mean), cfg["inputs"])
    model.load_state_dict(torch.load(run / "model.pt", map_location=device, weights_only=True))
    model = with_pattern_drop(model.to(device), cfg)
    sets = load_data(cfg)
    val, target = sets["val"], measurement_rates(sets["test_hospital2"])
    for t in todo:
        thinned = thin_to_rates(val, target, seed=t)
        check_only_removed(val, thinned)
        pred = predict(
            model, val, norm, cfg["data"]["task"], device, features=feature_kwargs(cfg),
            pattern_records=thinned, pattern_keys=("m", "delta"),
        )  # fmt: skip
        pred.to_parquet(run / "predictions" / val_thinned_name(t), index=False)
        print(f"done -> {run / 'predictions' / val_thinned_name(t)}")


def logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, EPS, 1 - EPS)
    return np.log(q / (1 - q))


def fit_recalibration(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Intercept a and slope b of P(y=1) = sigmoid(a + b * logit(p)), effectively unpenalised."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        fit = LogisticRegression(C=1e12, max_iter=1000).fit(logit(p)[:, None], y)
    return float(fit.intercept_[0]), float(fit.coef_[0, 0])


def apply_recalibration(p: np.ndarray, a: float, b: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(a + b * logit(p))))


def alarm_rate(frame: pd.DataFrame, tau: float) -> float:
    keep = e12.scored_rows(frame, "sepsis")
    return float((frame["score"].to_numpy()[keep] >= tau).mean())


def label_free_threshold(val_thin: pd.DataFrame, rate: float) -> float:
    """Threshold at which the thinned validation set alarms at ``rate`` (pre-onset hours)."""
    keep = e12.scored_rows(val_thin, "sepsis")
    return float(np.quantile(val_thin["score"].to_numpy()[keep], 1 - rate))


def run_settings(run: Path) -> dict[str, list[tuple[pd.DataFrame, dict]]]:
    """Per fix: the scored test frames (one per thinning seed) and their thresholds."""
    val = pd.read_parquet(run / "predictions" / "val.parquet")
    th = e12.thresholds(val, "sepsis")
    rate = alarm_rate(val, th["tau"])
    clean = e12.find_pred(run, e12.TASKS["sepsis"]["clean"][1], None)
    out = {"clean": [(clean, th)], "none": [], "label_free": [], "recalibrated": []}
    for t in THIN_SEEDS:
        test = e12.find_pred(run, "test_hospital1_thinned", f"thin_chpattern_seed{t}")
        vt = pd.read_parquet(run / "predictions" / val_thinned_name(t))
        out["none"].append((test, th))
        out["label_free"].append((test, th | {"tau": label_free_threshold(vt, rate)}))
        a, b = fit_recalibration(vt["label"].to_numpy(), vt["score"].to_numpy())
        rec = test.assign(score=apply_recalibration(test["score"].to_numpy(), a, b))
        out["recalibrated"].append((rec, th))
    return out


def model_rows(outputs: Path, model: str) -> list[dict]:
    """Mean over training seeds of each fix, and its change against clean with a paired
    95% patient interval (1000 resamples)."""
    runs = [outputs / f"physionet2019_{model}_all_seed{k}" for k in SEEDS]
    settings = [run_settings(r) for r in runs]
    sums = {
        f: [[e12.patient_sums(fr, "sepsis", th) for fr, th in s[f]] for s in settings]
        for f in FIXES
    }
    index = sums["clean"][0][0].index
    w = e12.boot_weights(len(index))
    rows = []
    for f in FIXES:
        per_seed = [
            {k: np.mean([e12.from_sums(g.loc[index].sum().to_dict())[k] for g in gs])
             for k in ("oe", "sensitivity", "ppv", "alarm_rate", "utility")}
            for gs in sums[f]
        ]  # fmt: skip
        row = {"model": model, "fix": f}
        row |= {k: float(np.mean([d[k] for d in per_seed])) for k in per_seed[0]}
        if f != "clean":
            flat = [g.loc[index] for gs in sums[f] for g in gs]
            base = [g.loc[index] for gs in sums["clean"] for g in gs]
            ci = e12.paired_change(base, flat, w)
            for k in ("oe", "sensitivity", "ppv", "alarm_rate", "utility"):
                row[f"d_{k}"] = row[k] - rows[0][k]
                row[f"d_{k}_lo"], row[f"d_{k}_hi"] = ci[k]
        rows.append(row)
    return rows


def verdict(table: pd.DataFrame) -> dict:
    """E14.1 (alarm loss undone) and E14.2 (O/E in 0.9-1.1) per fix and model."""
    out = {}
    for f in ("none", "label_free", "recalibrated"):
        sub = table[table["fix"] == f]
        undone = {
            r.model: bool(
                abs(r.d_sensitivity) <= 0.03 or r.d_sensitivity_lo <= 0 <= r.d_sensitivity_hi
            )
            for r in sub.itertuples()
        }
        calibrated = {r.model: bool(0.9 <= r.oe <= 1.1) for r in sub.itertuples()}
        out[f] = {"E14.1_alarm_loss_undone": undone, "E14.2_oe_in_0.9_1.1": calibrated}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("predict", "score"))
    ap.add_argument("runs", type=Path, nargs="*")
    ap.add_argument("--outputs", type=Path, default=OUTPUT_DIR)
    args = ap.parse_args()
    if args.mode == "predict":
        for run in args.runs:
            write_val_thinned(run)
        return
    table = pd.DataFrame([r for m in MODELS for r in model_rows(args.outputs, m)])
    OUT.mkdir(parents=True, exist_ok=True)
    table.round(5).to_csv(OUT / "e14_fixes.csv", index=False)
    (OUT / "e14_verdict.json").write_text(json.dumps(verdict(table), indent=2))
    print(table[["model", "fix", "oe", "sensitivity", "ppv", "alarm_rate", "utility"]].round(3))


if __name__ == "__main__":
    main()
