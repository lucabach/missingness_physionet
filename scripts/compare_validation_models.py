"""Compare the six seed-0, full-input checkpoints at the first D20 tuning setting.

Run after training both tasks. Writes aggregate validation metrics and paired AUROC
differences against the Transformer to results/validation_models.csv.
"""

import json

import pandas as pd
import torch
import yaml

from missingness.data.preprocessing import Normalizer
from missingness.eval.metrics import auprc, auroc, bootstrap_diff
from missingness.experiment import eval_subsets, load_data, predict
from missingness.models import build_model
from missingness.paths import OUTPUT_DIR, REPO_ROOT
from missingness.utils import get_device

MODELS = ("transformer", "gru", "grud", "odernn", "lstm", "tcn")


def compare(task: str) -> list[dict]:
    rows = []
    device = get_device()
    for name in MODELS:
        run = OUTPUT_DIR / f"tune_{task}_{name}_all_h64_lr1.0e-3_wd0.0"
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        protocol = {key: cfg[key] for key in ("data", "train", "split_seed", "seed", "inputs")}
        if name == "transformer":
            reference_protocol = protocol
            validation = load_data(cfg)["val"]
        if protocol != reference_protocol or cfg["model"]["hidden_size"] != 64:
            raise ValueError(f"training settings differ for {run.name}")
        norm = Normalizer.from_dict(json.loads((run / "normalizer.json").read_text()))
        model = build_model(cfg["model"], len(norm.mean), len(norm.static_mean), cfg["inputs"])
        model.load_state_dict(torch.load(run / "model.pt", map_location="cpu", weights_only=True))
        frame = predict(model.to(device), validation, norm, cfg["data"]["task"], device)
        if name == "transformer":
            reference = frame
            subsets = eval_subsets(frame, cfg["data"]["task"])
        keys = ["patient_id", "hour", "label"]
        if not frame[keys].equals(reference[keys]):
            raise ValueError(f"validation patients, hours or labels differ for {run.name}")
        metrics = json.loads((run / "metrics.json").read_text())
        if abs(auroc(frame.label, frame.score) - metrics["val_auroc"]) > 1e-5:
            raise ValueError(f"checkpoint does not reproduce saved validation AUROC for {run.name}")
        for subset, keep in subsets.items():
            sample = frame[keep]
            row = {
                "task": task,
                "subset": subset,
                "model": name,
                "training_commit": cfg["git_commit"],
                "epochs": metrics["epochs"],
                "n_patients": sample.patient_id.nunique(),
                "n_predictions": len(sample),
                "auroc": auroc(sample.label, sample.score),
                "auprc": auprc(sample.label, sample.score),
            }
            if name != "transformer":
                diff = bootstrap_diff(
                    sample.label, sample.score, reference.score[keep], sample.patient_id
                )
                row.update(delta_auroc=diff["value"], ci_low=diff["lo"], ci_high=diff["hi"])
            rows.append(row)
    return rows


if __name__ == "__main__":
    rows = compare("mortality") + compare("sepsis")
    pd.DataFrame(rows).to_csv(REPO_ROOT / "results" / "validation_models.csv", index=False)
