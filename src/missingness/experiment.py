"""Shared plumbing for train.py and evaluate.py: load data, split, predict, score."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from missingness.data.dataset import TimeSeriesDataset, collate
from missingness.data.preprocessing import Normalizer
from missingness.data.records import PatientRecord, load_processed
from missingness.data.splits import load_splits, make_splits, select
from missingness.data.synthetic import make_synthetic
from missingness.eval.metrics import bootstrap_ci, pre_onset_mask
from missingness.perturb.invariants import check_only_removed
from missingness.perturb.planted import apply_rule


def load_data(cfg: dict, apply_planted: bool = True) -> dict[str, list[PatientRecord]]:
    """Return named record sets: train, val, and one or more test sets.

    If the config has a ``planted`` block (experiment E5: variable, q1, q0; or a busy-hour
    rule, ``planted.rule``, for the L3 calibration), the planted rule is applied to every set,
    train, validation and test alike.

    PhysioNet 2019: train/val come from ``data.train_source``; test sets are
    ``test_hospital1`` and ``test_hospital2`` (the test split of each hospital).
    PhysioNet 2012 and synthetic data: a single ``test`` set.
    """
    data_cfg = cfg["data"]
    seed = cfg.get("split_seed", 0)
    if data_cfg["name"] == "synthetic":
        records = make_synthetic(task=data_cfg["task"], seed=seed, **data_cfg.get("kwargs", {}))
        splits = make_splits(records, seed=seed)
    else:
        records = load_processed(data_cfg)
        splits = load_splits(data_cfg["name"], seed)

    train_source = data_cfg.get("train_source")
    sets = {
        "train": select(records, splits["train"], train_source),
        "val": select(records, splits["val"], train_source),
    }
    sources = data_cfg.get("test_sources")
    if sources:
        for s in sources:
            sets[f"test_{s}"] = select(records, splits["test"], s)
    else:
        sets["test"] = select(records, splits["test"])
    return with_planted(cfg, sets) if apply_planted else sets


def with_planted(cfg: dict, sets: dict[str, list[PatientRecord]]) -> dict[str, list[PatientRecord]]:
    """Apply the config's ``planted`` rule (E5) to every set; unchanged if there is none.

    ``sets`` must be the full output of ``load_data`` (train, val, tests, in that order): the
    seed of each set depends on its position, so evaluation rebuilds the same test sets.
    Each planted set is checked with ``check_only_removed`` (invariant 2).
    """
    planted = cfg.get("planted")
    if not planted:
        return sets
    variables = cfg["data"].get("variables", [])
    seed = planted.get("seed", 0)
    out = {}
    for k, (name, recs) in enumerate(sets.items()):
        out[name] = apply_rule(planted, recs, variables, seed=seed + k)
        check_only_removed(recs, out[name])
    return out


def with_pattern_drop(model: nn.Module, cfg: dict) -> nn.Module:
    """Hide the measurement pattern of the variables in ``cfg['pattern_drop']`` from the model.

    Label-construction check (SOFA): the model keeps the forward-filled values of these
    variables but sees their mask as always 1 and their time gaps as 0, a constant that carries
    no timing. This is an input ablation like ``inputs=values``, not a perturbation of the
    data: the records and the derived m and delta are unchanged. Applied as a forward
    pre-hook, so checkpoints keep the plain model's keys.
    """
    names = cfg.get("pattern_drop")
    if not names:
        return model
    variables = list(cfg["data"].get("variables") or [])
    unknown = [v for v in names if v not in variables]
    if unknown:
        raise KeyError(f"pattern_drop: unknown variables {unknown}")
    idx = torch.tensor([variables.index(v) for v in names])

    def hook(module: nn.Module, args: tuple) -> tuple:
        batch = dict(args[0])
        m, delta = batch["m"].clone(), batch["delta"].clone()
        m[..., idx.to(m.device)] = 1.0
        delta[..., idx.to(delta.device)] = 0.0
        batch.update(m=m, delta=delta)
        return (batch, *args[1:])

    model.register_forward_pre_hook(hook)
    return model


def make_loader(
    records: list[PatientRecord],
    norm: Normalizer,
    task: str,
    batch_size: int,
    shuffle: bool,
    features: dict | None = None,
    pattern_records: list[PatientRecord] | None = None,
    pattern_keys: tuple[str, ...] = ("m", "delta"),
    pattern_as_alt: bool = False,
) -> DataLoader:
    ds = TimeSeriesDataset(
        records, norm, task, features, pattern_records, pattern_keys, pattern_as_alt
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.no_grad()
def predict(
    model: nn.Module,
    records: list[PatientRecord],
    norm: Normalizer,
    task: str,
    device: torch.device,
    batch_size: int = 128,
    features: dict | None = None,
    pattern_records: list[PatientRecord] | None = None,
    pattern_keys: tuple[str, ...] = ("m", "delta"),
) -> pd.DataFrame:
    """One row per labelled step: patient_id, hour, label, score (probability).

    ``features``: the run's view (``views.feature_kwargs``). ``pattern_records``: take m and
    delta (or only ``pattern_keys``) from these records instead (channel intervention, D29;
    E9).
    """
    model.eval()
    rows = []
    loader = make_loader(
        records, norm, task, batch_size, False, features, pattern_records, pattern_keys
    )
    for batch in loader:
        batch = to_device(batch, device)
        prob = torch.sigmoid(model(batch)).cpu().numpy()
        mask = batch["label_mask"].cpu().numpy()
        labels = batch["labels"].cpu().numpy()
        hours = batch["hours"].cpu().numpy()
        for i, pid in enumerate(batch["patient_id"]):
            sel = mask[i]
            rows.append(
                pd.DataFrame(
                    {
                        "patient_id": pid,
                        "hour": hours[i, sel],
                        "label": labels[i, sel],
                        "score": prob[i, sel],
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def eval_subsets(pred: pd.DataFrame, task: str) -> dict[str, np.ndarray]:
    """Row masks of the reported subsets: all rows; for sepsis also the pre-onset hours, with
    and without the patients who are positive from their first hour (P8, D18)."""
    subsets = {"all": np.ones(len(pred), dtype=bool)}
    if task == "hourly":
        subsets["pre_onset"] = pre_onset_mask(
            pred["patient_id"].to_numpy(), pred["hour"].to_numpy(), pred["label"].to_numpy()
        )
        # Patients positive from their first hour have no earlier hours and an unknown onset.
        first = pred.sort_values("hour").groupby("patient_id")["label"].first()
        early = pred["patient_id"].isin(first.index[first > 0]).to_numpy()
        subsets["pre_onset_excl_positive_at_start"] = subsets["pre_onset"] & ~early
    return subsets


def score_predictions(pred: pd.DataFrame, task: str, n_boot: int = 1000) -> dict:
    """AUROC/AUPRC with patient-bootstrap CIs.

    Sepsis also gets pre-onset hours, with and without the patients who are positive from
    their first hour (P8, D18).
    """
    out = {}
    for name, keep in eval_subsets(pred, task).items():
        p = pred[keep]
        for metric in ("auroc", "auprc"):
            out[f"{name}/{metric}"] = bootstrap_ci(
                p["label"].to_numpy(),
                p["score"].to_numpy(),
                p["patient_id"].to_numpy(),
                metric=metric,
                n_boot=n_boot,
            )
    return out
