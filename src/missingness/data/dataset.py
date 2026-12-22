"""Torch dataset and padding collate function.

A batch is a dict of tensors, all padded to the longest stay in the batch:
    x, m, delta   (B, T, D)   imputed values, mask, time since last measurement
    hours         (B, T)
    static        (B, S)
    labels        (B, T)      hourly labels; for stay-level tasks only the last real step
    label_mask    (B, T)      True where a label should enter loss and metrics
    lengths       (B,)
    patient_id    list[str]

Every model therefore outputs one logit per time step, and the stay-level task (mortality)
simply reads the logit at the last observed hour. Predictions at step t only use data up
to t, as long as the model is causal (all our RNNs are).

``features`` are the keyword arguments of ``preprocessing.featurize`` (the run's view, D29).
``pattern_records`` (channel intervention, D29): the same patients with another set of
observations; m and delta are then taken from them and x, static and labels from
``records``. This is an input ablation for evaluation only, like ``pattern_drop`` (D28).
``pattern_keys`` narrows it to ``("m",)`` or ``("delta",)`` (E9: the mask and the gaps
apart). With ``pattern_as_alt`` the other m and delta are kept next to the clean ones as
``m_alt`` and ``delta_alt`` (E10: the thinned copy of the invariance loss in training).
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from missingness.data.preprocessing import Normalizer, featurize
from missingness.data.records import PatientRecord


class TimeSeriesDataset(Dataset):
    def __init__(
        self,
        records: list[PatientRecord],
        norm: Normalizer,
        task: str,
        features: dict | None = None,
        pattern_records: list[PatientRecord] | None = None,
        pattern_keys: tuple[str, ...] = ("m", "delta"),
        pattern_as_alt: bool = False,
    ):
        assert task in ("hourly", "stay"), task
        assert set(pattern_keys) <= {"m", "delta"} and pattern_keys, pattern_keys
        self.records = records
        self.task = task
        self.features = features or {}
        self.pattern_keys = tuple(pattern_keys)
        self.pattern_as_alt = pattern_as_alt
        if pattern_records is None:
            self.items = [self._build(r, norm) for r in records]
        else:
            assert len(pattern_records) == len(records), "pattern_records: other patients"
            pairs = zip(records, pattern_records, strict=True)
            self.items = [self._build(r, norm, q) for r, q in pairs]

    def _build(self, r: PatientRecord, norm: Normalizer, q: PatientRecord | None = None) -> dict:
        item = featurize(r, norm, **self.features)
        if q is not None:
            assert q.patient_id == r.patient_id and np.array_equal(q.hours, r.hours)
            other = featurize(q, norm, **self.features)
            if self.pattern_as_alt:
                item.update(m_alt=other["m"], delta_alt=other["delta"])
            else:
                item.update({k: other[k] for k in self.pattern_keys})
        T = len(r.hours)
        if self.task == "hourly":
            labels = r.labels.astype(np.float32)
            label_mask = np.ones(T, dtype=bool)
        else:
            labels = np.zeros(T, dtype=np.float32)
            labels[-1] = r.labels[-1]
            label_mask = np.zeros(T, dtype=bool)
            label_mask[-1] = True
        item.update(labels=labels, label_mask=label_mask, patient_id=r.patient_id)
        return item

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]


def collate(batch: list[dict]) -> dict:
    lengths = torch.tensor([len(b["hours"]) for b in batch])
    T = int(lengths.max())

    def pad(key: str, dtype=torch.float32) -> torch.Tensor:
        first = batch[0][key]
        out = torch.zeros((len(batch), T, *first.shape[1:]), dtype=dtype)
        for i, b in enumerate(batch):
            out[i, : len(b[key])] = torch.as_tensor(b[key], dtype=dtype)
        return out

    out = {
        "x": pad("x"),
        "m": pad("m"),
        "delta": pad("delta"),
        "hours": pad("hours"),
        "labels": pad("labels"),
        "label_mask": pad("label_mask", torch.bool),
        "static": torch.as_tensor(np.stack([b["static"] for b in batch]), dtype=torch.float32),
        "lengths": lengths,
        "patient_id": [b["patient_id"] for b in batch],
    }
    if "m_alt" in batch[0]:  # E10: the thinned copy's pattern
        out.update(m_alt=pad("m_alt"), delta_alt=pad("delta_alt"))
    return out
