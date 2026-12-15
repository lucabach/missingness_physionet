"""Rate-matched thinning: make hospital 1 test patients look measured like hospital 2.

For each variable, rate = observed values per patient-hour. Where the source hospital
measures more than the target, each observation is kept with probability
target_rate / source_rate; where it measures less, nothing can be done (thinning only
removes) and the variable is left unchanged. This is why thinning runs from the hospital
that measures more to the one that measures less.

First version for the week-2 owner to review (e.g. per-variable vs per-patient matching).
"""

from __future__ import annotations

import numpy as np

from missingness.data.records import PatientRecord


def measurement_rates(records: list[PatientRecord]) -> np.ndarray:
    """Observed values per patient-hour for each variable, shape (D,)."""
    obs = np.concatenate([~np.isnan(r.values) for r in records], axis=0)
    return obs.mean(axis=0)


# Variable groups for the group thinning (plan 2026-12-15, step 2). Each group comes with its
# complement, so the two halves of a partition add up to the full thinning.
RATEDIFF = ("EtCO2", "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "Chloride", "TroponinI", "PTT")
VITALS = ("HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2")
THIN_GROUPS = {  # perturbation name -> (group, complement?)
    "thin_ratediff": (RATEDIFF, False),  # rate ratio between the hospitals beyond 3 (D22)
    "thin_comparable": (RATEDIFF, True),  # the other 25
    "thin_vitals": (VITALS, False),
    "thin_labs": (VITALS, True),
}


def group_columns(perturb: str, variables: list[str]) -> np.ndarray:
    """Column indices a group thinning touches, from the data config's variable names."""
    group, complement = THIN_GROUPS[perturb]
    unknown = [v for v in group if v not in variables]
    if unknown:
        raise KeyError(f"{perturb}: variables not in the data: {unknown}")
    inside = np.isin(np.asarray(variables), group)
    return np.flatnonzero(~inside if complement else inside)


def restrict_to(
    original: list[PatientRecord], perturbed: list[PatientRecord], columns: np.ndarray
) -> list[PatientRecord]:
    """Keep the perturbation only in ``columns``: every other column gets its recorded values
    back. Applied to one full thinning, the two groups of a partition use the same draws."""
    out = []
    for o, p in zip(original, perturbed, strict=True):
        v = o.values.copy()
        v[:, columns] = p.values[:, columns]
        out.append(o.with_values(v))
    return out


def thin_to_rates(
    records: list[PatientRecord], target_rates: np.ndarray, seed: int = 0
) -> list[PatientRecord]:
    rng = np.random.default_rng(seed)
    src = measurement_rates(records)
    keep_prob = np.where(src > target_rates, target_rates / np.maximum(src, 1e-12), 1.0)
    out = []
    for r in records:
        drop = (~np.isnan(r.values)) & (rng.random(r.values.shape) > keep_prob)
        v = r.values.copy()
        v[drop] = np.nan
        out.append(r.with_values(v))
    return out
