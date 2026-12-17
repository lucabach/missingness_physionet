"""Planted pattern (experiment E5, plan P4): a measurement habit whose effect we know.

On real records, measurements of one variable are kept with probability ``q1`` for patients
with the outcome and ``q0`` for the others. With q1 > q0 the mask of that variable now
carries outcome information that we put there ourselves; with q1 = q0 it carries none. The
strength of the rule is q1 / q0. D24: q1 = 0.8 and strength {1, 1.05, 1.1, 1.2} (1 is the
control). With q1 = 1 (D21) the patients with the outcome never lose a value, so an hour with
other vital signs but no HR gives the label away: the GRU reached AUROC 0.999 at strength 1.5.

"Rule off" is the test condition where the same share of that variable is deleted for every
patient, whatever the outcome. A model that learned the planted habit should lose accuracy
when the rule is switched off; the ``values`` model should not.

Busy-hour rules (calibration of the removal check, L3; config ``planted.rule``): the same idea
for the units the removal check takes away. ``busy_extras`` keeps each extra measurement of a
busy hour (D5: the observations above the patient's median count per hour) with probability
q1 or q0; ``busy_hours`` keeps each busy hour whole (D27) with probability q1 or q0;
``busy_draws`` keeps or drops, per busy hour, everything that is not routine for the patient
(variables seen in at most half of their measured hours) together, like a draw not ordered.
Only ``busy_draws`` leaves little deletion trace: the other two break up panels that are
measured together or empty whole hours, which alone gives the label away. For these
rules there is a second test condition, "timing off": per patient, as many values of each
variable as the rule deleted, but taken at random hours (D16 matching). It keeps the planted
difference in counts. It does not isolate timing: a deletion trace survives it.

Whole draws: ``variable`` may also be a list (for example all laboratory variables). Then the
unit is a draw, i.e. every listed variable observed at one hour, and a draw is kept or deleted
as a whole. This plants a habit in how often blood is drawn, without the partial draws that
deleting single tests leaves behind (removal-check calibration, 2 Dec 2026).

Removal only, same patients (invariants 2 and 3).
"""

from __future__ import annotations

import numpy as np

from missingness.data.records import PatientRecord
from missingness.perturb.removal import matched_random_removal, state_dependent_candidates

# planted.rule -> the unit a busy-hour rule keeps or deletes; "variable" is the E5 rule.
BUSY_UNITS = {"busy_extras": "extras", "busy_hours": "hours", "busy_draws": "draws"}


def planted_rule(planted: dict) -> str:
    """'variable' (E5, one variable) or a busy-hour rule from ``BUSY_UNITS``."""
    rule = planted.get("rule") or "variable"
    if rule != "variable" and rule not in BUSY_UNITS:
        raise ValueError(f"unknown planted rule {rule!r}; use 'variable' or {list(BUSY_UNITS)}")
    return rule


def planted_index(planted: dict, variables: list[str]) -> int | list[int]:
    """Column(s) of the planted variable(s): a name or index from data.variables, or a list."""
    v = planted["variable"]
    if isinstance(v, list):
        return [x if isinstance(x, int) else variables.index(x) for x in v]
    return v if isinstance(v, int) else variables.index(v)


def _observed(values: np.ndarray, d: int | list[int]) -> np.ndarray:
    """Hours at which the unit (one variable, or a draw of several) has an observation."""
    cols = values[:, d] if isinstance(d, int) else values[:, list(d)]
    return ~np.isnan(cols) if cols.ndim == 1 else (~np.isnan(cols)).any(axis=1)


def _keep(
    record: PatientRecord, d: int | list[int], prob: float, rng: np.random.Generator
) -> PatientRecord:
    v = record.values.copy()
    drop = _observed(v, d) & (rng.random(len(v)) >= prob)
    if isinstance(d, int):
        v[drop, d] = np.nan
    else:
        v[np.ix_(drop, list(d))] = np.nan
    return record.with_values(v)


def planted_removal(
    records: list[PatientRecord], variable: int | list[int], q1: float, q0: float, seed: int = 0
) -> list[PatientRecord]:
    """Keep observations (or draws) of ``variable`` with prob q1 (outcome) or q0 (no outcome)."""
    assert 0 <= q0 <= 1 and 0 <= q1 <= 1
    rng = np.random.default_rng(seed)
    return [_keep(r, variable, q1 if r.stay_label else q0, rng) for r in records]


def planted_keep_rate(
    records: list[PatientRecord], variable: int | list[int], q1: float, q0: float
) -> float:
    """Expected share of ``variable``'s observations (or draws) the rule keeps on these records."""
    n = np.array([_observed(r.values, variable).sum() for r in records], dtype=float)
    q = np.array([q1 if r.stay_label else q0 for r in records])
    return float((n * q).sum() / max(n.sum(), 1))


def planted_off(
    records: list[PatientRecord], variable: int | list[int], q1: float, q0: float, seed: int = 0
) -> list[PatientRecord]:
    """Rule off: the same overall deletion rate as the rule, for every patient alike."""
    rate = planted_keep_rate(records, variable, q1, q0)
    rng = np.random.default_rng(seed)
    return [_keep(r, variable, rate, rng) for r in records]


def busy_unit_count(record: PatientRecord, unit: str) -> int:
    """Number of extras (D5), or busy hours (D27, draws), a busy-hour rule acts on."""
    counts = (~np.isnan(record.values)).sum(axis=1)
    baseline = int(np.floor(np.median(counts)))
    busy = counts > baseline
    return int((counts[busy] - baseline).sum()) if unit == "extras" else int(busy.sum())


def _keep_busy(
    record: PatientRecord, prob: float, rng: np.random.Generator, unit: str
) -> PatientRecord:
    obs = ~np.isnan(record.values)
    n_vars = record.values.shape[1]
    if unit == "extras":
        cands = state_dependent_candidates(record, rng)
        drop = cands[rng.random(len(cands)) >= prob]
    else:
        counts = obs.sum(axis=1)
        hours = np.flatnonzero(counts > int(np.floor(np.median(counts))))
        gone = hours[rng.random(len(hours)) >= prob]
        taken = np.ones(n_vars, dtype=bool)
        if unit == "draws":  # keep the routine variables, so a thinned hour looks ordinary
            taken = obs[counts > 0].mean(axis=0) <= 0.5 if counts.any() else ~taken
        drop = [t * n_vars + np.flatnonzero(obs[t] & taken) for t in gone]
        drop = np.concatenate(drop) if drop else np.empty(0, dtype=int)
    v = record.values.copy()
    v.reshape(-1)[drop.astype(int)] = np.nan
    return record.with_values(v)


def planted_busy_removal(
    records: list[PatientRecord], q1: float, q0: float, unit: str = "extras", seed: int = 0
) -> list[PatientRecord]:
    """Keep each busy-hour unit with prob q1 (outcome) or q0 (no outcome)."""
    assert 0 <= q0 <= 1 and 0 <= q1 <= 1
    rng = np.random.default_rng(seed)
    return [_keep_busy(r, q1 if r.stay_label else q0, rng, unit) for r in records]


def planted_busy_keep_rate(
    records: list[PatientRecord], q1: float, q0: float, unit: str = "extras"
) -> float:
    """Expected share of the busy-hour units the rule keeps on these records."""
    n = np.array([busy_unit_count(r, unit) for r in records], dtype=float)
    q = np.array([q1 if r.stay_label else q0 for r in records])
    return float((n * q).sum() / max(n.sum(), 1))


def planted_busy_off(
    records: list[PatientRecord], q1: float, q0: float, unit: str = "extras", seed: int = 0
) -> list[PatientRecord]:
    """Rule off for a busy-hour rule: every patient keeps each unit at the same overall rate."""
    rate = planted_busy_keep_rate(records, q1, q0, unit)
    rng = np.random.default_rng(seed)
    return [_keep_busy(r, rate, rng, unit) for r in records]


def planted_timing_off(
    clean: list[PatientRecord], planted: list[PatientRecord], seed: int = 0
) -> list[PatientRecord]:
    """Timing off: from ``clean``, as many values of each variable as the rule deleted, per
    patient, taken at random hours (D16 matching). Counts stay as planted; timing does not."""
    rng = np.random.default_rng(seed)
    out = []
    for c, p in zip(clean, planted, strict=True):
        per_variable = (~np.isnan(c.values) & np.isnan(p.values)).sum(axis=0)
        out.append(matched_random_removal(c, per_variable, rng))
    return out


def apply_rule(
    planted: dict, records: list[PatientRecord], variables: list[str], seed: int = 0
) -> list[PatientRecord]:
    """The config's planted rule (E5 variable rule or a busy-hour rule) on ``records``."""
    rule = planted_rule(planted)
    q1, q0 = planted["q1"], planted["q0"]
    if rule == "variable":
        return planted_removal(records, planted_index(planted, variables), q1, q0, seed=seed)
    return planted_busy_removal(records, q1, q0, BUSY_UNITS[rule], seed=seed)


def apply_rule_off(
    planted: dict, records: list[PatientRecord], variables: list[str], seed: int = 0
) -> list[PatientRecord]:
    """Rule off for the config's planted rule, on the records without the rule."""
    rule = planted_rule(planted)
    q1, q0 = planted["q1"], planted["q0"]
    if rule == "variable":
        return planted_off(records, planted_index(planted, variables), q1, q0, seed=seed)
    return planted_busy_off(records, q1, q0, BUSY_UNITS[rule], seed=seed)
