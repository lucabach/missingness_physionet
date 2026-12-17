"""Change the measurement process of real records by *removing* observations only.

Every function here returns new PatientRecords with some values set to NaN. Nothing is ever
added or altered, patients and labels stay the same. ``check_only_removed`` asserts this and
should be called in every experiment script.
"""

from missingness.perturb.invariants import check_only_removed
from missingness.perturb.planted import (
    apply_rule,
    apply_rule_off,
    planted_busy_off,
    planted_busy_removal,
    planted_keep_rate,
    planted_off,
    planted_removal,
    planted_timing_off,
)
from missingness.perturb.removal import (
    augment_removal,
    drop_variables,
    matched_random_removal,
    paired_removal,
    random_removal,
    state_dependent_removal,
    unseen_columns,
)
from missingness.perturb.thinning import (
    THIN_GROUPS,
    group_columns,
    measurement_rates,
    restrict_to,
    thin_to_rates,
)

__all__ = [
    "THIN_GROUPS",
    "group_columns",
    "restrict_to",
    "apply_rule",
    "apply_rule_off",
    "augment_removal",
    "check_only_removed",
    "drop_variables",
    "matched_random_removal",
    "measurement_rates",
    "paired_removal",
    "planted_busy_off",
    "planted_busy_removal",
    "planted_keep_rate",
    "planted_off",
    "planted_removal",
    "planted_timing_off",
    "unseen_columns",
    "random_removal",
    "state_dependent_removal",
    "thin_to_rates",
]
