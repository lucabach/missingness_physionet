Status: active

## Done

- 23 Dec: plan and rules committed before any number; data in the container (2019 from the
  shared folder, 2012 downloaded); one sepsis GRU timed (about 30 s per epoch with validation).

- 23 Dec, code check on the GRU alone (before the other models ran): the subset of the
  calibration metrics was not fixed in the plan. On pre-onset hours O/E is biased low by
  construction (the subset drops the positive hours after onset: GRU O/E 0.66 clean), so O/E,
  Brier, log loss and slope use **all hours**; alarm metrics and AUROC stay on pre-onset hours,
  utility on all hours, as planned. Fixed before any other model was scored.

## Next

- Metrics code and tests; sepsis `all` runs; mortality `all` runs; results.

## Blockers

- None. Runs are sequential on 4 CPUs (about 10 h for all 60); `values` runs only if time.
