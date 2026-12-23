Status: done

## Done

- 23 Dec: plan and rules committed before any number; data in the container (2019 from the
  shared folder, 2012 downloaded); one sepsis GRU timed (about 30 s per epoch with validation).

- 23 Dec, code check on the GRU alone (before the other models ran): the subset of the
  calibration metrics was not fixed in the plan. On pre-onset hours O/E is biased low by
  construction (the subset drops the positive hours after onset: GRU O/E 0.66 clean), so O/E,
  Brier, log loss and slope use **all hours**; alarm metrics and AUROC stay on pre-onset hours,
  utility on all hours, as planned. Fixed before any other model was scored.

- 24 Dec: 30 runs (sepsis and mortality `all`, five models, seeds 0-2), scored; E12.1 and
  E12.2 hold, E12.3 fails (utility interval below 0 in 2 of 5). Results:
  `results/metrics_beyond_auroc/README.md`. Calibration slope switched to scikit-learn after the
  Newton fit diverged on the TCN at hospital 2 (EtCO2, extreme logits).

## Next

- Not run: plan item 3 (`values` runs). Only if the group wants a values-only reference here.
