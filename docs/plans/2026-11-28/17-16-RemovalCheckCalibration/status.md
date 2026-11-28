Status: active

## Done (28 Nov)

- Plan written from section 7.1 of Matteo's meeting prep and checked against `main` after PR #8,
  the 26 Nov meeting log (Q10, open item L3) and Luca's D29 branch.
- Step 0 numbers taken from `results/cloud_retrain_2026-11-24/measures.csv` (in `plan.md`).
- Checked: the planted runs were only evaluated with the rule off (`scripts/evaluate_runs.py`
  scheduled only `planted_off` for them; `results/runs.csv` has no removal rows for them).
- Step 1 code (commits `b0fbcf4`, `3f9fb08`, `463d163`): planted rules `busy_extras` and
  `busy_hours`, rule off and timing off, `evaluate_runs.py --calibration`, M3 `timing_off` and
  M2 per strength in `scripts/measures.py`, Modal runner `scripts/modal_runs.py`. Ruff and
  pytest pass (64 passed, 3 skipped).
- Modal smoke test (one 1-epoch GRU run with the busy rule, all 14 evaluations): passed.
- Matteo gave the go to run step 2 and the pilot (step 3) before the D-entry, as a preview
  (Luca did the same for D29). The 24 planted-HR GRU run folders were uploaded to the volume.

## Running

- Step 2 (removal on the 24 planted-HR GRU runs) and the pilot (8 GRU runs), on Modal
  workspace `andreasback2390`.

## Next

1. Measures of both (`modal run scripts/modal_runs.py::measures`), the strength grid from the
   pilot's M3, results in `results/removal_calibration/`.
2. Agree with Luca (L3 owner) and the group on the margin, the grid and the D-entry.
3. Step 4: the 72 runs.

## Blockers

- The group's agreement and a D-number before the full grid (step 4).

## Left on Modal

- Volume `missingness-runs` (workspace `andreasback2390`): `/outputs` (the 24 planted-HR GRU
  runs and the pilot runs), `/smoke` (the smoke run, can go), `/batches` (batch summaries).
  Delete it (with Matteo's OK) when the project ends.

*Last update: 2026-11-28.*
