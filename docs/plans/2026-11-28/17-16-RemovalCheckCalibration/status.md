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
  pytest pass (64 passed, 3 skipped). Modal smoke test passed.
- Matteo gave the go to run step 2 and the pilot before the D-entry, as a preview (Luca did the
  same for D29).
- Step 2 (removal on the 24 planted-HR GRU runs): M2 stays within ±0.004 with the extras rule;
  with whole busy hours at 30% and s = 1.2 it turns negative (−0.011).
- Step 3 (pilot, 8 GRU runs): the timing-off loss levels off near 0.03 while the rule-off loss
  reaches 0.20, so the GRU learns the habit mostly as counts. Proposed grid: s ∈ {1, 1.1, 1.25,
  1.5}. Details: `results/removal_calibration/README.md`.
- Cost so far: 0.43 USD (workspace `andreasback2390`).

## Next

1. Agree with Luca (L3 owner) and the group on the margin, the grid and the D-entry
   (`plan.md`, end).
2. Step 4: the 66 new runs of the grid (about 2 USD), then step 5 (evaluation with
   `--calibration`) and step 6 (analysis).

## Blockers

- The group's agreement and a D-number before step 4.

## Left on Modal

- Volume `missingness-runs` (workspace `andreasback2390`): `/outputs` (24 planted-HR GRU runs, 8
  pilot runs), `/smoke` (the smoke run, can go), `/batches` (batch summaries). Delete it (with
  Matteo's OK) when the project ends.

*Last update: 2026-11-28.*
