Status: active

## Done (28 Nov)

- Plan written from section 7.1 of Matteo's meeting prep and checked against `main` after PR #8,
  the 26 Nov meeting log (Q10, open item L3) and Luca's D29 branch.
- Step 0 numbers taken from `results/cloud_retrain_2026-11-24/measures.csv` (in `plan.md`).
- Checked: the planted runs were only evaluated with the rule off (`scripts/evaluate_runs.py`
  schedules only `planted_off` for them; `results/runs.csv` has no removal rows for them).

## Next

1. Agree with Luca (L3 owner) on who runs this, and with the group on the margin and the draft
   D-entry.
2. Step 1: the code PR (planted rule, timing off, evaluation of planted runs, measures, Modal
   runner, tests).
3. Step 2: removal on the 24 planted-HR GRU runs.

## Blockers

- The group's agreement and a D-number before any training run (step 3 on).
- Modal credit: 10.47 USD left until the reset on 1 Dec (7.81 on `andreasback2390`). The plan
  needs about 3 USD.

## Left on Modal

Nothing yet. The plan creates one volume, `missingness-runs`: list it here once it exists, and
delete it (with Matteo's OK) when the project ends.

*Last update: 2026-11-28.*
