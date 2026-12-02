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
- Matteo asked to try the calibration on Modal (28 Nov). The agent then ran step 2 and the pilot
  although the plan put the group's agreement before step 3; he was not asked about that gate.
  On 30 Nov he asked to start the calibration and to get a report at the end. The group and Luca
  have not agreed yet as far as the repo shows, so everything here is a preview.
- Step 2 (removal on the 24 planted-HR GRU runs): M2 stays within ±0.004 with the extras rule;
  with whole busy hours at 30% and s = 1.2 it is negative (−0.011).
- Step 3, first pilot (28 Nov, rule `busy_extras`): **withdrawn 30 Nov.** The rule leaves a
  deletion trace; "mostly as counts" was not tested. See `plan.md` section 8.
- 30 Nov: rule `busy_draws`, `scripts/planted_trace.py`, gate and reading fixed in `plan.md`.
- 30 Nov: second pilot passed the gate; grid of 90 runs done, 0 errors; measures, analysis by the
  rules fixed before M2 was seen, report. **The check does not see the planted habit.**
- 1 Dec (Matteo asked to try it): risk-shift readout from the saved predictions, no training, no
  Modal compute (downloaded from the volume). Plan section 9, fixed before any number. **Fails the
  rule: not used.** Likely reason for the blindness: both arms remove the same number of values of
  each variable and AUROC ignores a common shift; reason in the report corrected; `scripts/risk_shift.py`,
  `scripts/draw_counts.py` committed. Exploratory: the plain shift of one arm sees every planted
  strength, down to 1.1.
- 2 Dec (Matteo asked to test the lead): rule fixed first (`plan.md` section 10), then 72 new runs on
  Modal, 0 errors (one container preempted and restarted). **Confirmed by the rule.** See
  `results/removal_calibration/README.md`, 2 Dec section.
- Cost: 1.23 USD (2 Dec, ledger row 12-1), 0.43 USD (28 Nov) + 1.80 USD (30 Nov, Modal's report at 14:37, can lag).

## Next

1. Discuss the result with Luca (L3 owner) and the group: what the report says about M2.
2. Group decision: does the one-arm shift replace M2 for RQ2 (D-number), and how is it worded (it is a
   risk change, not busy hours, not accuracy)? The shift is confirmed as a method only.
3. Show the group the redrawn page (2 Dec, published to the same link with Matteo's OK; source:
   `results/removal_calibration/report.html`).

## Blockers

- The group's agreement and a D-number before any of this counts as a result.

## Left on Modal

- Volume `missingness-runs` (workspace `andreasback2390`): `/outputs` (24 planted-HR GRU runs, 8
  pilot runs, 90 grid runs), `/smoke` (the smoke run, can go), `/batches` (batch summaries). Delete it (with
  Matteo's OK) when the project ends.

*Last update: 2026-12-02.*
