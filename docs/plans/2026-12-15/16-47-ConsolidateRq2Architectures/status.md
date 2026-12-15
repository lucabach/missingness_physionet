Status: active

## Done

- 15 Dec: read all branches and PRs (PR #11 Giulio, PR #12 Luca, PR #9 meeting notes); project
  state in [plan.md](plan.md).
- 15 Dec: Giulio's PR #11 merged into this branch (`matteo/rq2-architectures`, stacked on
  `matteo/removal-calibration`). Lint clean, 116 tests pass. Transformer and TCN train in the
  forward-fill and snapshot views and run the channel-arm evaluation on synthetic data.
- 15 Dec: PR #13 (branch `matteo/docs-protocol`, from `main`): `docs/current/protocol.md`,
  `docs/current/research_questions.md` (D32 proposed), CLAUDE.md and docs map up to date.
  Merged into this branch.
- 15 Dec: plan revised: D31 folded in (Giulio has probably not run it), student cluster for the
  long runs.

- 15 Dec: rules for steps 2 and 3 committed (`634ae09`) before any run. Code: group thinning
  (`--perturb thin_ratediff|thin_comparable|thin_vitals|thin_labs`), `train.augment.p_max`,
  `scripts/sepsis_groups.py`, `scripts/sepsis_augment.py`, Modal entrypoints; 123 tests pass.
  E2 smoke on Modal passed (one 1-epoch GRU run with both channel arms).
- 15 Dec, 23:18: launched on Modal (andreasback2390, ledger row 12-7, estimate 2 USD):
  `aug` (18 runs) and `groups` (9 evaluations), both detached under a watchdog.

- 16 Dec: step 2 done (the 9 rate-different variables carry the drop; the pattern-driven fall
  is concentrated in high-risk hours). Step 3 (E2) done: by its rules, random removal during
  training does **not** reduce the shift (E2.1 and E2.3 fail, E2.2 holds). Both in
  `results/removal_calibration/README.md`. Ledger 12-7 closed (1.22 USD so far).
- 16 Dec: rules for steps 4 and 5 committed (`5001d27`). Ruler smoke passed. Launched ~23:45:
  `ruler` (72 runs, andreasback2390, ledger 12-8) and `ext_tune` (32 runs, blackdollar23,
  ledger 12-9), both detached under a watchdog.

- 16 Dec: the first ruler batch was stopped by a false watchdog alarm (one lost worker);
  relaunched, finished runs are skipped. Tuning done: both models pass the PR #12 gate
  (validation AUROC Transformer 0.878 mortality / 0.749 sepsis, TCN 0.873 / 0.737); tuned
  configs committed (`31159f7`). Launched `ext_train` (96 runs) and `ext_readout` (120 runs) on
  blackdollar23.

## Next

- When `ext_train` and `ext_readout` end: `MODAL_PROFILE=blackdollar23 modal run
  scripts/modal_runs.py::ext_results` (-> `results/extension_models/`), apply the rules, answer
  H1-H4, write up.
- When `ruler` ends: `::ruler_results`, apply R5.1 and R5.2, write up.
- Ask Giulio about taking over D31 (step 4); tell Luca and Parthiv.
- Step 1: draft the RQ2 answer.

## Blockers

- None. Giulio should still be told that we run D31 (step 4).

Last update: 16 Dec 2026.
