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
  E8 smoke on Modal passed (one 1-epoch GRU run with both channel arms).
- 15 Dec, 23:18: launched on Modal (andreasback2390, ledger row 12-7, estimate 2 USD):
  `aug` (18 runs) and `groups` (9 evaluations), both detached under a watchdog.

- 16 Dec: step 2 done (the 9 rate-different variables carry the drop; the pattern-driven fall
  is concentrated in high-risk hours). Step 3 (E8) done: by its rules, random removal during
  training does **not** reduce the shift (E8.1 and E8.3 fail, E8.2 holds). Both in
  `results/removal_calibration/README.md`. Ledger 12-7 closed (1.22 USD so far).
- 16 Dec: rules for steps 4 and 5 committed (`5001d27`). Ruler smoke passed. Launched ~23:45:
  `ruler` (72 runs, andreasback2390, ledger 12-8) and `ext_tune` (32 runs, blackdollar23,
  ledger 12-9), both detached under a watchdog.

- 16 Dec: the first ruler batch was stopped by a false watchdog alarm (one lost worker);
  relaunched, finished runs are skipped. Tuning done: both models pass the PR #12 gate
  (validation AUROC Transformer 0.878 mortality / 0.749 sepsis, TCN 0.873 / 0.737); tuned
  configs committed (`31159f7`). Launched `ext_train` (96 runs) and `ext_readout` (120 runs) on
  blackdollar23.

- 16 Dec: step 5 done: the planted sepsis ruler works (R5.1 holds); the real models move no more
  than a habit worth 0.006-0.016 AUROC. E7 done on Transformer and TCN: channel readouts
  confirmed, both below a habit worth 0.010-0.021 AUROC in mortality; part D's rules 1-3 hold in
  sepsis; the Transformer reacts least of all five. Commit `7fe12cf`.
- 16 Dec: D31 tables. The first `ext_results` run was cancelled when the laptop slept (01:43,
  client not detached); rerun as `ext_d31`, detached, parts kept in the volume (`df8097c`).
  H1-H4 answered (`scripts/d31_compare.py`, `results/extension_models/README.md`): H1 not
  supported, H2 and H3 wrong, H4 holds; the M2 null covers five architectures; the TCN's values
  model collapses at hospital 2; RQ3 figure rho = -0.50 (n = 5). Ledger 12-9 closed: 7.38 USD.
  Plan total on Modal: 13.0 USD (12-7 1.22, 12-8 4.42, 12-9 7.38).

## Next

- Step 1: write the RQ2 answer (proposed: the RQ2 section of `docs/current/conclusions.md` on
  this branch); Matteo to confirm the place.
- Open questions for Matteo: open the PR for `matteo/removal-calibration`; E8b (targeted
  augmentation) yes or no; update the public RQ2 page with parts A-D and these results.
- Tell Giulio that D31 is run (results on this branch), and Luca that H1-H4 are answered.
- Optional: paired model contrasts Transformer/TCN vs GRU (`model_contrasts.py` needs both
  models' predictions in one place).

## Blockers

- None.

Last update: 16 Dec 2026.
