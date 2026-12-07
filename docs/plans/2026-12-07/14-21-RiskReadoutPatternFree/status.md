Status: active

## Done

- 7 Dec: `main` (PR #10) merged into `matteo/removal-calibration` (commit `b7331f8`), tests pass.
- 7 Dec: plan and rules written and committed before any run.

- 7 Dec: code (`scripts/readout_confirm.py`, `scripts/planted_checks.py`, Modal entrypoints,
  Δmask per planted strength in `measures.py`), tests pass (92 + 4 new).
- 7 Dec: smoke test passed (one 1-epoch add-back GRU run with the channel arm). Launched on Modal:
  `readout` (72 runs, app `ap-SYq6ku8FOkeIuzUukNbflz`), `channel_ff` (36 evaluations,
  `ap-GL6bqQL0y2XUvCIrlfstxw`), `hours_high` (72 evaluations, `ap-fvz6Shw1SZDq6lHU5DiBrR`).
  Ledger row 12-3.

## Next

1. When the batch summaries are in `/runs/batches`: `modal run scripts/modal_runs.py::measures`,
   `::readout_results`, then `python scripts/planted_checks.py`.
2. Apply the rules, write the results into `results/removal_calibration/README.md`.

## Blockers

- None. The group's view (Luca) before anything gets a D-number.

*Last update: 2026-12-07.*
