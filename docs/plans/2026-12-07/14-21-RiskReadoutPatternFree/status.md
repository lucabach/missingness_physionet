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

- 7 Dec: all 72 part-A runs and 108 evaluations finished with every file (checked one by one:
  the `readout` orchestrator died with "Event loop is closed" after its local client was killed,
  so `/runs/batches/readout.json` is missing; the workers had finished).
- 7 Dec, **part A result**: C_ff and C_ab pass, T_ab is dropped (GRU control -0.135, outside
  +-0.10). Real models react less than a planted habit of s = 1.1 (ODE-RNN in forward fill 1.25),
  worth 0.005-0.026 AUROC. Most of the risk shift comes through m and delta. README, 7 Dec section.

- 7 Dec, **parts B and C**: M2 sees the habit at no rate up to 50% (blind); Δmask tracks the
  busy-hour habit (about half its worth at s = 2). README, 7 Dec section; `planted_checks.json`.
- 7 Dec: part D rules committed (`bae825f`) before any run; code and tests (`9051081`); smoke test
  passed (`ap-QgBo6QfkLKbFkQMx7kA9Nq`); the 36 sepsis runs launched (folder `/runs/sepsis`).

## Next

1. Part D: when the 36 sepsis runs are done, follow [handoff.md](handoff.md).

## Blockers

- None. The group's view (Luca) before anything gets a D-number.

*Last update: 2026-12-07.*
