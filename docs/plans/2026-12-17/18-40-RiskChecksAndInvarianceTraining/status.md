Status: active

## Done

- 17 Dec: code, tests (133 pass) and the rules of E9 and E10 committed before any run.
- 17 Dec: found while planning E9: EtCO2 (never measured at hospital 1) reaches the models raw at
  hospital 2 (normaliser mean 0, std 1), in 485 of 3000 hospital-2 test patients. E9.3 checks
  what it does to the hospital-2 results.

- 17 Dec, 18:55: E9 evaluations done in both workspaces (ledger 12-10 andreasback2390, 12-11
  blackdollar23; apps ap-jchKtMiakXkJTfKTI9f0tv, ap-052HL58IXEV76SxJFJr2lk), no failed job.
- 17 Dec, 19:05: E10 smoke passed (1-epoch GRU, ap-V9HHKiy6XlyZWegP1FiPQO). Weight grid moved to
  {1, 10, 100} before any run (plan.md, E10).
- 17 Dec, 19:15: E10 launched, detached: 27 runs in andreasback2390 and 18 in blackdollar23
  (apps in the launch logs: ap-pvNZMnwbahlW5QZGnPirsC, ap-zXChm2mEl5VqNNkFy8poca).

## Pending check (E10)

- Expected end about 20:30. Check: batch summaries `batches/e10_gru_grud_odernn.json`
  (andreasback2390) and `batches/e10_transformer_tcn.json` (blackdollar23) in volume
  `missingness-runs` (`modal volume get ...`); `modal app list` per profile.
- Stop: `MODAL_PROFILE=<profile> modal app stop -y <app id>`. Remote limits: batch 6 h, each run
  5 h. A failed job sends a phone message (ntfy topic claude-jobs).
- Then: `modal run scripts/modal_runs.py::e10_results --part core --models "gru grud odernn"`
  (andreasback2390) and `--part ext --models "transformer tcn"` (blackdollar23);
  `python scripts/invariance_training.py --merge results/invariance_training`.

## Next

- E9 tables (step 3), E10 tables (step 4), contributions page (step 5).

## Blockers

None. Last update: 2026-12-17.
