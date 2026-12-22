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

- 17 Dec, 19:55: E9 tables merged (`results/risk_checks/`, README with the readings of rules 1-4):
  rule 1 holds only for the Transformer (least in every seed); rule 2 check passed (ODE-RNN gaps
  part 0; the gaps carry the fall in the other four); rule 3 met (EtCO2 moves TCN and ODE-RNN
  hospital-2 AUROC by more than 0.01: group decision 7 in conclusions.md); E9.4 alarms 67-73%.
- 17 Dec, 20:00: contributions page created, https://claude.ai/artifact/DM7VxPihSNPnZCeywcGYuZ
  (`results/contributions/`, private).

- 17 Dec, 20:20: E10 done, 45 runs, no failure (apps ap-pvNZMnwbahlW5QZGnPirsC,
  ap-zXChm2mEl5VqNNkFy8poca). Tables merged (`results/invariance_training/`): rule E10.1 holds,
  E10.2 and E10.3 fail at every weight, so "works" is no (only the GRU meets all three at w = 1);
  hospital-2 AUROC falls in every model. Page updated (section 5). Modal ledger 12-10 and 12-11
  closed.

## Next

- The group: decisions 2 (RQ2 measure), 7 (hospital 2 without EtCO2) and whether E10 is the
  report's deep-learning experiment (`docs/current/conclusions.md`).
- Pull request for `matteo/risk-checks` (stacked on #15), when Matteo says so.

## Blockers

None. Last update: 2026-12-17.
