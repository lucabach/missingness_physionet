Status: done

## Done

- 2 Dec (Giulio, PR #11): Transformer, TCN and LSTM implemented and tested; one-grid-point
  validation pilot of six models (D30, `results/validation_models.csv`).
- 5 Dec (Luca): plan, predictions H1–H4, D31 (proposed), driver `slurm/run_extension.sh`,
  guide for Giulio ([handoff.md](handoff.md)). Smoke runs of both models (train + state
  removal) pass on synthetic data.

- 16 Dec (Matteo, `matteo/rq2-architectures`): the 128 runs on Modal with the E1 readouts;
  H4 holds, H1–H3 do not (`results/extension_models/README.md`).
- 22 Dec (Luca): plan merged with Matteo's branches into the integration branch for main; `handoff.md` kept as the record of the guide.

## Next

- Group OK on D31 (still marked proposed).

## Blockers

- None. L3 (equivalence margin) is needed to word a null result, not to run.
