# Results

Small, aggregate, report-ready outputs only (CSV tables, PDF/PNG figures), each next to or
named after the script that produced it, with the `outputs/` run names it was built from.
No patient-level data, no predictions, no checkpoints.

## What is where

One folder per experiment family; the findings overview is `docs/current/conclusions.md`, the
names `docs/current/labels.md`. Loose files at this level are the GRU-era protocol tables.

| Folder or file | Experiment | Question | Branch |
| --- | --- | --- | --- |
| `runs.csv`, `measures.csv` | E2-E5 for GRU, GRU-D, ODE-RNN (the protocol runs, M1-M4) | RQ1-RQ3 | `main` |
| `findings_<model>_*.png` | the four findings per core model (week 2-3 figures) | RQ1-RQ3 | `main` |
| `baselines*.csv`, `sofa_check*.csv`, `hospital_rates.*`, `thinning_rates.csv`, `removal_shares.csv`, `predictor_*.json` | classical baselines, data checks, thinning rates | setup, RQ1 | `main` |
| `leak_audit/` | E6: how much of the pattern a forward-fill model sees | RQ1, RQ2 | `main` |
| `rq2_redesign/` | E6: snapshot and decoded views, channel arm, model contrasts (D29) | RQ1, RQ2 | `main` |
| `sofa_check_neural/` | D28: SOFA label check for the neural models | RQ1 | `main` |
| `cloud_retrain_2026-11-24/` | E3: M2 at 5-30%, including whole busy hours (D27), on a cloud retrain of the frozen configs | RQ2 | `main` |
| `removal_calibration/` | E7: the removal check against a planted habit, the risk readout and its ruler, sepsis under thinning; E8: training with random removal | RQ2 | `matteo/removal-calibration`, `matteo/rq2-architectures` |
| `extension_models/` | D31 and E7 on Transformer and TCN | RQ1-RQ3 | `matteo/rq2-architectures` |
| `overview/` | the findings overview page (all experiments, most important first) | all | `matteo/rq2-architectures` |
| `risk_checks/` | E9: C_ff per seed, mask and gaps apart, hospital 2 without EtCO2, missed alarms | RQ2, RQ3 | `matteo/risk-checks` |
| `invariance_training/` | E10: training with a loss that asks for the same risk when only the pattern thins | RQ2 | `matteo/risk-checks` |
| `contributions/` | the page of our three contributions, in plain words | all | `matteo/risk-checks` |
| `observation_shift/` | E11 (Parthiv's P2): training on records thinned to hospital-2 rates; rate, count and co-observation diagnostics | RQ3 | `main` (PR #18) |
| `metrics_beyond_auroc/` | E12: calibration, alarm precision and the challenges' own scores under thinning, five models, both tasks | RQ2 | `main` |
| `architecture_evidence/` | E13: the five-model comparison on 8 training seeds and the clock ablation | RQ2 | `main` |
| `recalibration/` | E14: label-free threshold and logistic recalibration against the alarm loss under thinning | RQ2 | `main` |
