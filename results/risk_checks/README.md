# E9: checks on the sepsis results without new training

**RQ2 (and RQ3 for E9.3). Status: support** (proposed, 17 Dec; the group decides). Plan and rules,
fixed before the results: `docs/plans/2026-12-17/18-40-RiskChecksAndInvarianceTraining/plan.md`.

**Headline.** An alarm set at hospital 1 to flag 80% of the hours before sepsis flags only
67-73% of them when the hospital-1 patients are thinned to hospital 2's test rates (values kept,
only m and δ thinned), while AUROC changes by -0.020 to -0.027. The fall of the predicted risk
comes mostly through the gaps δ, not the mask. The Transformer shifts least in every training
seed. EtCO2, which hospital 1 never measures, reached the models raw at hospital 2 and explains
part of the TCN's collapse there.

Runs: part D of plan 2026-12-07 (sepsis, trained at hospital 1; forward fill `all` and
`values`, snapshot `values`, add-back `all`; seeds 0-2), five models; for E9.3 also the D31
standard runs of Transformer and TCN. Means of 3 training seeds (and 3 thinning seeds); 95%
intervals from 1000 resamples of the test patients.

## E9.1: the risk shift seed by seed (`e9_seeds.csv`)

C_ff (change of predicted log-odds, only m and δ thinned, all hours) per training seed, as %
change of the odds:

| | seed 0 | seed 1 | seed 2 |
| --- | --- | --- | --- |
| GRU | -18% | -15% | -15% |
| GRU-D | -22% | -19% | -15% |
| ODE-RNN | -32% | -35% | -23% |
| Transformer | -12% | -5% | -10% |
| TCN | -16% | -22% | -29% |

- Every seed of every model falls (interval below 0).
- **Rule 1 does not hold as written:** the Transformer is the smallest in every seed, but the
  largest is the ODE-RNN in seeds 0 and 1 and the TCN in seed 2. So the claim is limited to the
  Transformer: it falls 5-12% in every seed, every other model 15% or more.
- The spread over seeds (TCN: -16% to -29%) is far wider than the patient intervals (about
  ±1%): the pooled intervals understate the uncertainty of a comparison between models.

## E9.2: mask or gaps (`e9_channels.csv`)

% change of the odds, all hours, mean of seeds:

| | everything (C_ff) | only the gaps δ (Cg_ff) | only the mask m (Cm_ff) |
| --- | --- | --- | --- |
| GRU | -16% | -17% | +2% |
| GRU-D | -19% | -12% | -7% |
| ODE-RNN | -30% | 0% | -30% |
| Transformer | -9% | -13% | +4% |
| TCN | -23% | -21% | -1% |

- In four models the gaps carry the fall; the mask alone barely moves the risk (or raises it a
  little). Reading: a long wait since the last test is read as good health.
- The ODE-RNN reads no gaps (hourly grid, `models/odernn.py`): its gap part is exactly 0 (the
  built-in check of rule 2 passed), and its whole fall comes through the mask.

## E9.3: hospital 2 without EtCO2 (`e9_h2.csv`, `e9_transfer.csv`)

Hospital 1 never measures EtCO2, so its normaliser falls back to mean 0, std 1 and hospital-2
values reached the models raw, through input weights that never trained (16% of hospital-2 test
patients, who are septic 2.4 times as often). `--perturb drop_unseen` removes the variable at
test time. Hospital-2 AUROC before onset, recorded -> without EtCO2:

- TCN `values` 0.565 -> 0.626, TCN `all` 0.649 -> 0.681: EtCO2 explains about 40% of the TCN's
  values-only collapse; the TCN still transfers worst.
- ODE-RNN `values` 0.679 -> 0.690, `all` 0.711 -> 0.705.
- GRU, GRU-D, Transformer: within 0.004. GRU-D and Transformer do not move at all.
- Calibration: the GRU `values` model's over-prediction at hospital 2 (calibration-in-the-large
  0.041) was EtCO2: 0.011 without it.
- M4 transfer (pre-onset): TCN -0.037 -> -0.008, ODE-RNN +0.006 -> +0.024; the others unchanged.
  All intervals still include 0.
- **Rule 3 is met** (TCN and ODE-RNN `values` move by more than 0.01): every hospital-2 number is
  to be re-stated without EtCO2. Which version the report uses is a group decision (a D-number).

## E9.4: alarms at a fixed threshold, and the ranking (`e9_alarms.csv`, `e9_ranking.csv`)

Threshold per run: 80% of the positive pre-onset hours of the clean hospital-1 test set lie
above it. Change of that share after thinning (points), and AUROC change for the same thinning:

| | alarm, only m and δ thinned | alarm, `values` model, all thinned | AUROC, only m and δ thinned |
| --- | --- | --- | --- |
| GRU | -10.7 [-13.9, -7.7] | -1.3 | -0.023 |
| GRU-D | -12.7 [-15.9, -10.0] | -2.0 | -0.027 |
| ODE-RNN | -12.2 [-15.0, -9.5] | -0.4 | -0.021 |
| Transformer | -6.8 [-9.5, -4.3] | -2.4 | -0.020 |
| TCN | -13.1 [-16.1, -10.3] | +1.0 | -0.025 |

- The share of all pre-onset hours flagged falls from 41-43% to 32-36%: fewer alarms, also for
  the patients who go on to sepsis.
- AUROC drops by about the same 0.02 in every model, while the alarm loss differs (Transformer
  least): AUROC understates the practical effect.
- At the real hospital 2 (EtCO2 removed), at the hospital-1 threshold, every `all` model flags
  fewer pre-sepsis hours than its `values` twin: 55-67% against 65-74% (exploratory; the
  hospitals differ in more than testing).

## Rebuild

```bash
MODAL_PROFILE=andreasback2390 modal run --detach scripts/modal_runs.py::e9 --models "gru grud odernn"
MODAL_PROFILE=blackdollar23 modal run --detach scripts/modal_runs.py::e9 --models "transformer tcn"
MODAL_PROFILE=andreasback2390 modal run scripts/modal_runs.py::e9_results --part core --models "gru grud odernn"
MODAL_PROFILE=blackdollar23 modal run scripts/modal_runs.py::e9_results --part ext --models "transformer tcn"
python scripts/risk_checks.py --merge results/risk_checks     # tables + e9_verdict.json
```

`parts/` holds each workspace's tables; the merged tables and `e9_verdict.json` sit here.
