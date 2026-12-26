# E12: metrics beyond AUROC (calibration, alarm precision, the challenges' own scores)

**RQ2. Status: report (proposed, 23 Dec; the group decides).** Plan and rules, fixed before the
results: `docs/plans/2026-12-23/21-30-MetricsBeyondAuroc/plan.md`.

**Headline.** When hospital-1 sepsis patients are thinned to hospital 2's test rates (only m and
δ, values kept), AUROC falls by only 0.015-0.021, but the models' risk numbers go wrong: observed
÷ predicted (O/E) rises by 0.20-0.50 in all five models (from about 1, i.e. calibrated, to 1.1-1.8,
i.e. under-predicting by 10-45%), and an alarm set on validation data to catch 80% of the
pre-sepsis hours catches 7-11 points fewer. The alarms get fewer, not much better: precision
(PPV) rises by only 4-10% of its value (1.7% to 1.8%). The challenge's own utility score falls
in every model, but its interval excludes 0 only for GRU-D and TCN. The Transformer changes least
on every metric. Brier score does not move at all, so it cannot see this either.

Second finding, without any perturbation: models with the same AUROC differ a lot in
calibration. Mortality AUROC is 0.864-0.873 for all five, but O/E ranges from 0.81
(Transformer, over-predicts) to 1.56 (TCN, under-predicts by a third) and Hosmer-Lemeshow H
from 17 to 115.

## Runs

Retrained in the cloud container (no E7-E10 checkpoint survives outside Matteo's Modal account):
forward-fill `all`, five models, tuned configs, seeds 0-2, sepsis trained at hospital 1 and
mortality, 30 runs (`slurm/run_e12.sh`). Sepsis: thinning to hospital-2 rates, thinning seeds
0-2, everything thinned and only m and δ (`--channel pattern`). Mortality: 10% random removal,
seeds 0-2, same two arms. The recorded hospital-1 AUROC (0.750-0.767) matches the protocol runs.
The `values` runs (plan item 3) were not run.

```bash
bash slurm/run_e12.sh sepsis all && bash slurm/run_e12.sh mortality all
python scripts/e12_metrics.py --task sepsis
python scripts/e12_metrics.py --task mortality
```

Thresholds are set on each run's hospital-1 validation predictions, never on a test set:
alarm at 80% sensitivity (sepsis) or 50% (mortality); the utility threshold and the Event 1
threshold that maximise each score. Means of 3 training seeds (and 3 thinning or removal
draws); 95% intervals from 1000 resamples of the test patients, paired (same patients).
Calibration (O/E, Brier, log loss, slope) uses all hours; alarm metrics and AUROC the pre-onset
hours (D18); utility every hour of the record cut at ICU hour 59 (D15), so it is not the
challenge's leaderboard number. Calibration slope and H have no interval (not additive over
patients).

## Sepsis: only m and δ thinned, hospital-1 test patients (`sepsis_changes.csv`)

clean → thinned (change [95% interval]):

| Model | AUROC | O/E | sensitivity at τ | PPV at τ | share of hours flagged | utility |
| --- | --- | --- | --- | --- | --- | --- |
| GRU | 0.758 → 0.740 | 1.03 → 1.35 (+0.32 [+0.27, +0.37]) | 0.82 → 0.71 (-0.10 [-0.14, -0.07]) | 0.0173 → 0.0183 (+0.0010 [+0.0002, +0.0019]) | 0.44 → 0.36 | 0.170 → 0.143 (-0.027 [-0.057, +0.007]) |
| GRU-D | 0.758 → 0.737 | 0.84 → 1.10 (+0.25 [+0.22, +0.29]) | 0.85 → 0.75 (-0.10 [-0.13, -0.07]) | 0.0170 → 0.0182 (+0.0012 [+0.0005, +0.0019]) | 0.46 → 0.38 | 0.157 → 0.102 (-0.055 [-0.087, -0.020]) |
| ODE-RNN | 0.750 → 0.735 | 0.98 → 1.33 (+0.35 [+0.29, +0.40]) | 0.83 → 0.73 (-0.11 [-0.13, -0.08]) | 0.0165 → 0.0177 (+0.0012 [+0.0005, +0.0020]) | 0.47 → 0.38 | 0.155 → 0.126 (-0.029 [-0.053, +0.000]) |
| Transformer | 0.767 → 0.750 | 1.06 → 1.27 (+0.20 [+0.17, +0.24]) | 0.83 → 0.76 (-0.07 [-0.10, -0.04]) | 0.0173 → 0.0180 (+0.0006 [-0.0001, +0.0013]) | 0.44 → 0.39 | 0.185 → 0.171 (-0.014 [-0.038, +0.013]) |
| TCN | 0.758 → 0.739 | 1.28 → 1.78 (+0.50 [+0.42, +0.58]) | 0.83 → 0.72 (-0.11 [-0.15, -0.09]) | 0.0167 → 0.0184 (+0.0016 [+0.0007, +0.0025]) | 0.46 → 0.36 | 0.188 → 0.140 (-0.048 [-0.081, -0.013]) |

Brier stays at 0.014 in every model (change within ±0.0002); log loss rises by 0.001-0.003; the
calibration slope falls by 0.03-0.06. Thinning everything (values too) gives nearly the same
changes (`sepsis_changes.csv`, `thinned_all`): the fall comes through m and δ, as in E7.

**Addendum, 26 Dec (AUROC interval).** The AUROC change above was a point estimate. Same rows,
runs and patient resamples (`scripts/e12_auroc_ci.py`, `sepsis_auroc_changes.csv`): GRU −0.018
[−0.031, −0.006], GRU-D −0.021 [−0.033, −0.008], ODE-RNN −0.015 [−0.027, −0.004], Transformer
−0.017 [−0.029, −0.006], TCN −0.019 [−0.032, −0.008]. So the ranking does get worse in every model,
by a small amount.

## Rules (`sepsis_verdict.json`)

- **E12.1 holds:** O/E rises with the interval above 0 in 5 of 5 models.
- **E12.2 holds:** sensitivity falls with the interval below 0 in 5 of 5, and PPV rises by at most
  0.0016 (rule: no more than 0.01). The 0.01 margin was too loose for a base PPV of 1.7%; in
  relative terms PPV rises 4-10%, so the honest reading is "fewer alarms, almost as imprecise".
- **E12.3 fails:** utility falls in all five, but the interval lies below 0 in only 2 of 5
  (GRU-D, TCN). The challenge score sees the shift only partly at this sample size.

## Hospital 2 as recorded (`sepsis_metrics.csv`)

| Model | hospital-1 AUROC | O/E | slope | utility | hospital-2 AUROC | O/E | utility |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GRU | 0.758 | 1.03 | 0.72 | 0.170 | 0.698 | 0.83 | -0.041 |
| GRU-D | 0.758 | 0.84 | 0.79 | 0.157 | 0.692 | 0.76 | 0.026 |
| ODE-RNN | 0.750 | 0.98 | 0.76 | 0.155 | 0.703 | 0.56 | -0.048 |
| Transformer | 0.767 | 1.06 | 0.83 | 0.185 | 0.726 | 0.92 | 0.060 |
| TCN | 0.758 | 1.28 | 0.79 | 0.188 | 0.650 | 1.51 | 0.070 |

At the real hospital 2 four of five models **over**-predict (O/E 0.56-0.92), the opposite of
thinning, which makes them under-predict. So thinning to hospital-2 rates does not reproduce
hospital 2's calibration (with E11: rates, not panels or patients). The TCN's hospital-2 numbers
include the EtCO2 artefact (E9.3) and are not interpreted. Utility at hospital 2 is near zero
for every model.

## Mortality (`mortality_metrics.csv`, `mortality_changes.csv`; E12.4, descriptive)

| Model | AUROC | O/E | slope | H (Event 2) | Event 1 | O/E change, 10% removal of m and δ | sensitivity change | AUROC change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GRU | 0.870 | 1.13 | 0.92 | 22 | 0.516 | +0.028 [+0.022, +0.033] | -0.010 [-0.022, +0.001] | -0.002 |
| GRU-D | 0.873 | 1.08 | 0.89 | 32 | 0.517 | +0.004 [-0.005, +0.012] | -0.019 [-0.032, -0.006] | -0.005 |
| ODE-RNN | 0.864 | 1.03 | 0.98 | 17 | 0.493 | -0.022 [-0.025, -0.019] | +0.010 [+0.001, +0.020] | -0.001 |
| Transformer | 0.871 | 0.81 | 0.90 | 43 | 0.524 | +0.031 [+0.026, +0.035] | -0.025 [-0.040, -0.012] | -0.001 |
| TCN | 0.865 | 1.56 | 0.94 | 115 | 0.496 | +0.122 [+0.106, +0.139] | -0.029 [-0.042, -0.016] | -0.001 |

10% random removal is a small change of the pattern (E7 part A), and every change is small;
direction differs between models. The larger point is the clean column: the same AUROC hides
calibrations from 0.81 to 1.56.

## Limits

- One operating point per metric; the 80% alarm flags 36-47% of all pre-onset hours, so PPV is
  low at hospital 1 already (hourly labels are rare).
- `values` models not run, so this table does not separate the pattern from lost information by
  a values-only reference; the m-and-δ-only arm does that instead (as E7's C_ff).
- Three training seeds; the hospital-2 numbers are exploratory (RQ3).
- Sepsis label is built from lab values (SOFA), so measurement and label are partly linked.

Files: `sepsis_metrics.csv`, `sepsis_changes.csv`, `sepsis_verdict.json`, `mortality_metrics.csv`,
`mortality_changes.csv`. Code: `src/missingness/eval/calibration.py` (the utility is checked
against the official `evaluate_sepsis_score.py` on 2,000 random patients), `scripts/e12_metrics.py`,
`scripts/e12_val_predictions.py`, `slurm/run_e12.sh`.
