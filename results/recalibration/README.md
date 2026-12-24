# E14: does a simple fix undo the alarm loss under thinning?

**RQ2 (narrative N2). Status: support** (proposed, 24 Dec; the group decides). Plan and rules,
fixed before the runs: `docs/plans/2026-12-24/12-40-ArchitectureEvidenceAndRecalibration/plan.md`.

**Headline.** Re-setting the alarm threshold on unlabelled validation records thinned to
hospital-2 rates (so that they alarm as often as before) brings back about two thirds of the lost
sensitivity in all five models: the loss shrinks from 7-11 points to 3-4 points, at the same alarm
rate. Full logistic recalibration with labels fixes the risk numbers (O/E 0.95-0.97 in all five,
from 1.10-1.78) but overshoots the alarm: sensitivity rises 3-12 points above clean, alarms rise by
12-32 points of all pre-onset hours, and PPV falls by about a quarter. Neither fix restores the
clean alarm (E14.1 fails for both); recalibration passes E14.2.

Runs: the 15 sepsis `all` runs of E12 (five models, seeds 0-2, trained at hospital 1). Test set:
hospital-1 test patients thinned to hospital-2 rates, values kept, only m and δ thinned (channel
pattern), thinning seeds 0-2. The fixes are fitted on the hospital-1 validation set thinned the
same way (`scripts/e14_recalibration.py predict`); the test set only scores. Means of 3 training
seeds; 95% intervals from 1000 paired resamples of the test patients. Tables: `e14_fixes.csv`,
`e14_verdict.json`.

## Sensitivity of the alarm (pre-onset hours; threshold set at 80% on clean validation)

| | clean | thinned, no fix | label-free threshold | recalibrated |
| --- | --- | --- | --- | --- |
| GRU | 0.815 | 0.710 | 0.787 | 0.921 |
| GRU-D | 0.846 | 0.747 | 0.808 | 0.878 |
| ODE-RNN | 0.833 | 0.725 | 0.807 | 0.914 |
| Transformer | 0.827 | 0.758 | 0.798 | 0.931 |
| TCN | 0.834 | 0.719 | 0.797 | 0.953 |

Change against clean, label-free: −0.026 to −0.038, every interval below 0 (E14.1: within 0.03
for GRU, ODE-RNN, Transformer; not for GRU-D, TCN). Recalibrated: +0.03 to +0.12, every interval
above 0.

## The price of each fix

| | O/E clean | O/E no fix | O/E recalibrated | alarm rate clean | alarm rate recalibrated | PPV clean | PPV recalibrated |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GRU | 1.03 | 1.35 | 0.97 | 0.44 | 0.66 | 0.017 | 0.013 |
| GRU-D | 0.84 | 1.10 | 0.96 | 0.46 | 0.58 | 0.017 | 0.014 |
| ODE-RNN | 0.98 | 1.33 | 0.96 | 0.47 | 0.66 | 0.016 | 0.013 |
| Transformer | 1.07 | 1.27 | 0.95 | 0.44 | 0.69 | 0.017 | 0.013 |
| TCN | 1.28 | 1.78 | 0.96 | 0.46 | 0.78 | 0.017 | 0.011 |

- The label-free threshold keeps the alarm rate (change below 0.2 points) and the PPV (−0.0005 to
  −0.0007). It does not touch the risk numbers, so O/E stays as without a fix.
- Recalibration is fitted on all hours (as O/E, E12), and post-onset hours dominate the positives,
  so it lifts the whole risk scale; the fixed clean threshold then flags far more pre-onset hours.

## Reading and limits

- The cheap, label-free fix recovers most of the alarm loss: a site that re-sets its threshold on
  its own unlabelled data would lose 3-4 points of sensitivity instead of 7-11. What remains is a
  loss of ranking among the pre-onset hours, not a scale shift.
- Recalibration needs labelled data at the new rates and here trades a calibration fix for many
  more alarms. A recalibration fitted on pre-onset hours only, or a threshold re-set after it,
  was not run.
- The thinned validation set is thinned to hospital 2's test rates, the same target as the test
  set: an idealisation of "a few days of unlabelled records from the new site".
- The utility column in `e14_fixes.csv` keeps the clean utility threshold for every fix; it was
  not re-fitted.
