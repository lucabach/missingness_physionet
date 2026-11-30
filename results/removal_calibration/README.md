# Calibrating the removal check (L3)

Page with the figures: `report.html`. **Proposed, not agreed by the group: a preview.**

## Result (30 Nov, 90 runs, rule `busy_draws`)

The check does not see a planted busy-hour habit, even a strong one. Primary setting (extras, 10%),
mean of 3 seeds, all − values:

| | habit worth at s = 2 (rule-off loss) | M2 at s = 2 | real models' M2 |
| --- | --- | --- | --- |
| GRU | 0.178 [0.156, 0.204] | +0.004 [−0.002, +0.009] | −0.002 [−0.006, +0.002] |
| GRU-D | 0.170 [0.146, 0.195] | +0.005 [−0.000, +0.010] | +0.003 [−0.002, +0.008] |
| ODE-RNN | 0.180 [0.155, 0.207] | +0.004 [−0.002, +0.010] | −0.001 [−0.004, +0.002] |

- By the reading fixed before M2 was seen (`plan.md` section 8) there is **no detection threshold X**
  in the primary setting for any model (`thresholds.csv`). One of the 18 model × setting cells has
  one (GRU, extras 5%), only at the strongest habit. The sentence "any real effect is smaller than
  X" is not available.
- Of 72 intervals with a planted habit, 2 lie above 0 and 4 below (about 4 expected by chance; they
  share patients and draws). M2 leans to +0.004 to +0.005 at s = 2 in all three models at 5 and 10%.
- So M2 near 0 on the real models is not evidence of no sensitivity. It is not evidence of
  sensitivity either.
- At s = 2 removing 10% of values costs `all` at most 0.007 AUROC in each arm, against 0.21 to 0.23
  for switching the habit off. The two arms share most of what they remove (last section). Other
  explanations were not tested.
- Limits: one habit, mortality only, one planting seed, one removal seed.

Scripts: `scripts/modal_runs.py`, `planted_trace.py`, `calibration_table.py`, `calibration_report.py`.
Cost 30 Nov: 1.80 USD by Modal's report at 14:37 (it can lag).

# Earlier: specificity check and first pilot, 28 Nov 2026

> **Correction, 30 Nov.** The first version of this page said the GRU learns the planted habit
> "mostly as counts" and that the timing-off loss bounds the timing part. Neither was tested, and
> neither is supported. `busy_extras` breaks up panels that are measured together, and that trace alone
> gives AUROC 0.95 at s = 2 without a neural network (`planted_trace.csv`). Timing off keeps the
> trace. The step-3 pilot below therefore cannot say *how* the GRU recognises the habit, and its
> grid is withdrawn. The calibration continues with the rule `busy_draws`.

Plan: `docs/plans/2026-11-28/17-16-RemovalCheckCalibration/`. **Proposed, not yet a decision:**
these runs are a preview before the D-entry (as Luca's D29 preview). Mortality (PhysioNet 2012,
Silva et al. 2012), GRU, Modal CPU containers. `runs.csv` has every score and `measures.csv`
M2 and M3 (`modal run scripts/modal_runs.py::measures`). Intervals: 95% paired patient
bootstrap; * = interval excludes 0.

## Step 2 · Specificity: the removal check on the planted-HR runs (E5 / D24, seeds 0–2)

The planted HR habit (HR kept with probability 0.8 if the patient died, 0.8 / s otherwise) has
nothing to do with busy hours. M2 = extra loss of `all` over `values` under state-dependent
removal, against random removal of the same values per variable:

| strength (rule-off loss, all − values) | extras 5% | 10% | 15% | whole hours 20% | 25% | 30% |
| --- | --- | --- | --- | --- | --- | --- |
| 1 (−0.000) | −0.001 | −0.000 | +0.003 | −0.001 | +0.001 | +0.001 |
| 1.05 (+0.003) | +0.002 | +0.004 * | −0.003 | +0.001 | +0.002 | +0.005 |
| 1.1 (+0.030) | −0.001 | +0.004 | −0.003 | −0.002 | +0.003 | −0.000 |
| 1.2 (+0.141) | +0.001 | +0.001 | −0.003 | −0.000 | −0.000 | −0.011 * |

- With the extras rule (D5), M2 stays within ±0.004 at every strength, although switching the HR
  habit off costs up to 0.14. One interval of 12 excludes 0 (+0.004 [+0.000, +0.007]), which is
  what chance gives. M2 does not react to a strong habit that is not about busy hours.
- With whole busy hours (D27) at 30% and the strongest rule, M2 is negative (−0.011
  [−0.019, −0.002]), one interval of 12. Possible reason, not tested: random removal takes HR out
  of hours that keep their other tests, which looks like the planted habit.
- So a strong habit that is not about busy hours does not raise M2, and "M2 ≈ 0" cannot be read
  as "the model ignores the pattern". GRU only.

## Step 3 · Pilot: the planted busy-hour rule (GRU, seed 0)

Each extra measurement of a busy hour (D5) is kept with probability 0.8 if the patient died
and 0.8 / s otherwise. Test AUROC and M3 (rule on minus the condition; all − values):

| s | `all` | rule off | timing off | M3 loss_off | M3 timing_off | `values` |
| --- | --- | --- | --- | --- | --- | --- |
| 1.1 | 0.869 | 0.863 | 0.869 | +0.003 [−0.001, +0.007] | −0.001 [−0.004, +0.003] | 0.860 |
| 1.25 | 0.904 | 0.805 | 0.885 | +0.097 [+0.078, +0.116] * | +0.018 [+0.011, +0.026] * | 0.861 |
| 1.5 | 0.962 | 0.758 | 0.936 | +0.197 [+0.170, +0.223] * | +0.023 [+0.013, +0.032] * | 0.863 |
| 2 | 0.990 | 0.743 | 0.962 | +0.232 [+0.205, +0.260] * | +0.028 [+0.019, +0.037] * | 0.866 |

- The `all` model learns the planted habit quickly; s = 2 saturates (test AUROC 0.990).
- Switching the rule off costs 0.10–0.23 from s = 1.25 on; moving the same deletions to random
  hours (timing off) costs 0.02–0.03. Timing off keeps both the counts and the deletion trace, so
  this does not separate timing from counts (see the correction above).
- The `values` model barely reacts (rule-off loss at most 0.015): forward fill leaks little of
  this habit.
- M2 was not computed on this pilot.

Caveats: one seed and the GRU only.

Cost of the smoke test, both steps and the measures: 0.43 USD (Modal, 28 Nov).

## Why the rule was changed, and what the random arm removes (30 Nov, `scripts/planted_trace.py`)

Logistic regression on the planted records, mortality test set: can it tell the outcome from the
deletion trace alone (broken panels, empty hours), or from the busy-hour counts (the habit)?

| rule at s = 2 | trace AUROC | habit AUROC |
| --- | --- | --- |
| `busy_extras` (single extra tests, 28 Nov pilot) | 0.952 | 0.958 |
| `busy_hours` (whole busy hours) | 0.923 | 0.915 |
| `busy_draws` (everything non-routine in a busy hour together) | 0.585 | 0.851 |
| no planted habit (`busy_draws`, s = 1) | 0.470 | 0.591 |

Separately (`arm_overlap.csv`): the random arm of the removal check also takes 66-71% of its values
from busy hours, because labs are mostly measured there and the matching is per variable. The two
arms differ on only about a third of the removed values, which by itself keeps M2 small.
