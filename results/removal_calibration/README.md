# Calibrating the removal check (L3): specificity check and pilot, 28 Nov 2026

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
- With whole busy hours (D27) at 30% and the strongest rule, M2 turns negative (−0.011
  [−0.019, −0.002]). Matched random removal then takes HR values out of hours that keep their
  other measurements, which is what the planted habit looks like, so random removal hurts more.
- So M2 tests busy-hour timing only. A habit that sits elsewhere does not raise it and can even
  push it below 0, and "M2 ≈ 0" cannot be read as "the model ignores the pattern".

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
- **Most of what it learns is the number of measurements, not their timing.** Switching the
  rule off costs 0.10–0.23. Moving the same deletions to random hours (timing off, counts kept)
  costs only 0.02–0.03. M2's random arm is matched per variable, so M2 can at most see this
  timing part.
- The `values` model barely reacts (rule-off loss at most 0.015): forward fill leaks little of
  this habit.
- **Proposed grid for step 4:** s ∈ {1, 1.1, 1.25, 1.5}. That spans no timing signal (1.1),
  the steep part (1.25) and close to the plateau (1.5), without saturation. It was chosen on M3
  only; M2 was not computed on the pilot.

Caveats: one seed and the GRU only. Timing off also deletes values in hours the rule never
touches, an input the model never saw in training, so its loss is an upper bound on the timing
part.

Cost of the smoke test, both steps and the measures: 0.43 USD (Modal, 28 Nov).
