# E13: does the Transformer really shift least, and is its clock the reason?

**RQ2 (narrative N4). Status: support** (proposed, 24 Dec; the group decides). Plan and rules,
fixed before the runs: `docs/plans/2026-12-24/12-40-ArchitectureEvidenceAndRecalibration/plan.md`.

**Headline.** With 8 training seeds per model instead of 3, the Transformer's predicted odds of
sepsis fall by only 4-12% when hospital-1 patients are thinned to hospital-2 rates (only m and δ,
values kept), against a mean of 16-25% for the GRU, GRU-D, ODE-RNN and TCN. It is the smallest of
the five in 7 of 8 seeds, and the seed-level interval of the difference excludes 0 against each of
the four (rule E13.1 holds). It is also the most accurate model (AUROC before onset 0.768). The
pre-registered explanation fails: without its hour encoding the Transformer still shifts little
(−10%, interval of the difference includes 0, E13.2), and giving the GRU the hour does not make it
shift less (E13.3).

Runs: sepsis, trained at hospital 1, forward fill `all`, tuned configs; GRU, GRU-D, ODE-RNN,
Transformer, TCN seeds 0-7 (seeds 0-2 are the E12 runs), Transformer without hour encoding
(`model.clock=false`) and GRU with the hour as an input (`model.clock=true`), seeds 0-7: 56 runs,
all in the cloud container. Readout C_ff (E9.1): per patient, mean change of the logit over all
hours, mean of thinning seeds 0-2. Comparisons use the training seed as the unit: 95% intervals
from 10,000 bootstrap resamples of the 8 seeds of each arm. Tables: `e13_runs.csv` (one row per
run), `e13_arms.csv`, `e13_contrasts.csv`, `e13_verdict.json`.

## Change of the predicted odds per training seed (%, only m and δ thinned)

| seed | GRU | GRU-D | ODE-RNN | Transformer | TCN | Transformer, no clock | GRU, with clock |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | −18 | −16 | −21 | −12 | −16 | −10 | −24 |
| 1 | −15 | −17 | −34 | −5 | −19 | −2 | −10 |
| 2 | −15 | −15 | −23 | −9 | −30 | −13 | −17 |
| 3 | −15 | −22 | −34 | −6 | −31 | −16 | −25 |
| 4 | −12 | −20 | −24 | −5 | −19 | −8 | −19 |
| 5 | −14 | −21 | −25 | −10 | −31 | −16 | −16 |
| 6 | −21 | −15 | +8 | −4 | −24 | −7 | −16 |
| 7 | −20 | −2 | −19 | −5 | −24 | −10 | −13 |
| mean | −16 | −16 | −23 | −7 | −25 | −10 | −18 |
| AUROC before onset | 0.757 | 0.757 | 0.744 | 0.768 | 0.760 | 0.754 | 0.757 |

## Rules

- **E13.1 holds.** Smallest |C_ff| in 7 of 8 seeds (seed 7: GRU-D −2%). |C_ff| difference
  against the Transformer, seed-level interval: GRU +0.10 [0.07, 0.14], GRU-D +0.10 [0.05, 0.15],
  ODE-RNN +0.20 [0.12, 0.27], TCN +0.21 [0.15, 0.26].
- **E13.2 fails.** No clock − Transformer: +0.03 [−0.01, +0.07]. The clock explanation is dropped.
- **E13.3 fails.** GRU − GRU with clock: −0.01 [−0.06, +0.03].
- **E13.4 holds.** Cost in AUROC: no clock 0.013, GRU with clock 0.000 (both under 0.02).

## Mask or gaps (seeds 0-2, % change of the odds)

| | only the mask m | only the gaps δ |
| --- | --- | --- |
| GRU | +2.3 | −16.9 |
| GRU, with clock | +2.3 | −18.6 |
| Transformer | +4.5 | −12.7 |
| Transformer, no clock | +4.9 | −12.3 |

The Transformer reacts less to the gaps, and its mask part pushes the other way a little more, so
the two partly cancel. The clock changes neither.

## Reading and limits

- The "what" is now firm: across 8 seeds the Transformer is the least sensitive to the
  measurement change, and the most accurate. Which model shifts most still depends on the seed
  (ODE-RNN in 4, TCN in 4); single seeds of the others can be small (ODE-RNN seed 6, GRU-D seed 7).
- The "why" is open: not the absolute clock. Remaining candidates (attention averaging over many
  past hours; its smaller learning rate from tuning) were not tested.
- Eight seeds make a bootstrap over seeds rough; the 7-of-8 count and the per-seed table carry
  the claim as much as the intervals.
- Sepsis only, thinning to one hospital's rates, `all` inputs only.
