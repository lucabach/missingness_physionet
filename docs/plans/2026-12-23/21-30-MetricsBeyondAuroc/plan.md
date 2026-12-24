# E12: metrics beyond AUROC (calibration, alarm precision, the challenges' own scores)

*Luca, with an agent, 23 Dec 2026. Branch `claude/project-thread-4t0fa2`. Luca asked for it on
23 Dec ("go for it", after: "shouldn't we measure whether the risk numbers are still right?").
Label E12 (`docs/current/labels.md`). Plan and rules committed before any E12 number is seen.*

## Why

AUROC only scores the order of patients. Thinning the measurement pattern lowers almost every
predicted risk by a similar fraction (E7, E9: odds −9% to −30%), so the order and AUROC barely
change while the risk numbers and the alarms do. The questions a clinician asks are different:
are the risk numbers right (calibration), and when the alarm goes off, how often is it right
(precision, PPV)? Both challenges built scores for exactly this: the 2019 utility (Reyna et al.
2020) and the 2012 Event 1 and Event 2 scores (Silva et al. 2012). E7 and E9 already have
calibration-in-the-large, decile calibration, Brier and alarm sensitivity for sepsis; E12 adds
precision, calibration slope, the challenge scores and mortality, in one table for five models.

## Runs

No checkpoint from E7-E10 survives outside Matteo's Modal account, so the runs are retrained
in the cloud container with the tuned configs (`configs/experiment/<task>_<model>.yaml`),
forward fill, trained at hospital 1 (sepsis), seeds 0-2. In order, as time allows:

1. Sepsis `all`, five models (GRU, GRU-D, ODE-RNN, Transformer, TCN): 15 runs. Evaluation:
   `--perturb thin --seed 0 1 2` and the same with `--channel pattern` (only m and δ thinned,
   values clean, as C_ff).
2. Mortality `all`, five models: 15 runs. Evaluation: `--perturb random --p 0.10 --seed 0 1 2`
   with `--channel pattern`.
3. If time: the `values` runs of both tasks (another 30), for "thinning everything" against the
   values model and for hospital 2.

## Metrics (`missingness.eval.calibration`)

Every interval: 1000 resamples of test patients; a thinned-minus-clean change is paired (same
patients and draws; mean over the three thinning or removal seeds, then over training seeds).

- **O/E**: observed positives ÷ sum of predicted risks. 1 is calibrated on average; above 1 the
  model under-predicts.
- **Calibration slope**: slope of a logistic regression of the label on the predicted
  log-odds (1 is ideal; below 1 too extreme, above 1 too timid).
- **Brier** and **log loss**.
- **Alarm metrics** at a fixed threshold τ, set on the **hospital-1 validation set** (not on a
  test set) so that 80% of its positive pre-onset hours are flagged (sepsis), or so that the
  validation sensitivity is 50% (mortality: about the share at which min(Se, +P) peaks in the
  challenge): sensitivity, **PPV** (share of alarms that are positive), alarm rate.
- **Sepsis utility** (PhysioNet 2019): the official per-hour rewards and penalties of
  `evaluate_sepsis_score.py` (physionetchallenges/evaluation-2019: early true alarms up to +1,
  late misses down to −2, false alarms −0.05), normalised as (U − U_none) / (U_best − U_none).
  Binary prediction at a threshold τ_U chosen to maximise utility on the hospital-1 validation
  set, then fixed. Our records end at ICU hour 59 (D15), so this is the utility of the cut
  records, not the challenge's number.
- **Mortality, 2012 Event 1**: min(Se, +P) at the validation threshold that maximises it.
  **Event 2**: the challenge's Hosmer-Lemeshow H over risk deciles (with the +0.001 term).

Sepsis threshold metrics use pre-onset hours (D18); utility uses every hour of the cut record,
as the challenge does. Mortality is per patient.

## Rules (fixed before the results)

1. **E12.1, calibration moves.** Sepsis, hospital-1 test patients, only m and δ thinned: O/E of
   the `all` model rises, with the paired interval above 0, in at least four of five models.
   Otherwise: "calibration moves in k of 5 models".
2. **E12.2, the alarm gets fewer, not better.** Same setting: sensitivity at τ falls (interval
   below 0) in at least four of five models, **and** PPV does not rise by more than 0.01 in any
   of them. Otherwise the alarm result is worded as what it is (e.g. "fewer but more precise").
3. **E12.3, the challenge score sees it.** Normalised utility falls (interval below 0) under m and
   δ thinning in at least four of five models, while the AUROC change is reported next to it.
4. **E12.4, mortality.** Descriptive: O/E, H and Event 1 change under 10% random removal of m and
   δ. Expected small (E7 part A: odds −3.5% to −7%); no rule.
5. Every result is a change for the **same patients and values**; it is never described as
   "measured like hospital 2" (Parthiv's E11 diagnostics: thinning keeps rates, not panels).

## Output

`scripts/e12_metrics.py` → `results/metrics_beyond_auroc/` (tables, README with the headline,
rules and verdicts); rows in `docs/current/conclusions.md`; narrative N2 updated.
