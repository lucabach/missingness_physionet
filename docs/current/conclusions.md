# Findings: everything the group ran, what it found, what goes in the report

*Kind: living (update the row of an experiment in the same commit as its results). Map of all
docs: [docs/README.md](../README.md). Last update: 2026-12-24 (Luca: E12, E13, E14). Replaces the version of
19 Nov (GRU only): `git show a195285:docs/current/conclusions.md` for its text.*

This is the one overview of the project's results. One row per experiment, grouped by research
question. Each row says who ran it, its **status**, its result in one line with the number, and
where the full result is. The report is written from this file.

- **report**: a main result of the report.
- **support**: backs a main result (method check, robustness); appendix or one sentence.
- **dropped**: done but not used, or stopped; the row says why.
- **open**: proposed, not run; needs a decision.

The statuses are Matteo's proposal of 16 Dec until the group agrees on them.

Names (E2, D29, C_ff, ...) are explained in `docs/current/labels.md`; how every run is done in
`docs/current/protocol.md`; the questions themselves in `docs/current/research_questions.md`
(proposed rewording D32).

## Setup in brief

Two tasks: in-hospital mortality from the first 48 h (PhysioNet 2012, Silva et al. 2012) and
hourly sepsis prediction, trained at hospital 1 and tested at hospitals 1 and 2 (PhysioNet 2019,
Reyna et al. 2020; Goldberger et al. 2000). Five models: GRU, GRU-D, ODE-RNN (core), Transformer,
TCN (extensions, D30, D31). Each in three input variants: `values`, `pattern` (only when and how
often variables are measured: mask m and time gaps δ), `all`. Test AUROC, mean of seeds 0-2,
95% intervals from resampling patients. Sepsis headline: hours before onset.

## RQ1: how much information does the measurement pattern carry?

**Answer so far:** the pattern is usable on its own but adds little to the values.

| Exp | What | Who | Status | Result | Where |
| --- | --- | --- | --- | --- | --- |
| E2 | information ablation, 5 models | Matteo (GRU), Giulio (GRU-D, ODE-RNN), Matteo (Transformer, TCN) | report | the pattern alone gets 65-73% (mortality) and 83-88% (sepsis) of the way from chance to the full model (S); adding it to the values gains Δmask -0.001 to +0.012 (mortality) and +0.034 to +0.051 (sepsis, hospital 1) | `results/measures.csv`; `results/extension_models/` (branch `matteo/rq2-architectures`) |
| E6 | how much of the pattern a forward-fill `values` model sees (leak audit, decoded pattern, snapshot view) | Luca | support | 81-88% of measurements show up as a change of the filled value; with a common schedule (snapshot) the pattern adds nothing (Δmask about 0). So Δmask is a lower bound | `results/leak_audit/`, `results/rq2_redesign/` |
| D28 | SOFA check: hide the pattern of the 5 variables the sepsis label is built from | Luca | support | costs +0.009 to +0.019 AUROC before onset; more than 5 random variables in some cells. Caveat for sepsis: label and measurement are partly linked | `results/sofa_check_neural/` |
| – | classical baselines | Luca | support | gradient boosting: Δmask 0 to +0.01 | `results/baselines.csv` |

## RQ2: when only the measurement process changes, how do predictions change?

**Answer so far:** the ranking (AUROC) slips a little (about 0.02); the predicted risk, the
calibration and alarms at a fixed threshold move a lot. The standard removal check (M2) cannot see
this; the risk readout can. Training the habit away (E10) removes the shift only with the
pattern's useful information.

| Exp | What | Who | Status | Result | Where |
| --- | --- | --- | --- | --- | --- |
| E3 | removal check M2: tests removed where the patient's state suggests vs at random, 5 models | Matteo, Giulio, Luca (D27: whole busy hours, 20-30%) | report, as a negative | M2 about 0 for all five models, every interval within -0.007 to +0.010; also at 20-50% removal | `results/measures.csv`, `results/rq2_redesign/`, `results/extension_models/` |
| E7 | can M2 see a planted testing habit? | Matteo | report | no: even a habit worth 0.17 AUROC leaves M2 inside its noise. So "M2 = 0" does not mean "no sensitivity" | `results/removal_calibration/` (branch `matteo/removal-calibration`) |
| E5 | planted heart-rate habit (M3), 5 models | Matteo (GRU), Giulio, Matteo (D31) | support | every `all` model picks the habit up from strength 1.1 and loses it when it is switched off; `values` models never do (H4) | `results/measures.csv`, `results/extension_models/` |
| E7 | risk readout C_ff: change of predicted risk when only m and δ are perturbed, with a planted-habit ruler (mortality) | Matteo | report | detects weak planted habits; the real models move less than a model with a habit worth 0.005-0.026 AUROC (all 5 models) | `results/removal_calibration/`, `results/extension_models/` |
| E7 | sepsis, hospital-1 patients thinned to hospital-2 test rates (part D) | Matteo | report | predicted odds fall 9-30% through m and δ alone (Transformer least, ODE-RNN most), and calibration gets worse | same |
| E7 | sepsis ruler | Matteo | report | the fall is at most that of a planted habit worth 0.006-0.016 AUROC | `results/removal_calibration/` |
| E7 | which tests drive the fall; where in the risk range | Matteo | support | the 9 variables whose rates differ most between hospitals (mostly blood gases); the fall is largest in the highest-risk hours | same |
| E8 | training with random removal (augmentation), 3 models | Matteo | report, as a negative (deep-learning angle) | does not remove the shift, at no AUROC cost | same |
| E8b | augmentation targeted at the 9 rate-different variables | – | open | | |
| E11 (Parthiv's P2) | train on hospital-1 records thinned to hospital 2's per-variable rates (marginal, Zhou et al. 2023), against recorded training and uniform thinning with the same budget; GRU, seeds 0-2, one thinning draw | Parthiv | report, as a negative (proposed) | the rate gap to hospital 2 narrows from 4.9 to 1.7 points, but hospital-2 pre-onset AUROC does not improve: 0.694 vs 0.698 recorded (−0.004 [−0.017, +0.008]); uniform thinning is lower (−0.008 [−0.014, −0.001]); on hospital 1 thinned at test time marginal training is +0.004 (interval includes 0) | `results/observation_shift/` |
| E11 diagnostics | what rate thinning does to the joint pattern | Parthiv | support | thinning matches the marginal rates but not the panels: P(Hct observed given Hgb observed) falls from 97.9% to 47.4% (97.9% at hospital 2), and measurements per hour fall to 5.9 against 7.0 (hospital 1) and 6.5 (hospital 2), because 10 variables hospital 2 measures more cannot be added. Caveat for every thinning result (E4, E7 part D) | `results/observation_shift/distribution_diagnostics/` |
| E9 | checks without training: C_ff per seed, the mask and the gaps apart, alarms at a fixed threshold | Matteo | support (proposed: E9.4 into the report) | an alarm set at 80% flags 67-73% of pre-sepsis hours after thinning of m and δ only, AUROC -0.020 to -0.027; the gaps δ carry the fall (mask alone -7% to +4% odds); the Transformer shifts least in every seed (-5% to -12%, others -15% or more), which model shifts most changes with the seed | `results/risk_checks/` (branch `matteo/risk-checks`) |
| E10 | invariance training: a loss that asks for the same risk when only m and δ are thinned, 5 models x weights 1, 10, 100 (deep-learning angle) | Matteo | report, as a negative (proposed) | removes the shift (at w = 1 6-49% of it is left, at w = 10 at most 8%) but costs 0.009-0.033 hospital-1 AUROC and most of the gain from the pattern (13-70% kept), and hospital-2 AUROC falls in every model: by rules E10.1-E10.3 it does not work (only the GRU meets all three) | `results/invariance_training/` (branch `matteo/risk-checks`) |
| E12 | metrics beyond AUROC: O/E, Brier, slope, alarm sensitivity and PPV at a validation threshold, 2019 utility; 2012 Event 1 and H; five models, retrained in the cloud (30 runs, `all` only) | Luca | report (proposed) | sepsis, only m and δ thinned: AUROC −0.015 to −0.021 (intervals below 0, addendum 26 Dec), but O/E +0.20 to +0.50 in all five (calibrated → under-predicting by 9-44%), alarm sensitivity −7 to −11 points, PPV almost unchanged (1.7% → 1.8%), Brier unchanged; utility falls in all five, interval below 0 in 2 (rule E12.3 fails); Transformer least on every metric. At the real hospital 2 four of five over-predict (O/E 0.56-0.92): thinning does not reproduce hospital 2's calibration. Mortality: same AUROC (0.864-0.873) hides O/E 0.81-1.56 and H 17-115 | `results/metrics_beyond_auroc/` |
| E13 | the architecture claim on 8 training seeds (seeds 3-7 added for all five models), Transformer without hour encoding, GRU with the hour; 56 sepsis runs | Luca | support (proposed) | Transformer's odds fall 4-12% per seed (mean −7%) vs means of −16 to −25% for the others; smallest in 7 of 8 seeds, seed-level interval excludes 0 against each (E13.1 holds); most accurate (AUROC 0.768). Clock explanation fails: no clock −10% (E13.2 fails), GRU with clock no smaller (E13.3 fails) | `results/architecture_evidence/` |
| E14 | does a simple fix undo the alarm loss under thinning: label-free threshold re-set on unlabelled thinned validation records, or logistic recalibration with labels; five models, E12 runs | Luca | support (proposed) | label-free threshold: sensitivity loss shrinks from 7-11 to 3-4 points in all five at the same alarm rate and PPV (within 0.03 in 3 of 5, rule E14.1 fails); recalibration: O/E 0.95-0.97 in all five (E14.2 holds) but sensitivity overshoots by 3-12 points with 12-32 points more alarms and PPV down about a quarter | `results/recalibration/` |

## RQ3 (exploratory): do models that gain more from the pattern shift more, also at the other hospital?

**Answer so far:** no clear link across five models; the hospital-2 losses are mostly within
noise.

| Exp | What | Who | Status | Result | Where |
| --- | --- | --- | --- | --- | --- |
| E4 | M4 thinning: extra AUROC loss of `all` over `values` when hospital 1 is thinned to hospital-2 rates | Matteo, Giulio, Matteo (D31) | report | +0.015 to +0.026, intervals above 0 | `results/measures.csv`, `results/extension_models/` |
| E4 | M4 transfer: the same gap, hospital 1 against hospital 2 | same | report | +0.007 to +0.043, most intervals include 0; TCN -0.051 because its `values` model collapses at hospital 2 (AUROC 0.713 to 0.565) | same |
| D22 | M4 on the 25 variables both hospitals measure alike | Matteo, Giulio | support | smaller (+0.007 to +0.010) | `results/measures.csv` |
| – | gain against shift: Δmask against C_ff, one point per model | Matteo | report (exploratory) | Spearman rho -0.50, n = 5: no clear link; the Transformer gains as much as the ODE-RNN but shifts a quarter as much | `results/extension_models/gain_vs_shift.png` |
| E9.3 | hospital 2 with EtCO2 removed: hospital 1 never measures it, so it reached the models raw (normaliser mean 0, std 1) in 16% of hospital-2 test patients | Matteo | support | TCN `values` 0.565 -> 0.626 (about 40% of its collapse), ODE-RNN `values` +0.011, others within 0.004; the GRU `values` over-prediction at hospital 2 was EtCO2 (0.041 -> 0.011). By rule 3 every hospital-2 number is re-stated without EtCO2: decision for the group | `results/risk_checks/` |
| – | sepsis trained at hospital 2 (work plan, week 5) | – | dropped | not run; no time | |

## Architectures (the deep-learning angle)

| Exp | What | Who | Status | Result | Where |
| --- | --- | --- | --- | --- | --- |
| D30 | Transformer, TCN, LSTM pilot | Giulio | support | test AUROC close to the core models (mortality 0.862-0.875, sepsis 0.715-0.736 for all six) | `results/validation_models.csv` |
| D31 | Transformer and TCN through the full protocol (64 runs each), predictions H1-H4 | plan Luca, runs Matteo | report | H4 holds; H1-H3 do not: the architectures differ less than their intervals | `results/extension_models/` |
| – | LSTM beyond the pilot | – | dropped | D31 takes only Transformer and TCN further | |
| D1 | Neural CDE | – | dropped | not started | |

## Decisions needed (16 Dec)

1. **Research questions (D32):** confirm the rewording in the group, then with Sarah.
2. **The RQ2 measure:** report the risk readout with its ruler as the main RQ2 measure and M2 as
   the check that cannot see a habit. Needs a D-number (next free: D33), agreed with Luca.
3. **L3, the "no effect" margin:** set it, or replace "no effect" by the ruler's bound
   ("at most a habit worth X AUROC").
4. **Open runs:** E8b: run it (about a day on Modal) or drop it. Parthiv's P2 is done as E11 (22 Dec, GRU only).
5. **Pull requests:** #9 and #11 are merged (17 Dec). Luca closes or updates #12 (D31 is run).
   Ours: `matteo/removal-calibration`, then `matteo/rq2-architectures`.
6. **Report:** who writes which section, from this file.
7. **Hospital 2 without EtCO2 (E9.3):** report the hospital-2 numbers with EtCO2 removed (it reached
   the models raw), or as recorded with a note. Needs a D-number.
