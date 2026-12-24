# E13 and E14: firmer evidence for N4 (architectures) and N2 (a simple fix)

Luca, 24 Dec: "start the work left for N2 and for N4; for N4, if we could do anything to make
the evidence high instead of moderate, run it". Narratives: plan `2026-12-22/13-40-PaperNarratives`.
Rules below are written before any of these runs exist.

## Why N4 is only "moderate"

1. The only claim that stands (E9.1) is that the Transformer shifts least, on 3 training seeds;
   the seed spread (TCN -16% to -29%) is far wider than the patient intervals, so a comparison
   between models needs seeds as the unit, and 3 seeds are too few for that.
2. The "why" (the Transformer's absolute hour encoding replaces δ) is a hypothesis.

## E13: more seeds and a clock ablation (sepsis, trained at hospital 1, forward fill `all`)

- **E13.a** Seeds 3-7 for GRU, GRU-D, ODE-RNN, Transformer, TCN (25 runs; tuned configs as
  frozen), so each model has 8 training seeds. Readout C_ff as in E9.1: per patient, mean change
  of the logit when only m and δ are thinned to hospital-2 rates (thinning seeds 0-2), all hours.
- **E13.b** Transformer without its hour encoding (`model.clock=false`, only the causal order is
  left) and GRU with the ICU hour as one more input (`model.clock=true`, hours / 60); seeds 0-7,
  16 runs, otherwise the tuned configs of the two models. For seeds 0-2 also the mask-only and
  gap-only channels (as E9.2).

Seed-level test: the 8 seed values of C_ff per model; the difference of two means with a 95%
interval from 10,000 bootstrap resamples of the seeds of each arm (independent arms).

Rules:
- **E13.1** (N4 claim, evidence "high" if it holds) The Transformer has the smallest |C_ff| of
  the five in at least 7 of 8 seeds, and its mean |C_ff| is smaller than each other model's with a
  seed-level interval of the difference excluding 0.
- **E13.2** (clock hypothesis for the Transformer) Removing the hour encoding raises |C_ff|: the
  seed-level interval of (no clock − Transformer) in |C_ff| lies above 0. If it includes 0, the
  clock explanation is dropped.
- **E13.3** (clock in general) Adding the hour to the GRU lowers |C_ff|: interval of
  (GRU − GRU with clock) above 0.
- **E13.4** Neither ablation may cost more than 0.02 clean hospital-1 AUROC before onset (mean of
  seeds); if one does, its readout is reported but not interpreted.

## E14: does recalibration undo the alarm loss? (N2 missing item iii)

Runs: the 15 sepsis `all` runs of E12 (seeds 0-2). New predictions: the hospital-1 validation
set thinned to hospital-2 rates (`thin_to_rates`, same target rates as the test set, thinning
seeds 0-2), only m and δ (channel pattern), exactly as the thinned test set.

Two fixes, both fitted on validation data only and applied to the thinned test set:
- **label-free**: a new alarm threshold that gives the thinned validation set the clean
  validation set's alarm rate (needs only unlabelled records at the new rates);
- **recalibration**: logistic recalibration (intercept and slope on the logit) fitted on the
  thinned validation set with its labels, then the clean-validation threshold.

Rules:
- **E14.1** A fix "undoes the alarm loss" for a model if the thinned-test sensitivity at the fixed
  threshold is within 0.03 of the clean-test sensitivity (paired patient interval of the
  difference including 0 counts too).
- **E14.2** Recalibration "undoes the calibration loss" if the thinned-test O/E lies in 0.9-1.1.
- **E14.3** Report the price: alarm rate and PPV after each fix.

## Not in scope

`values` runs; mortality; LSTM (stays a pilot). D33 (risk readout and calibration as RQ2
measures beside AUROC) is drafted in `docs/log/decisions.md` as **proposed**: the group decides.
