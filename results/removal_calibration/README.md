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
  for switching the habit off. **Corrected 1 Dec:** the overlap of the two arms (last section) is not
  the main reason. See "Why the check cannot see it" below.
- Limits: one habit, mortality only, one planting seed, one removal seed.

Scripts: `scripts/modal_runs.py`, `planted_trace.py`, `calibration_table.py`, `calibration_report.py`, `risk_shift.py`, `draw_counts.py`, `shift_confirm.py`.
Cost 30 Nov: 1.80 USD by Modal's report at 14:37 (it can lag).


## 1 Dec: a second readout (fixed rule, no threshold), and why the check cannot see it

Plan section 9, fixed before any number: `scripts/risk_shift.py`, tables `shift.csv` and
`shift_summary.csv`. Nothing was trained; the predictions of the saved runs were used.

**Result: the readout is not usable.** R = the extra drop of the predicted log-odds under
state-dependent removal over random removal, `all` - `values`, mean of 3 seeds. In the primary
setting (extras 10%) its excess over the s = 1 control is above 0 for no model at s = 1.25, 1.5 or
2 (the rule asked for all three models). Over all 72 planted cells, 4 intervals lie above 0 and 24
below; the negative ones are mostly at the higher strengths, in all three models (GRU-D most). The HR-planted runs (specificity) pass. R is not used.

**Why the check cannot see it.** Two facts, the first without any model (`scripts/draw_counts.py`,
`draw_counts.csv`, `draw_removal_arms.csv`):

1. *AUROC only compares patients, and removing the same share from everyone leaves their order.*
   The number of draws per stay (strength 2, planted test set) predicts death at AUROC 0.794. It
   is 0.794 / 0.791 / 0.782 after 25% / 50% / 75% of each patient's draws are removed, 0.728 at
   90%, 0.550 when every patient keeps at most 6 draws, and 0.567 with the habit off.
2. *Both arms remove the same number of values per variable (D16), and the habit is mostly how many
   draws a patient has.* At s = 2 removing 10% lowers the `all` models' predicted log-odds by 1.0 to
   1.1 in **both** arms (`random_shift` -1.09 / -1.04 / -1.04 for GRU / GRU-D / ODE-RNN; state-dependent
   within 0.02). At s = 1 it changes by 0.01 to 0.06. Subtracting one arm from the other cancels a shift
   that large. The per-variable matching is the likely main reason rather than the overlap of the
   arms, but the two were not separated.

The calm hours could not give a control either: they hold 29% of the non-routine values the extras
rule removes at 10% (27% for whole hours at 30%), since a draw is usually what makes an hour busy.
Today's extras rule removes 1% of draws completely, 44% in part; whole hours at 30% remove 51%
completely and report nothing, as above.

**Exploratory, chosen after the result above: the plain shift of one arm.** Random removal alone,
`all` - `values` (change of predicted log-odds, extras 10%), with the same 95% bootstrap:

| | s = 1 | 1.1 | 1.25 | 1.5 | 2 |
| --- | --- | --- | --- | --- | --- |
| GRU | -0.024 | -0.198 | -0.469 | -0.779 | -0.914 |
| GRU-D | -0.010 | -0.170 | -0.354 | -0.535 | -0.884 |
| ODE-RNN | +0.025 | -0.021 | -0.095 | -0.574 | -0.981 |

The change from s = 1 is below 0 at every planted strength in all three models, also at 1.1 (habit
worth 0.002 or less). Real GRU (`all` - `values`): -0.036 [-0.046, -0.026], close to the GRU s = 1
control (-0.024) and far from s = 1.1. It is not a test of busy hours only: the planted-HR runs
move too (-0.029, -0.101, -0.261 at 1.05, 1.1, 1.2), and it is a change of risk, not of accuracy.
It was chosen after seeing that R failed, so it needs its own rule and fresh data before it counts.
GRU-D and ODE-RNN real runs are not on this machine.


## 2 Dec: the one-arm shift, tested on new runs (72 runs, rule fixed first)

Plan section 10, rule committed before any run (`17a5278`). Planted runs: planting seed 10, training
seeds 3 to 5, removal seed 1, s = 1, 1.1, 1.25; real models: training seeds 3 to 5. Same test
patients as before, so this tests the method, not a new population. 72 of 72 runs finished (one
container was preempted and restarted). Cost 1.23 USD by Modal's report (can lag).

**By the rule: confirmed.** The shift detects the habit at s = 1.25 in all three models, and the models
without a habit stay within +-0.10. Files: `confirm.csv`, `confirm_off.csv`, `confirm_verdict.json`.

T = change of predicted log-odds when 10% of values are removed at random, `all` - `values`, mean of
three seeds, 95% patient interval:

| | s = 1 (no habit) | 1.1 | 1.25 | real model | habit worth at 1.1 / 1.25 (rule-off loss) |
| --- | --- | --- | --- | --- | --- |
| GRU | -0.032 [-0.043, -0.022] | -0.235 [-0.248, -0.223] found | -0.463 [-0.480, -0.446] found | -0.060 [-0.070, -0.050] | 0.010 [0.004, 0.016] / 0.045 |
| GRU-D | +0.021 [+0.008, +0.033] | -0.125 [-0.141, -0.111] found | -0.267 [-0.284, -0.251] found | -0.069 [-0.084, -0.056] | 0.005 [-0.001, 0.011] / 0.029 |
| ODE-RNN | +0.007 [-0.002, +0.014] | +0.007 [-0.003, +0.016] missed | -0.104 [-0.117, -0.093] found | +0.034 [+0.027, +0.040] | 0.004 [0.001, 0.008] / 0.017 |

Reading, in order of what it allows:

- **Detection.** The shift finds planted habits that M2 (`state_vs_random`, 10%) could not: M2 missed
  a habit worth 0.17 AUROC; the shift finds one worth 0.010 (GRU, s = 1.1), 0.005 (GRU-D, s = 1.1, its
  interval includes 0) and 0.017 (ODE-RNN, s = 1.25). It misses the ODE-RNN at s = 1.1, although
  that model did learn the habit (0.004 [0.001, 0.008]).
- **The real models react, a little.** In every one of the three seeds of every model the real shift has
  one sign: predicted odds fall by 6% (GRU) and 7% (GRU-D) and rise by 3.5% (ODE-RNN), relative to the
  `values` model. It grows with the share removed (5, 10, 15%), so it is not noise.
- **Bound (rule 4).** GRU: less than a habit of s = 1.1 (worth 0.010 [0.004, 0.016]). GRU-D: less than
  s = 1.1 (worth 0.005 [-0.001, 0.011]). ODE-RNN: less than s = 1.25 (worth 0.017 [0.010, 0.025]).
  These bounds are about the size of the whole real pattern gain (Delta-mask 0.009, 0.010, 0.005), so
  they are not a small-effect claim.
- **Not shown.** Not busy hours (the planted-HR runs move too), not a loss of accuracy, and a signed
  mean can hide effects of opposite sign in different patients. `values` for GRU-D is a plain GRU.
- Control: the shift at s = 1 is within +-0.10 in all models and seeds, but not exactly 0: the
  interval excludes 0 for GRU (-0.03) and GRU-D (+0.02).

## 7 Dec: the readout against a pattern-free reference and in the channel arm (plan 2026-12-07, part A)

Plan `docs/plans/2026-12-07/14-21-RiskReadoutPatternFree/`, rules committed before any run. 72 new
runs (snapshot `values`, add-back `all`; 3 models x seeds 3-5 x {s = 1, 1.1, 1.25, real}), plus the
channel arm on the 36 forward-fill `all` runs of section 10. Snapshot widths fixed to the real data
(8 variables). Removal seed 1, p = 0.10. Files: `readout_confirm.csv`, `readout_off.csv`,
`readout_verdict.json`. Change of predicted log-odds, mean of 3 seeds, 95% patient interval:

| | s = 1 | 1.1 | 1.25 | real | verdict |
| --- | --- | --- | --- | --- | --- |
| **C_ff** GRU | -0.030 | -0.244 | -0.498 | -0.064 [-0.072, -0.057] | passes; real < s 1.1 (worth 0.010) |
| C_ff GRU-D | +0.029 | -0.129 | -0.293 | -0.053 [-0.066, -0.042] | real < s 1.1 (worth 0.005) |
| C_ff ODE-RNN | +0.019 | -0.014 | -0.100 | +0.028 [+0.024, +0.032] | real < s 1.25 (worth 0.017) |
| **C_ab** GRU | -0.137 | -0.380 | -0.589 | -0.152 [-0.165, -0.140] | passes; real < s 1.1 (worth 0.026) |
| C_ab GRU-D | -0.043 | -0.263 | -0.440 | -0.085 [-0.102, -0.070] | real < s 1.1 (worth 0.016) |
| C_ab ODE-RNN | -0.033 | -0.074 | -0.281 | -0.011 [-0.020, -0.004] | real < s 1.1 (worth 0.017) |
| **T_ab** GRU | -0.135 | -0.361 | -0.534 | -0.142 [-0.160, -0.123] | **dropped**: GRU control not quiet |
| T_ab GRU-D | -0.041 | -0.237 | -0.371 | -0.060 [-0.080, -0.038] | (seeds -0.17 to -0.09 at s = 1) |
| T_ab ODE-RNN | -0.016 | -0.087 | -0.239 | +0.000 [-0.014, +0.014] | |

C_ff: forward-fill `all`, only m and delta see the removal. C_ab: add-back `all`, the same (snapshot x
untouched, so no value is lost). T_ab: add-back `all` minus snapshot `values`, full random removal.
Worth = rule-off loss of the model minus its reference in the same view.

- **Both channel readouts pass.** Every model detects the habit at s = 1.1 and 1.25 (excess interval
  below 0, seeds separate), also the ODE-RNN at 1.1, which the forward-fill readout T of section 10
  missed.
- **The real models' risk shift comes through the pattern inputs.** C_ff on the real models (-0.064,
  -0.053, +0.028) is about the same as T with full removal (-0.060, -0.069, +0.034, section 10). In
  the channel arm no value is lost, so this part of the shift is not information loss (Sarah's
  objection). Caveat for C_ff: x still changes at a removed hour while m says "not measured"; C_ab
  has no such mismatch and points the same way for GRU and GRU-D.
- **The bound holds against the pattern-free view.** In every model and both channel readouts the
  real model reacts less than one with a planted habit of s = 1.1 (ODE-RNN in forward fill: 1.25),
  worth 0.005-0.026 AUROC.
- **T_ab is dropped by the rule.** The add-back GRU already moves -0.135 at s = 1 (one seed -0.17),
  outside +-0.10. The add-back view makes the model lean on the pattern (it stands in for the coarse
  values), so it reacts to the natural pattern even without a plant. Luca's lead +0.098 for the GRU
  add-back model (PR #10) is this same reaction: real and control are equal here (-0.142 vs -0.135).
- **ODE-RNN's rise is a forward-fill effect.** Its risk rises in C_ff (+0.028) but not in C_ab
  (-0.011). Why is open.
- **The GRU disagreement** (reported, no rule). Luca's pair, forward-fill `all` minus snapshot `values`,
  on our seeds 3-5: GRU -0.037 [-0.057, -0.018], GRU-D -0.035, ODE-RNN +0.054. Against the forward-fill
  `values` model: -0.060, -0.069, +0.034. Luca's seeds 0-2: -0.007 (n.s.), -0.045, +0.061. So the
  reference moves the GRU by about 0.02 and the training seeds by about 0.03: the GRU's shift is small
  and its size is not robust, its direction (risk falls) holds in 3 of 4 estimates.

Cost: ledger row 12-3 (Modal's report). Limits as in section 10: risk, not accuracy; any test, not
busy hours only; mortality only; GRU-D's snapshot `values` is a plain GRU.

## 7 Dec: M2 at 35-50% and Δmask on the busy-hour plant (plan 2026-12-07, parts B and C)

Rules committed before the runs; applied by `scripts/planted_checks.py` -> `planted_checks.json`. The
72 grid runs of section 8 (`busy_draws`, s = 1, 1.25, 1.5, 2, seeds 0-2), evaluation only.

**B. M2 stays blind up to 50% removal.** Whole busy hours, state-dependent vs random, at s = 2 (a habit
worth 0.17-0.18 AUROC), all - values:

| p | GRU | GRU-D | ODE-RNN |
| --- | --- | --- | --- |
| 0.35 | +0.008 [-0.001, +0.019] | +0.009 [-0.003, +0.022] | +0.001 [-0.011, +0.013] |
| 0.40 | -0.003 [-0.016, +0.010] | -0.013 [-0.027, +0.003] | -0.016 [-0.029, -0.003] |
| 0.45 | -0.002 [-0.014, +0.013] | -0.016 [-0.031, +0.000] | -0.006 [-0.022, +0.011] |
| 0.50 | -0.001 [-0.015, +0.013] | -0.004 [-0.020, +0.010] | -0.007 [-0.025, +0.009] |

By the rule (interval above 0 in all three models at s = 2) M2 sees the habit at no rate. So Luca's
M2 ≈ 0 at 35-50% on the real models (README of `results/rq2_redesign/`) cannot be read as "no
sensitivity" either: removing more does not make the check able to see a habit.

**C. Δmask tracks the busy-hour habit.** M1 = AUROC(`all`) - AUROC(`values`) on the planted test set:

| s | GRU | GRU-D | ODE-RNN | habit worth (rule-off loss, all - values) |
| --- | --- | --- | --- | --- |
| 1 | +0.007 | +0.005 | +0.007 | -0.001 / -0.004 / -0.000 |
| 1.25 | +0.025 [+0.011, +0.038] | +0.010 | +0.008 | 0.035 / 0.022 / 0.014 |
| 1.5 | +0.057 | +0.046 | +0.029 | 0.107 / 0.084 / 0.074 |
| 2 | +0.085 [+0.067, +0.102] | +0.077 [+0.059, +0.096] | +0.091 [+0.071, +0.111] | 0.178 / 0.170 / 0.180 |

By the rule it tracks (means rise with s in every model, the s = 2 interval lies above s = 1). It
sees about half of the habit's worth at s = 2 and little below s = 1.5 (GRU-D and ODE-RNN at 1.25:
intervals include 0), the same as Luca found on his whole-draw plant. So Δmask is a lower bound that
moves with a habit, and the channel risk readout (part A) is the more sensitive detector of a weak one.

## 7 Dec: sepsis, the risk and the calibration under thinning (plan 2026-12-07, part D)

Rules committed before any run (`bae825f`), applied by `scripts/sepsis_readout.py`. 36 runs on PhysioNet
2019 (Reyna et al. 2020): GRU, GRU-D, ODE-RNN x {forward-fill `all`, `values`, snapshot `values`,
add-back `all`} x seeds 0-2, trained on hospital 1, tested on hospitals 1 and 2. Hospital-1 test
patients thinned to hospital-2 rates (D14), thinning seeds 0-2. Files: `sepsis_readout.csv`,
`sepsis_calibration.csv`, `sepsis_verdict.json`. Change of predicted log-odds (per patient: mean
over its hours), mean of 3 seeds, 95% patient interval, all hours (pre-onset hours: within 0.002):

| | GRU | GRU-D | ODE-RNN |
| --- | --- | --- | --- |
| S_ff: thinning, `all` - `values` | -0.143 [-0.155, -0.131] (-13%) | -0.184 (-17%) | -0.292 (-25%) |
| C_ff: only m and delta thinned | -0.175 [-0.187, -0.163] (-16%) | -0.206 (-19%) | -0.361 (-30%) |
| V_ff: only the values thinned | +0.032 [+0.024, +0.040] (+3%) | +0.042 (+4%) | +0.067 (+7%) |
| C_ab: add-back, only m and delta | -0.174 [-0.188, -0.160] (-16%) | -0.173 (-16%) | -0.410 (-34%) |
| T_ab: add-back - snapshot `values` | -0.168 (-15%) | -0.167 (-15%) | -0.390 (-32%) |

(%) = change of the predicted odds of sepsis. Every interval excludes 0.

**By the rules: all three hold.**

1. *Thinning moves the predicted risk through the pattern.* With only m and delta thinned, the odds
   fall by 16-30% in every model; with only the values thinned they rise by 3-7%. So the fall is the
   models reading "fewer tests" as "less sepsis", not lost information.
2. *The same in the pattern-free view.* The add-back models, whose values carry no timing, fall by
   16-34%.
3. *Thinning costs calibration through the pattern.* K_thin (the extra change of mean predicted risk,
   `all` - `values`) is -0.0021, -0.0029, -0.0042 (intervals about +-0.0003), i.e. 0.2-0.4 percentage
   points against an observed rate of 1.45% of hours: the pattern models under-predict by an extra
   15-29% of the base rate once the same patients are measured like at hospital 2. Brier barely moves
   (0.0142 to 0.0142), because the shift is small next to the hour-to-hour noise; AUROC (M4, Luca)
   moves 0.015-0.03.
4. *Transfer (RQ3, exploratory, no verdict).* K_h2 (change of calibration from hospital 1 to 2,
   `all` - `values`): GRU -0.031 [-0.034, -0.028], GRU-D -0.005, ODE-RNN -0.004. The GRU number comes
   from the `values` GRU over-predicting at hospital 2 (CITL +0.038, Brier 0.028 against 0.010), not from
   the `all` model. The add-back pairs give -0.003 for all three.

**Reading.** For the same patients, measuring them at hospital 2's rates lowers the predicted sepsis
risk of every pattern model by about a sixth to a third of the odds, and the drop comes through m and
delta. Mortality under 10% random removal gave 3.5-7% (part A): thinning removes far more of the tests
that hospital 1 does often (BaseExcess 45x, HCO3 42x), so the pattern changes much more. ODE-RNN
reacts most here, while for mortality its risk rose slightly. No size bound yet (rule 5): a planted
sepsis ruler would say how strong a habit this is. Caveats: the sepsis label is computed from labs,
so measurement and label are linked; this is a change of risk and calibration, not of ranking;
channel-arm caveat for forward fill as in part A.

## 16 Dec: which tests drive the sepsis risk drop, and where in the risk range (plan 2026-12-15, step 2)

Rules committed before any evaluation (`634ae09`), applied by `scripts/sepsis_groups.py`. Part D's 9
forward-fill `all` runs (GRU, GRU-D, ODE-RNN x seeds 0-2), no training. Group thinning: the full
thinning to hospital-2 rates (seeds 0-2), kept for one group of variables only, the other variables
as recorded; pattern channel only (x clean). Files: `sepsis_groups.csv`, `sepsis_groups_verdict.json`,
`sepsis_deciles.csv`, `sepsis_deciles.png` (`scripts/plot_sepsis_deciles.py`).

**Which tests.** Change of predicted log-odds, all hours, 95% patient interval (pre-onset hours
within 0.002):

| Pattern thinned for | GRU | GRU-D | ODE-RNN | share of removed values |
| --- | --- | --- | --- | --- |
| all 34 variables (part D's C_ff) | -0.175 | -0.206 | -0.361 | 100% |
| the 9 with a rate ratio beyond 3 | -0.175 [-0.186, -0.164] | -0.236 [-0.248, -0.224] | -0.261 [-0.270, -0.252] | 52% |
| the other 25 | +0.004 [+0.001, +0.007] | +0.040 [+0.035, +0.044] | -0.083 [-0.085, -0.081] | 48% |
| the 8 vital signs | -0.037 | -0.025 | -0.065 | 20% |
| the 26 labs | -0.136 | -0.179 | -0.290 | 80% |

The two halves of each partition add up to the full readout within 0.02.

- **R1 and R2 hold for the 9 rate-different variables:** they carry 102%, 120% and 76% of the drop
  (GRU, GRU-D, ODE-RNN) with 52% of the removed values. For GRU and GRU-D the other 25 do nothing or
  raise the risk slightly; only ODE-RNN also reacts to them. The 9 are mostly the blood-gas panel
  (BaseExcess, HCO3, pH, PaCO2, FiO2, plus Chloride and PTT; EtCO2 and TroponinI are never thinned),
  which hospital 1 measures up to 45 times as often. So the models read "a blood gas was taken" as
  "sicker", and hospital 2's patients rarely have one.
- **Labs against vitals: R1 holds for the labs (79-88% of the drop), R2 does not** (80% of the
  removed values): per removed test, labs and vital signs move the risk about alike. The split that
  matters is which tests the hospitals order at different rates, not lab against vital sign.

**Where in the risk range** (no verdict; `sepsis_deciles.png`). Hospital-1 hours in deciles of the
recorded prediction, full thinning:

- Thinning pulls every model's predictions toward the middle: the lowest deciles rise (+13% to
  +47% of the odds), the highest fall. The `values` models do the same, so this part is lost
  information.
- Above the lowest deciles the `all` model falls further than the `values` model, and the gap grows
  with the risk: in the top decile -32%, -32%, -39% of the odds against -18%, -18%, -15%. The
  pattern-driven fall is concentrated in the hours the model rates as high risk.
- Calibration: the recorded GRU `all` model over-predicts in its top decile (7.0% against 5.1%
  observed) and under-predicts in the middle; thinning brings the top decile to 4.9% but moves the
  middle deciles further below the observed rate. So part D's "costs calibration" holds in the large
  (mean risk) and for deciles 3-9; it is not a uniform under-prediction.

## 16 Dec: training with random removal does not remove the shift (plan 2026-12-15, step 3, E2)

Rules committed before the runs (`634ae09`), applied by `scripts/sepsis_augment.py`. 18 new sepsis
runs: GRU, GRU-D, ODE-RNN x forward fill {`all`, `values`} x seeds 0-2, tuned configs, trained on
hospital 1 with `train.augment.p_max=0.3` (each epoch every training patient loses a fresh random
share p ~ U(0, 0.3) of its values; validation and test clean). Compared with part D's unaugmented
runs (same models, seeds and test sets). Files: `sepsis_augment.csv`, `sepsis_augment_verdict.json`.

| | GRU | GRU-D | ODE-RNN |
| --- | --- | --- | --- |
| C_ff (only m and δ thinned), part D -> augmented | -0.175 -> -0.184 | -0.206 -> -0.188 | -0.361 -> -0.280 |
| V_ff (only the values thinned) | +0.032 -> +0.012 | +0.042 -> +0.042 | +0.067 -> +0.027 |
| hospital-1 AUROC, pre-onset, `all` | 0.758 -> 0.763 | 0.754 -> 0.762 | 0.752 -> 0.749 |
| K_thin (extra change of mean risk, `all` - `values`) | -0.0021 -> -0.0020 | -0.0029 -> -0.0028 | -0.0042 -> -0.0033 |
| M4 thinning (AUROC) | 0.012 -> 0.014 | 0.021 -> 0.023 | 0.013 -> 0.019 |
| M4 transfer to hospital 2 (AUROC) | 0.022 -> 0.025 | 0.023 -> 0.033 | 0.006 -> 0.003 |

All C_ff intervals are about +-0.012 and exclude 0. Epochs trained rose by 2-3 on average.

**By the rules: E2.1 fails, E2.2 holds, E2.3 fails, so augmentation does not reduce the shift.**
The risk drop under thinning stays (GRU and GRU-D unchanged, ODE-RNN about a quarter smaller), the
calibration cost stays, and transfer to hospital 2 does not improve. Accuracy on hospital 1 does not
suffer (it rises slightly for GRU and GRU-D).

Reading: random removal teaches the model to tolerate random gaps, but thinning to hospital-2
rates is not random. It removes the blood-gas panel (step 2), and in the augmented training data a
blood gas is still taken more often for patients who develop sepsis, because random removal hits
septic and other patients alike. The association the models use survives the augmentation. A fix
would have to break that association: hide the pattern of the 9 rate-different variables, or train
on records thinned to hospital-2 rates (P2). Neither is in this plan.

## 16 Dec: a planted sepsis ruler (plan 2026-12-15, step 5)

Rules committed before the runs (`5001d27`), applied by `scripts/sepsis_ruler.py`. 72 runs: GRU,
GRU-D, ODE-RNN x forward fill {`all`, `values`} x s in {1, 1.1, 1.25, 1.5} x seeds 0-2, tuned
configs. Plant: at every hour the 26 labs are kept or deleted together, with probability 0.8 for
patients who develop sepsis and 0.8/s for the others, in every split and both hospitals (Luca's
plant used 25 labs and s 1-2). Readout C_ff: only m and δ of the planted hospital-1 test set
thinned to the planted hospital 2's rates. Worth: rule-off AUROC loss, `all` - `values`. Files:
`sepsis_ruler.csv`, `sepsis_ruler_verdict.json`.

| | real (part D) | s = 1 | s = 1.1 | s = 1.25 | s = 1.5 |
| --- | --- | --- | --- | --- | --- |
| GRU C_ff | -0.175 | -0.212 | -0.339 | -0.481 | -0.598 |
| GRU-D C_ff | -0.206 | -0.211 | -0.296 | -0.503 | -0.620 |
| ODE-RNN C_ff | -0.361 | -0.321 | -0.377 | -0.424 | -0.514 |
| worth (GRU / GRU-D / ODE-RNN) | | 0.002 / 0.002 / 0.004 | 0.006 / 0.006 / 0.016 | 0.028 / 0.032 / 0.030 | 0.065 / 0.092 / 0.090 |

Intervals about +-0.01 to +-0.02 on C_ff; the worth at s = 1 and 1.1 includes 0 for GRU and GRU-D.

- **R5.1 holds: the ruler works.** In every model C_ff falls with the strength, and the excess over
  s = 1 lies below 0 at s = 1.25 and 1.5 (also at 1.1).
- **R5.2, placement:** the real GRU moves less than its s = 1 control; GRU-D and ODE-RNN move less
  than a model with a planted habit of s = 1.1. So the real models' sepsis risk shift is at most that
  of a planted lab-draw habit worth 0.006-0.016 AUROC.
- **Reading.** The 13-25% fall of the odds under thinning is large as a change of risk but small as
  a habit: a habit that would cost only about 0.01 AUROC if switched off already moves the risk that
  much. This is the same order as the mortality bound (0.005-0.026) and fits Δmask (+0.03, a lower
  bound). Caveat (written before the runs): the s = 1 control loses 20% of the lab draws of every
  patient, so its natural pattern is weaker than the real records'; the comparison is between
  readouts.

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
arms differ on only about a third of the removed values. (Not the main reason, see the 1 Dec section.)
