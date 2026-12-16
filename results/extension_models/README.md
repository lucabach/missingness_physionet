# Extension models: Transformer and TCN (D31 and E7)

Plan `docs/plans/2026-12-15/16-47-ConsolidateRq2Architectures/` (step 4), rules committed before
any run (`5001d27`). Models: Giulio's causal Transformer (one attention layer, four heads,
sinusoidal encoding of the ICU hour) and causal TCN (five residual convolutions, dilations 1-16,
63-hour receptive field), PR #11 (D30). Runs on Modal, workspace blackdollar23. **Proposed, a
preview:** D31 is not yet confirmed by the group.

## Tuning (D20) and the gate of PR #12

8 configurations per model and task, seed 0, `all`, validation AUROC. Both models pass the gate
(at least 0.865 mortality, 0.726 sepsis):

| Model | Mortality | Sepsis (hospital 1, all hours) | Chosen (mortality / sepsis) |
| --- | --- | --- | --- |
| Transformer | 0.878 | 0.749 | h128 lr 3e-4 wd 0 / h64 lr 3e-4 wd 1e-5 |
| TCN | 0.873 | 0.737 | h128 lr 3e-4 wd 1e-5 / h128 lr 3e-4 wd 0 |

Tuned blocks: `configs/experiment/{mortality,sepsis,sepsis_comparable}_{transformer,tcn}.yaml`.

## E7, mortality: the risk readouts with the planted ruler (part A of plan 2026-12-07)

48 runs per model (forward-fill `all`/`values`, snapshot `values`, add-back `all` x busy-draw plant
s = 1, 1.1, 1.25 and real x seeds 3-5). Change of predicted log-odds under 10% random removal,
mean of 3 seeds, 95% patient interval. Files: `confirm_ext.csv`, `readout_confirm_ext.csv`,
`*_off_ext.csv`, `*_verdict_ext.json`.

| Readout | Model | s = 1 | s = 1.1 | s = 1.25 | real | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| C_ff (only m and δ removed) | Transformer | -0.042 | -0.230 | -0.495 | -0.027 [-0.034, -0.019] | confirmed; real < s 1.1 (worth 0.010) |
| | TCN | -0.084 | -0.270 | -0.504 | -0.092 [-0.100, -0.084] | real < s 1.1 (worth 0.012) |
| C_ab (add-back, only m and δ) | Transformer | -0.082 | -0.330 | -0.602 | -0.082 | confirmed; real < s 1.1 (worth 0.021) |
| | TCN | -0.116 | -0.318 | -0.595 | -0.078 | real < s 1.1 (worth 0.014) |
| T (ff `all` - ff `values`) | Transformer | -0.026 | -0.196 | -0.448 | -0.006 [-0.017, +0.005] | not confirmed: TCN control not quiet |
| | TCN | -0.104 | -0.298 | -0.517 | -0.099 | (control -0.104, limit +-0.10) |
| T_ab (add-back - snapshot) | Transformer | -0.066 | -0.296 | -0.528 | -0.089 | not confirmed: TCN control not quiet |
| | TCN | -0.105 | -0.281 | -0.525 | -0.067 | |

- **The same bound as for the three recurrent models.** In both channel readouts every planted
  habit is detected, and both real models react less than a model with a habit of s = 1.1, worth
  0.010-0.021 AUROC (GRU, GRU-D, ODE-RNN: 0.005-0.026).
- **The Transformer reacts least of all five models** in mortality (C_ff -0.027; GRU -0.064,
  GRU-D -0.053, ODE-RNN +0.028, TCN -0.092). Against its `values` model it does not move at all
  (T -0.006, interval includes 0).
- The readouts with a reference model fail their rule because the TCN's s = 1 control moves by
  about -0.10, as the add-back GRU did in part A.

## E7, sepsis: risk and calibration under thinning (part D of plan 2026-12-07)

12 runs per model (forward-fill `all`/`values`, snapshot `values`, add-back `all` x seeds 0-2),
hospital-1 test patients thinned to hospital-2 rates. File: `sepsis_readout_ext.csv`,
`sepsis_calibration_ext.csv`, `sepsis_verdict_ext.json`. Change of predicted log-odds (all hours;
in brackets the change of the odds), next to part D's models:

| | GRU | GRU-D | ODE-RNN | Transformer | TCN |
| --- | --- | --- | --- | --- | --- |
| C_ff, only m and δ thinned | -0.175 (-16%) | -0.206 (-19%) | -0.361 (-30%) | -0.096 (-9%) | -0.258 (-23%) |
| V_ff, only the values thinned | +0.032 | +0.042 | +0.067 | -0.002 | +0.099 |
| S_ff, `all` - `values`, full thinning | -0.143 | -0.184 | -0.292 | -0.041 | -0.219 |
| C_ab, add-back, only m and δ | -0.174 | -0.173 | -0.410 | -0.072 | -0.209 |
| K_thin (extra change of mean risk) | -0.0021 | -0.0029 | -0.0042 | -0.0010 | -0.0030 |

Every interval excludes 0 except the Transformer's V_ff. **Part D's rules 1-3 hold for the two new
models**: the fall comes through m and δ, also in the pattern-free view, and costs calibration.

**Predictions written before the runs:**

- "The Transformer's sepsis C_ff is at least as negative as the GRU's": **wrong.** It falls about
  half as much (-9% against -16%), the least of all five models, and its calibration cost is half
  the GRU's. Attention over the whole history, with an explicit clock, does not make the model
  read the test count more.
- "The TCN's C_ff lies between the GRU's and the ODE-RNN's": **holds** (-23% between -16% and -30%).

## D31: the full protocol, and Luca's predictions H1-H4

64 runs per model, as for the GRU: 16 tuning, 18 ablation, 6 on the 25 comparable variables, 24
planted HR (D24); standard evaluation and the busy-hour removal of D27. Files:

- `runs.csv`: every score of the 128 runs (`collect_results.py`);
- `measures.csv`: M1-M4 of the two models (`measures.py`, 1000 patient resamples);
- `five_models.csv`, `d31_verdict.json`: the rows H1-H4 read, five models side by side (core
  models from `results/measures.csv`, the protocol runs);
- `gain_vs_shift.csv`, `gain_vs_shift.png`: the exploratory RQ3 figure.

```bash
MODAL_PROFILE=blackdollar23 modal run --detach scripts/modal_runs.py::ext_d31   # runs.csv, measures.csv
python scripts/d31_compare.py                                                   # the rest
```

AUROC differences, mean of seeds 0-2, 95% patient interval:

| Measure | GRU | GRU-D | ODE-RNN | Transformer | TCN |
| --- | --- | --- | --- | --- | --- |
| M1 Δmask, mortality | +0.009 [+0.002, +0.017] | +0.012 [+0.004, +0.021] | +0.004 [-0.004, +0.012] | +0.006 [-0.003, +0.015] | -0.001 [-0.010, +0.009] |
| M1 Δmask, sepsis hospital 1, pre-onset | +0.029 [+0.005, +0.055] | +0.026 [+0.003, +0.051] | +0.043 [+0.022, +0.064] | +0.036 [+0.013, +0.059] | +0.047 [+0.022, +0.072] |
| M1 Δmask, sepsis hospital 2, pre-onset | +0.007 [-0.018, +0.031] | -0.001 [-0.029, +0.024] | +0.025 [+0.002, +0.047] | +0.027 [+0.005, +0.049] | +0.084 [+0.050, +0.118] |
| M2, mortality, p 0.10 | -0.002 [-0.006, +0.002] | +0.002 [-0.003, +0.007] | -0.002 [-0.004, +0.001] | +0.001 [-0.003, +0.004] | -0.001 [-0.005, +0.005] |
| M2, sepsis hospital 1, p 0.10 | +0.001 [-0.004, +0.007] | -0.001 [-0.007, +0.005] | +0.003 [-0.002, +0.007] | +0.001 [-0.004, +0.006] | +0.003 [-0.004, +0.010] |
| M4 thinning, hospital 1 | +0.015 [+0.002, +0.027] | +0.026 [+0.013, +0.038] | +0.020 [+0.010, +0.032] | +0.017 [+0.006, +0.028] | +0.020 [+0.007, +0.034] |
| M4 transfer, hospital 1 - 2 | +0.028 [-0.007, +0.062] | +0.043 [+0.011, +0.079] | +0.022 [-0.007, +0.056] | +0.007 [-0.024, +0.037] | -0.051 [-0.093, -0.010] |
| M3 gain of `all`, planted HR s = 1.1 | +0.015 [+0.007, +0.023] | +0.007 [+0.000, +0.015] | +0.003 [-0.002, +0.008] | +0.008 [+0.003, +0.012] | +0.005 [+0.002, +0.008] |
| M3 gain of `values`, s = 1.1 | -0.000 | -0.000 | -0.000 | +0.000 | -0.000 |
| M3 loss of `all` with the habit off, s = 1.2 | +0.142 [+0.122, +0.164] | +0.118 [+0.100, +0.137] | +0.098 [+0.082, +0.114] | +0.118 [+0.100, +0.137] | +0.064 [+0.053, +0.077] |

For GRU-D the `values` variant is a plain GRU. Δmask is a lower bound (forward-filled values leak
timing).

**The predictions of PR #12, written before the runs:**

- **H1, the Transformer's Δmask is at least as large as the GRU's: not supported.** It is larger
  in sepsis (+0.036 against +0.029) and smaller in mortality (+0.006, interval includes 0,
  against +0.009). The intervals overlap widely in both tasks; this is a comparison of the two
  intervals, not a paired model contrast (`model_contrasts.py` would need both models' predictions
  in one place).
- **H2, the Transformer's M2 > 0 at p = 0.10: wrong.** +0.001 in both tasks, both intervals
  around 0.
- **H3, the TCN has the largest M2 and the largest M4 thinning loss: wrong.** Its sepsis M2 is
  the largest point (+0.003, interval includes 0); in mortality GRU-D's is; the largest thinning
  loss is GRU-D's (+0.026 against the TCN's +0.020, overlapping).
- **H4, `values` ignores a planted habit and `all` picks it up and loses it when it is switched
  off: holds** for both models from s = 1.1 (`values` gain 0.000; `all` gain +0.008 / +0.005,
  loss +0.009 / +0.007 at s = 1.1, +0.118 / +0.064 at s = 1.2). At s = 1.05 the Transformer
  gains +0.002 [+0.001, +0.004] but its loss with the habit off is not shown; the TCN shows
  neither (the GRU shows both).
- **So the M2 null now covers five architectures**, as Luca wrote it would if H2 and H3 failed:
  no model has an M2 interval above 0, in either task; every interval lies within -0.007 to
  +0.010. Two limits on reading it as "no effect": the equivalence margin L3 is still open, and
  M2 missed a planted habit that the risk readouts detected (`results/removal_calibration/`). The
  channel readout C_ff (above) does show sensitivity in all five models.

**One finding nobody predicted: the TCN's values model collapses at hospital 2.** Its pre-onset
AUROC falls from 0.713 to 0.565 (the other four `values` models: 0.68-0.70 at hospital 2). The TCN's
`all` model transfers worst too (0.760 to 0.649), and its `pattern` model is better at hospital 2
(0.660). So the TCN's large hospital-2 Δmask (+0.084) and its negative M4 transfer come from the
values model failing, not from the pattern helping more. The Transformer transfers best (`all`
0.767 to 0.726).

**RQ3, exploratory: gain against shift** (`gain_vs_shift.png`). Across the five models, Δmask
(sepsis, hospital 1, pre-onset) and C_ff (only m and δ thinned, pre-onset) have Spearman
rho = -0.50 (exact p = 0.45, n = 5). The Δmask intervals of all five overlap; the C_ff intervals
do not. The Transformer gains about as much from the pattern as the ODE-RNN (+0.036 against
+0.043) but its risk falls a quarter as much (-0.094 against -0.359). How much a model gains from
the pattern does not tell how sensitive its risk is to the number of tests. The transfer drops of
the `all` models (above) don't line up with C_ff either: the ODE-RNN shifts most and transfers
second best.
