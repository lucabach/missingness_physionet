# Extension models: Transformer and TCN (D31 and E1)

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

## E1, mortality: the risk readouts with the planted ruler (part A of plan 2026-12-07)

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

## E1, sepsis: risk and calibration under thinning (part D of plan 2026-12-07)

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

## D31: the full protocol

Runs: 32 tuning + 96 (ablation 18, 25 variables 6, planted HR 24 per model), standard evaluation
and D27. `runs.csv`, `measures.csv`: see the next section once written.
