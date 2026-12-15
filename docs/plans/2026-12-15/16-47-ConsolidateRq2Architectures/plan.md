# Consolidate RQ2, then two deep-learning leads: other architectures and pattern augmentation

*Created 15 Dec 2026 (Matteo: "this week we consolidate our experiments and see if anything is
still worth exploring, also in terms of the deep learning course objective; maybe Giulio's new
models"). Proposed: parts E1 and E2 start only after Matteo's go, and after Giulio (D31) and
Parthiv (P2) have been told, because both touch their items. Nothing here is a decision without
a D-number.*

## Where the project stands (15 Dec, week 6 of the work plan)

| Part | State |
| --- | --- |
| RQ1, information (M1, S, Δmask) | done for GRU, GRU-D, ODE-RNN on both tasks; snapshot bound (Luca, D29). Sarah: say "usable", not "redundant" |
| RQ2, sensitivity | much work, two branches. M2 (AUROC, busy-hour removal) is blind up to 50% removal even to a habit worth 0.17 AUROC (Luca PR #10; us, part B). The risk readout in the channel arm sees planted habits down to 0.005-0.026 AUROC; every real mortality model is below the weakest plant. Sepsis thinning lowers predicted risk 13-25% through m and δ and costs calibration (part D). Not yet: one written answer, the D-entry for the measures, the L3 margin |
| RQ3, transfer | M4 thinning and transfer for the three models (intervals include 0 for transfer); P1-P4 (Parthiv) not on any branch |
| Extensions | Transformer, TCN, LSTM: one-seed validation pilot (Giulio, PR #11, D30). D31 (Luca, PR #12, draft): full protocol for Transformer and TCN, assigned to Giulio, not started |
| Decisions | D27, D28, D29, D31 proposed; L3 open |
| Report | not started; slides cleanup T1 open |

## Part 0: consolidation (no compute)

1. **RQ wording.** Proposed rewording, for the group:
   - RQ1: how much predictive information does the measurement pattern carry on its own, and how
     much does it add to the values for each architecture? ("usable", Sarah 26 Nov)
   - RQ2: when only the measurement process changes, for the same patients with the same values,
     how do each model's predictions change: their ranking (AUROC), their predicted risk and their
     calibration? The channel arm is exactly "same patients, same values, only the pattern
     changes", the proposal's RQ2. Answer so far: ranking barely moves, risk and calibration do.
   - RQ3 (exploratory): do architectures that gain more from the pattern also shift more when it
     changes, and does it show at the other hospital? (Sarah's project text: "modelling
     informative missingness may improve in-distribution prediction while increasing
     sensitivity".) With three similar RNNs there is no spread; E1 adds two architectures.
2. **One RQ2 answer** in report form (half a page, one table, one figure): the ladder of measures
   (M2 blind, Δmask about half, channel risk readout sensitive), the bound for the real mortality
   models, the sepsis thinning risk and calibration result. Source: `results/removal_calibration/README.md`.
3. Update the RQ2 page (public, ask first) and the message to Luca with parts A-D.

## E1: the RQ2 readouts on a Transformer and a TCN (72 runs, about 3-4 USD)

Why: all three core models are recurrent. A causal Transformer reads every earlier mask entry
directly; a TCN reads fixed windows of it. If the size of the risk shift is a property of
recurrence, these differ; if it is a property of the data, they agree.

Runs (Modal CPU, models from PR #11, merged into this branch). Common pilot grid point of D30:
hidden 64, lr 1e-3, weight decay 0, 30-epoch cap, patience 5. Training seeds 3-5, so D31's
seeds 0-2 stay Giulio's.

- **Sepsis** (24 runs): {transformer, tcn} x {forward-fill `all`, forward-fill `values`, add-back
  `all`, snapshot `values`} x seeds 3-5. Evaluation as part D: hospital 1 clean and thinned
  (thinning seeds 0-2), channel arms (pattern only, values only), hospital 2.
- **Mortality ruler** (48 runs): {transformer, tcn} x forward-fill {`all`, `values`} x
  {`busy_draws` s = 1, 1.1, 1.25; real} x seeds 3-5. Evaluation as part A: rule off, random
  removal p = 0.10 (removal seed 1), channel arm.

Rules, written before any run (as in plan 2026-12-07):

1. The sepsis rules 1-3 of part D apply per model unchanged (C_ff interval below 0 and V_ff not
   below 0 → "through the pattern"; the same in add-back; K_thin interval below 0).
2. The mortality ruler applies per model unchanged (part A rules for C_ff and C_ab: control quiet
   within +-0.10, s = 1.1 and 1.25 detected; then place the real model).
3. Gate as D31: a model whose forward-fill `all` validation AUROC is more than 0.01 below the
   GRU's at the same grid point (mortality 0.865, sepsis 0.726) is reported, with this caveat,
   not dropped.
4. Exploratory, no verdict: five points of (Δmask on hospital 1, C_ff under thinning), one per
   architecture, with the Spearman correlation. That is the RQ3 trade-off figure.

Predictions (before the runs): the Transformer's sepsis C_ff is at least as negative as the
GRU's (it sees the whole mask history); the TCN's lies between GRU and ODE-RNN.

## E2: pattern augmentation, a training-side fix (18 runs, about 1-2 USD; after E1 or in parallel)

Why: the readouts so far diagnose. A deep-learning answer to "the model reads fewer tests as
less sepsis" is to train it so the test count is unreliable. Sarah's project text lists
"robustness methods that discourage reliance on unstable observation patterns"; P2 (Parthiv,
"train on thinned data") is the deterministic version of this.

- Code: `train.augment: {kind: random, p_max: 0.3}`. Each epoch, each training patient loses a
  fresh random share p ~ U(0, p_max) of its measurements (`paired_removal` random arm, D16), then
  forward fill, m and δ are rebuilt. Validation and test stay clean. Run-name tag `_aug-r0.3`.
- Runs: sepsis, {GRU, GRU-D, ODE-RNN} x forward-fill {`all`, `values`} x seeds 3-5, augmented.
  The unaugmented references are part D's runs (seeds 0-2) and, for a seed-matched check, the
  three `all` GRU runs on seeds 3-5 already trained in E1's pipeline if available.
- Read: hospital-1 AUROC (cost), C_ff and K_thin under thinning (does the shift shrink?), M4
  transfer and calibration at hospital 2 (does it help where it matters?).
- Rule, before the runs: augmentation "reduces the shift" if, in every model, |C_ff| falls by at
  least half and its hospital-1 pre-onset AUROC falls by less than 0.01. Transfer is reported,
  no verdict.

## Not now

Sepsis planted ruler (72 runs): would size the sepsis habit; after E1/E2 if money and time are
left. Representation probe (linear probe of the hidden state for recent test counts): only if
E1 shows architectures differ.

## Steps

1. Part 0, items 1-2 (draft text); item 3 after Matteo's OK.
2. Tell Giulio (E1 uses his models, seeds 3-5, pilot point) and Parthiv (E2 next to P2).
3. E1: Modal entrypoints for the two models (`scripts/modal_runs.py`), smoke test, launch.
4. E2: augmentation code and test, smoke, launch.
5. Apply the rules, write results into `results/removal_calibration/README.md`, status, ledger.
