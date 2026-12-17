# Consolidate RQ2, then extend it: other architectures (with D31) and pattern augmentation

*Labels: our readouts on Transformer and TCN belong to experiment E7 (the risk readout and its
planted ruler) and are called E7 here; training with random removal is the new experiment E8
(rules E8.1-E8.3, targeted variant E8b). On 15-16 Dec they were first called E1 and E2, then
for a few hours E6 and E7, which both clashed with `docs/current/experiments.md`; the work
ledger and commit messages of those days keep the old names. Every label:
`docs/current/labels.md`.*

*Created 15 Dec 2026 (Matteo: "this week we consolidate our experiments and see if anything is
still worth exploring, also in terms of the deep learning course objective"). Revised the same
day: D31 (PR #12) folded in, since Giulio has probably not run it; the ETH student cluster as the
free place for the long runs. Nothing here is a decision without a D-number. Runs that cost money
start only after Matteo's go.*

## Where the project stands (15 Dec, week 6 of the work plan)

| Part | State |
| --- | --- |
| RQ1, information (M1, S, Δmask) | done for GRU, GRU-D, ODE-RNN on both tasks; snapshot bound (Luca, D29). Sarah: say "usable" |
| RQ2, sensitivity | M2 is blind up to 50% removal even to a habit worth 0.17 AUROC (Luca PR #10; us, part B). The channel risk readout sees planted habits down to 0.005-0.026 AUROC; every real mortality model is below the weakest plant. Sepsis thinning lowers predicted risk 13-25% through m and δ and costs calibration (part D). Missing: one written answer, the D-entry for the measures, the L3 margin |
| RQ3, transfer | M4 for the three models; transfer intervals include 0; the three RNNs give no spread. P1-P4 (Parthiv) not on any branch |
| Extensions | Transformer, TCN, LSTM: one-seed validation pilot (D30, PR #11). D31 (PR #12): not started |
| Docs | protocol and research questions now in `docs/current/` (PR #13, D32 proposed); `conclusions.md` stale since 19 Nov |
| Report | not started |

## Goal

Turn our RQ2 work into the report's answer, and extend it in two directions that also serve the
course's deep-learning focus: does the architecture change how predictions react to the pattern
(RQ3 trade-off), and can training make a model react less (a fix, not only a diagnosis).

## Step 1: consolidation (this week, no compute)

1. **RQ2 answer in report form**: half a page, one table, one figure. The ladder of measures (M2
   blind, Δmask about half, channel risk readout sensitive), the bound for the real mortality
   models, the sepsis risk and calibration result. Draft in `results/removal_calibration/` and as
   the RQ2 section of `conclusions.md`.
2. **Agree with Luca**: a D-entry for M2's role and the risk readout; the L3 margin.
3. **RQ wording** (D32, proposed): group, then Sarah.

## Step 2: two cheap analyses on existing models (Modal, evaluation only, cents)

1. **Which tests drive the sepsis risk drop.** Channel arm under thinning, one variable group
   thinned at a time: the 9 variables whose rates differ more than threefold between the
   hospitals against the other 25; labs against vital signs. Part D's 36 runs, no training.
2. **Calibration plot under thinning**: predicted against observed risk, recorded and thinned,
   per model (Sarah asked for better thinning plots, P3).

### Rules for step 2 (committed before any evaluation; Matteo's go: 15 Dec)

Runs: part D's 9 forward-fill `all` runs (GRU, GRU-D, ODE-RNN x seeds 0-2, `/runs/sepsis`).
No training.

**2.1 Group thinning.** Thinning seeds 0-2 as in part D, but only the variables of one group are
thinned; every other variable keeps its recorded values. The group's draws are exactly those of
the full thinning (same seed, the other columns restored), so the two groups of a partition add
up to the full thinning. Pattern channel only (x clean, m and δ from the group-thinned records):
the readout C_ff(G), all hours and pre-onset hours, computed as part D's C_ff.

- Partition 1: the 9 variables whose hospital rates differ more than threefold (D22: EtCO2,
  BaseExcess, HCO3, FiO2, pH, PaCO2, Chloride, TroponinI, PTT) against the other 25. EtCO2 and
  TroponinI are measured less at hospital 1, so thinning never touches them.
- Partition 2: the 8 vital signs against the 26 labs (`configs/data/physionet2019.yaml`).

Also reported: each group's share of the values thinning removes (removal share), and the sum
C_ff(G) + C_ff(not G) next to part D's full C_ff (additivity; no rule).

Readings, fixed now (all-hours cells; a reading holds only if it holds in all three models):

- R1 "the drop comes mostly from group G": C_ff(G) interval below 0, and G's effect share
  C_ff(G) / (C_ff(G) + C_ff(not G)) above 0.5.
- R2 "per removed test, G moves the risk more than the rest": G's effect share above its
  removal share.
- Otherwise the result is reported as "spread over both groups".

**2.2 Calibration by risk decile (no verdict, a figure).** For each model and variant (forward
fill `all` and `values`), hospital-1 hours are put in deciles of the clean predicted risk (per
training seed). Per decile: mean clean prediction, mean thinned prediction (mean of thinning
seeds), observed sepsis rate. It shows where in the risk range the fall happens and how far the
thinned predictions move from the observed rate. Also the usual reliability curve (deciles of
each condition's own prediction), clean and thinned. Figure: one panel per model.

## Step 3: E8, pattern augmentation (18 runs, Modal, about 1-2 USD)

Why: the readouts diagnose. A deep-learning answer to "the model reads fewer tests as less
sepsis" is to train it so the test count is unreliable. Sarah's project text lists "robustness
methods that discourage reliance on unstable observation patterns"; P2 (Parthiv, "train on
thinned data") is the deterministic version.

- Code: `train.augment: {kind: random, p_max: 0.3}`. Each epoch every training patient loses a
  fresh random share p ~ U(0, p_max) of its measurements (random removal, D16), then x, m and δ
  are rebuilt. Validation and test stay clean. Run-name tag `_aug-r0.3`. Test on synthetic data.
- Runs: sepsis, {GRU, GRU-D, ODE-RNN} x forward-fill {`all`, `values`} x seeds 0-2, augmented.
  Unaugmented references: part D's runs (same seeds).
- Read: hospital-1 AUROC (cost), C_ff and K_thin under thinning (does the shift shrink?), M4 and
  calibration at hospital 2.
- Rule, before the runs: augmentation "reduces the shift" if in every model |C_ff| falls by at
  least half and hospital-1 pre-onset AUROC falls by less than 0.01. Transfer: reported, no verdict.

### Rules for step 3 in detail (committed before any run; Matteo's go: 15 Dec)

- Augmentation: at the start of every epoch, each training patient gets p ~ U(0, 0.3) and each
  of its recorded values is deleted with probability p (removal only, `check_only_removed`); x,
  m and δ are rebuilt from the result. Draws are seeded by (training seed, epoch). The normalizer
  is fitted on the clean training records; validation (early stopping) and test are clean.
- Runs: sepsis, {GRU, GRU-D, ODE-RNN} x forward fill {`all`, `values`} x seeds 0-2 = 18, the
  tuned configs, `train.augment.p_max=0.3`. Evaluation as part D: hospital 1, hospital 2,
  thinning seeds 0-2, and for `all` the channel arms (pattern only, values only).
- Compared with part D's unaugmented runs (same models, seeds, configs and test sets).

| Rule | Holds if, in all three models |
| --- | --- |
| E8.1 the shift shrinks | \|C_ff\| of the augmented `all` model is at most half of part D's \|C_ff\| (all hours) |
| E8.2 at little cost | hospital-1 pre-onset AUROC of the augmented `all` model, mean of seeds, is at most 0.01 below part D's |
| E8.3 calibration | \|K_thin\| (augmented `all` - augmented `values`) is at most half of part D's |

"Augmentation reduces the shift" = E8.1 and E8.2. Reported without a verdict: S_ff, V_ff, M4
thinning and transfer (AUROC), calibration-in-the-large at hospital 2, and the `values` models'
own change. If the augmented models stop early much sooner or later than part D's, say so.

## Step 4: D31 and E7 together (Modal, workspace blackdollar23; Matteo's go: 16 Dec)

Giulio has probably not run D31; Matteo decided on 16 Dec to run everything, on Modal (the cluster
is not set up). Running D31 gives the report a five-model table for every measure.

**D31 as written** (`docs/current/protocol.md`, section 4; Luca's plan in PR #12): Transformer and
TCN (Giulio's models, PR #11), 64 runs each.

1. Tuning: the D20 grid, 8 configurations x 2 tasks, seed 0, `all`, `eval.test=false`.
2. `scripts/pick_config.py --write` for both tasks; the tuned blocks are committed before step 3.
   Gate of PR #12 (validation AUROC at least 0.865 mortality, 0.726 sepsis): a model below it is
   **reported with this caveat, not dropped** (Matteo: run everything).
3. Training with the tuned configs: {`values`, `pattern`, `all`} x {mortality, sepsis} x seeds
   0-2; sepsis on the 25 comparable variables, {`values`, `all`} x seeds 0-2; planted HR (D24),
   {`all`, `values`} x strength {1, 1.05, 1.1, 1.2} x seeds 0-2.
4. Standard evaluation (`scripts/evaluate_runs.py`, and `--hours` for D27), then
   `collect_results.py` and `measures.py`. Luca's predictions H1-H4 (PR #12) are answered with
   them, positive or negative.

**E7, our readouts on the same two models** (tuned configs, after step 2):

- Mortality, as section 10 and part A: {forward-fill `all`, forward-fill `values`, snapshot
  `values`, add-back `all`} x {`busy_draws` s = 1, 1.1, 1.25 (planting seed 10); real} x seeds
  3-5 = 48 runs per model; random removal p 0.05-0.15 and rule off (seed 1); channel arm on the
  `all` runs. Readouts T (section 10), C_ff, C_ab, T_ab (part A) with their rules unchanged,
  per model (the "confirmed" verdict is computed over the two new models).
- Sepsis, as part D: {forward-fill `all`, forward-fill `values`, snapshot `values`, add-back
  `all`} x seeds 0-2 = 12 runs per model; thinning seeds 0-2 and channel arms. Part D's rules 1-3
  unchanged, over the two new models.
- Exploratory figure (RQ3, no verdict): Δmask (sepsis, hospital 1, pre-onset, M1) against C_ff
  under thinning, five architectures, with the Spearman correlation.
- Predictions, before the runs: the Transformer's sepsis C_ff is at least as negative as the
  GRU's; the TCN's lies between GRU and ODE-RNN.

Runs: 32 tuning + 96 D31 + 120 E7 = 248, about 10-14 USD.

## Step 5: sepsis planted ruler (Modal, workspace andreasback2390, next to part D's runs)

Sizes the sepsis risk shift as the mortality ruler does for mortality.

- Plant: whole lab draws, as Luca's sepsis plant (PR #10): at every hour, the 26 labs of
  `configs/data/physionet2019.yaml` are kept or deleted together, with probability q1 = 0.8 for
  patients who develop sepsis and 0.8/s for the others; s in {1, 1.1, 1.25, 1.5}; all splits,
  both hospitals (Luca used 25 labs and s in 1-2).
- Runs: {GRU, GRU-D, ODE-RNN} x forward fill {`all`, `values`} x 4 strengths x seeds 0-2 = 72,
  tuned configs. Evaluation: thinning of the planted hospital-1 test set to the planted
  hospital 2's rates (seeds 0-2), the pattern channel for `all`, rule off (seed 0).
- Readout: C_ff under thinning, as part D. Worth of the habit: rule-off AUROC loss on hospital 1,
  `all` - `values`, all hours. Real models: part D's runs (same configs and seeds).

| Rule | Holds if |
| --- | --- |
| R5.1 the ruler works | in every model, C_ff(s) - C_ff(1) has its interval below 0 at s = 1.25 and 1.5, and the means fall with s |
| R5.2 placement (only if R5.1) | per model: the smallest s whose C_ff interval lies entirely at or below the real model's C_ff point; "the real model's shift is at most that of a planted habit of strength s, worth W"; if none, "beyond s = 1.5" |

Caveat written now: the s = 1 control loses 20% of lab draws for every patient, so its natural
pattern is weaker than the real records'; the comparison is between readouts, as in part A.

## What each step adds to the answers

| | RQ1 | RQ2 | RQ3 |
| --- | --- | --- | --- |
| Step 1 | wording | the written answer | wording |
| Step 2 | – | why the risk falls; a clearer calibration figure | which variables carry the hospital difference |
| Step 3 (E8) | cost of the fix in AUROC | does training remove the shift? | does it help at hospital 2? |
| Step 4 (D31 + E7) | Δmask and S for 5 models | readouts for 5 models | the gain-against-shift figure |
