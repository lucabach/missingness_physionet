# Consolidate RQ2, then extend it: other architectures (with D31) and pattern augmentation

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

## Step 3: E2, pattern augmentation (18 runs, Modal, about 1-2 USD)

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
| E2.1 the shift shrinks | \|C_ff\| of the augmented `all` model is at most half of part D's \|C_ff\| (all hours) |
| E2.2 at little cost | hospital-1 pre-onset AUROC of the augmented `all` model, mean of seeds, is at most 0.01 below part D's |
| E2.3 calibration | \|K_thin\| (augmented `all` - augmented `values`) is at most half of part D's |

"Augmentation reduces the shift" = E2.1 and E2.2. Reported without a verdict: S_ff, V_ff, M4
thinning and transfer (AUROC), calibration-in-the-large at hospital 2, and the `values` models'
own change. If the augmented models stop early much sooner or later than part D's, say so.

## Step 4: D31 and E1 together (student cluster, free; Modal fallback about 8-11 USD)

Giulio has probably not run D31. Running it ourselves gives the report a five-model table for
every measure, and E1 reuses its models instead of training its own.

- **D31 as written** (`docs/current/protocol.md`, section 4): Transformer and TCN, 64 runs each:
  tuning (16, with the gate of PR #12: mortality ≥ 0.865, sepsis ≥ 0.726), the ablation (18),
  25 variables (6), planted HR (24), standard evaluation.
- **E1 on top**, using the tuned configs: sepsis add-back `all` and snapshot `values` (12 per
  model, seeds 0-2) for C_ab and T_ab; mortality planted busy-draw ruler s = 1, 1.1, 1.25 x
  {`all`, `values`} x seeds 0-2 (18 per model); the real models come from D31's ablation. Then
  part A and part D readouts per model, with their rules unchanged.
- **E1 exploratory figure (RQ3)**: Δmask (sepsis, hospital 1) against C_ff under thinning, five
  architectures, Spearman correlation, no verdict.
- Predictions, before the runs: the Transformer's sepsis C_ff is at least as negative as the
  GRU's; the TCN's lies between GRU and ODE-RNN. Luca's H1-H4 (PR #12) stand.
- **Cluster:** one running GPU job and two queued per user, so all runs of a phase go inside one
  job, one after the other (`run_extension.sh` without `CLUSTER=1`, inside one `sbatch`), not one
  job each. Four team members could each run one job in parallel. Setup goes into
  `docs/current/cluster.md`. Needs: Matteo's login and the cluster's "Running Jobs" page.
- Ask Giulio before starting (it is his D31), and tell Luca.

## Step 5 (optional): sepsis planted ruler

About 72 runs: sizes the sepsis habit as the mortality ruler does. Only if time and money are left.

## What each step adds to the answers

| | RQ1 | RQ2 | RQ3 |
| --- | --- | --- | --- |
| Step 1 | wording | the written answer | wording |
| Step 2 | – | why the risk falls; a clearer calibration figure | which variables carry the hospital difference |
| Step 3 (E2) | cost of the fix in AUROC | does training remove the shift? | does it help at hospital 2? |
| Step 4 (D31 + E1) | Δmask and S for 5 models | readouts for 5 models | the gain-against-shift figure |
