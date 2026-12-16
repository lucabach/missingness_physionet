# Protocol: how every run is done

*Kind: living (rewrite in place in the same commit as the decision that changes it). Map of all
docs: [docs/README.md](../README.md). Last update: 2026-12-15 (Matteo).*

The one place that says how runs are done, for every model. It collects what was decided: the
study plan, sections 4–7 (`docs/plans/2026-11-13/17-03-StudyPlanTwoTasks/plan.md`, 13 Nov),
frozen with the git tag `protocol-v1` on 18 Nov (D20–D23), plus every later decision. Items
marked **proposed** have a D-number that the group has not confirmed yet. A change to anything
here needs a new D-number in `docs/log/decisions.md`; runs made under the old rule are repeated
or labelled.

Run counts and commands per experiment: `docs/current/experiments.md`. Why two tasks:
`docs/reference/study_design.md`. The research questions: `docs/current/research_questions.md`.

## 1. Data and tasks

| | Sepsis | Mortality |
| --- | --- | --- |
| Data | PhysioNet 2019 (Reyna et al. 2020), 34 variables | PhysioNet 2012 (Silva et al. 2012), 37 variables; 11,988 stays (D10) |
| Label | one per hour, positive from 6 h before onset; loss on every hour | one per stay (in-hospital death); loss on the last observed hour |
| Records | cut at ICU hour 59 (D15) | first 48 h |
| Training | hospital 1 only (D11) | – |
| Test sets | hospital 1 and hospital 2, every run | one test split |
| Headline subset | pre-onset hours; all hours and "without patients positive from hour 1" next to it (D18) | all stays |

- **Splits:** committed patient-level 70/15/15 splits, `splits/*_seed0.json` (D8). The test split
  is not used until tuning is frozen.
- **Preprocessing:** hourly grid, forward fill (x), z-score from the training split, mask (m),
  log(1 + time since last measurement) (δ). Same functions for both tasks
  (`data/preprocessing.py`).

## 2. Models and input variants

| Model | Status | `values` | `pattern` | `all` |
| --- | --- | --- | --- | --- |
| GRU | core | forward-filled x | m, log gap | x, m, log gap |
| GRU-D (D25) | core | plain GRU on x (say so wherever reported) | decay from the gaps, values constant | the original model |
| ODE-RNN (D26) | core | update every hour with x, no mask | update with m only | x and m |
| Transformer | extension: pilot (D30, PR #11); full protocol run 16 Dec (D31 proposed, PR #12) | as GRU | as GRU | as GRU; adds a sinusoidal encoding of the ICU hour in every variant |
| TCN | extension: pilot (D30, PR #11); full protocol run 16 Dec (D31 proposed, PR #12) | as GRU | as GRU | as GRU |
| LSTM | pilot only (D30) | as GRU | as GRU | as GRU |

Neural CDE is an extension (D1) and not started. A new model follows the interface in
`CLAUDE.md` (core invariant 5) and passes `tests/test_models.py`.

## 3. Tuning and training

- **Tuning (D20):** hidden size {64, 128} × learning rate {1e-3, 3e-4} × weight decay {0, 1e-5}
  = 8 configurations per model and task, seed 0, `all` inputs, chosen by validation AUROC.
  `scripts/pick_config.py <task> <model> --write` writes the `tuned:` block into
  `configs/experiment/<task>_<model>.yaml`; it is used for every input variant and seed.
  Tuning runs never score the test sets.
- **Training:** Adam, batch 64, at most 30 epochs, early stopping on validation AUROC with
  patience 5, gradient clip 1.0, no class weights.
- **Seeds:** 0, 1, 2 for every cell of the matrix below. Extra seeds (3–5 and up) are used by
  later calibration plans and are named in their plan.

## 4. The run matrix per model (64 runs)

| Block | What | Runs |
| --- | --- | --- |
| Tuning (D20) | 8 configurations × 2 tasks | 16 |
| Information ablation (RQ1) | {`values`, `pattern`, `all`} × {mortality, sepsis} × seeds 0–2 | 18 |
| 25 comparable variables (D22) | sepsis, {`values`, `all`} × seeds 0–2, on the 25 variables both hospitals measure at a rate ratio within 1/3 and 3 | 6 |
| Planted HR habit, E5 (D24) | mortality, {`all`, `values`} × strength {1, 1.05, 1.1, 1.2} × seeds 0–2 (HR kept with q1 = 0.8 for patients who died, 0.8/strength for the others) | 24 |
| **Total** | | **64** |

| Model | Tuning | Ablation | 25 variables | Planted HR | Standard evaluation |
| --- | --- | --- | --- | --- | --- |
| GRU | done (week 2) | done | done | done | done |
| GRU-D | done (week 3) | done | done | done | done |
| ODE-RNN | done (week 3) | done | done | done | done |
| Transformer | done (16 Dec, Modal, D31; gate passed) | done | done | done | done |
| TCN | done (16 Dec, Modal, D31; gate passed) | done | done | done | done |

Scores of every run: `results/runs.csv`; measures: `results/measures.csv`. Transformer and TCN
(D31, still proposed): `results/extension_models/runs.csv` and `measures.csv`, on branch
`matteo/rq2-architectures`.

## 5. Standard evaluation of every run (D23)

`python scripts/evaluate_runs.py` runs all of these on every finished run:

| Perturbation | Settings |
| --- | --- |
| Random and state-dependent removal | p ∈ {0.05, 0.10, 0.15}, primary 0.10 (D17); state-dependent = the extra measurements of hours busier than the patient's median (D5); random takes the same number of each variable at random hours (D16); removal seed 0 for every model |
| Whole busy hours, **proposed** (D27) | p ∈ {0.20, 0.25, 0.30}; state-dependent removes whole busy hours, random the same number of each variable |
| Thinning (sepsis) | hospital-1 test patients thinned per variable to hospital-2 rates (D6, D14), thinning seeds 0–2 |
| Rule off (planted runs) | the same overall keep rate for every patient |
| Transfer (sepsis) | the hospital-1 model scored on the hospital-2 test split, no retraining |

Every perturbed set passes `perturb.check_only_removed` (removal only, same patients).

## 6. Measures and statistics

Primary measures, fixed before any run (study plan, section 4):

| # | Measure | Used for |
| --- | --- | --- |
| M1 | Δmask = AUROC(`all`) − AUROC(`values`); S (pattern share) next to it | RQ1 |
| M2 | (state-dependent − random removal loss) for `all`, minus the same for `values`, p = 0.10 | RQ2 |
| M3 | planted habit: gain with the rule on, loss when it is switched off, by strength | RQ1, RQ2 with a known truth |
| M4 | loss under thinning and from hospital 1 to hospital 2, `all` − `values` | RQ3 (exploratory) |

- AUROC first, AUPRC next to it.
- A measure is the mean over seeds; its 95% interval comes from a paired patient bootstrap,
  the same resampled patients for every model and variant (D19, D23).
- Only differences inside a task are compared between tasks, never raw scores.
- Anything beyond M1–M4 is reported as exploratory unless a decision makes it primary.

## 7. Additions after `protocol-v1` (not part of the 64)

| Addition | Decision or plan | Status | Where |
| --- | --- | --- | --- |
| SOFA check for the neural models (pattern of 5 SOFA variables hidden) | D28 | proposed; results in | `results/sofa_check_neural/`, main |
| Pattern-free reference: leak audit, snapshot and add-back views, channel arm (only m and δ perturbed, values clean) | D29 | proposed; results in | `results/leak_audit/`, `results/rq2_redesign/`, main |
| Planted whole-lab-draw habit: does M2, Δmask or the odds-shift lead see it? | plan `2026-12-02/11-00-CalibrateRemovalCheck` | done (Luca) | `results/rq2_redesign/`, main |
| Planted busy-hour habit; risk readout (change of predicted log-odds, `all` − reference); readout in the channel arm; sepsis risk and calibration under thinning | plans `2026-11-28/17-16-RemovalCheckCalibration`, `2026-12-07/14-21-RiskReadoutPatternFree` | done (Matteo), no D-number yet | `results/removal_calibration/`, branch `matteo/removal-calibration` (PR pending) |
| Transformer, TCN, LSTM pilot | D30 | done (Giulio) | `results/validation_models.csv`, PR #11 |
| Transformer and TCN through sections 3–5 | D31 | proposed; run by Matteo 16 Dec, H1–H4 answered | `results/extension_models/`, branch `matteo/rq2-architectures`; plan in PR #12 |
| Group thinning, training with random removal (E2), planted sepsis ruler, the risk readouts on Transformer and TCN (E1) | plan `2026-12-15/16-47-ConsolidateRq2Architectures` | done (Matteo), no D-number yet | `results/removal_calibration/`, `results/extension_models/`, branch `matteo/rq2-architectures` |

## 8. Rules for runs (study plan, section 7)

1. No run counts as a result before the tag `protocol-v1`. A later change to the protocol is a
   decision, and the affected runs are repeated.
2. Validation for choices, test for results: tuning and early stopping use the validation split.
3. Every run is reproducible: the resolved config and the git commit are saved with it; the run
   name comes from `train.py`.
4. One table of results: `scripts/collect_results.py` collects every run into `results/runs.csv`;
   figures and tables come from it.
5. A test or rule for a new analysis is written into its plan and committed before the runs.
6. One line in `docs/log/work_ledger.md` when a piece of work starts and when it ends.

## 9. Where runs can go

- **Laptop CPU:** every GRU run fits (the 104 GRU runs took about 7 hours).
- **Modal** (CPU containers): `scripts/modal_runs.py` on branch `matteo/removal-calibration`;
  spend and setup in `docs/current/cluster.md`.
- **ETH student cluster:** not set up yet (`docs/current/cluster.md`). Per user: one running GPU
  job and two queued, so many short runs go inside one job, not one `sbatch` each.
