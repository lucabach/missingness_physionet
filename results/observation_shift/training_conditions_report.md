# Training-time observation thinning: results and reproducibility audit

**Primary finding.** On recorded hospital 2, marginal thinning did not improve mean pre-onset AUROC over recorded training: −0.004467 (95% paired patient-bootstrap CI [−0.017167, +0.008395]). Its contrast with deletion-budget-matched uniform thinning was +0.003331 [−0.009082, +0.015270]. Neither interval establishes equivalence. Uniform was lower than recorded for all three model seeds; the nominal interval for their mean difference excluded zero, conditional on these fitted models and this thinning realization.

## Protocol and provenance

- Data: [PhysioNet/CinC Challenge 2019, v1.0.0](https://doi.org/10.13026/v64v-d857); [Reyna et al. (2020)](https://doi.org/10.1097/CCM.0000000000004145). Causal hourly prediction, cut at ICU hour 59. The [committed patient split](../../splits/physionet2019_seed0.json) uses seed 0. Pre-onset retains all non-septic hours and only hours strictly before first positive label + 6 hours for septic stays; it is not a negative-only subset. The primary outcome is pre-onset AUROC on recorded hospital 2; all other cohort/metric combinations below are secondary.
- All nine saved configurations report commit `c2d0872969f4a9bb6c89ec1ea0ca3af5ce449823` and the same scientific settings except model seed (0, 1, 2) and the intended training-deletion policy. The [tuned GRU](../../configs/experiment/sepsis_gru.yaml) used `inputs=all`, one 64-unit layer, no dropout, Adam (learning rate 0.001, weight decay 0), batch size 64, gradient clipping at 1, at most 30 epochs, and early stopping with patience 5 on recorded hospital 1 validation AUROC. The validation-selected checkpoint was used for test prediction.
- Training and validation use hospital 1 patients only. Policy fitting uses the masks of 14,232 hospital 1 training patients (525,053 patient-hours) and 14,000 hospital 2 training patients (504,987 patient-hours), at hour 59 or earlier. The [fitting code](../../src/missingness/observation_shift/training_thinning.py) projects measurement columns and patient IDs for the hospital 2 training cohort and uses their null status. It does not use hospital 2 outcomes or validation/test rows to fit retention. The training pipeline loads test labels for scoring; this is separate from policy fitting. hospital 2 is a target hospital with unlabeled adaptation data, not a completely unseen site.
- Recorded hospital 1, frozen-thinned hospital 1, and recorded hospital 2 all use the held-out test split. The frozen hospital 1 stress test uses the same hospital 1 patients, hours and labels as recorded hospital 1 and the common training-derived marginal retention vector (test-thinning seed 0); there is no test-set refit. The recorded hospital 1 training normalizer is shared across arms.

## Measurement removal and rate matching

Let `s[j]` and `t[j]` be the fractions of training patient-hours with variable `j` observed at hospital 1 and hospital 2. Marginal retention is `k[j] = min(1, t[j]/s[j])` for positive source rates and 1 otherwise. Uniform retention is the source-observation-weighted mean of `k[j]`, so the two thinned arms have the same expected deletion fraction across observed hospital 1 training cells. Recorded retention is 1. The relative-availability rule is motivated by [Zhou, Balakrishnan & Lipton (2023), Algorithm 1](https://proceedings.mlr.press/v206/zhou23b.html); its missingness-only assumptions are not established for these clinical systems.

The two thinned arms differ by 266 realized deletions (0.007254 percentage points), despite both targeting 15.598313%. Counts below match deterministic replay using the saved policies and the original record order. Uniform and marginal threshold the same seeded random draws at different retention probabilities. The same mask is used for each model seed within an arm; the rows are not three draws of the intervention.

| Training | Model seeds | Observed before | Observed after | Removed | Expected removed | Realized removed |
|---|---|---:|---:|---:|---:|---:|
| Recorded | 0, 1, 2 (each) | 3,666,779 | 3,666,779 | 0 | 0.000000% | 0.000000% |
| Uniform | 0, 1, 2 (each) | 3,666,779 | 3,095,342 | 571,437 | 15.598313% | 15.584168% |
| Marginal | 0, 1, 2 (each) | 3,666,779 | 3,095,608 | 571,171 | 15.598313% | 15.576914% |

**Training-cohort rate diagnostics.** Across 34 variables (each weighted equally for this diagnostic), mean absolute difference from hospital 2 training rates was **4.886 percentage points** for recorded hospital 1, **5.401** for realized uniform and **1.692** for realized marginal (expected **1.682**). hospital 1 rates exceeded hospital 2 on 24 variables; those were matchable by deletion in expectation. The remaining 10 were lower at hospital 1 and cannot be matched by removal. The audit prints all variable rates; the largest residuals and the Hgb/Hct example are:

| Variable | hospital 1 recorded % | hospital 1 marginal expected % | hospital 1 marginal replay % | hospital 2 train % |
|---|---:|---:|---:|---:|
| DBP | 50.672 | 50.672 | 50.672 | 85.711 |
| Glucose | 12.401 | 12.401 | 12.401 | 22.031 |
| EtCO2 | 0.000 | 0.000 | 0.000 | 6.673 |
| Hgb | 8.928 | 5.923 | 5.915 | 5.923 |
| Hct | 11.950 | 5.870 | 5.867 | 5.870 |

A reduction in marginal discrepancy does not imply that joint observation rates, hour-specific rates, time gaps, or measurement counts per hour were matched. In particular, hospital 2 has variables or measurements the adapter cannot supply from hospital 1.

## Pre-onset absolute performance

These are per-model point estimates and their arithmetic means, not metrics for an ensemble. AUPRC is average precision; it is sensitive to prevalence and should not be compared across hospitals as though prevalence were fixed.

| Test cohort | Metric | Training | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---:|---:|---:|---:|
| hospital 2 recorded | AUROC | recorded | 0.703450 | 0.695105 | 0.696618 | 0.698391 |
| hospital 2 recorded | AUROC | uniform | 0.691535 | 0.689410 | 0.690833 | 0.690593 |
| hospital 2 recorded | AUROC | marginal | 0.687696 | 0.683358 | 0.710717 | 0.693923 |
| hospital 2 recorded | AUPRC | recorded | 0.016008 | 0.015721 | 0.016875 | 0.016202 |
| hospital 2 recorded | AUPRC | uniform | 0.014937 | 0.015110 | 0.014621 | 0.014889 |
| hospital 2 recorded | AUPRC | marginal | 0.013981 | 0.014152 | 0.018047 | 0.015393 |
| hospital 1 recorded | AUROC | recorded | 0.758320 | 0.758527 | 0.757523 | 0.758123 |
| hospital 1 recorded | AUROC | uniform | 0.754639 | 0.757116 | 0.753815 | 0.755190 |
| hospital 1 recorded | AUROC | marginal | 0.750718 | 0.751208 | 0.751238 | 0.751055 |
| hospital 1 recorded | AUPRC | recorded | 0.025460 | 0.025538 | 0.025512 | 0.025503 |
| hospital 1 recorded | AUPRC | uniform | 0.026527 | 0.025895 | 0.025319 | 0.025914 |
| hospital 1 recorded | AUPRC | marginal | 0.021898 | 0.022633 | 0.022852 | 0.022461 |
| hospital 1 frozen-thinned | AUROC | recorded | 0.743555 | 0.734863 | 0.743760 | 0.740726 |
| hospital 1 frozen-thinned | AUROC | uniform | 0.738022 | 0.735390 | 0.737977 | 0.737130 |
| hospital 1 frozen-thinned | AUROC | marginal | 0.744566 | 0.746024 | 0.744630 | 0.745073 |
| hospital 1 frozen-thinned | AUPRC | recorded | 0.026195 | 0.026962 | 0.026731 | 0.026630 |
| hospital 1 frozen-thinned | AUPRC | uniform | 0.026541 | 0.027255 | 0.026057 | 0.026618 |
| hospital 1 frozen-thinned | AUPRC | marginal | 0.024386 | 0.025059 | 0.024534 | 0.024660 |

## Paired training contrasts

The [comparison CSV](training_conditions.csv) is the unrounded source. Each row is first minus second. The [comparison code](../../scripts/observation_shift/compare_training_conditions.py) applies the same patient/hour/label alignment and pre-onset filter across arms. It resamples whole test patients with replacement, keeps their included hours together, and uses the same draw for all six fitted models in each contrast. It takes percentile limits of the mean of the three seed-wise metric differences; all 1,000 draws were valid in each row. This is appropriate for the patient-sampling question **conditional on these fitted models and these thinning realizations**. It does not sample training patients, refit policy or models, propagate tuning uncertainty, or estimate variability across new model seeds, masks, hospitals or splits. The three seed-specific differences show model-seed variation descriptively, not as an independent-sample CI.

| Test cohort | Metric | Contrast | Seed 0 | Seed 1 | Seed 2 | Mean | Nominal 95% CI |
|---|---|---|---:|---:|---:|---:|---|
| hospital 2 recorded | AUROC | marginal − recorded | -0.015754 | -0.011747 | 0.014099 | -0.004467 | [-0.017167, 0.008395] |
| hospital 2 recorded | AUROC | marginal − uniform | -0.003840 | -0.006053 | 0.019884 | 0.003331 | [-0.009082, 0.015270] |
| hospital 2 recorded | AUROC | uniform − recorded | -0.011915 | -0.005694 | -0.005784 | -0.007798 | [-0.013962, -0.001454] |
| hospital 2 recorded | AUPRC | marginal − recorded | -0.002028 | -0.001569 | 0.001171 | -0.000809 | [-0.004739, 0.001779] |
| hospital 2 recorded | AUPRC | marginal − uniform | -0.000957 | -0.000958 | 0.003426 | 0.000504 | [-0.002075, 0.002650] |
| hospital 2 recorded | AUPRC | uniform − recorded | -0.001071 | -0.000611 | -0.002254 | -0.001312 | [-0.003472, 0.000042] |
| hospital 1 recorded | AUROC | marginal − recorded | -0.007602 | -0.007319 | -0.006285 | -0.007068 | [-0.023604, 0.009671] |
| hospital 1 recorded | AUROC | marginal − uniform | -0.003921 | -0.005907 | -0.002576 | -0.004135 | [-0.021685, 0.014444] |
| hospital 1 recorded | AUROC | uniform − recorded | -0.003681 | -0.001411 | -0.003709 | -0.002934 | [-0.008532, 0.002989] |
| hospital 1 recorded | AUPRC | marginal − recorded | -0.003562 | -0.002906 | -0.002660 | -0.003043 | [-0.006466, -0.000136] |
| hospital 1 recorded | AUPRC | marginal − uniform | -0.004629 | -0.003262 | -0.002467 | -0.003453 | [-0.008371, -0.000281] |
| hospital 1 recorded | AUPRC | uniform − recorded | 0.001067 | 0.000357 | -0.000193 | 0.000410 | [-0.000736, 0.003079] |
| hospital 1 frozen-thinned | AUROC | marginal − recorded | 0.001011 | 0.011161 | 0.000870 | 0.004347 | [-0.008222, 0.017325] |
| hospital 1 frozen-thinned | AUROC | marginal − uniform | 0.006544 | 0.010634 | 0.006653 | 0.007944 | [-0.005011, 0.021437] |
| hospital 1 frozen-thinned | AUROC | uniform − recorded | -0.005533 | 0.000527 | -0.005783 | -0.003596 | [-0.010130, 0.002763] |
| hospital 1 frozen-thinned | AUPRC | marginal − recorded | -0.001809 | -0.001903 | -0.002197 | -0.001970 | [-0.005822, 0.000295] |
| hospital 1 frozen-thinned | AUPRC | marginal − uniform | -0.002155 | -0.002196 | -0.001523 | -0.001958 | [-0.005312, 0.000376] |
| hospital 1 frozen-thinned | AUPRC | uniform − recorded | 0.000346 | 0.000293 | -0.000674 | -0.000012 | [-0.001878, 0.001727] |

## Interpretation and limits

- **hospital 2 transfer:** marginal minus recorded and marginal minus uniform both change sign across model seeds. The result does not establish a transfer benefit or its absence. Uniform minus recorded shows a consistent negative direction across these seeds and a nominal conditional interval below zero; it does not establish that thinning generally harms transfer. All 18 intervals are unadjusted; the hospital 2 AUROC outcome is primary, not 18 confirmatory tests. Treat the secondary and cross-metric patterns as exploratory.
- **Synthetic versus real shift:** for hospital 1 frozen-thinned AUROC, marginal training was above both comparator arms at each seed, but both corresponding intervals include zero. On recorded hospital 1 the AUROC differences point the other way. This is a descriptive robustness pattern, not a formal training-by-test-mask interaction, and it is not consistent across metrics: frozen-hospital 1 AUPRC does not favor marginal. Earlier [test-cohort diagnostics](distribution_diagnostics/co_observation.csv), using the historical test-rate-calibrated thinning rather than this training-derived policy, showed P(Hct observed | Hgb observed) changing from 97.9% on recorded hospital 1 to 47.4% after thinning versus 97.9% on recorded hospital 2. That illustrates why plausible marginal rates need not recreate joint timing, ordering or clinical context; it does not identify the cause of this transfer result.
- **For Sarah:** the uniform arm controls the *expected number* of deletions, not which clinical measurements are lost. Marginal thinning demonstrably narrows marginal rate differences, but the hospital 2 comparison gives no evidence that targeting those rates improves generalization in this experiment. Deletion removes physiological information and changes the measurement pattern; this all-input design cannot attribute the effect to one of those channels. Patient mix, care workflows, observation timing, joint panels and the connection between measurements and clinical labels are plausible explanations, not established mechanisms.

## Audit scope and reproduction

**Verified:** The current processed parquet hash matches its README (`146c1e5f81cbbff41f9d9b1462eddcd431095c0c291a58abfa85ae917abd86fb`); the split file hash is `6938f5b703c46da3ffd4be1af817ee9f68f61e33774d23bc5f56e58e6bb0df68`. The source/target policy fit, retention vectors and before/after counts were reproduced in all arms; the shared normalizer exactly matched a fresh fit to recorded hospital 1 training records. Its empty-slice warning is consistent with EtCO2 never being recorded in hospital 1 training; the acquired normalizer matched the saved one, so this is not an arm-specific discrepancy. The hospital 1 validation set has 3,050 patients. All saved prediction identities and labels match the corresponding loaded test records. hospital 1 has 3,051 test patients and 112,312 hours (111,712 pre-onset, 1,032 positive); hospital 2 has 3,000 and 108,327 (107,948 pre-onset, 715 positive). The pre-onset positive-hour rates are approximately 0.924% and 0.662%, respectively. All 162 saved test metric point estimates match rescoring of saved predictions, and all 18 CSV rows (including individual metrics, contrasts and intervals) match recomputation within absolute tolerance `1e-12`. The original comparison CSV SHA-256 is `a62eedbb8fa5b59c38b5de6e1d51ca9cc6c1b329ebb4809515ffad1036c3bcf0`.

**Not independently established:** Config provenance records the commit but does not by itself prove the runtime data digest, software stack, device or deterministic training state. Checkpoint-to-prediction equivalence, actual initial weights, validation trajectories and the exact historical masks were not independently observed. Mask replay reproduces aggregate counts under the current checksummed inputs and committed implementation; training and test masks were not stored per cell. Code inspection verifies the prescribed data flow and the absence of a test-set refit, not every operation of the historical processes. No discrepancies were found in the saved artifacts checked.

From the repository root, at the experimental revision with the original local data and saved runs available (or with this reporting script added to it), rerun the read-only audit:

```powershell
& .venv/Scripts/python.exe scripts/observation_shift/audit_training_results.py
```

It prints aggregate results only. It reconstructs the cohorts, normalizer and seeded training-deletion masks, scores **saved** predictions, and recomputes the comparison in memory using the original comparator. It performs no model inference, retraining, tuning, or writes to the original artifacts.

## Follow-up options and recommendation

| Option | What it would establish | Cost and interpretive limit |
|---|---|---|
| A. Independent training-thinning realizations | Whether the marginal and uniform results are sensitive to the particular mask draw. Use multiple prespecified thinning seeds crossed with matched model seeds; keep the frozen test stress condition fixed to isolate training-mask variability. | Six additional fits per added thinning seed if all three model seeds are retained in both thinned arms; reuse recorded fits. Does not establish generality to other hospitals. hospital 2 results already seen are not a new confirmatory test. |
| B. GRU-D and ODE-RNN | Whether the contrast depends on how a model handles values, masks and time gaps. | At least 18 fits for the analogous two nine-run blocks, plus architecture-specific protocol verification. With one thinning seed it would not resolve mask variation or explain the original mechanism. |
| C. Existing-data diagnostics | On training/adaptation cohorts only, compare co-observation, observations per hour and gaps by variable or ICU time; test whether the synthetic mask resembles hospital 2 beyond marginal rates. | Low cost, no model fits. Can show which parts of the shift remain unmatched, not which discrepancy caused predictive transfer. Keep descriptive and do not choose a new policy on the observed hospital 2 test set. |
| D. Report and stop empirical work | Answers the bounded question: this marginal intervention did not demonstrate improved hospital 2 transfer under the fixed GRU protocol. | No fits; leaves sensitivity to mask realization and architectural generality unresolved. |

**Priority: D now, then C only if explanatory evidence is needed.** Propose adding the bounded negative transfer result and the conditional-uncertainty caveat to the group report for review; no shared document was changed. If the group needs stronger evidence about stability of this intervention, choose A before B, with a prespecified analysis and a genuinely independent evaluation cohort for any new confirmatory claim.
