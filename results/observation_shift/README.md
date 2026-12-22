# E11 (Parthiv's P2): training-time observation thinning

**RQ3 (exploratory), the deep-learning angle. Status: report, as a negative** (proposed, 22 Dec;
the group decides). **Headline:** training the GRU on hospital-1 records thinned to hospital 2's
per-variable rates narrows the rate gap from 4.9 to 1.7 percentage points but does not help at
hospital 2: pre-onset AUROC 0.694 against 0.698 for recorded training (marginal − recorded
−0.004 [−0.017, +0.008]); deletion-matched uniform thinning is lower (−0.008 [−0.014, −0.001]).
Hospital names in these files were changed from H1/H2 to hospital 1/2 on 22 Dec (CLAUDE.md;
H1–H4 are the D31 predictions).

Does making hospital 1 training measurements look more like hospital 2
improve sepsis prediction on hospital 2? This experiment adapts the relative-availability
rule from [Zhou, Balakrishnan & Lipton (2023), *Domain Adaptation under Missingness Shift*, Algorithm 1](https://proceedings.mlr.press/v206/zhou23b.html)
to longitudinal ICU data from [Reyna et al. (2020), PhysioNet/CinC 2019](https://doi.org/10.1097/CCM.0000000000004145).
It is not a reproduction of their original experiments.

## Design

Let `s_j` and `t_j` be the fractions of training patient-hours in which variable
`j` is observed in hospital 1 and hospital 2, respectively. For each observed hospital 1 training cell:

- **Recorded:** Keep it with probability 1 (no thinning).
- **Uniform thinning:** Keep it with the same probability for every variable,
  `Σ_j s_j k_j / Σ_j s_j`, so the expected number of deletions matches marginal thinning.
- **Marginal thinning:** Keep it with probability `k_j = min(1, t_j / s_j)` for
  `s_j > 0`, and set `k_j = 1` otherwise. Independent Bernoulli thinning gives an
  expected post-thinning rate of `min(s_j, t_j)`.

The distribution-matching guarantee in Zhou et al. assumes an invariant
complete-data feature/label distribution and ordered, independent missingness.
Those assumptions are not established here: thinning cannot add observations
where hospital 2 measures more often, and matching marginal rates does not match temporal
patterns or which measurements are taken together.

The fixed protocol uses the tuned GRU (`inputs=all`), ICU hour cutoff 59, split
seed 0, and model seeds 0, 1 and 2. All arms train on hospital 1, share a normalizer fitted
on recorded hospital 1 training data, and validate on recorded hospital 1. Retention is estimated
only from hospital 1 and unlabeled hospital 2 training masks. Evaluation uses held-out recorded
hospital 1 and hospital 2, plus a stress test on the same held-out hospital 1 patients with the frozen
training-derived marginal policy. Training thinning and frozen test thinning
both use seed 0, fixed across model seeds.

## Main result

Both thinned arms targeted **15.5983%** deletion of **originally observed hospital 1
training measurement cells**, not patients, patient-hours or already-missing
values. Realized deletion was **15.5842%** for uniform and **15.5769%** for
marginal thinning; recorded training removed none.

Marginal thinning reduced the mean absolute per-variable gap to hospital 2 training
observation rates from **4.886 to 1.692 percentage points**. The primary outcome
was mean pre-onset AUROC on recorded hospital 2:

| Training condition | hospital 2 pre-onset AUROC |
| --- | ---: |
| Recorded | **0.6984** |
| Uniform thinning | 0.6906 |
| Marginal thinning | 0.6939 |

**Marginal thinning did not demonstrate improved hospital 2 predictive
performance; this does not establish equivalence.** The paired patient-bootstrap
confidence intervals are conditional on the fitted models and fixed thinning
realizations. Three model seeds and one thinning draw per arm do not quantify
variability across new training samples, model seeds or thinning draws.

## Review and reproduce

Start with the [detailed report](training_conditions_report.md) and the
[comparison CSV](training_conditions.csv). See the
[thinning policy implementation](../../src/missingness/observation_shift/training_thinning.py),
[experiment runner](../../scripts/observation_shift/run_experiments.py), and
[read-only audit](../../scripts/observation_shift/audit_training_results.py).

From the repository root in PowerShell, using the local virtual environment:

```powershell
& .venv/Scripts/python.exe scripts/observation_shift/run_experiments.py plan
& .venv/Scripts/python.exe scripts/observation_shift/run_experiments.py train
& .venv/Scripts/python.exe scripts/observation_shift/run_experiments.py compare
& .venv/Scripts/python.exe scripts/observation_shift/audit_training_results.py
```

Use `plan` to inspect the run matrix and the audit to verify the archived runs;
neither writes experiment outputs.
`train` requires a clean Git revision and local processed data.
`compare` requires all nine compatible runs and refuses to overwrite an existing
comparison CSV; use the audit to recompute it in memory instead.
