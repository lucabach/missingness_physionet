# Training-time observation thinning

Does making hospital 1 (H1) training measurements look more like hospital 2 (H2)
improve sepsis prediction on H2? This experiment adapts the relative-availability
rule from [Zhou, Balakrishnan & Lipton (2023), *Domain Adaptation under Missingness Shift*, Algorithm 1](https://proceedings.mlr.press/v206/zhou23b.html)
to longitudinal ICU data from [Reyna et al. (2020), PhysioNet/CinC 2019](https://doi.org/10.1097/CCM.0000000000004145).
It is not a reproduction of their original experiments.

## Design

Let `s_j` and `t_j` be the fractions of training patient-hours in which variable
`j` is observed in H1 and H2, respectively. For each observed H1 training cell:

- **Recorded:** Keep it with probability 1 (no thinning).
- **Uniform thinning:** Keep it with the same probability for every variable,
  `Σ_j s_j k_j / Σ_j s_j`, so the expected number of deletions matches marginal thinning.
- **Marginal thinning:** Keep it with probability `k_j = min(1, t_j / s_j)` for
  `s_j > 0`, and set `k_j = 1` otherwise. Independent Bernoulli thinning gives an
  expected post-thinning rate of `min(s_j, t_j)`.

The distribution-matching guarantee in Zhou et al. assumes an invariant
complete-data feature/label distribution and ordered, independent missingness.
Those assumptions are not established here: thinning cannot add observations
where H2 measures more often, and matching marginal rates does not match temporal
patterns or which measurements are taken together.

The fixed protocol uses the tuned GRU (`inputs=all`), ICU hour cutoff 59, split
seed 0, and model seeds 0, 1 and 2. All arms train on H1, share a normalizer fitted
on recorded H1 training data, and validate on recorded H1. Retention is estimated
only from H1 and unlabeled H2 training masks. Evaluation uses held-out recorded
H1 and H2, plus a stress test on the same held-out H1 patients with the frozen
training-derived marginal policy. Training thinning and frozen test thinning
both use seed 0, fixed across model seeds.

## Main result

Both thinned arms targeted **15.5983%** deletion of **originally observed H1
training measurement cells**, not patients, patient-hours or already-missing
values. Realized deletion was **15.5842%** for uniform and **15.5769%** for
marginal thinning; recorded training removed none.

Marginal thinning reduced the mean absolute per-variable gap to H2 training
observation rates from **4.886 to 1.692 percentage points**. The primary outcome
was mean pre-onset AUROC on recorded H2:

| Training condition | H2 pre-onset AUROC |
| --- | ---: |
| Recorded | **0.6984** |
| Uniform thinning | 0.6906 |
| Marginal thinning | 0.6939 |

**Marginal thinning did not demonstrate improved H2 predictive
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
