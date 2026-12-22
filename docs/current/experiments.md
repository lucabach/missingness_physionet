# Experiment matrix

*Kind: living (rewrite in place when a run type or timing changes). Map of all docs: [docs/README.md](../README.md).*

All runs: same preprocessing, splits (`splits/*_seed0.json`), tuning budget and evaluation.
Seeds 0, 1, 2. Run names: `<dataset>_<model>_<inputs>_seed<k>` (set by `train.py`; the
25-variable runs use the data `tag` instead of the dataset name). Sepsis records are cut at
ICU hour 59 (D15). The protocol every run follows is `docs/current/protocol.md`; the order of
the first runs is in the study plan (`docs/plans/2026-11-13/17-03-StudyPlanTwoTasks/plan.md`,
section 5): mortality first.
No run counts as a result before the tag `protocol-v1`. Collect results with
`python scripts/collect_results.py` → `results/runs.csv`.

## E1 Week-1 check (CPU)

| What | Output |
| --- | --- |
| per-variable measurement rate and inter-measurement time, hospital 1 vs 2 | `results/hospital_rates.csv` + figure (done 13 Nov) |
| LR and gradient boosting on pattern-only / values-only / time-only features, both tasks | `results/baselines.csv` (redone after the cut, 17 Nov; before the cut: `results/baselines_before_cut.csv`) |
| SOFA-variable check: drop pattern features of SOFA variables vs same number of others | `results/sofa_check.csv` (17 Nov, after the cut; before: `results/sofa_check_before_cut.csv`) |
| How much state-dependent removal can remove, per p; variable mix of each removal method | `results/removal_shares.csv` (17 Nov, `scripts/removal_shares.py`) |

## E2 Information ablation (RQ1)

| Task | Models | Inputs | Seeds | Hospitals trained | Runs |
| --- | --- | --- | --- | --- | --- |
| mortality (first) | gru, grud, odernn | values, pattern, all | 3 | – | 27 |
| sepsis | gru, grud, odernn | values, pattern, all | 3 | hospital 1 (D11) | 27 |

Plus tuning (D20): 3 models × 8 configs × 2 tasks = 48 runs, and 8 more per task for the GRU
`values` check. `slurm/submit_tuning.sh <task> <model>`, then `python scripts/pick_config.py
<task> <model> --write` freezes the choice in the experiment config. Then
`slurm/submit_ablations.sh <task>` (`MODELS=gru LOCAL=1` for one model on a laptop).
Report S and Δmask per model (M1, `scripts/measures.py`). GRU-D "values" = plain GRU.

## E3 Removal (RQ1 sensitivity, RQ2)

On every trained `all` model and the matching `values` model, for p in {0.05, 0.10, 0.15}
(D17; p = 0.10 is the primary level, measure M2), removal seed 0 for every model (D23):
`python scripts/evaluate_runs.py` runs these for every finished run.
Random removal takes the same number of values per variable as state-dependent removal (D16).
Sensitivity (M2) = (loss under state-dependent − loss under random) for `all`, minus the same
for `values`, with a paired bootstrap (`eval.bootstrap_contrast`, weights [1, −1, −1, 1]).

## E4 Thinning and transfer (sepsis, RQ2–RQ3)

Train on the hospital that measures more (`data.train_source`, decided in week 1). Evaluate on:
(a) same hospital as recorded, (b) same patients thinned to the other hospital's rates
(`--perturb thin`), (c) the other hospital (`test_hospital2` in `metrics.json`).
Relate (a)−(b) and (a)−(c) losses to sensitivity scores, as an exploratory association (M4).

Thinning seeds 0, 1, 2 for every sepsis `all` and `values` run (`scripts/evaluate_runs.py`).

Contrast on the 25 variables both hospitals measure at a comparable rate (D22): 3 models ×
`values`, `all` × 3 seeds = 18 runs, `INPUTS="values all" bash slurm/submit_ablations.sh
sepsis_comparable` (uses the sepsis tuned configuration).

## E5 Planted pattern (plan P4, D21, D24)

On real mortality records, keep the HR measurements with probability q1 = 0.8 for patients
who died and q0 = 0.8/strength for the others (`perturb/planted.py`), in train, validation
and test. Strength {1, 1.05, 1.1, 1.2}; `all` and `values` × 4 strengths × 3 seeds = 24 runs
per model (`slurm/submit_planted.sh`, `MODELS=gru LOCAL=1` for one model). Run names carry
the rule (`physionet2012_gru_all_plantedHR-q0.8-s1.1_seed0`). Rule off (`planted_off`) is
evaluated by `scripts/evaluate_runs.py`.

The first design (D21: q1 = 1.0, strength {1, 1.5, 2, 4}) saturates: the GRU finds the rule
perfectly at every strength (test AUROC 0.999), so it has no dose-response. Its 24 GRU runs
stay as the saturated end (`Q1=1.0 STRENGTHS="1 1.5 2 4"`); the other models skip it (D24).

## E6 Pattern-blind reference for RQ2 (D29, proposed)

Forward fill lets the `values` model rebuild the mask from value changes, so it is not a clean
reference for M2. Plan: `docs/plans/2026-11-28/15-50-RQ2PatternFreeReference/`.

```bash
python scripts/leak_audit.py --coverage       # bin coverage per width, fix the snapshot block first
python scripts/leak_audit.py                  # -> results/leak_audit/leak_audit.csv (no training)
python scripts/evaluate_runs.py --channel     # channel intervention on the forward-fill `all` runs
python scripts/leak_audit.py --print-commands # 18 decoded-pattern + 36 snapshot training runs
python scripts/evaluate_runs.py --runs '*_snapshot_*'
```

Run names carry the view: `physionet2012_gru_values_snapshot_seed0`,
`physionet2012_gru_pattern_decoded_seed0`. Measures: `M1_decoded_gap`, `M1_bound_snapshot`,
`M2_ref_snapshot`, `M4_thinning_ref_snapshot`, `M2_channel_pattern|values`,
`M4_thinning_channel_pattern|values`; the snapshot check is M1 with `view = snapshot`.

## E7 Calibration of the removal check (L3, proposed)

How large a busy-hour sensitivity M2 can detect. Plan:
`docs/plans/2026-11-28/17-16-RemovalCheckCalibration/`. Mortality only, on Modal CPU
containers (`scripts/modal_runs.py`, run folders in the volume `missingness-runs`).

- Planted rule `planted.rule=busy_draws`: in each busy hour (D5), everything not routine for the
  patient is kept together with probability q1 = 0.8 if the patient died and q0 = 0.8/strength
  otherwise. `busy_extras` and `busy_hours` leave a deletion trace (`scripts/planted_trace.py`)
  and are not used. Run names: `physionet2012_gru_all_plantedBusyDraws-q0.8-s1.5_seed0`.
- Test conditions: rule off (`planted_off`), timing off (`planted_timing_off`: the same
  per-variable counts deleted at random hours) and, with `evaluate_runs.py --calibration`, the
  removal check on the planted test sets (D5 at 5–15%, D27 at 20–30%).
- Measures: `M3_timing_off` and M2 per strength (setting `s=<s> p=<p>`), column `planted_rule`.

```bash
modal run scripts/modal_runs.py::smoke                 # one 1-epoch run, end to end
python scripts/planted_trace.py                        # trace check, no model
modal run --detach scripts/modal_runs.py::pilot        # 8 GRU runs, s 1.1-2, no M2
modal run --detach scripts/modal_runs.py::grid --strengths "1 1.25 1.5 2"
modal run --detach scripts/modal_runs.py::specificity  # removal on the 24 planted-HR GRU runs
modal run scripts/modal_runs.py::measures              # -> results/removal_calibration/
```

Since 7 Dec also on sepsis (part D of plan `2026-12-07/14-21-RiskReadoutPatternFree`: risk and
calibration under thinning), and on 16 Dec extended (plan `2026-12-15/16-47-ConsolidateRq2Architectures`):
the sepsis planted ruler (whole lab draws, `::ruler`), group thinning (`--perturb thin_ratediff|
thin_comparable|thin_vitals|thin_labs`, `::groups`), and the readouts on Transformer and TCN
(`::ext_readout`). Results: `results/removal_calibration/README.md`, `results/extension_models/README.md`.

## E8 Training with random removal (augmentation, plan 2026-12-15)

Can training make the risk shift go away? `train.augment.p_max: 0.3`: every epoch each training
patient loses a fresh random share p ~ U(0, 0.3) of its values (random removal, D16); validation
and test stay clean; run-name tag `_aug-r0.3`. 18 sepsis runs (3 models x `all`/`values` x seeds
0-2), rules E8.1-E8.3 fixed before the runs. Result: it does not remove the shift
(`results/removal_calibration/README.md`, "16 Dec: training with random removal").

```bash
modal run --detach scripts/modal_runs.py::aug          # 18 augmented sepsis runs
modal run scripts/modal_runs.py::aug_results           # -> results/removal_calibration/sepsis_augment*
```

## E9 Checks without training (plan 2026-12-17)

On part D's sepsis runs (five models): C_ff per seed (E9.1); the thinning's mask and gaps
channels apart, `--channel mask|gaps` (E9.2); hospital 2 with the variables hospital 1 never
measures removed, `--perturb drop_unseen` (EtCO2; E9.3); missed alarms at a fixed threshold
(E9.4). Rules in the plan.

```bash
MODAL_PROFILE=andreasback2390 modal run --detach scripts/modal_runs.py::e9 --models "gru grud odernn"
MODAL_PROFILE=blackdollar23 modal run --detach scripts/modal_runs.py::e9 --models "transformer tcn"
modal run scripts/modal_runs.py::e9_results --part core --models "gru grud odernn"   # per workspace
python scripts/risk_checks.py --merge results/risk_checks
```

## E10 Invariance training (plan 2026-12-17)

`train.consistency.weight: w`, `train.consistency.p_max: 0.3`: loss = BCE + w x mean squared
change of the logit when only m and δ come from a thinned copy (p ~ U(0, 0.3), fresh each
epoch); run-name tag `_cons-w<w>`. 45 sepsis runs (5 models x forward-fill `all` x w in
{1, 10, 100} x seeds 0-2); rules E10.1-E10.3 in the plan.

```bash
modal run scripts/modal_runs.py::e10_smoke
MODAL_PROFILE=andreasback2390 modal run --detach scripts/modal_runs.py::e10 --models "gru grud odernn"
MODAL_PROFILE=blackdollar23 modal run --detach scripts/modal_runs.py::e10 --models "transformer tcn"
```

## Standard evaluation and measures (D23)

```bash
python scripts/evaluate_runs.py      # removal, thinning, rule off for every finished run
python scripts/collect_results.py    # every score -> results/runs.csv
python scripts/measures.py           # M1-M4 -> results/measures.csv
```

Each measure is a mean over seeds with a paired patient bootstrap (definitions in the
docstring of `scripts/measures.py` and the study plan, section 4).

## Compute budget

Proposal: ~15 min per GRU-type run and ~25 min per ODE-RNN run on PhysioNet 2019, about a
third on 2012; core ≈ 35 GPU-hours. Measured 18 Nov on a laptop CPU (14 cores) after the cut:
sepsis GRU 11 s per epoch, mortality GRU about 4 s; loading the sepsis data 36 s; scoring one
sepsis test set 13 s. Every GRU run fits on a laptop: the 104 GRU runs of week 2 and their
standard evaluation take roughly 7 hours of one chain (two chains in parallel slow each
other down 2–3x); `scripts/measures.py` takes about 20 minutes per model.

## Predictive performance across seeds

After the Week 3 runs, `python scripts/select_predictor.py mortality` (or `sepsis`) compares
the six full-input checkpoints, the two within-model seed averages, and mixtures that give
GRU-D 25%, 50%, or 75% of the weight. Each member predicts a probability. Selection maximizes
validation AUROC over stays for mortality and over pre-onset hours at hospital 1 for sepsis.
The selected mixture is fixed for all test hospitals. Its report in
`results/predictor_<task>.json` includes a paired patient-bootstrap interval for the test AUROC
gain over the individual checkpoint selected on the same validation set.

To predict on additional records with the saved checkpoints, pass the report to
`missingness.models.predictor.load_predictor`. It returns a model and normalizer for the
usual `missingness.experiment.predict` interface. Move the model to the prediction device first.

The first mortality sweep configuration (hidden size 64, batch size 64) took about 2 seconds
per epoch for GRU-D and 2–3 seconds for ODE-RNN on the Week 3 laptop CPU, including validation.

## Transformer extension

The encoder uses one causal self-attention layer with four heads. At every hour it projects
the shared input variant and adds a fixed sinusoidal encoding of the recorded ICU hour. All
three variants can therefore use the ICU clock, including the hour of the first row. The
`pattern` variant also sees the measurement mask and time gaps. The hourly sepsis task reads
each logit and the mortality task reads the logit at the last real hour.

The first configuration in the D20 grid used all inputs, seed 0, hidden size 64, learning
rate 0.001 and zero weight decay. Each run selected its checkpoint on validation AUROC with
patience 5. Both runs used code at `17141c0`.

| Validation set | Best AUROC | Epochs trained |
| --- | ---: | ---: |
| Mortality, one prediction per stay | 0.8680 | 11 |
| Sepsis, all eligible hospital 1 hours | 0.7365 | 12 |

Reproduce these two runs from the repository root:

```bash
for task in mortality sepsis; do
  python -m missingness.train "configs/experiment/${task}_transformer.yaml" \
    eval.test=false "run_name=tune_${task}_transformer_all_h64_lr1.0e-3_wd0.0"
done
```

Seven configurations per task remain before selection. The standard sweep resumes with
`LOCAL=1 bash slurm/submit_tuning.sh <task> transformer`, skipping completed runs.
After selection with `python scripts/pick_config.py <task> transformer --write`, run the
three-seed comparison with `MODELS=transformer LOCAL=1 bash slurm/submit_ablations.sh <task>`.
Sensitivity and cross-hospital transfer require the held-out evaluations.

## Six-model validation comparison

The LSTM uses one unidirectional recurrent layer. The temporal convolutional network (TCN)
uses five residual convolutions of width three, with dilations 1, 2, 4, 8 and 16. Left
padding gives it a 63-hour receptive field covering both study windows. Both extensions
read the same forward-filled features as the GRU for each input variant.

The comparison uses one checkpoint per model and task, selected by early stopping at the
same grid point. Hidden width is fixed at 64 across architectures. Parameter counts differ.
The validation patients also determined early stopping, so this comparison is exploratory.
For sepsis, checkpoints are selected using all eligible hours at hospital 1 and also scored
on the pre-onset subset.

Run this from the repository root to reproduce the comparison. The explicit overrides apply
the common grid point even when an experiment config has a frozen tuning result.

```bash
for task in mortality sepsis; do
  for model in transformer gru grud odernn lstm tcn; do
    python -m missingness.train "configs/experiment/${task}_${model}.yaml" \
      inputs=all seed=0 model.hidden_size=64 train.lr=1.0e-3 train.weight_decay=0.0 \
      eval.test=false "run_name=tune_${task}_${model}_all_h64_lr1.0e-3_wd0.0" --skip-done
  done
done
python scripts/compare_validation_models.py
```

[Validation results](../../results/validation_models.csv) contains AUROC, AUPRC and the
paired AUROC difference from the Transformer. Intervals use 1,000 patient-bootstrap draws
with the checkpoints held fixed. Training-seed variation remains unmeasured.

| Model | Mortality AUROC | Mortality AUPRC | Sepsis pre-onset AUROC | Sepsis pre-onset AUPRC |
| --- | ---: | ---: | ---: | ---: |
| GRU | 0.8753 | 0.5846 | 0.7292 | 0.0259 |
| GRU-D | 0.8730 | 0.5898 | 0.7222 | 0.0250 |
| ODE-RNN | 0.8627 | 0.5542 | 0.7107 | 0.0239 |
| Transformer | 0.8680 | 0.5698 | 0.7321 | 0.0287 |
| LSTM | 0.8748 | 0.6031 | 0.7217 | 0.0246 |
| TCN | 0.8635 | 0.5705 | 0.7179 | 0.0245 |

The LSTM had the highest mortality AUPRC of the six. The Transformer had the highest
pre-onset sepsis AUROC and AUPRC. For both new models the paired 95% interval for the
AUROC difference from the Transformer included zero on each task.

## Transformer and TCN, full protocol (D31, proposed)

The GRU's matrix for each of the two models: 16 tuning, 18 ablation, 24 planted-pattern and
6 25-variable runs, 64 per model and 128 in total, plus the standard evaluation and D27.
One command per phase: `bash slurm/run_extension.sh <transformer|tcn> <tune|pick|train|evaluate|measures>`.
Plan, predictions and the gate after tuning: `docs/plans/2026-12-05/14-30-ExtensionModels/`.
