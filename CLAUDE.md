# CLAUDE.md

Instructions for AI coding agents (Claude Code, Codex, Cursor, ...) and a compact reference
for humans. Read this fully before changing anything. `AGENTS.md` points here.

## The project in five lines

ETH Deep Learning HS26 group project "Values or Habits?". In ICU data, *whether and when* a
variable is measured carries information (sicker patients are tested more). We measure
(1) how much predictive information the measurement pattern carries, (2) how sensitive
trained GRU, GRU-D and ODE-RNN models are to changes in it, and (3) whether that sensitivity
goes with larger losses at another hospital. Full proposal summary: `docs/reference/project_overview.md`.
The research questions in force, and the proposed rewording (D32): `docs/current/research_questions.md`.
Why two tasks and how to read the results: `docs/reference/study_design.md`.

- **Tasks:** causal hourly sepsis prediction (PhysioNet 2019, two hospital systems) and
  in-hospital mortality from the first 48 h (PhysioNet 2012).
- **Core models:** GRU (forward-filled inputs), GRU-D, ODE-RNN. **Extensions:** Transformer,
  TCN and LSTM are implemented and piloted (D30, PR #11); Transformer and TCN through the full
  protocol is proposed (D31, PR #12). Neural CDE: extension, not started (D1). eICU and MIMIC
  need credentialed access, so they fail Sarah's rule that the data be public (26 Nov). Do not
  grow the core scope without a decision in `docs/log/decisions.md`.
- **Experiments:** information ablation (values / pattern / all inputs), test-time removal
  (random vs state-dependent), rate-matched thinning of the same patients, cross-hospital
  transfer, a planted measurement habit (E5), and pattern-free views with the channel arm
  (D29). **How every run is done: `docs/current/protocol.md`.** Run counts and commands:
  `docs/current/experiments.md`.

## The documents (read at the start of every session)

All documents are in `docs/`, in three folders with one rule each (full map, file by file:
`docs/README.md`):

| Folder | Kind | Rule |
| --- | --- | --- |
| `docs/reference/` | static | proposal, study design, handoff template, bibliography. Do not rewrite; add a dated note if something is wrong |
| `docs/current/` | living | `protocol.md`, `research_questions.md`, `labels.md`, `conclusions.md`, `work_plan.md`, `experiments.md`, `cluster.md`, `pages.md`: always the current state; rewrite in place |
| `docs/log/` | log | `decisions.md`, `work_ledger.md`, `ta_feedback.md`, `handoff_week_NN.md`: append only, never edit an old entry |
| `docs/plans/` | plans | one folder per plan, layout below |

| You want to know | Read |
| --- | --- |
| **How every run is done** (data, models, tuning, the 64 runs per model, evaluation, measures) | `docs/current/protocol.md` |
| The research questions, and the proposed rewording | `docs/current/research_questions.md` |
| **Everything the group ran and found**, per research question, with status (report, support, dropped, open) and where each result is | `docs/current/conclusions.md` (the findings overview; the report is written from it) |
| What the next person does | the newest `docs/log/handoff_week_NN.md` (the weekly relay stopped after week 3); then the active plans |
| What to do next, in which order | the active plans: `docs/plans/ledger.md` → their `plan.md` and `status.md` |
| Why we run sepsis **and** mortality, what each result may be taken to mean | `docs/reference/study_design.md` |
| Which runs exist, run counts, commands | `docs/current/experiments.md` |
| Choices that change results (D1, D2, ...; newest at the bottom of the table) | `docs/log/decisions.md` |
| Who did what, on which branch | `docs/log/work_ledger.md` (all branches: `bash scripts/ledger.sh`) |
| Who does what in which week | `docs/current/work_plan.md` |

Start of a session, in this order: `bash scripts/ledger.sh`; `docs/plans/ledger.md` and the
`status.md` (and `handoff.md`) of each active plan; the newest `docs/log/handoff_week_NN.md`;
`docs/current/conclusions.md`; before any run, `docs/current/protocol.md`.

Do not confuse `docs/plans/ledger.md` (the **index of plans**: what we intend to do) with
`docs/log/work_ledger.md` (the **work ledger**: what was done, by whom, one line per piece of
work).

**How a plan is stored.**

```text
docs/plans/
  ledger.md                          index of plans: Active, Noteworthy finished
  YYYY-MM-DD/HH-MM-ShortName/        day and time the plan was created
    plan.md                          goal, approach, steps; update it when the plan changes
    status.md                        first line "Status: active | done | dropped"; done, next, blockers
    handoff.md                       only while work is handed to another session; delete when done
```

Keep `status.md` current as the work moves. A new plan gets a line under Active in
`docs/plans/ledger.md`; a finished one leaves Active.

**The protocol for all runs** is `docs/current/protocol.md`: data, models and input variants,
tuning, the run matrix per model, the standard evaluation, the measures M1–M4, the additions
since `protocol-v1` and the rules for runs. It collects sections 4–7 of the study plan
(`docs/plans/2026-11-13/17-03-StudyPlanTwoTasks/plan.md`, frozen as `protocol-v1`) and every
later decision. A change to it needs a D-number and is made in the same commit. Items marked
"proposed" are not decisions until the group confirms them, so ask a human before acting on them.

## Commands

```bash
source .venv/bin/activate                     # setup: see README "Quick start"
pytest                                        # all tests, synthetic data, ~10 s
ruff check . --fix && ruff format .           # lint + format (CI enforces both)
python -m missingness.train configs/experiment/smoke.yaml        # end-to-end smoke run
LOCAL=1 bash slurm/submit_tuning.sh <task> <model>               # tuning sweep (D20)
python scripts/pick_config.py <task> <model> --write             # freeze the tuned block
python -m missingness.train configs/experiment/<task>_<model>.yaml inputs=<values|pattern|all> seed=<0|1|2>
python -m missingness.evaluate outputs/<run> --perturb <random|state|thin|planted_off> [--p 0.10]
python scripts/evaluate_runs.py                                   # standard evaluation of every run (D23)
python scripts/collect_results.py                                 # all runs -> results/runs.csv
python scripts/measures.py                                        # M1-M4 -> results/measures.csv
python scripts/prepare_data.py physionet2019 physionet2012       # raw -> processed
```

Before you say a change is done: `ruff check . && ruff format --check . && pytest` must pass.

## Code map

```
src/missingness/
  paths.py            all paths; override with MISSINGNESS_DATA_DIR / MISSINGNESS_OUTPUT_DIR
  config.py           YAML loading: data cfg + model cfg + experiment cfg + CLI overrides
  data/records.py     PatientRecord (the one data format) + processed parquet I/O
  data/physionet2019.py, physionet2012.py   raw-file parsers
  data/preprocessing.py   x (forward fill), m (mask), delta (time gap), Normalizer
  data/views.py       which view a run sees (D29): forward fill, snapshot, add-back, decoded
  data/splits.py      patient-level stratified splits (committed in splits/)
  data/dataset.py     TimeSeriesDataset + collate -> padded batch dict
  data/synthetic.py   fake data for tests only
  perturb/            paired_removal (state-dependent vs matched random, D16), thin_to_rates,
                      planted_removal / planted_off (E5), check_only_removed
  models/             build_model registry; inputs.py defines the input variants
  baselines/          causal hand-made features for the classical baselines
  eval/               metrics (AUROC, AUPRC, patient bootstrap, paired bootstrap_diff /
                      bootstrap_contrast, pre_onset_mask), scores (S, Δmask), leak (leak audit, D29)
  experiment.py       load_data / predict / score_predictions shared by train and evaluate
  train.py, evaluate.py   CLI entry points
  results.py          writes results/*.csv; --models updates one model's rows only
configs/{data,model,experiment}/   all hyperparameters live here
```

## Core invariants (do not break these)

1. **One data format.** Everything goes through `PatientRecord`: `values` (T, D) with NaN for
   "not measured". Mask and time gaps are always *derived* from the NaNs by
   `preprocessing.featurize`, never stored or edited by hand. A perturbation only sets
   values to NaN, then the inputs are recomputed.
2. **Removal only.** Perturbations may remove existing observations, never add, move or
   change one. Every perturbed test set must pass `perturb.check_only_removed(original,
   perturbed)`: same patients in the same order, same hours, same labels.
3. **Same patients.** Recorded and thinned test sets contain exactly the same patients
   (Sarah's rule). Splits are patient-level, fixed in `splits/`, never regenerated silently.
4. **Causal predictions.** The prediction at hour t may only use data up to t. Models output
   one logit per step `(B, T)`; mortality reads the last observed step via `label_mask`.
5. **Model interface.** A model is `__init__(n_vars, n_static, inputs, **cfg)` +
   `forward(batch) -> logits (B, T)`, registered in `models/__init__.py::MODELS`, with a
   `configs/model/<name>.yaml`. It must support the three input variants of `models/inputs.py`
   and pass `tests/test_models.py` (shape, causality, what each variant may see).
6. **Same evaluation for everyone.** Use `eval.bootstrap_ci` (resamples patients, not
   hours) and `experiment.score_predictions`; for sepsis always report pre-onset hours too.
7. **Config, not code.** Hyperparameters and paths go in `configs/` or env vars. A run must
   be reproducible from its saved `outputs/<run>/config.yaml`.

## Terminology and labels (from TA feedback, binding for code, docs, plots and the report)

- Say **"sensitivity to measurement changes"**. Do **not** say "reliance" (too strong).
- The PhysioNet 2019 hospital systems are **hospital 1** (challenge set A) and **hospital 2**
  (set B); in code `hospital1` / `hospital2`. Never call them A/B.
- Never reuse a letter or label for two different things (the draft proposal used "B" twice).
  Keep names unique: RQ1–RQ3, D1… for decisions, hospital 1/2, input variants
  `values` / `pattern` / `all`. **Every label in use (D, E, M, H, P, L, T, Q, the readouts, rules,
  plan parts) and the next free number: `docs/current/labels.md`.** Look there before you name
  anything, and add the new label in the same commit.
- Removal methods are **random** and **state-dependent**; the rate-matched one is **thinning**.
- Information scores: **S** (pattern share) and **Δmask** (gain from adding mask and gaps).

## Claims and wording (scientific rules from the TA)

- Thinning removes physiological information *and* changes the measurement pattern. Never
  attribute a thinning loss to the pattern alone; compare with the values-only model under
  the same thinning, and state the limitation.
- Δmask is a lower bound (forward-filled values leak timing). For GRU-D, the values-only
  variant is a plain GRU: say so wherever it is reported.
- The sepsis label is computed from lab values (SOFA), so measurement and label are partly
  linked by construction; mortality is the cleaner contrast.
- The transfer analysis (RQ3) is an exploratory association, not a predictive claim.
- Always cite the paper when mentioning SHAP, PhysioNet or MIMIC (and the datasets:
  Reyna et al. 2020 for 2019, Silva et al. 2012 for 2012, Goldberger et al. 2000 for PhysioNet).
  BibTeX keys are in the proposal's `references.bib`.
- Full TA feedback with context: `docs/log/ta_feedback.md`.

## Data rules

- Never commit data, processed tables, checkpoints, predictions or anything patient-level.
  `data/`, `outputs/` and `*.pt` are git-ignored; do not force-add them.
- Committed exceptions: `splits/*.json` (public record IDs only) and small aggregate
  tables/figures in `results/`.
- Raw data lives in `data/raw/`, processed in `data/processed/<dataset>/timeseries.parquet`
  (format documented in `data/records.py` and `data/README.md`).

## Working conventions

- **Branches and PRs.** Never push to `main` directly; branch as `<name>/<short-topic>`
  (e.g. `matteo/grud`), open a PR, get one review from a teammate. CI must be green.
- **Small PRs** with a run command in the description. Code without a run command is not done.
- **Tests.** New logic gets a test in `tests/` on synthetic data (`data/synthetic.py`); tests
  must not need the real datasets or a GPU.
- **Commits** are made under the human teammate's own name. Do not add AI co-author
  trailers or "Generated with ..." lines to commits or PR descriptions.
- **Decisions.** Any choice that changes results (preprocessing, label, split, metric,
  removal definition, model scope) gets an entry in `docs/log/decisions.md`.
- **Experiments and results.** Every experiment has a name from `docs/current/labels.md` (an
  E-number, or a D-number for a decision) **before** it runs, and a row in
  `docs/current/conclusions.md` (status report, support, dropped or open). Results go in one
  folder under `results/` with a `README.md` that starts with the experiment's name, its research
  question, its status and the headline number; the folder is listed in `results/README.md`. The
  row in `conclusions.md` and the folder's README are updated in the same commit as the results.
  A result that is not in `conclusions.md` does not exist for the report.
- **Work ledger.** Before starting, run `bash scripts/ledger.sh` to see what the others
  are working on, on every branch. Before pushing, add your line at the bottom of
  `docs/log/work_ledger.md` (one line per piece of work, append only; rules at the top of the file).
- **Weekly relay.** One owner per week; on Sunday the owner writes
  `docs/log/handoff_week_NN.md` from `docs/reference/handoff_template.md`. Read the latest
  handoff before starting work.
- **Published pages (claude.ai artifacts) always have a local, up-to-date copy.** A page is only
  a copy of a file in this repo (e.g. `results/<topic>/report.html`), never the only place a
  result lives. Write or change the file first, publish from it, and commit the file in the same
  commit as its row in `docs/current/pages.md` (link, what it shows, source file, who, when).
  When a page is republished, the file in the repo is updated to the same content; a page
  changed only online is a bug. The findings a page shows also go in the topic's `README.md`
  in plain text, so they can be read without the page.
- **Notebooks** are for exploration; move reusable code into `src/missingness/`. Outputs are
  stripped by the pre-commit hook. Name them `NN_initials_topic.ipynb`.
- Style: ruff (line length 100), type hints on public functions, short docstrings that say
  *what* and *why*. Keep code comments simple.

## Open items an agent should not decide alone

See `docs/log/decisions.md` → "Open questions" (e.g. final label choice, which hospital trains,
state-dependent removal definition). Ask the human instead of picking silently.
