# Guide for Giulio: Transformer and TCN through the full protocol

Written 5 Dec 2026 by Luca. Why we do this, the predictions H1–H4 and the gate are in
[plan.md](plan.md); read it first (5 minutes). Tick progress in [status.md](status.md).
Delete this file when the work is done.

## What you start from

- Your branch `giulio/transformer-experiments` (PR #11) with the Transformer, TCN and LSTM
  models and the D30 pilot. This work sits on top of it on branch
  `claude/project-thread-as2so1`; merge that branch into yours (or continue on it).
- Nothing in the models changes. New: `slurm/run_extension.sh` (one command per phase), this
  plan, decision D31 (proposed).
- Only **Transformer** and **TCN** get the full protocol. The LSTM stays in the pilot table.
- Same data, splits, cut at hour 59, seeds, tuning grid and evaluation as the core models
  (`protocol-v1`). Do not change any of them for the new models.

## Steps

Everything runs from the repository root with the venv active. Each phase skips runs that
are already done, so you can stop and restart it. On the cluster put `CLUSTER=1` in front of
`tune` and `train` and wait for the jobs before the next phase; without it the runs go one
after another on your machine.

Do the steps for `transformer` first, then for `tcn` (or both in parallel on two machines).

### 1. Tuning (16 runs per model)

```bash
bash slurm/run_extension.sh transformer tune
bash slurm/run_extension.sh transformer pick
```

`pick` prints the 8 configurations per task, best first, and writes the `tuned:` block into
`configs/experiment/{mortality,sepsis,sepsis_comparable}_transformer.yaml`. Your pilot run at
h64 / lr 1e-3 / wd 0 counts as one of the 8 if it is still in `outputs/`.

**Gate.** Check the best validation AUROC that `pick` printed: at least **0.865** for
mortality and **0.726** for sepsis. If one is lower, stop and write in the group chat.
Otherwise commit the three configs:
`git commit -m "Tuned Transformer configs (D20)" configs/experiment/*_transformer.yaml`.

### 2. Training (48 runs per model)

```bash
bash slurm/run_extension.sh transformer train
```

This runs, with the tuned config:

| What | Runs |
| --- | --- |
| mortality, `values` / `pattern` / `all`, seeds 0–2 | 9 |
| sepsis (train hospital 1, test hospitals 1 and 2), same | 9 |
| sepsis on the 25 variables both hospitals measure alike, `values` / `all` | 6 |
| planted HR habit on mortality (D24): `all` / `values` × strength 1, 1.05, 1.1, 1.2 × seeds | 24 |

### 3. Evaluation

```bash
bash slurm/run_extension.sh transformer evaluate
```

Random and state-dependent removal at p 0.05, 0.10, 0.15 (D17), thinning hospital 1 to
hospital 2 rates with seeds 0–2 (D14), rule off for the planted runs (E5), and the
whole-busy-hour removal at 20–30% (D27). Same seeds as every other model, so the measures
compare models on identical test sets.

### 4. Tables

```bash
bash slurm/run_extension.sh transformer measures
```

Updates only the Transformer rows of `results/runs.csv` and `results/measures.csv`. Commit
both CSVs (they are aggregates, no patient data). Then repeat steps 1–4 with `tcn`.

### 5. Write-up

Add a short section per model to `docs/current/conclusions.md` that answers H1–H4 of the
plan with the numbers and intervals from `results/measures.csv`, including the null results.
Put the five models side by side in one table per measure (M1 Δmask, M2 at p = 0.10, M3 at
strength 1.2, M4 thinning and transfer, sepsis pre-onset as the headline). If PR #10 is
merged by then, `python scripts/model_contrasts.py` gives the paired model-vs-GRU contrasts;
otherwise compare the measures and their intervals.

## Checks before you push

- `ruff check . && ruff format --check . && pytest` pass.
- `git status` shows no `outputs/`, `data/` or `*.pt` files.
- One line per piece of work at the bottom of `docs/log/work_ledger.md`.
- `status.md` updated (done, next, blockers).

## Rules worth repeating

- Wording: "sensitivity to measurement changes", never "reliance"; hospital 1 / hospital 2,
  never A/B.
- Thinning removes values *and* changes the pattern: always compare the `all` loss with the
  `values` loss under the same thinning (that is what M4 does).
- Δmask is a lower bound, because forward-filled values leak the timing. This holds for both
  new models: they read the same forward-filled inputs as the GRU.
- The Transformer adds a sinusoidal encoding of the ICU hour in all three variants; the TCN
  sees position only through its left padding. Mention this in the write-up, since the
  recurrent models know the hour only by counting steps.
- Something looks off (a model far below the gate, a measure with the wrong sign everywhere,
  NaNs)? Stop and ask rather than change the protocol.

## Time

About 5–8 hours of laptop CPU per model for steps 1–3 (the 104 GRU runs took about 7 hours),
less on the cluster; `measures` takes about 20 minutes per model. Target: results in
`results/` by the end of week 5, write-up in week 6.
