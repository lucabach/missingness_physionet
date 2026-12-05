#!/usr/bin/env bash
# Full protocol for one extension model (D31, proposed): the same runs and evaluation as the
# GRU, in phases, so that each phase can be checked before the next one starts.
#   bash slurm/run_extension.sh <transformer|tcn> tune      # 16 tuning runs (8 per task)
#   bash slurm/run_extension.sh <transformer|tcn> pick      # freeze the tuned block, both tasks
#   bash slurm/run_extension.sh <transformer|tcn> train     # 18 + 24 planted + 6 (25 vars) = 48
#   bash slurm/run_extension.sh <transformer|tcn> evaluate  # removal, thinning, rule off, D27
#   bash slurm/run_extension.sh <transformer|tcn> measures  # results/runs.csv, measures.csv
# Default: one run after another on this machine. CLUSTER=1 submits with sbatch instead
# (tune and train only; wait for the jobs before the next phase). Every phase skips what is
# already done, so rerun a phase after an interruption. Guide:
# docs/plans/2026-12-05/14-30-ExtensionModels/handoff.md
set -euo pipefail
model="${1:?usage: run_extension.sh transformer|tcn tune|pick|train|evaluate|measures}"
phase="${2:?usage: run_extension.sh transformer|tcn tune|pick|train|evaluate|measures}"
case "$model" in transformer | tcn) ;; *) echo "model must be transformer or tcn" >&2; exit 1 ;; esac
local_flag=1
[[ -n "${CLUSTER:-}" ]] && local_flag=""

case "$phase" in
  tune)
    for task in mortality sepsis; do
      LOCAL="$local_flag" bash slurm/submit_tuning.sh "$task" "$model"
    done
    ;;
  pick)
    for task in mortality sepsis; do
      python scripts/pick_config.py "$task" "$model" --write
    done
    echo "Now commit configs/experiment/*_${model}.yaml (tuned blocks)."
    ;;
  train)
    MODELS="$model" LOCAL="$local_flag" bash slurm/submit_ablations.sh mortality
    MODELS="$model" LOCAL="$local_flag" bash slurm/submit_ablations.sh sepsis
    MODELS="$model" INPUTS="values all" LOCAL="$local_flag" \
      bash slurm/submit_ablations.sh sepsis_comparable
    MODELS="$model" LOCAL="$local_flag" bash slurm/submit_planted.sh
    ;;
  evaluate)
    python scripts/evaluate_runs.py --runs "*_${model}_*"
    python scripts/evaluate_runs.py --runs "*_${model}_*" --hours
    ;;
  measures)
    python scripts/collect_results.py --models "$model"
    python scripts/measures.py --models "$model"
    ;;
  *)
    echo "phase must be tune, pick, train, evaluate or measures" >&2
    exit 1
    ;;
esac
