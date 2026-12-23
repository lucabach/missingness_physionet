#!/usr/bin/env bash
# E12 (plan 2026-12-23/21-30-MetricsBeyondAuroc): train, evaluate and predict validation for
# the forward-fill runs, skipping what exists, so it can be restarted after an interruption.
#   bash slurm/run_e12.sh sepsis all      # 5 models x seeds 0-2
#   bash slurm/run_e12.sh mortality all
set -euo pipefail
cd "$(dirname "$0")/.."
task="$1"; inputs="${2:-all}"
OUT="${MISSINGNESS_OUTPUT_DIR:-outputs}"
case "$task" in
  sepsis) data=physionet2019 ;;
  mortality) data=physionet2012 ;;
  *) echo "task: sepsis | mortality"; exit 1 ;;
esac
for model in gru grud odernn transformer tcn; do
  for seed in 0 1 2; do
    run="$OUT/${data}_${model}_${inputs}_seed${seed}"
    if [[ ! -f "$run/metrics.json" ]]; then
      python -m missingness.train "configs/experiment/${task}_${model}.yaml" inputs="$inputs" seed="$seed"
    fi
    if [[ "$task" == sepsis ]]; then
      python -m missingness.evaluate "$run" --perturb thin --seed 0 1 2
      [[ "$inputs" == all ]] && python -m missingness.evaluate "$run" --perturb thin --seed 0 1 2 --channel pattern
    else
      python -m missingness.evaluate "$run" --perturb random --p 0.10 --seed 0 1 2
      [[ "$inputs" == all ]] && python -m missingness.evaluate "$run" --perturb random --p 0.10 --seed 0 1 2 --channel pattern
    fi
    python scripts/e12_val_predictions.py "$run"
  done
done
