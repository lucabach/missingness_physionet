#!/usr/bin/env bash
# E13 (plan 2026-12-24/12-40-ArchitectureEvidenceAndRecalibration): sepsis forward-fill `all`
# runs, trained at hospital 1, evaluated with only m and delta thinned (channel pattern).
# Skips what exists, so it can be restarted after an interruption.
#   bash slurm/run_e13.sh ablation   # Transformer without hour encoding, GRU with the hour, seeds 0-7
#   bash slurm/run_e13.sh seeds      # five models, seeds 3-7 (seeds_reverse: a second worker)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${MISSINGNESS_OUTPUT_DIR:-outputs}"

one() {  # model seed [tag clock]
  local model="$1" seed="$2" tag="${3:-}" clock="${4:-}"
  local run="$OUT/physionet2019_${model}_all${tag:+_$tag}_seed${seed}" extra=()
  [[ -n "$tag" ]] && extra=(model.clock="$clock" run_name="$(basename "$run")")
  if [[ ! -f "$run/metrics.json" ]]; then
    python -m missingness.train "configs/experiment/sepsis_${model}.yaml" inputs=all \
      seed="$seed" "${extra[@]}"
  fi
  python -m missingness.evaluate "$run" --perturb thin --seed 0 1 2 --channel pattern
  if [[ -n "$tag" && "$seed" -le 2 ]]; then
    python -m missingness.evaluate "$run" --perturb thin --seed 0 1 2 --channel mask
    python -m missingness.evaluate "$run" --perturb thin --seed 0 1 2 --channel gaps
  fi
}

case "$1" in
  ablation)
    for seed in 0 1 2 3 4 5 6 7; do
      one transformer "$seed" noclock false
      one gru "$seed" clock true
    done ;;
  seeds)
    for seed in 3 4 5 6 7; do
      for model in transformer gru grud odernn tcn; do one "$model" "$seed"; done
    done ;;
  seeds_reverse)  # a second worker from the other end
    for seed in 7 6 5 4 3; do
      for model in tcn odernn grud gru transformer; do one "$model" "$seed"; done
    done ;;
  *) echo "phase: ablation | seeds | seeds_reverse"; exit 1 ;;
esac
