#!/usr/bin/env bash
# Runs all Phase 1 experiments and writes reports. Requires a clean, committed git tree.
#
#   1. EWC lambda selection on tuning seed 7 (validation data only), per model
#   2. sequential experiment: 5 methods x seeds 42/123/456, per model
#   3. multitask generalisation experiment, per model
#   4. reports in reports/phase1/ (written last: any new file in the repository would make the
#      tree dirty, and later runs would correctly refuse to start)
#
# Usage: scripts/run_phase1.sh [tf|mlp|all]   (default: all)
set -euo pipefail
cd "$(dirname "$0")/.."
SYN=".venv/bin/synapse"
MODELS=${1:-all}
[[ "$MODELS" == all ]] && MODELS="tf mlp"
LAMBDAS="10 100 1000 10000"
for m in $MODELS; do
  cfg="configs/exp/p1_sequential_${m}.yaml"
  tune="p1_ewc_tuning_${m}"
  if [[ ! -d "runs/${tune}" ]]; then
    for lam in $LAMBDAS; do
      $SYN run "$cfg" --set name="$tune" --set params.method=ewc \
        --set params.ewc_lambda="$lam" --set "reproducibility.seeds=[7]" > /dev/null
    done
  fi
  best=$(.venv/bin/python scripts/select_ewc_lambda.py "runs/${tune}" | tail -1)
  echo "[$m] selected ewc_lambda=${best}"
  echo "$best" > "runs/${tune}/selected_lambda.txt"

  for method in naive replay ewc joint independent; do
    $SYN run "$cfg" --set params.method="$method" --set params.ewc_lambda="$best" > /dev/null
    echo "[$m] sequential/${method} done"
  done
  $SYN run "configs/exp/p1_multitask_${m}.yaml" > /dev/null
  echo "[$m] multitask done"
done

mkdir -p reports/phase1
for m in $MODELS; do
  $SYN report "runs/p1_sequential_${m}" "runs/p1_multitask_${m}" --out "reports/phase1/${m}.md"
  cp "runs/p1_ewc_tuning_${m}/selected_lambda.txt" "reports/phase1/ewc_lambda_${m}.txt"
done
echo "[all] reports written"
