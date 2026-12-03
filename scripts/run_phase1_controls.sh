#!/usr/bin/env bash
# Phase 1 control experiment (decided after seeing p1_multitask_tf results):
# in multitask training the Transformer stayed near 0 on sequence/arith, sequence/fib and
# induction/shift, although a single-task probe had learned them. Two explanations:
#   (a) budget: each of the 14 tasks receives only ~1/14 of the examples;
#   (b) interference between tasks.
# Control: each of these tasks trained alone, with
#   - matched examples: 8000 steps * 128 / 14 tasks ~= 73k examples = 571 steps of 128
#   - a larger budget: 2000 steps (256k examples)
# using the same model, optimizer, schedule and seeds as p1_multitask_tf.
# If single-task at 571 steps clearly beats multitask, budget alone does not explain (a).
set -euo pipefail
cd "$(dirname "$0")/.."
SYN=".venv/bin/synapse"
CFG="configs/exp/p1_multitask_tf.yaml"

declare -A TASKS=(
  [arith]="{family: sequence, rule: arith, holdout_theta: [3, 7]}"
  [fib]="{family: sequence, rule: fib}"
  [shift]="{family: induction, rule: shift, holdout_theta: [4, 9]}"
  [lookup]="{family: induction, rule: lookup}"
)
for budget in 571 2000; do
  for t in arith fib shift lookup; do
    $SYN run "$CFG" --set name="p1_single_${t}_s${budget}_tf" \
      --set "params.train_tasks=[${TASKS[$t]}]" --set "params.eval_tasks=[]" \
      --set params.steps="$budget" --set params.eval_every=100 \
      --set checkpoint.every_n_steps=null > /dev/null
    echo "[control] ${t} steps=${budget} done"
  done
done
mkdir -p reports/phase1
$SYN report runs/p1_single_*_tf --out reports/phase1/single_task_controls_tf.md
echo "[control] report written"
