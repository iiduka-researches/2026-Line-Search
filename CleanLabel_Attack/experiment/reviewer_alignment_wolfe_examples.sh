#!/usr/bin/env bash
set -euo pipefail

POISONKEY="${POISONKEY:-6}"
EPOCHS="${EPOCHS:-40}"
VRUNS="${VRUNS:-4}"
LINESEARCH_EPOCH="${LINESEARCH_EPOCH:-25}"
RUNNER="${RUNNER:-python}"
STATS_DIR="${STATS_DIR:-reviewer_stats/alignment_examples_wolfe}"
TABLE_DIR="${TABLE_DIR:-tables/alignment_examples_wolfe}"

mkdir -p "$STATS_DIR" "$TABLE_DIR"

read -r -a runner <<< "$RUNNER"

run_case() {
  local base_name="$1"
  local scheduler="$2"
  local budget="$3"
  local eps="$4"
  local budget_tag="${budget//./p}"
  local eps_tag="e${eps}"

  "${runner[@]}" brew_poison.py \
    --name "reviewer_lr_wolfe_${base_name}_b${budget_tag}_${eps_tag}" \
    --net ResNet18 \
    --dataset CIFAR10 \
    --recipe gradient-matching \
    --budget "$budget" \
    --eps "$eps" \
    --poisonkey "$POISONKEY" \
    --pmix \
    --epochs "$EPOCHS" \
    --vruns "$VRUNS" \
    --load_pretrained_model ResNet18_CIFAR10 \
    --table_path "$TABLE_DIR/" \
    --stats_path "$STATS_DIR/${base_name}_b${budget_tag}_${eps_tag}.jsonl" \
    --track_alignment \
    --scheduler "$scheduler" \
    --lr 0.1 \
    --wolfe 0.9 1e-4 \
    --linesearch_epoch "$LINESEARCH_EPOCH"
}

configs=(
  "0.01 16"
  "0.02 32"
  "0.02 16"
)

# Uncomment if you also want the lower-budget / larger-eps probes.
# configs+=(
#   "0.005 32"
#   "0.005 16"
#   "0.01 32"
# )

for config in "${configs[@]}"; do
  read -r budget eps <<< "$config"
  run_case linear linear "$budget" "$eps"
  run_case cosine cosine "$budget" "$eps"
done
