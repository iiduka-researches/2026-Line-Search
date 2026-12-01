#!/usr/bin/env bash
set -euo pipefail

POISONKEYS="${POISONKEYS:-6}"
EPOCHS="${EPOCHS:-40}"
VRUNS="${VRUNS:-4}"
RUNNER="${RUNNER:-python}"
STATS_DIR="${STATS_DIR:-reviewer_stats/alignment_examples_clean}"
TABLE_DIR="${TABLE_DIR:-tables/alignment_examples_clean}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

mkdir -p "$STATS_DIR" "$TABLE_DIR"
read -r -a runner <<< "$RUNNER"
extra_args=()
if [[ -n "$EXTRA_ARGS" ]]; then
  read -r -a extra_args <<< "$EXTRA_ARGS"
fi

run_case() {
  local scheduler="$1"
  local poisonkey="$2"
  "${runner[@]}" brew_poison.py \
    --name "reviewer_alignment_clean_${scheduler}_pk${poisonkey}" \
    --net ResNet18 \
    --dataset CIFAR10 \
    --recipe gradient-matching \
    --budget 0 \
    --eps 0 \
    --poisonkey "$poisonkey" \
    --epochs "$EPOCHS" \
    --vruns "$VRUNS" \
    --load_pretrained_model ResNet18_CIFAR10 \
    --table_path "$TABLE_DIR/" \
    --stats_path "$STATS_DIR/${scheduler}_pk${poisonkey}.jsonl" \
    --track_alignment \
    --scheduler "$scheduler" \
    --lr 0.1 \
    "${extra_args[@]}"
}

for poisonkey in $POISONKEYS; do
  run_case linear "$poisonkey"
  run_case cosine "$poisonkey"
done
