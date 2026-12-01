#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-docker compose run --rm poison python}"
read -r -a PYTHON_CMD <<< "${PYTHON_BIN}"

DATASETS_RAW="${DATASETS:-${DATASET:-CIFAR10 CIFAR100}}"
NETS_RAW="${NETS:-${NET:-ResNet18}}"
BUDGETS_RAW="${BUDGETS:-${BUDGET:-0.01}}"
EPS_LIST_RAW="${EPS_LIST:-${EPS:-16}}"
VRUNS="${VRUNS:-4}"
DRYRUN="${DRYRUN:-0}"
CLEAN_TRAIN_EPOCHS="${CLEAN_TRAIN_EPOCHS:-90}"
CLEAN_TRAIN_SCHEDULER="${CLEAN_TRAIN_SCHEDULER:-cosine}"
TARGET_CRITERION="${TARGET_CRITERION:-cross-entropy}"
POISONKEYS_RAW="${POISONKEYS:-0}"
SCHEDULERS_RAW="${SCHEDULERS:-cosine linear step cosine_warm reduce_on_plateau}"
ABLATION_PRIORITY_RAW="${ABLATION_PRIORITY:-poisonkey dataset budget eps net scheduler}"
RUN_WOLFE_STEP="${RUN_WOLFE_STEP:-0}"
WOLFE_C2="${WOLFE_C2:-0.9}"
WOLFE_C1="${WOLFE_C1:-1e-4}"
LINESEARCH_EPOCH="${LINESEARCH_EPOCH:-30}"

TABLE_PATH="${TABLE_PATH:-tables/cleanlabel_scheduler_alignment}"
STATS_PATH="${STATS_PATH:-reviewer_stats/cleanlabel_scheduler_alignment}"
LOG_DIR="${LOG_DIR:-experiments/logs/collect_scheduler_alignment_data}"
PRETRAIN_CACHE_DIR="${PRETRAIN_CACHE_DIR:-pretrain}"
POISON_CACHE_DIR="${POISON_CACHE_DIR:-poisons/cache}"

mkdir -p "${TABLE_PATH}" "${STATS_PATH}" "${LOG_DIR}" "${PRETRAIN_CACHE_DIR}" "${POISON_CACHE_DIR}"

read -r -a DATASETS <<< "${DATASETS_RAW//,/ }"
read -r -a NETS <<< "${NETS_RAW//,/ }"
read -r -a BUDGETS <<< "${BUDGETS_RAW//,/ }"
read -r -a EPS_LIST <<< "${EPS_LIST_RAW//,/ }"
read -r -a POISONKEYS <<< "${POISONKEYS_RAW//,/ }"
read -r -a SCHEDULERS <<< "${SCHEDULERS_RAW//,/ }"
read -r -a REQUESTED_PRIORITY <<< "${ABLATION_PRIORITY_RAW}"

if [[ "${RUN_WOLFE_STEP}" == "1" ]]; then
  has_wolfe=0
  for scheduler in "${SCHEDULERS[@]}"; do
    if [[ "${scheduler}" == "wolfe" ]]; then
      has_wolfe=1
      break
    fi
  done
  if [[ "${has_wolfe}" == "0" ]]; then
    SCHEDULERS+=("wolfe")
  fi
fi

ALL_AXES=(scheduler dataset budget eps net poisonkey)
PRIORITY=()
for axis in "${REQUESTED_PRIORITY[@]}"; do
  case "${axis}" in
    scheduler|dataset|budget|eps|net|poisonkey)
      ;;
    *)
      echo "Unknown ablation axis: ${axis}" >&2
      exit 1
      ;;
  esac
  already_seen=0
  for chosen in "${PRIORITY[@]}"; do
    if [[ "${chosen}" == "${axis}" ]]; then
      already_seen=1
      break
    fi
  done
  if [[ "${already_seen}" == "0" ]]; then
    PRIORITY+=("${axis}")
  fi
done

for axis in "${ALL_AXES[@]}"; do
  already_seen=0
  for chosen in "${PRIORITY[@]}"; do
    if [[ "${chosen}" == "${axis}" ]]; then
      already_seen=1
      break
    fi
  done
  if [[ "${already_seen}" == "0" ]]; then
    PRIORITY+=("${axis}")
  fi
done

sanitize() {
  local value="$1"
  value="${value//\//-}"
  value="${value// /_}"
  echo "${value}"
}

run_case() {
  local scheduler="$1"
  local dataset="$2"
  local budget="$3"
  local eps="$4"
  local net="$5"
  local poisonkey="$6"

  local scheduler_tag
  if [[ "${scheduler}" == "wolfe" ]]; then
    scheduler_tag="step_wolfe"
  else
    scheduler_tag="${scheduler}"
  fi

  local tag="sched_$(sanitize "${scheduler_tag}")__ds_$(sanitize "${dataset}")__budget_$(sanitize "${budget}")__eps_$(sanitize "${eps}")__net_$(sanitize "${net}")"
  local poison_tag="ds_$(sanitize "${dataset}")__budget_$(sanitize "${budget}")__eps_$(sanitize "${eps}")__net_$(sanitize "${net}")"
  local log_path="${LOG_DIR}/${tag}_poisonkey-$(sanitize "${poisonkey}").log"
  local pretrain_path="${PRETRAIN_CACHE_DIR}/$(sanitize "${net}")-$(sanitize "${dataset}")-$(sanitize "${CLEAN_TRAIN_SCHEDULER}")-${CLEAN_TRAIN_EPOCHS}epoch.pt"
  local poison_path="${POISON_CACHE_DIR}/${poison_tag}_poisonkey-$(sanitize "${poisonkey}").pt"

  local cmd=(
    "${PYTHON_CMD[@]}" brew_poison.py
    --net "${net}"
    --dataset "${dataset}"
    --recipe gradient-matching
    --budget "${budget}"
    --eps "${eps}"
    --target_criterion "${TARGET_CRITERION}"
    --vruns "${VRUNS}"
    --clean_train_epochs "${CLEAN_TRAIN_EPOCHS}"
    --clean_train_scheduler "${CLEAN_TRAIN_SCHEDULER}"
    --track_alignment
    --table_path "${TABLE_PATH}"
    --stats_path "${STATS_PATH}"
    --poisonkey "${poisonkey}"
    --name "${tag}"
    --pretrain_path "${pretrain_path}"
    --poison_path "${poison_path}"
  )

  if [[ "${DRYRUN}" == "1" ]]; then
    cmd+=(--dryrun)
  fi

  if [[ "${scheduler}" == "wolfe" ]]; then
    cmd+=(
      --scheduler step
      --wolfe "${WOLFE_C2}" "${WOLFE_C1}"
      --linesearch_epoch "${LINESEARCH_EPOCH}"
    )
  else
    cmd+=(--scheduler "${scheduler}")
  fi

  echo "[run] scheduler=${scheduler} dataset=${dataset} budget=${budget} eps=${eps} net=${net} poisonkey=${poisonkey}"
  "${cmd[@]}" >"${log_path}" 2>&1
}

current_scheduler=""
current_dataset=""
current_budget=""
current_eps=""
current_net=""
current_poisonkey=""

run_grid() {
  local depth="$1"
  if (( depth == ${#PRIORITY[@]} )); then
    run_case \
      "${current_scheduler}" \
      "${current_dataset}" \
      "${current_budget}" \
      "${current_eps}" \
      "${current_net}" \
      "${current_poisonkey}"
    return
  fi

  local axis="${PRIORITY[depth]}"
  case "${axis}" in
    scheduler)
      for value in "${SCHEDULERS[@]}"; do
        current_scheduler="${value}"
        run_grid $((depth + 1))
      done
      ;;
    dataset)
      for value in "${DATASETS[@]}"; do
        current_dataset="${value}"
        run_grid $((depth + 1))
      done
      ;;
    budget)
      for value in "${BUDGETS[@]}"; do
        current_budget="${value}"
        run_grid $((depth + 1))
      done
      ;;
    eps)
      for value in "${EPS_LIST[@]}"; do
        current_eps="${value}"
        run_grid $((depth + 1))
      done
      ;;
    net)
      for value in "${NETS[@]}"; do
        current_net="${value}"
        run_grid $((depth + 1))
      done
      ;;
    poisonkey)
      for value in "${POISONKEYS[@]}"; do
        current_poisonkey="${value}"
        run_grid $((depth + 1))
      done
      ;;
  esac
}

run_grid 0
