#!/usr/bin/env bash
# Scheduler / Scheduler+Wolfe comparison on CIFAR10, ResNet18.
#   - Baselines: step, cosine, reduce_on_plateau, linear.
#   - Wolfe: each base scheduler -> Wolfe line search with the same scheduler cap.
#   - Poison cache path intentionally excludes scheduler/Wolfe settings so all
#     scheduler variants reuse the same poison for each budget/eps/poisonkey.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

RUNNER="${RUNNER:-uv run python}"
read -r -a runner <<< "${RUNNER}"

DATASET="${DATASET:-CIFAR10}"
NET="${NET:-ResNet18}"
THREATMODEL="${THREATMODEL:-single-class}"
SCENARIO="${SCENARIO:-from-scratch}"
BUDGETS_RAW="${BUDGETS:-0.01}"
EPS="${EPS:-16}"
POISONKEYS_RAW="${POISONKEYS:-0, 1, 2, 3, 4, 5, 6, 7}"
VRUNS="${VRUNS:-8}"
EPOCHS="${EPOCHS:-40}"
BATCH_SIZE="${BATCH_SIZE:-128}"
SCHEDULERS_RAW="${SCHEDULERS:-step}"  # IGNORE: reduce_on_plateu is a common typo of reduce_on_plateau, so accept it for user convenience but normalize later
LINESEARCH_EPOCH="${LINESEARCH_EPOCH:-25}"
CLEAN_TRAIN_EPOCHS="${CLEAN_TRAIN_EPOCHS:-90}"
CLEAN_TRAIN_SCHEDULER="${CLEAN_TRAIN_SCHEDULER:-cosine}"
TARGET_CRITERION="${TARGET_CRITERION:-cross-entropy}"
SHARPSIGMA="${SHARPSIGMA:-0.05}"
WOLFE_C2="${WOLFE_C2:-none}"
WOLFE_C1="${WOLFE_C1:-none}"
DRY_RUN="${DRY_RUN:-${DRYRUN:-0}}"
EXTRA_ARGS_RAW="${EXTRA_ARGS:-}"

PRETRAIN_DIR="${PRETRAIN_DIR:-pretrain}"
TABLE_DIR_WAS_SET="${TABLE_DIR+x}"
STATS_DIR_WAS_SET="${STATS_DIR+x}"
LOG_DIR_WAS_SET="${LOG_DIR+x}"
POISON_CACHE_DIR_WAS_SET="${POISON_CACHE_DIR+x}"
TABLE_DIR="${TABLE_DIR:-tables/wolfe_scheduler_${DATASET}}"
STATS_DIR="${STATS_DIR:-reviewer_stats/wolfe_scheduler_${DATASET}}"
LOG_DIR="${LOG_DIR:-experiment/logs/wolfe_scheduler_${DATASET}}"
POISON_CACHE_DIR="${POISON_CACHE_DIR:-poisons/cache/wolfe_scheduler_${DATASET}}"

first_existing_parent() {
  local path="$1"
  local parent="${path}"
  while [[ ! -e "${parent}" && "${parent}" != "." && "${parent}" != "/" ]]; do
    parent="$(dirname "${parent}")"
  done
  echo "${parent}"
}

path_is_available() {
  local path="$1"
  if [[ -e "${path}" ]]; then
    [[ -w "${path}" ]]
  else
    [[ -w "$(first_existing_parent "${path}")" ]]
  fi
}

if [[ -z "${TABLE_DIR_WAS_SET}" ]] && ! path_is_available "${TABLE_DIR}"; then
  echo "[path] Default TABLE_DIR is not writable; using tables/wolfe_scheduler_${DATASET}_local" >&2
  TABLE_DIR="tables/wolfe_scheduler_${DATASET}_local"
fi
if [[ -z "${STATS_DIR_WAS_SET}" ]] && ! path_is_available "${STATS_DIR}"; then
  echo "[path] Default STATS_DIR is not writable; using reviewer_stats/wolfe_scheduler_${DATASET}_local" >&2
  STATS_DIR="reviewer_stats/wolfe_scheduler_${DATASET}_local"
fi
if [[ -z "${LOG_DIR_WAS_SET}" ]] && ! path_is_available "${LOG_DIR}"; then
  echo "[path] Default LOG_DIR is not writable; using experiment/wolfe_scheduler_${DATASET}_logs" >&2
  LOG_DIR="experiment/wolfe_scheduler_${DATASET}_logs"
fi
if [[ -z "${POISON_CACHE_DIR_WAS_SET}" ]] && ! path_is_available "${POISON_CACHE_DIR}"; then
  echo "[path] Default POISON_CACHE_DIR is not writable; using poisons/wolfe_scheduler_${DATASET}_cache" >&2
  POISON_CACHE_DIR="poisons/wolfe_scheduler_${DATASET}_cache"
fi
mkdir -p "${TABLE_DIR}" "${STATS_DIR}" "${LOG_DIR}" "${POISON_CACHE_DIR}"

read -r -a BUDGETS <<< "${BUDGETS_RAW//,/ }"
read -r -a POISONKEYS <<< "${POISONKEYS_RAW//,/ }"
read -r -a SCHEDULERS_IN <<< "${SCHEDULERS_RAW//,/ }"
EXTRA_ARGS=()
if [[ -n "${EXTRA_ARGS_RAW}" ]]; then
  read -r -a EXTRA_ARGS <<< "${EXTRA_ARGS_RAW}"
fi

sanitize() {
  local value="$1"
  value="${value//\//-}"
  value="${value// /_}"
  echo "${value}"
}

is_true() {
  case "${1,,}" in
    1|true|yes|on) return 0 ;;
    *) return 1 ;;
  esac
}

wolfe_enabled() {
  [[ "${WOLFE_C2,,}" != "none" && "${WOLFE_C1,,}" != "none" ]]
}

normalize_scheduler() {
  case "$1" in
    reduce_on_plateu) echo "reduce_on_plateau" ;;
    *) echo "$1" ;;
  esac
}

validate_scheduler() {
  case "$1" in
    step|cosine|reduce_on_plateau|linear) ;;
    *)
      echo "Unknown scheduler: $1" >&2
      echo "Use one of: step cosine reduce_on_plateau linear" >&2
      exit 1
      ;;
  esac
}

run_case() {
  local scheduler="$1" wolfe_mode="$2" budget="$3" poisonkey="$4"
  local scheduler_tag
  scheduler_tag="$(sanitize "${scheduler}")"

  local wolfe_suffix=""
  local wolfe_args=()
  local effective_wolfe_mode="${wolfe_mode}"
  case "${wolfe_mode}" in
    base)
      ;;
    wolfe)
      if wolfe_enabled; then
        wolfe_suffix="_wolfe"
        wolfe_args=(
          --wolfe "${WOLFE_C2}" "${WOLFE_C1}"
          --linesearch_epoch "${LINESEARCH_EPOCH}"
          --no-wolfe_stabilize
          --wolfe_scheduler_cap
        )
      else
        effective_wolfe_mode="base"
      fi
      ;;
    *)
      echo "Unknown wolfe mode: ${wolfe_mode}" >&2
      exit 1
      ;;
  esac

  local table_tag="sched_${scheduler_tag}${wolfe_suffix}__ds_$(sanitize "${DATASET}")__net_$(sanitize "${NET}")__budget_$(sanitize "${budget}")__eps_$(sanitize "${EPS}")"
  local run_tag="${table_tag}__key_$(sanitize "${poisonkey}")"
  local poison_tag="gm__$(sanitize "${THREATMODEL}")__$(sanitize "${SCENARIO}")__target_$(sanitize "${TARGET_CRITERION}")__ds_$(sanitize "${DATASET}")__net_$(sanitize "${NET}")__budget_$(sanitize "${budget}")__eps_$(sanitize "${EPS}")__key_$(sanitize "${poisonkey}")"
  local pretrain_path="${PRETRAIN_DIR}/${NET}-${DATASET}-${CLEAN_TRAIN_SCHEDULER}-${CLEAN_TRAIN_EPOCHS}epoch.pt"
  local poison_path="${POISON_CACHE_DIR}/${poison_tag}.pt"
  local log_path="${LOG_DIR}/${run_tag}.log"
  local stats_path="${STATS_DIR}/${table_tag}.jsonl"

  local cmd=(
    "${runner[@]}" brew_poison.py
    --net "${NET}"
    --dataset "${DATASET}"
    --threatmodel "${THREATMODEL}"
    --scenario "${SCENARIO}"
    --recipe gradient-matching
    --target_criterion "${TARGET_CRITERION}"
    --sharpsigma "${SHARPSIGMA}"
    --budget "${budget}"
    --eps "${EPS}"
    --poisonkey "${poisonkey}"
    --vruns "${VRUNS}"
    --epochs "${EPOCHS}"
    --batch_size "${BATCH_SIZE}"
    --scheduler "${scheduler}"
    --clean_train_epochs "${CLEAN_TRAIN_EPOCHS}"
    --clean_train_scheduler "${CLEAN_TRAIN_SCHEDULER}"
    --pretrain_path "${pretrain_path}"
    --poison_path "${poison_path}"
    --table_path "${TABLE_DIR}/"
    --stats_path "${stats_path}"
    --name "${table_tag}"
    "${wolfe_args[@]}"
    "${EXTRA_ARGS[@]}"
  )

  echo "[run] scheduler=${scheduler} mode=${effective_wolfe_mode} budget=${budget} poisonkey=${poisonkey} poison=$(basename "${poison_path}")"
  if is_true "${DRY_RUN}"; then
    printf '[dry-run]'
    printf ' %q' "${cmd[@]}"
    printf '\n'
    return
  fi

  {
    printf '[cmd]'
    printf ' %q' "${cmd[@]}"
    printf '\n'
    "${cmd[@]}"
  } > "${log_path}" 2>&1
}

SCHEDULERS=()
for scheduler in "${SCHEDULERS_IN[@]}"; do
  scheduler="$(normalize_scheduler "${scheduler}")"
  validate_scheduler "${scheduler}"
  SCHEDULERS+=("${scheduler}")
done

for budget in "${BUDGETS[@]}"; do
  for poisonkey in "${POISONKEYS[@]}"; do
    for scheduler in "${SCHEDULERS[@]}"; do
      run_case "${scheduler}" base "${budget}" "${poisonkey}"
      if wolfe_enabled; then
        run_case "${scheduler}" wolfe "${budget}" "${poisonkey}"
      fi
    done
  done
done

echo "[done] logs: ${LOG_DIR}"
echo "[done] stats: ${STATS_DIR}"
echo "[done] tables: ${TABLE_DIR}"
echo "[done] poison cache: ${POISON_CACHE_DIR}"
