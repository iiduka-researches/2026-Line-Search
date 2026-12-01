#!/usr/bin/env bash
# GM / GM+Wolfe / GM+SAPA / GM+SAPA+Wolfe on CIFAR10, ResNet18.
#   - budgets 0.01 and 0.005
#   - Wolfe: step -> wolfe line search using WOLFE_C2/WOLFE_C1,
#     stabilize OFF (--no-wolfe_stabilize), mgda OFF, scheduler-cap clipping ON.
#   - SAPA: --target_criterion worstsharp (worst-case sharpness-aware target grad).
#   - Poison cache path excludes Wolfe settings so GM/GM+Wolfe and SAPA/SAPA+Wolfe
#     reuse the same poison for each target criterion, sharpness, budget, eps, and key.
# poisonkey / vruns can be increased later via env vars.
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
BUDGETS_RAW="${BUDGETS:-0.01 0.005}"
EPS="${EPS:-16}"
POISONKEYS_RAW="${POISONKEYS:-0 1 2 3}"
VRUNS="${VRUNS:-4}"
EPOCHS="${EPOCHS:-40}"
BATCH_SIZE="${BATCH_SIZE:-128}"
SCHEDULER="${SCHEDULER:-step}"
LINESEARCH_EPOCH="${LINESEARCH_EPOCH:-25}"
CLEAN_TRAIN_EPOCHS="${CLEAN_TRAIN_EPOCHS:-90}"
CLEAN_TRAIN_SCHEDULER="${CLEAN_TRAIN_SCHEDULER:-cosine}"
WOLFE_C2="${WOLFE_C2:-0.9}"
WOLFE_C1="${WOLFE_C1:-1e-4}"
SHARPSIGMA="${SHARPSIGMA:-0.05}"
METHODS_RAW="${METHODS:-gm gm_wolfe gm_sapa gm_sapa_wolfe}"
DRY_RUN="${DRY_RUN:-${DRYRUN:-0}}"
EXTRA_ARGS_RAW="${EXTRA_ARGS:-}"

PRETRAIN_DIR="${PRETRAIN_DIR:-pretrain}"
TABLE_DIR_WAS_SET="${TABLE_DIR+x}"
STATS_DIR_WAS_SET="${STATS_DIR+x}"
LOG_DIR_WAS_SET="${LOG_DIR+x}"
POISON_CACHE_DIR_WAS_SET="${POISON_CACHE_DIR+x}"
TABLE_DIR="${TABLE_DIR:-tables/wolfe_sapa_${DATASET}}"
STATS_DIR="${STATS_DIR:-reviewer_stats/wolfe_sapa_${DATASET}}"
LOG_DIR="${LOG_DIR:-experiment/logs/wolfe_sapa_${DATASET}}"
POISON_CACHE_DIR="${POISON_CACHE_DIR:-poisons/cache/wolfe_sapa_${DATASET}}"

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
  echo "[path] Default TABLE_DIR is not writable; using tables/wolfe_sapa_${DATASET}_local" >&2
  TABLE_DIR="tables/wolfe_sapa_${DATASET}_local"
fi
if [[ -z "${STATS_DIR_WAS_SET}" ]] && ! path_is_available "${STATS_DIR}"; then
  echo "[path] Default STATS_DIR is not writable; using reviewer_stats/wolfe_sapa_${DATASET}_local" >&2
  STATS_DIR="reviewer_stats/wolfe_sapa_${DATASET}_local"
fi
if [[ -z "${LOG_DIR_WAS_SET}" ]] && ! path_is_available "${LOG_DIR}"; then
  echo "[path] Default LOG_DIR is not writable; using experiment/wolfe_sapa_${DATASET}_logs" >&2
  LOG_DIR="experiment/wolfe_sapa_${DATASET}_logs"
fi
if [[ -z "${POISON_CACHE_DIR_WAS_SET}" ]] && ! path_is_available "${POISON_CACHE_DIR}"; then
  echo "[path] Default POISON_CACHE_DIR is not writable; using poisons/wolfe_sapa_${DATASET}_cache" >&2
  POISON_CACHE_DIR="poisons/wolfe_sapa_${DATASET}_cache"
fi
mkdir -p "${TABLE_DIR}" "${STATS_DIR}" "${LOG_DIR}" "${POISON_CACHE_DIR}"

read -r -a BUDGETS <<< "${BUDGETS_RAW//,/ }"
read -r -a POISONKEYS <<< "${POISONKEYS_RAW//,/ }"
read -r -a METHODS <<< "${METHODS_RAW//,/ }"
EXTRA_ARGS=()
if [[ -n "${EXTRA_ARGS_RAW}" ]]; then
  read -r -a EXTRA_ARGS <<< "${EXTRA_ARGS_RAW}"
fi

sanitize() { local v="$1"; v="${v//\//-}"; v="${v// /_}"; echo "${v}"; }

is_true() {
  case "${1,,}" in
    1|true|yes|on) return 0 ;;
    *) return 1 ;;
  esac
}

run_case() {
  local method="$1" budget="$2" poisonkey="$3"
  local target_criterion="cross-entropy"
  local poison_family="gm"
  local wolfe_args=()
  case "${method}" in
    gm) ;;
    gm_wolfe)
      wolfe_args=(--wolfe "${WOLFE_C2}" "${WOLFE_C1}" --linesearch_epoch "${LINESEARCH_EPOCH}" --no-wolfe_stabilize --wolfe_scheduler_cap) ;;
    gm_sapa)
      target_criterion="worstsharp"
      poison_family="gm_sapa" ;;
    gm_sapa_wolfe)
      target_criterion="worstsharp"
      poison_family="gm_sapa"
      wolfe_args=(--wolfe "${WOLFE_C2}" "${WOLFE_C1}" --linesearch_epoch "${LINESEARCH_EPOCH}" --no-wolfe_stabilize --wolfe_scheduler_cap) ;;
    *) echo "Unknown method: ${method}" >&2; exit 1 ;;
  esac

  local run_tag="${method}__ds_$(sanitize "${DATASET}")__net_$(sanitize "${NET}")__budget_$(sanitize "${budget}")__eps_$(sanitize "${EPS}")__key_$(sanitize "${poisonkey}")"
  local sharp_tag=""
  if [[ "${target_criterion}" == "worstsharp" ]]; then
    sharp_tag="__sharp_$(sanitize "${SHARPSIGMA}")"
  fi
  local poison_tag="$(sanitize "${poison_family}")__$(sanitize "${THREATMODEL}")__$(sanitize "${SCENARIO}")__target_$(sanitize "${target_criterion}")${sharp_tag}__ds_$(sanitize "${DATASET}")__net_$(sanitize "${NET}")__budget_$(sanitize "${budget}")__eps_$(sanitize "${EPS}")__key_$(sanitize "${poisonkey}")"
  local pretrain_path="${PRETRAIN_DIR}/${NET}-${DATASET}-${CLEAN_TRAIN_SCHEDULER}-${CLEAN_TRAIN_EPOCHS}epoch.pt"
  local poison_path="${POISON_CACHE_DIR}/${poison_tag}.pt"
  local log_path="${LOG_DIR}/${run_tag}.log"

  local cmd=(
    "${runner[@]}" brew_poison.py
    --net "${NET}"
    --dataset "${DATASET}"
    --threatmodel "${THREATMODEL}"
    --scenario "${SCENARIO}"
    --recipe gradient-matching
    --target_criterion "${target_criterion}"
    --sharpsigma "${SHARPSIGMA}"
    --budget "${budget}"
    --eps "${EPS}"
    --poisonkey "${poisonkey}"
    --vruns "${VRUNS}"
    --epochs "${EPOCHS}"
    --batch_size "${BATCH_SIZE}"
    --scheduler "${SCHEDULER}"
    --clean_train_epochs "${CLEAN_TRAIN_EPOCHS}"
    --clean_train_scheduler "${CLEAN_TRAIN_SCHEDULER}"
    --pretrain_path "${pretrain_path}"
    --poison_path "${poison_path}"
    --table_path "${TABLE_DIR}/"
    --stats_path "${STATS_DIR}/${run_tag}.jsonl"
    --name "${run_tag}"
    "${wolfe_args[@]}"
    "${EXTRA_ARGS[@]}"
  )

  echo "[run] ${run_tag} poison=$(basename "${poison_path}")"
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

for budget in "${BUDGETS[@]}"; do
  for poisonkey in "${POISONKEYS[@]}"; do
    for method in "${METHODS[@]}"; do
      run_case "${method}" "${budget}" "${poisonkey}"
    done
  done
done

echo "[done] logs: ${LOG_DIR}"
echo "[done] stats: ${STATS_DIR}"
echo "[done] tables: ${TABLE_DIR}"
echo "[done] poison cache: ${POISON_CACHE_DIR}"
