#!/usr/bin/env bash
# GM / GM+Wolfe / GM+SAPA / GM+SAPA+Wolfe on CIFAR100, ResNet18.
#   - budgets 0.01 and 0.005
#   - Wolfe: step -> wolfe line search (scheduler=step, --wolfe 0.999 1e-5),
#     stabilize OFF (--no-wolfe_stabilize), mgda OFF, scheduler-cap clipping ON.
#   - SAPA: --target_criterion worstsharp (worst-case sharpness-aware target grad).
# poisonkey / vruns can be increased later via env vars.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

RUNNER="${RUNNER:-uv run python}"
read -r -a runner <<< "${RUNNER}"

DATASET="${DATASET:-CIFAR100}"
NET="${NET:-ResNet18}"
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
WOLFE_C2="${WOLFE_C2:-0.999}"
WOLFE_C1="${WOLFE_C1:-1e-5}"
SHARPSIGMA="${SHARPSIGMA:-0.05}"
METHODS_RAW="${METHODS:-gm gm_wolfe gm_sapa gm_sapa_wolfe}"

PRETRAIN_DIR="${PRETRAIN_DIR:-pretrain}"
TABLE_DIR="${TABLE_DIR:-tables/wolfe_sapa_${DATASET}}"
STATS_DIR="${STATS_DIR:-reviewer_stats/wolfe_sapa_${DATASET}}"
LOG_DIR="${LOG_DIR:-experiment/logs/wolfe_sapa_${DATASET}}"
mkdir -p "${TABLE_DIR}" "${STATS_DIR}" "${LOG_DIR}"

read -r -a BUDGETS <<< "${BUDGETS_RAW//,/ }"
read -r -a POISONKEYS <<< "${POISONKEYS_RAW//,/ }"
read -r -a METHODS <<< "${METHODS_RAW//,/ }"

sanitize() { local v="$1"; v="${v//\//-}"; v="${v// /_}"; echo "${v}"; }

run_case() {
  local method="$1" budget="$2" poisonkey="$3"
  local target_criterion="cross-entropy"
  local wolfe_args=()
  case "${method}" in
    gm) ;;
    gm_wolfe)
      wolfe_args=(--wolfe "${WOLFE_C2}" "${WOLFE_C1}" --linesearch_epoch "${LINESEARCH_EPOCH}" --no-wolfe_stabilize --wolfe_scheduler_cap) ;;
    gm_sapa)
      target_criterion="worstsharp" ;;
    gm_sapa_wolfe)
      target_criterion="worstsharp"
      wolfe_args=(--wolfe "${WOLFE_C2}" "${WOLFE_C1}" --linesearch_epoch "${LINESEARCH_EPOCH}" --no-wolfe_stabilize --wolfe_scheduler_cap) ;;
    *) echo "Unknown method: ${method}" >&2; exit 1 ;;
  esac

  local run_tag="${method}__ds_$(sanitize "${DATASET}")__net_$(sanitize "${NET}")__budget_$(sanitize "${budget}")__eps_$(sanitize "${EPS}")__key_$(sanitize "${poisonkey}")"
  local pretrain_path="${PRETRAIN_DIR}/${NET}-${DATASET}-${CLEAN_TRAIN_SCHEDULER}-${CLEAN_TRAIN_EPOCHS}epoch.pt"
  local log_path="${LOG_DIR}/${run_tag}.log"

  local cmd=(
    "${runner[@]}" brew_poison.py
    --net "${NET}"
    --dataset "${DATASET}"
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
    --table_path "${TABLE_DIR}/"
    --stats_path "${STATS_DIR}/${run_tag}.jsonl"
    --track_alignment
    --name "${run_tag}"
    "${wolfe_args[@]}"
  )

  echo "[run] ${run_tag}"
  "${cmd[@]}" > "${log_path}" 2>&1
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
