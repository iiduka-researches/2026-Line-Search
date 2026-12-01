#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-uv run python}"
read -r -a PYTHON_CMD <<< "${PYTHON_BIN}"

DATASET="${DATASET:-CIFAR10}"
NET="${NET:-ResNet18}"
BUDGET="${BUDGET:-0.01}"
EPS="${EPS:-16}"
POISONKEYS_RAW="${POISONKEYS:-0 1 2 3}"
VRUNS="${VRUNS:-4}"
EPOCHS="${EPOCHS:-40}"
DRYRUN="${DRYRUN:-0}"
SCHEDULER="${SCHEDULER:-step}"
LINESEARCH_EPOCH="${LINESEARCH_EPOCH:-15}"
LATE_LINESEARCH_EPOCH="${LATE_LINESEARCH_EPOCH:-20}"
CLEAN_TRAIN_EPOCHS="${CLEAN_TRAIN_EPOCHS:-90}"
CLEAN_TRAIN_SCHEDULER="${CLEAN_TRAIN_SCHEDULER:-cosine}"
TARGET_CRITERION="${TARGET_CRITERION:-cross-entropy}"

WOLFE_C2="${WOLFE_C2:-0.999}"
WOLFE_C1="${WOLFE_C1:-1e-5}"
WOLFE_MAX_ITERS="${WOLFE_MAX_ITERS:-10}"
WOLFE_RHO="${WOLFE_RHO:-0.5}"
WOLFE_LR_MIN_FACTOR="${WOLFE_LR_MIN_FACTOR:-}"
WOLFE_LR_MAX_FACTOR="${WOLFE_LR_MAX_FACTOR:-}"
WOLFE_LR_EMA="${WOLFE_LR_EMA:-}"
WOLFE_MIN_LR="${WOLFE_MIN_LR:-}"
SAFE_LINESEARCH_EPOCH="${SAFE_LINESEARCH_EPOCH:-${LATE_LINESEARCH_EPOCH}}"
SAFE_WOLFE_LR_MIN_FACTOR="${SAFE_WOLFE_LR_MIN_FACTOR:-0.25}"
SAFE_WOLFE_LR_MAX_FACTOR="${SAFE_WOLFE_LR_MAX_FACTOR:-1.1}"
SAFE_WOLFE_LR_EMA="${SAFE_WOLFE_LR_EMA:-0.9}"
SAFE_WOLFE_MIN_LR="${SAFE_WOLFE_MIN_LR:-0.0}"
# Modes: none, raw, stable, late, safe, mgda, mgda_late, mgda_safe.
WOLFE_MODES_RAW="${WOLFE_MODES:-${STABILIZED_MODES:-none raw stable mgda mgda_late mgda_safe}}"
EXTRA_ARGS_RAW="${EXTRA_ARGS:-}"

TABLE_PATH_WAS_SET="${TABLE_PATH+x}"
STATS_PATH_WAS_SET="${STATS_PATH+x}"
LOG_DIR_WAS_SET="${LOG_DIR+x}"
POISON_CACHE_DIR_WAS_SET="${POISON_CACHE_DIR+x}"
TABLE_PATH="${TABLE_PATH:-tables/wolfe_stabilize_compare}"
STATS_PATH="${STATS_PATH:-reviewer_stats/wolfe_stabilize_compare/wolfe_stabilize_compare.jsonl}"
LOG_DIR="${LOG_DIR:-experiments/logs/compare_wolfe_stabilize}"
PRETRAIN_PATH="${PRETRAIN_PATH:-pretrain/ResNet18-CIFAR10-cosine-90epoch.pt}"
POISON_CACHE_DIR="${POISON_CACHE_DIR:-poisons/cache/wolfe_stabilize_compare}"

if [[ "${PRETRAIN_PATH}" == CleanLabel_Attack/* ]]; then
  PRETRAIN_PATH="${PRETRAIN_PATH#CleanLabel_Attack/}"
fi
if [[ ! -f "${PRETRAIN_PATH}" ]]; then
  echo "Pretrained checkpoint not found: ${PRETRAIN_PATH}" >&2
  exit 1
fi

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

if [[ -z "${TABLE_PATH_WAS_SET}" ]] && ! path_is_available "${TABLE_PATH}"; then
  echo "[path] Default TABLE_PATH is not writable; using tables/wolfe_stabilize_compare_local" >&2
  TABLE_PATH="tables/wolfe_stabilize_compare_local"
fi
if [[ -z "${LOG_DIR_WAS_SET}" ]] && ! path_is_available "${LOG_DIR}"; then
  echo "[path] Default LOG_DIR is not writable; using experiments/compare_wolfe_stabilize_logs" >&2
  LOG_DIR="experiments/compare_wolfe_stabilize_logs"
fi
if [[ -z "${POISON_CACHE_DIR_WAS_SET}" ]] && ! path_is_available "${POISON_CACHE_DIR}"; then
  echo "[path] Default POISON_CACHE_DIR is not writable; using poisons/wolfe_stabilize_compare_cache" >&2
  POISON_CACHE_DIR="poisons/wolfe_stabilize_compare_cache"
fi
if [[ -z "${STATS_PATH_WAS_SET}" ]]; then
  if [[ "${STATS_PATH}" == *.jsonl || "${STATS_PATH}" == *.json ]]; then
    if ! path_is_available "$(dirname "${STATS_PATH}")"; then
      echo "[path] Default STATS_PATH directory is not writable; using reviewer_stats/wolfe_stabilize_compare_local/wolfe_stabilize_compare.jsonl" >&2
      STATS_PATH="reviewer_stats/wolfe_stabilize_compare_local/wolfe_stabilize_compare.jsonl"
    fi
  elif ! path_is_available "${STATS_PATH}"; then
    echo "[path] Default STATS_PATH is not writable; using reviewer_stats/wolfe_stabilize_compare_local" >&2
    STATS_PATH="reviewer_stats/wolfe_stabilize_compare_local"
  fi
fi

mkdir -p "${TABLE_PATH}" "${LOG_DIR}" "${POISON_CACHE_DIR}"
if [[ "${STATS_PATH}" == *.jsonl || "${STATS_PATH}" == *.json ]]; then
  mkdir -p "$(dirname "${STATS_PATH}")"
else
  mkdir -p "${STATS_PATH}"
fi

for dir in "${TABLE_PATH}" "${LOG_DIR}" "${POISON_CACHE_DIR}"; do
  if [[ ! -w "${dir}" ]]; then
    echo "Directory is not writable: ${dir}" >&2
    echo "Use TABLE_PATH/LOG_DIR/POISON_CACHE_DIR to point to writable directories, or fix ownership." >&2
    exit 1
  fi
done
if [[ "${STATS_PATH}" == *.jsonl || "${STATS_PATH}" == *.json ]]; then
  stats_dir="$(dirname "${STATS_PATH}")"
  if [[ ! -w "${stats_dir}" ]]; then
    echo "Stats directory is not writable: ${stats_dir}" >&2
    exit 1
  fi
  if [[ -e "${STATS_PATH}" && ! -w "${STATS_PATH}" ]]; then
    echo "Stats file is not writable: ${STATS_PATH}" >&2
    exit 1
  fi
elif [[ ! -w "${STATS_PATH}" ]]; then
  echo "Stats path is not writable: ${STATS_PATH}" >&2
  exit 1
fi

read -r -a POISONKEYS <<< "${POISONKEYS_RAW//,/ }"
read -r -a WOLFE_MODES <<< "${WOLFE_MODES_RAW//,/ }"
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

run_case() {
  local wolfe_mode="$1"
  local poisonkey="$2"
  local wolfe_tag
  local stabilize_profile
  local line_epoch="${LINESEARCH_EPOCH}"
  local use_wolfe=1
  local use_mgda=0
  local wolfe_args=()
  local stabilize_args=()

  case "${wolfe_mode}" in
    none|baseline|no-wolfe|no_wolfe)
      wolfe_tag="no_wolfe"
      stabilize_profile="none"
      use_wolfe=0
      ;;
    raw|off|false|0|no|normal|wolfe)
      wolfe_tag="wolfe_raw"
      stabilize_profile="off"
      ;;
    stable|on|true|1|yes|stabilized|wolfe_stable)
      wolfe_tag="wolfe_stable"
      stabilize_profile="on"
      ;;
    late|stable_late|wolfe_late)
      wolfe_tag="wolfe_stable_late"
      stabilize_profile="on"
      line_epoch="${LATE_LINESEARCH_EPOCH}"
      ;;
    safe|stable_safe|wolfe_safe)
      wolfe_tag="wolfe_safe"
      stabilize_profile="safe"
      line_epoch="${SAFE_LINESEARCH_EPOCH}"
      ;;
    mgda|mgda_stable|stable_mgda)
      wolfe_tag="wolfe_mgda"
      stabilize_profile="on"
      use_mgda=1
      ;;
    mgda_late|late_mgda)
      wolfe_tag="wolfe_mgda_late"
      stabilize_profile="on"
      line_epoch="${LATE_LINESEARCH_EPOCH}"
      use_mgda=1
      ;;
    mgda_safe|safe_mgda|recommended)
      wolfe_tag="wolfe_mgda_safe"
      stabilize_profile="safe"
      line_epoch="${SAFE_LINESEARCH_EPOCH}"
      use_mgda=1
      ;;
    *)
      echo "Unknown WOLFE_MODES entry: ${wolfe_mode}" >&2
      echo "Known modes: none raw stable late safe mgda mgda_late mgda_safe" >&2
      exit 1
      ;;
  esac

  if [[ "${use_wolfe}" == "1" ]]; then
    wolfe_args=(
      --wolfe "${WOLFE_C2}" "${WOLFE_C1}"
      --linesearch_epoch "${line_epoch}"
      --wolfe_max_iters "${WOLFE_MAX_ITERS}"
      --wolfe_rho "${WOLFE_RHO}"
    )
    if [[ "${use_mgda}" == "1" ]]; then
      wolfe_args+=(--wolfe_mgda)
    fi

    case "${stabilize_profile}" in
      off)
        stabilize_args=(--no-wolfe_stabilize)
        ;;
      on)
        stabilize_args=(--wolfe_stabilize)
        if [[ -n "${WOLFE_LR_MIN_FACTOR}" ]]; then
          stabilize_args+=(--wolfe_lr_min_factor "${WOLFE_LR_MIN_FACTOR}")
        fi
        if [[ -n "${WOLFE_LR_MAX_FACTOR}" ]]; then
          stabilize_args+=(--wolfe_lr_max_factor "${WOLFE_LR_MAX_FACTOR}")
        fi
        if [[ -n "${WOLFE_LR_EMA}" ]]; then
          stabilize_args+=(--wolfe_lr_ema "${WOLFE_LR_EMA}")
        fi
        if [[ -n "${WOLFE_MIN_LR}" ]]; then
          stabilize_args+=(--wolfe_min_lr "${WOLFE_MIN_LR}")
        fi
        ;;
      safe)
        stabilize_args=(
          --wolfe_stabilize
          --wolfe_lr_min_factor "${SAFE_WOLFE_LR_MIN_FACTOR}"
          --wolfe_lr_max_factor "${SAFE_WOLFE_LR_MAX_FACTOR}"
          --wolfe_lr_ema "${SAFE_WOLFE_LR_EMA}"
          --wolfe_min_lr "${SAFE_WOLFE_MIN_LR}"
        )
        ;;
    esac
  fi

  local run_tag="${wolfe_tag}"
  if [[ "${use_wolfe}" == "1" ]]; then
    run_tag+="__ls_$(sanitize "${line_epoch}")__c2_$(sanitize "${WOLFE_C2}")__c1_$(sanitize "${WOLFE_C1}")"
    if [[ "${stabilize_profile}" == "safe" ]]; then
      run_tag+="__max_$(sanitize "${SAFE_WOLFE_LR_MAX_FACTOR}")__ema_$(sanitize "${SAFE_WOLFE_LR_EMA}")"
    fi
  fi
  run_tag+="__ds_$(sanitize "${DATASET}")__budget_$(sanitize "${BUDGET}")__eps_$(sanitize "${EPS}")__net_$(sanitize "${NET}")"
  local cache_tag="ds_$(sanitize "${DATASET}")__budget_$(sanitize "${BUDGET}")__eps_$(sanitize "${EPS}")__net_$(sanitize "${NET}")"
  local log_path="${LOG_DIR}/${run_tag}_poisonkey-$(sanitize "${poisonkey}").log"
  local poison_path="${POISON_CACHE_DIR}/${cache_tag}_poisonkey-$(sanitize "${poisonkey}").pt"

  local cmd=(
    "${PYTHON_CMD[@]}" brew_poison.py
    --net "${NET}"
    --dataset "${DATASET}"
    --recipe gradient-matching
    --budget "${BUDGET}"
    --eps "${EPS}"
    --target_criterion "${TARGET_CRITERION}"
    --vruns "${VRUNS}"
    --epochs "${EPOCHS}"
    --clean_train_epochs "${CLEAN_TRAIN_EPOCHS}"
    --clean_train_scheduler "${CLEAN_TRAIN_SCHEDULER}"
    --scheduler "${SCHEDULER}"
    --track_alignment
    --table_path "${TABLE_PATH}"
    --stats_path "${STATS_PATH}"
    --poisonkey "${poisonkey}"
    --name "${run_tag}"
    --pretrain_path "${PRETRAIN_PATH}"
    --poison_path "${poison_path}"
    "${wolfe_args[@]}"
    "${stabilize_args[@]}"
    "${EXTRA_ARGS[@]}"
  )

  if [[ "${DRYRUN}" == "1" ]]; then
    cmd+=(--dryrun)
  fi

  echo "[run] mode=${wolfe_tag} stabilize=${stabilize_profile} mgda=${use_mgda} line_epoch=${line_epoch} wolfe=(${WOLFE_C2}, ${WOLFE_C1}) dataset=${DATASET} budget=${BUDGET} eps=${EPS} net=${NET} poisonkey=${poisonkey}"
  {
    printf '[cmd]'
    printf ' %q' "${cmd[@]}"
    printf '\n'
    "${cmd[@]}"
  } >"${log_path}" 2>&1
}

for poisonkey in "${POISONKEYS[@]}"; do
  for wolfe_mode in "${WOLFE_MODES[@]}"; do
    run_case "${wolfe_mode}" "${poisonkey}"
  done
done

echo "[done] logs: ${LOG_DIR}"
echo "[done] stats: ${STATS_PATH}"
echo "[done] tables: ${TABLE_PATH}"

if [[ "${SUMMARIZE:-1}" == "1" && -f "${STATS_PATH}" ]]; then
  python3 - "${STATS_PATH}" <<'PY'
import json
import statistics
import sys

path = sys.argv[1]

def numeric(values):
    return [float(v) for v in values if isinstance(v, (bool, int, float))]

def mean_stat(stats, key):
    vals = numeric(stats.get(key, []))
    return statistics.fmean(vals) if vals else ""

def last_stat(stats, key):
    vals = numeric(stats.get(key, []))
    return vals[-1] if vals else ""

rows = []
with open(path) as handle:
    for line in handle:
        if not line.strip():
            continue
        payload = json.loads(line)
        args = payload.get("metadata", {}).get("args", {})
        name = args.get("name", "")
        if "wolfe_" not in name and "no_wolfe" not in name:
            continue
        stats = payload.get("stats", {}).get("reinit", {}) or {}
        rows.append(
            [
                name,
                args.get("wolfe_mgda", ""),
                args.get("linesearch_epoch", ""),
                args.get("wolfe_stabilize", ""),
                args.get("wolfe_lr_max_factor", ""),
                args.get("wolfe_lr_ema", ""),
                last_stat(stats, "train_accs"),
                last_stat(stats, "valid_accs"),
                last_stat(stats, "target_accs"),
                last_stat(stats, "target_losses"),
                mean_stat(stats, "cos_sim"),
                mean_stat(stats, "wolfe_raw_alpha"),
                mean_stat(stats, "wolfe_stabilized_alpha"),
                mean_stat(stats, "wolfe_satisfied_rate"),
                mean_stat(stats, "wolfe_step_skipped_rate"),
                mean_stat(stats, "wolfe_lr_clipped_rate"),
                mean_stat(stats, "wolfe_recovered_alpha_rate"),
            ]
        )

if rows:
    print("[summary]")
    print(
        "\t".join(
            [
                "name",
                "mgda",
                "linesearch_epoch",
                "stabilize",
                "lr_max_factor",
                "lr_ema",
                "train_acc_last",
                "valid_acc_last",
                "target_acc_last",
                "target_loss_last",
                "cos_sim_mean",
                "raw_alpha_mean",
                "stabilized_alpha_mean",
                "wolfe_satisfied_mean",
                "step_skipped_mean",
                "lr_clipped_mean",
                "recovered_alpha_mean",
            ]
        )
    )
    for row in rows[-20:]:
        print("\t".join(str(item) for item in row))
else:
    print("[summary] no matching Wolfe comparison records found yet")
PY
fi
