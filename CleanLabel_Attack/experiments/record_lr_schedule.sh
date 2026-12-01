#!/usr/bin/env bash
# Record per-epoch and per-step learning rates plus Wolfe line-search activation epoch.
# Sweeps over WOLFE_MODES × LINESEARCH_EPOCHS.
#
# Usage:
#   bash experiments/record_lr_schedule.sh
#
# Key env vars:
#   WOLFE_MODES="none raw stable mgda mgda_stable"
#   LINESEARCH_EPOCHS="15 20 25 30"
#   EPOCHS=40  POISONKEY=0  DRYRUN=1
#
# Modes:
#   none        – no Wolfe (baseline)
#   raw         – Wolfe, no stabilize, no MGDA
#   stable      – Wolfe + wolfe_stabilize
#   mgda        – Wolfe + MGDA, no stabilize
#   mgda_stable – Wolfe + MGDA + wolfe_stabilize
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
EPOCHS="${EPOCHS:-40}"
POISONKEY="${POISONKEY:-0}"
CLEAN_TRAIN_EPOCHS="${CLEAN_TRAIN_EPOCHS:-90}"
CLEAN_TRAIN_SCHEDULER="${CLEAN_TRAIN_SCHEDULER:-cosine}"
SCHEDULER="${SCHEDULER:-step}"
PRETRAIN_PATH="${PRETRAIN_PATH:-pretrain/ResNet18-CIFAR10-cosine-90epoch.pt}"
POISON_CACHE_DIR="${POISON_CACHE_DIR:-poisons/cache/wolfe_stabilize_compare}"
DRYRUN="${DRYRUN:-0}"

WOLFE_C2="${WOLFE_C2:-0.999}"
WOLFE_C1="${WOLFE_C1:-1e-5}"
WOLFE_ADV_TEMPERATURE="${WOLFE_ADV_TEMPERATURE:-1.0}"
WOLFE_MAX_ITERS="${WOLFE_MAX_ITERS:-10}"
WOLFE_RHO="${WOLFE_RHO:-0.5}"
WOLFE_LR_MIN_FACTOR="${WOLFE_LR_MIN_FACTOR:-0.0}"
WOLFE_LR_MAX_FACTOR="${WOLFE_LR_MAX_FACTOR:-1.0}"
WOLFE_LR_EMA="${WOLFE_LR_EMA:-0.9}"
WOLFE_MIN_LR="${WOLFE_MIN_LR:-0.0}"

# Sweep axes
WOLFE_MODES_RAW="${WOLFE_MODES:-none raw stable mgda mgda_stable}"
LINESEARCH_EPOCHS_RAW="${LINESEARCH_EPOCHS:-15 20 25 30}"

LOG_DIR="${LOG_DIR:-experiments/logs/lr_schedule}"
STATS_PATH="${STATS_PATH:-reviewer_stats/lr_schedule/lr_schedule.jsonl}"

if [[ "${PRETRAIN_PATH}" == CleanLabel_Attack/* ]]; then
  PRETRAIN_PATH="${PRETRAIN_PATH#CleanLabel_Attack/}"
fi
if [[ ! -f "${PRETRAIN_PATH}" ]]; then
  echo "Pretrained checkpoint not found: ${PRETRAIN_PATH}" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}" "$(dirname "${STATS_PATH}")"

read -r -a WOLFE_MODES    <<< "${WOLFE_MODES_RAW//,/ }"
read -r -a LINESEARCH_EPOCHS <<< "${LINESEARCH_EPOCHS_RAW//,/ }"

sanitize() { local v="$1"; v="${v//\//-}"; v="${v// /_}"; echo "${v}"; }

# run_case <mode> <linesearch_epoch>
# linesearch_epoch is ignored (and tag omits it) when mode=none.
run_case() {
  local mode="$1"
  local ls_epoch="$2"
  local tag wolfe_args=() stabilize_args=() mgda_args=()
  local use_wolfe=1

  case "${mode}" in
    none)
      tag="no_wolfe"
      use_wolfe=0
      ;;
    raw)
      tag="raw_ls${ls_epoch}"
      stabilize_args=(--no-wolfe_stabilize)
      ;;
    stable)
      tag="stable_ls${ls_epoch}"
      stabilize_args=(
        --wolfe_stabilize
        --wolfe_lr_min_factor "${WOLFE_LR_MIN_FACTOR}"
        --wolfe_lr_max_factor "${WOLFE_LR_MAX_FACTOR}"
        --wolfe_lr_ema        "${WOLFE_LR_EMA}"
        --wolfe_min_lr        "${WOLFE_MIN_LR}"
      )
      ;;
    mgda)
      tag="mgda_ls${ls_epoch}"
      mgda_args=(--wolfe_mgda)
      stabilize_args=(--no-wolfe_stabilize)
      ;;
    mgda_stable)
      tag="mgda_stable_ls${ls_epoch}"
      mgda_args=(--wolfe_mgda)
      stabilize_args=(
        --wolfe_stabilize
        --wolfe_lr_min_factor "${WOLFE_LR_MIN_FACTOR}"
        --wolfe_lr_max_factor "${WOLFE_LR_MAX_FACTOR}"
        --wolfe_lr_ema        "${WOLFE_LR_EMA}"
        --wolfe_min_lr        "${WOLFE_MIN_LR}"
      )
      ;;
    *)
      echo "Unknown mode: ${mode}. Valid: none raw stable mgda mgda_stable" >&2
      exit 1
      ;;
  esac

  if [[ "${use_wolfe}" == 1 ]]; then
    wolfe_args=(
      --wolfe "${WOLFE_C2}" "${WOLFE_C1}"
      --linesearch_epoch "${ls_epoch}"
      --wolfe_adv_temperature "${WOLFE_ADV_TEMPERATURE}"
      --wolfe_max_iters "${WOLFE_MAX_ITERS}"
      --wolfe_rho "${WOLFE_RHO}"
      "${mgda_args[@]}"
      "${stabilize_args[@]}"
    )
  fi

  local cache_tag="ds_$(sanitize "${DATASET}")__budget_$(sanitize "${BUDGET}")__eps_$(sanitize "${EPS}")__net_$(sanitize "${NET}")"
  local poison_path="${POISON_CACHE_DIR}/${cache_tag}_poisonkey-$(sanitize "${POISONKEY}").pt"
  local log_path="${LOG_DIR}/${tag}_key${POISONKEY}.log"

  local cmd=(
    "${PYTHON_CMD[@]}" brew_poison.py
    --net "${NET}"
    --dataset "${DATASET}"
    --recipe gradient-matching
    --budget "${BUDGET}"
    --eps "${EPS}"
    --epochs "${EPOCHS}"
    --clean_train_epochs "${CLEAN_TRAIN_EPOCHS}"
    --clean_train_scheduler "${CLEAN_TRAIN_SCHEDULER}"
    --scheduler "${SCHEDULER}"
    --poisonkey "${POISONKEY}"
    --pretrain_path "${PRETRAIN_PATH}"
    --poison_path "${poison_path}"
    --track_alignment
    --track_step_lrs
    --stats_path "${STATS_PATH}"
    --name "${tag}"
    "${wolfe_args[@]}"
  )
  [[ "${DRYRUN}" == "1" ]] && cmd+=(--dryrun)

  echo "[run] mode=${mode} linesearch_epoch=${ls_epoch} key=${POISONKEY} poison=${poison_path}"
  { printf '[cmd]'; printf ' %q' "${cmd[@]}"; printf '\n'; "${cmd[@]}"; } > "${log_path}" 2>&1
  echo "[done] ${tag} → ${log_path}"
}

# none mode runs once (linesearch_epoch is irrelevant)
for mode in "${WOLFE_MODES[@]}"; do
  if [[ "${mode}" == "none" ]]; then
    run_case "none" "0"
  else
    for ls_epoch in "${LINESEARCH_EPOCHS[@]}"; do
      run_case "${mode}" "${ls_epoch}"
    done
  fi
done

echo ""
echo "=== Per-epoch LR summary ==="
"${PYTHON_CMD[@]}" - "${STATS_PATH}" <<'PY'
import json, sys

path = sys.argv[1]
records = []
with open(path) as fh:
    for line in fh:
        line = line.strip()
        if line:
            records.append(json.loads(line))

for rec in records:
    args  = rec.get("metadata", {}).get("args", {})
    name  = args.get("name", "?")
    ls_ep = args.get("linesearch_epoch", None)
    wolfe = args.get("wolfe", None)
    temp  = args.get("wolfe_adv_temperature", 1.0)
    maxit = args.get("wolfe_max_iters", 10)
    rho   = args.get("wolfe_rho", 0.5)
    mgda  = args.get("wolfe_mgda", False)
    stab  = args.get("wolfe_stabilize", False)
    phase = rec.get("phase", "?")

    stats = rec.get("stats", {})
    lr_list, step_lr_list, wolfe_alpha, wolfe_stab_alpha = [], [], [], []
    for s in stats.values():
        if not isinstance(s, dict):
            continue
        if not lr_list and s.get("learning_rates"):
            lr_list = s["learning_rates"]
        if not step_lr_list and s.get("step_learning_rates"):
            step_lr_list = s["step_learning_rates"]
        if not wolfe_alpha and s.get("wolfe_alpha"):
            wolfe_alpha = s["wolfe_alpha"]
        if not wolfe_stab_alpha and s.get("wolfe_stabilized_alpha"):
            wolfe_stab_alpha = s["wolfe_stabilized_alpha"]

    print(f"\n[{name}]  ls_epoch={ls_ep}  wolfe={wolfe}  temp={temp}  max_iters={maxit}  rho={rho}  mgda={mgda}  stabilize={stab}  phase={phase}")
    print(f"  {'epoch':>5}  {'sched_lr':>12}  {'raw_alpha':>12}  {'stab_alpha':>12}  {'active':>6}")
    for i, lr in enumerate(lr_list):
        ra   = wolfe_alpha[i]      if i < len(wolfe_alpha)      else None
        sa   = wolfe_stab_alpha[i] if i < len(wolfe_stab_alpha) else None
        active = ls_ep is not None and wolfe is not None and i > int(ls_ep)
        ra_s = f"{ra:.6f}" if ra is not None else "—"
        sa_s = f"{sa:.6f}" if sa is not None else "—"
        print(f"  {i:>5}  {lr:>12.8f}  {ra_s:>12}  {sa_s:>12}  {'yes' if active else 'no':>6}")
    if step_lr_list:
        print(
            f"  step_lr entries={len(step_lr_list)} "
            f"min={min(step_lr_list):.8f} max={max(step_lr_list):.8f}"
        )
PY
