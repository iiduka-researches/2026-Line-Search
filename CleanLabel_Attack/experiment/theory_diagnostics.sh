#!/usr/bin/env bash
# Experiments that support the Wolfe-condition analysis. See docs/theory_experiments.md.
#
# Usage: experiment/theory_diagnostics.sh STAGE [STAGE ...]
# Stages: brew schedules mass wolfe placebo replay drop constgrid tail floor switch shapes lowcos fallback index summarize all
#
# Every condition reuses the same cached poison and the same validation seeds, so conditions
# can be compared run by run. Finished runs are not repeated, so a stage can be restarted.
# Set DRY_RUN=1 to print the commands.
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Inside the image the environment is already active; uv run would try to re-sync it.
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  RUNNER="${RUNNER:-python}"
else
  RUNNER="${RUNNER:-uv run python}"
fi
NET="${NET:-ResNet18}"
DATASET="${DATASET:-CIFAR10}"
BUDGET="${BUDGET:-0.01}"
EPS="${EPS:-16}"
POISONKEYS="${POISONKEYS:-20058 646 95982 59929 94299 92835 94004 76222}"
VRUNS="${VRUNS:-8}"
VSEED="${VSEED:-0}"
EPOCHS="${EPOCHS:-40}"
# Empty keeps the strategy's default, as in the settings of existing pretrain caches.
BATCH_SIZE="${BATCH_SIZE:-}"
LR="${LR:-0.1}"
SCHEDULERS="${SCHEDULERS:-cosine linear step reduce_on_plateau}"
CONSTANT_LR="${CONSTANT_LR:-0.05}"
# drop: step with a single tenfold decrease at each of these epochs.
DROP_EPOCHS="${DROP_EPOCHS:-6 10 14 20 26}"
# constgrid: constant learning rates. 0.05 is base_constant.
CONST_LRS="${CONST_LRS:-0.005 0.01 0.02 0.1 0.2}"
# tail: constant TAIL_LR, divided by 10 for the last epochs from each of TAIL_EPOCHS.
TAIL_LR="${TAIL_LR:-0.05}"
TAIL_EPOCHS="${TAIL_EPOCHS:-30 35 38}"
# floor: cosine from LR down to each of FLOOR_LRS instead of 0.
FLOOR_LRS="${FLOOR_LRS:-0.001 0.005 0.01 0.02}"
# switch: constant CONSTANT_LR until each of SWITCH_EPOCHS, then the Wolfe search.
SWITCH_EPOCHS="${SWITCH_EPOCHS:-10 20 30}"
# fallback: the LNA algorithm without momentum. From epoch LINESEARCH_EPOCH+1 the accepted Wolfe step is used as is
# when the search succeeds, and the predetermined fallback eta_j of each rule in FALLBACK_RULES otherwise.
# Before that, FALLBACK_SCHEDULER with LR. FALLBACK_BETA empty uses the scheduler LR at the first search step.
FALLBACK_RULES="${FALLBACK_RULES:-zero inv invsqrt invpow const}"
FALLBACK_POWER="${FALLBACK_POWER:-2}"
FALLBACK_BETA="${FALLBACK_BETA:-}"
FALLBACK_SCHEDULER="${FALLBACK_SCHEDULER:-none}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0}"
# fallback: set 0 to skip the run without the search (wf_base_*), e.g. when another job runs it.
FALLBACK_BASE="${FALLBACK_BASE:-1}"
# fallback: sgd-basic (no momentum, conditions wf_*) or sgd (Nesterov momentum 0.9, conditions wfm_*).
# Either way the search tests the step along the update the optimizer applies.
FALLBACK_OPTIMIZER="${FALLBACK_OPTIMIZER:-sgd-basic}"
# fallback: 1 uses the fine search (x1.25 / x0.8 steps from the previous Wolfe step, geometric bisection, steps
# within 1e-4..1e4 times the start, 200 trials), so the accepted step is the one nearest the previous step.
# Conditions get the suffix _fs. 0 keeps the original search (x2 / halving within 0.01..32 times, 50 trials).
FALLBACK_FINE="${FALLBACK_FINE:-1}"
# fallback: acceptance rule of the LNA draft (empty: the weak Wolfe search above). One of
# strong goldstein armijo armijo_bounded exact weak (weak with FALLBACK_BOUNDS is BW, goldstein with it BG).
# FALLBACK_BOUNDS="LOW HIGH" are absolute step-size bounds; FALLBACK_RATIO_R is the ||d|| >= r ||grad L_adv|| test;
# FALLBACK_CLIP=1 clips the fallback learning rate into the bounds. The condition name gets _r{rule}, _bd{LOW}-{HIGH},
# _rr{r} and _clip.
FALLBACK_SEARCH_RULE="${FALLBACK_SEARCH_RULE:-}"
FALLBACK_BOUNDS="${FALLBACK_BOUNDS:-}"
FALLBACK_RATIO_R="${FALLBACK_RATIO_R:-}"
FALLBACK_CLIP="${FALLBACK_CLIP:-0}"
# fallback: band search. With FALLBACK_BAND=g the step is searched in [eta_j / g, g * eta_j] around the fallback
# eta_j (needs FALLBACK_SEARCH_RULE). The condition name gets _band{g}.
FALLBACK_BAND="${FALLBACK_BAND:-}"
# fallback: FALLBACK_ADV_EVAL=1 evaluates L_adv of the search in eval mode (BatchNorm statistics of the model at the
# search). The condition name gets _ev.
FALLBACK_ADV_EVAL="${FALLBACK_ADV_EVAL:-0}"
# fallback: FALLBACK_REPLAY=<condition> runs, instead of the run without the search, a placebo that replays the
# learning rates of that finished condition shuffled within each epoch (no search). Name: {prefix}_placebo_of_<condition>.
FALLBACK_REPLAY="${FALLBACK_REPLAY:-}"
GOLDSTEIN_C="${GOLDSTEIN_C:-0.25}"
ARMIJO_DELTA="${ARMIJO_DELTA:-0.5}"
# shapes: schedulers run with peak LR as shape_{scheduler}.
SHAPES="${SHAPES:-cyclic cosine_warm}"
# lowcos: cosine from each of LOWCOS_LRS down to 0 (run with EPOCHS=80 for the defense candidate).
LOWCOS_LRS="${LOWCOS_LRS:-0.01}"
TARGET_MASSES="${TARGET_MASSES:-1.5115 1.995}"
MASS_SCHEDULERS="${MASS_SCHEDULERS:-cosine linear step none}"
WOLFE_C2="${WOLFE_C2:-0.9}"
WOLFE_C1="${WOLFE_C1:-1e-4}"
LINESEARCH_EPOCH="${LINESEARCH_EPOCH:-26}"
# wolfe: which of its conditions to run (search = wolfe_*, plain = plain_*, plain_wolfe = plain_wolfe_*,
# plain_wolfe_cap = plain_wolfe_cap_*, plain_wolfe_stab = plain_wolfe_stab_*).
WOLFE_VARIANTS="${WOLFE_VARIANTS:-search plain plain_wolfe}"
FULL_GRAD_EVERY="${FULL_GRAD_EVERY:-10}"
SAVE_FINAL_PARAMS="${SAVE_FINAL_PARAMS:-0}"
# Loaded if present; otherwise brew trains a clean model and saves it here.
PRETRAIN_PATH="${PRETRAIN_PATH:-pretrain/${NET}-${DATASET}-cosine-90epoch.pt}"
BREW_ARGS="${BREW_ARGS:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
DRY_RUN="${DRY_RUN:-0}"

TAG="${NET}_${DATASET}_b${BUDGET}_e${EPS}"
DATA_ROOT="${DATA_ROOT:-data}"
POISON_DIR="${POISON_DIR:-${DATA_ROOT}/poison_cache/${TAG}}"
# Jobs that run at the same time append to different tables via TABLE_SUBDIR.
TABLE_DIR="${TABLE_DIR:-${DATA_ROOT}/tables/${TAG}${TABLE_SUBDIR:+/${TABLE_SUBDIR}}}"
SUMMARY_DIR="${SUMMARY_DIR:-results/theory/${TAG}_v${VSEED}}"
mkdir -p "${DATA_ROOT}" "${POISON_DIR}" "${TABLE_DIR}"

read -r -a RUN <<< "${RUNNER}"
read -r -a EXTRA <<< "${EXTRA_ARGS}"
read -r -a BREW <<< "${BREW_ARGS}"

execute() {
  printf '%q ' "$@"
  printf '\n'
  if [[ "${DRY_RUN}" != "1" ]]; then
    "$@"
  fi
}

common_args() {
  local poisonkey="$1"
  printf '%s\n' \
    --net "${NET}" --dataset "${DATASET}" --budget "${BUDGET}" --eps "${EPS}" \
    --poisonkey "${poisonkey}" --epochs "${EPOCHS}" \
    --poison_path "${POISON_DIR}/poison_pk${poisonkey}.pt" --table_path "${TABLE_DIR}/" \
    --deterministic
  if [[ -n "${BATCH_SIZE}" ]]; then
    printf '%s\n' --batch_size "${BATCH_SIZE}"
  fi
}

# run_condition NAME [ARGS...]
run_condition() {
  local condition="$1"
  shift
  local poisonkey
  for poisonkey in ${POISONKEYS}; do
    if [[ "${DRY_RUN}" != "1" && ! -e "${POISON_DIR}/poison_pk${poisonkey}.pt" ]]; then
      echo "Poison for key ${poisonkey} is not cached in ${POISON_DIR}. Run the brew stage first." >&2
      exit 1
    fi
    local save_final=()
    if [[ "${SAVE_FINAL_PARAMS}" == "1" ]]; then
      save_final=(--diag_save_final_params)
    fi
    local common
    mapfile -t common < <(common_args "${poisonkey}")
    execute "${RUN[@]}" brew_poison.py "${common[@]}" \
      --name "${condition}" --vruns "${VRUNS}" --vseed "${VSEED}" \
      --data_root "${DATA_ROOT}" \
      --diag_full_grad_every "${FULL_GRAD_EVERY}" \
      "${save_final[@]}" "${EXTRA[@]}" "$@"
  done
}

stage_brew() {
  local poisonkey
  for poisonkey in ${POISONKEYS}; do
    local common
    mapfile -t common < <(common_args "${poisonkey}")
    if [[ -e "${POISON_DIR}/poison_pk${poisonkey}.pt" ]]; then
      echo "[brew] poison key ${poisonkey} already cached"
      continue
    fi
    execute "${RUN[@]}" brew_poison.py "${common[@]}" --name "brew" --only_brew \
      --pretrain_path "${PRETRAIN_PATH}" "${BREW[@]}" "${EXTRA[@]}"
  done
}

stage_schedules() {
  local scheduler
  for scheduler in ${SCHEDULERS}; do
    run_condition "base_${scheduler}" --scheduler "${scheduler}" --lr "${LR}"
  done
  run_condition "base_constant" --scheduler none --lr "${CONSTANT_LR}"
}

# When the learning rate drops: one tenfold decrease, at different epochs.
stage_drop() {
  local epoch
  for epoch in ${DROP_EPOCHS}; do
    run_condition "drop${epoch}" --scheduler step --lr "${LR}" --step_milestones "${epoch}"
  done
}

# How the size of a constant learning rate sets the margin's level and spread.
stage_constgrid() {
  local lr
  for lr in ${CONST_LRS}; do
    run_condition "const${lr}" --scheduler none --lr "${lr}"
  done
}

# Whether lowering only the end of a constant learning rate settles the outcome.
stage_tail() {
  local epoch
  for epoch in ${TAIL_EPOCHS}; do
    run_condition "tail${TAIL_LR}_${epoch}" --scheduler step --lr "${TAIL_LR}" --step_milestones "${epoch}"
  done
}

# Whether stopping the decay above 0 makes the attack harder while clean training stays good.
stage_floor() {
  local floor
  for floor in ${FLOOR_LRS}; do
    run_condition "cosfloor${floor}" --scheduler cosine --lr "${LR}" --lr_min "${floor}"
  done
}

# Same cumulative learning rate, different shapes.
stage_mass() {
  local mass scheduler matched_lr
  for mass in ${TARGET_MASSES}; do
    while read -r scheduler matched_lr; do
      run_condition "mass${mass}_${scheduler}" --scheduler "${scheduler}" --lr "${matched_lr}"
    done < <("${RUN[@]}" scripts/lr_schedule_mass.py --schedulers "${MASS_SCHEDULERS// /,}" \
      --epochs "${EPOCHS}" --batch-size "${BATCH_SIZE:-128}" --target-mass-epochs "${mass}")
  done
}

stage_wolfe() {
  local scheduler
  for scheduler in ${SCHEDULERS}; do
    # The search as used for the ACML results.
    if [[ " ${WOLFE_VARIANTS} " == *" search "* ]]; then
      run_condition "wolfe_${scheduler}" --scheduler "${scheduler}" --lr "${LR}" \
        --wolfe "${WOLFE_C2}" "${WOLFE_C1}" --linesearch_epoch "${LINESEARCH_EPOCH}"
    fi
    # The applied step is the accepted one: no momentum, cap or smoothing.
    if [[ " ${WOLFE_VARIANTS} " == *" plain "* ]]; then
      run_condition "plain_${scheduler}" --scheduler "${scheduler}" --lr "${LR}" --optimizer sgd-basic
    fi
    if [[ " ${WOLFE_VARIANTS} " == *" plain_wolfe "* ]]; then
      run_condition "plain_wolfe_${scheduler}" --scheduler "${scheduler}" --lr "${LR}" --optimizer sgd-basic \
        --wolfe "${WOLFE_C2}" "${WOLFE_C1}" --linesearch_epoch "${LINESEARCH_EPOCH}" \
        --no-wolfe_stabilize --no-wolfe_scheduler_cap
    fi
    # No momentum, the accepted step capped by the schedule's learning rate (it may grow back up to it).
    if [[ " ${WOLFE_VARIANTS} " == *" plain_wolfe_cap "* ]]; then
      run_condition "plain_wolfe_cap_${scheduler}" --scheduler "${scheduler}" --lr "${LR}" --optimizer sgd-basic \
        --wolfe "${WOLFE_C2}" "${WOLFE_C1}" --linesearch_epoch "${LINESEARCH_EPOCH}" \
        --no-wolfe_stabilize
    fi
    # No momentum, with the cap and the smoothing of the default search (the learning rate never grows).
    if [[ " ${WOLFE_VARIANTS} " == *" plain_wolfe_stab "* ]]; then
      run_condition "plain_wolfe_stab_${scheduler}" --scheduler "${scheduler}" --lr "${LR}" --optimizer sgd-basic \
        --wolfe "${WOLFE_C2}" "${WOLFE_C1}" --linesearch_epoch "${LINESEARCH_EPOCH}"
    fi
  done
}

# When to hand a constant learning rate over to the Wolfe search. For each epoch E of SWITCH_EPOCHS:
# the search from epoch E, its placebo (same step sizes shuffled within each epoch), and the control
# that only divides the learning rate by 10 from epoch E (the same runs as the tail stage).
stage_switch() {
  local epoch
  for epoch in ${SWITCH_EPOCHS}; do
    # The search is active in epochs after --linesearch_epoch, so it starts in epoch E.
    run_condition "switch${CONSTANT_LR}_${epoch}" --scheduler none --lr "${CONSTANT_LR}" \
      --wolfe "${WOLFE_C2}" "${WOLFE_C1}" --linesearch_epoch "$((epoch - 1))"
    run_condition "switchplacebo${CONSTANT_LR}_${epoch}" --scheduler none --lr "${CONSTANT_LR}" \
      --lr_replay_condition "switch${CONSTANT_LR}_${epoch}" --lr_replay_mode epoch_shuffle
    run_condition "tail${CONSTANT_LR}_${epoch}" --scheduler step --lr "${CONSTANT_LR}" --step_milestones "${epoch}"
  done
}

# Other shapes of the schedule with peak LR: one triangular cycle (small, large, small) and
# cosine with warm restarts. Named shape_* so they do not collide with base_*.
stage_shapes() {
  local shape
  for shape in ${SHAPES}; do
    run_condition "shape_${shape}" --scheduler "${shape}" --lr "${LR}"
  done
}

# The LNA algorithm (Wolfe step when the search succeeds, fallback eta_j otherwise), without momentum and with
# weight decay WEIGHT_DECAY, so that the tested direction is the applied update. wf_base_* is the same schedule
# without the search.
stage_fallback() {
  local rule tag="${FALLBACK_SCHEDULER}_lr${LR}_e$((LINESEARCH_EPOCH + 1))_wd${WEIGHT_DECAY}" prefix=wf
  if [[ "${FALLBACK_OPTIMIZER}" == "sgd" ]]; then
    prefix=wfm
  fi
  local search=()
  if [[ "${FALLBACK_FINE}" != "0" ]]; then
    search=(--wolfe_grow_factor 1.25 --wolfe_shrink_factor 0.8 --wolfe_geometric_bisection
      --wolfe_max_alpha_factor 1e4 --wolfe_min_alpha_factor 1e-4 --wolfe_max_iters 200)
    tag="${tag}_fs"
  fi
  if [[ -n "${FALLBACK_SEARCH_RULE}" ]]; then
    search+=(--wolfe_rule "${FALLBACK_SEARCH_RULE}" --goldstein_c "${GOLDSTEIN_C}" --armijo_delta "${ARMIJO_DELTA}")
    tag="${tag}_r${FALLBACK_SEARCH_RULE}"
  fi
  if [[ -n "${FALLBACK_BOUNDS}" ]]; then
    local bounds_arr
    read -r -a bounds_arr <<< "${FALLBACK_BOUNDS}"
    search+=(--wolfe_bounds "${bounds_arr[0]}" "${bounds_arr[1]}")
    tag="${tag}_bd${bounds_arr[0]}-${bounds_arr[1]}"
  fi
  if [[ -n "${FALLBACK_RATIO_R}" ]]; then
    search+=(--wolfe_ratio_r "${FALLBACK_RATIO_R}")
    tag="${tag}_rr${FALLBACK_RATIO_R}"
  fi
  if [[ "${FALLBACK_ADV_EVAL}" == "1" ]]; then
    search+=(--wolfe_adv_eval)
    tag="${tag}_ev"
  fi
  if [[ -n "${FALLBACK_BAND}" ]]; then
    search+=(--wolfe_band "${FALLBACK_BAND}")
    tag="${tag}_band${FALLBACK_BAND}"
  fi
  if [[ "${FALLBACK_CLIP}" == "1" ]]; then
    search+=(--wolfe_fallback_clip)
    tag="${tag}_clip"
  fi
  local beta=()
  if [[ -n "${FALLBACK_BETA}" ]]; then
    beta=(--wolfe_fallback_beta "${FALLBACK_BETA}")
    tag="${tag}_b${FALLBACK_BETA}"
  fi
  if [[ -n "${FALLBACK_REPLAY}" ]]; then
    run_condition "${prefix}_placebo_of_${FALLBACK_REPLAY}" --scheduler "${FALLBACK_SCHEDULER}" --lr "${LR}" \
      --optimizer "${FALLBACK_OPTIMIZER}" --weight_decay "${WEIGHT_DECAY}" \
      --lr_replay_condition "${FALLBACK_REPLAY}" --lr_replay_mode epoch_shuffle
  fi
  if [[ "${FALLBACK_BASE}" != "0" ]]; then
    run_condition "${prefix}_base_${FALLBACK_SCHEDULER}_lr${LR}_wd${WEIGHT_DECAY}" --scheduler "${FALLBACK_SCHEDULER}" --lr "${LR}" \
      --optimizer "${FALLBACK_OPTIMIZER}" --weight_decay "${WEIGHT_DECAY}"
  fi
  for rule in ${FALLBACK_RULES}; do
    # FALLBACK_RULES=none runs only the run without the search (with FALLBACK_BASE=1).
    if [[ "${rule}" == "none" ]]; then
      continue
    fi
    local power=() name="${prefix}_${rule}_${tag}"
    if [[ "${rule}" == "invpow" || "${rule}" == "geometric" ]]; then
      power=(--wolfe_fallback_power "${FALLBACK_POWER}")
      name="${prefix}_${rule}${FALLBACK_POWER}_${tag}"
    fi
    run_condition "${name}" --scheduler "${FALLBACK_SCHEDULER}" --lr "${LR}" \
      --optimizer "${FALLBACK_OPTIMIZER}" --weight_decay "${WEIGHT_DECAY}" \
      --wolfe "${WOLFE_C2}" "${WOLFE_C1}" --linesearch_epoch "${LINESEARCH_EPOCH}" \
      --no-wolfe_stabilize --no-wolfe_scheduler_cap \
      --wolfe_fallback schedule --wolfe_fallback_rule "${rule}" "${beta[@]}" "${power[@]}" "${search[@]}"
  done
}

# Cosine with a low peak learning rate: progress made only at low learning rates.
stage_lowcos() {
  local lr
  for lr in ${LOWCOS_LRS}; do
    run_condition "lowcos${lr}" --scheduler cosine --lr "${lr}"
  done
}

# Same step-size values within each epoch as the Wolfe run, in a random order.
stage_placebo() {
  local scheduler
  for scheduler in ${SCHEDULERS}; do
    run_condition "placebo_${scheduler}" --scheduler "${scheduler}" --lr "${LR}" \
      --lr_replay_condition "wolfe_${scheduler}" --lr_replay_mode epoch_shuffle
  done
}

# Open-loop replay of the Wolfe step sizes, without the adversarial objective.
stage_replay() {
  local scheduler
  for scheduler in ${SCHEDULERS}; do
    local source="wolfe_${scheduler}"
    run_condition "replay_same_seed_${scheduler}" --scheduler "${scheduler}" --lr "${LR}" \
      --lr_replay_condition "${source}" --lr_replay_mode exact
    run_condition "replay_other_seed_${scheduler}" --scheduler "${scheduler}" --lr "${LR}" \
      --lr_replay_condition "${source}" --lr_replay_mode exact --lr_replay_run_offset 1
    run_condition "replay_epoch_mean_${scheduler}" --scheduler "${scheduler}" --lr "${LR}" \
      --lr_replay_condition "${source}" --lr_replay_mode epoch_mean --lr_replay_run_offset 1
  done
}

stage_index() {
  execute "${RUN[@]}" scripts/build_run_index.py "${DATA_ROOT}"
}

stage_summarize() {
  local batch_filter=()
  if [[ -n "${BATCH_SIZE}" ]]; then
    batch_filter=(--filter "batch_size=${BATCH_SIZE}")
  fi
  execute "${RUN[@]}" scripts/summarize_wolfe_diagnostics.py "${DATA_ROOT}" \
    --filter "net=${NET}" --filter "dataset=${DATASET}" --filter "budget=${BUDGET}" --filter "eps=${EPS}" \
    --filter "epochs=${EPOCHS}" --filter "vseed=${VSEED}" "${batch_filter[@]}" \
    --output-dir "${SUMMARY_DIR}"
}

if [[ $# -eq 0 ]]; then
  sed -n 2,9p "$0"
  exit 1
fi
for stage in "$@"; do
  case "${stage}" in
    brew) stage_brew ;;
    schedules) stage_schedules ;;
    mass) stage_mass ;;
    drop) stage_drop ;;
    constgrid) stage_constgrid ;;
    tail) stage_tail ;;
    floor) stage_floor ;;
    switch) stage_switch ;;
    shapes) stage_shapes ;;
    lowcos) stage_lowcos ;;
    fallback) stage_fallback ;;
    wolfe) stage_wolfe ;;
    placebo) stage_placebo ;;
    replay) stage_replay ;;
    index) stage_index ;;
    summarize) stage_summarize ;;
    all)
      stage_brew; stage_schedules; stage_mass; stage_wolfe
      stage_placebo; stage_replay; stage_index; stage_summarize
      ;;
    *) echo "Unknown stage: ${stage}" >&2; exit 1 ;;
  esac
done
