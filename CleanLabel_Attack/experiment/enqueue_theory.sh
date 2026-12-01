#!/usr/bin/env bash
# Queue experiment/theory_diagnostics.sh stages on GPUs 6 and 7 with task spooler. Run this on the host.
#
# Usage: [POISONKEYS="..."] [VRUNS=...] [other settings] experiment/enqueue_theory.sh STAGE [STAGE ...]
#
# Each poison key and stage is one job. A key's stages run in the order given, each only after the
# previous one succeeded; different keys run side by side, QUEUE_SLOTS jobs at once (default 6, three per GPU). The settings are the
# environment variables of theory_diagnostics.sh, fixed when the jobs are queued. Unless SUMMARIZE=0,
# a last job rebuilds the index and the summary once the others have ended.
# Follow the queue with experiment/tq -l; each job also writes logs/queue/{time}_{stage}-pk{key}.log.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root}"

if [[ $# -eq 0 ]]; then
  sed -n 2,11p "$0"
  exit 1
fi
for stage in "$@"; do
  case "${stage}" in
    brew | schedules | mass | wolfe | placebo | replay | drop | constgrid | tail | floor | switch | shapes | lowcos | fallback) ;;
    *) echo "Cannot queue stage '${stage}' per key. index and summarize run in the last job." >&2; exit 1 ;;
  esac
done

default_keys="$(sed -n 's/^POISONKEYS="\${POISONKEYS:-\(.*\)}"$/\1/p' experiment/theory_diagnostics.sh)"
keys="${POISONKEYS:-${default_keys}}"

settings=()
for name in NET DATASET BUDGET EPS VRUNS VSEED EPOCHS BATCH_SIZE LR SCHEDULERS CONSTANT_LR DROP_EPOCHS CONST_LRS TAIL_LR TAIL_EPOCHS FLOOR_LRS SWITCH_EPOCHS LOWCOS_LRS \
  TARGET_MASSES MASS_SCHEDULERS WOLFE_C2 WOLFE_C1 WOLFE_VARIANTS SHAPES FALLBACK_RULES FALLBACK_POWER FALLBACK_BETA FALLBACK_SCHEDULER WEIGHT_DECAY FALLBACK_BASE FALLBACK_OPTIMIZER FALLBACK_FINE FALLBACK_SEARCH_RULE FALLBACK_BOUNDS FALLBACK_RATIO_R FALLBACK_CLIP FALLBACK_BAND FALLBACK_ADV_EVAL FALLBACK_REPLAY GOLDSTEIN_C ARMIJO_DELTA LINESEARCH_EPOCH FULL_GRAD_EVERY SAVE_FINAL_PARAMS \
  PRETRAIN_PATH BREW_ARGS EXTRA_ARGS DRY_RUN DATA_ROOT POISON_DIR SUMMARY_DIR QUEUE_GPUS; do
  if [[ -n "${!name+set}" ]]; then
    settings+=("${name}=${!name}")
  fi
done

tq="${root}/experiment/tq"
run="${root}/experiment/gpu_run.sh"
"${tq}" -S "${QUEUE_SLOTS:-6}" >/dev/null
stamp="$(date +%Y%m%d-%H%M%S)"

echo "settings: ${settings[*]:-(defaults)}"
ids=()
for key in ${keys}; do
  previous=""
  for stage in "$@"; do
    label="${stage}-pk${key}"
    after=()
    if [[ -n "${previous}" ]]; then
      after=(-D "${previous}")
    fi
    id="$("${tq}" "${after[@]}" -L "${label}" "${run}" "logs/queue/${stamp}_${label}.log" \
      env "${settings[@]}" POISONKEYS="${key}" TABLE_SUBDIR="pk${key}" "${root}/experiment/docker_theory.sh" "${stage}")"
    echo "queued ${id} ${label}"
    ids+=("${id}")
    previous="${id}"
  done
done

# Queued last, it starts only after every job above has started, so waiting holds no GPU from them.
if [[ "${SUMMARIZE:-1}" != "0" ]]; then
  id="$("${tq}" -L summarize env "${settings[@]}" "${root}/experiment/queue_summarize.sh" \
    "logs/queue/${stamp}_summarize.log" "${ids[@]}")"
  echo "queued ${id} summarize (after ${ids[*]})"
fi
