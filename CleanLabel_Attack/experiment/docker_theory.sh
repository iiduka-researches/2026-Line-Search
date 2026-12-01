#!/usr/bin/env bash
# Run experiment/theory_diagnostics.sh in the poison container. Run this on the host.
#
# Usage: [BUDGET=0.01 ...] experiment/docker_theory.sh STAGE [STAGE ...]
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# compose.yaml requires both of these; these experiments use neither.
touch .env
export SSH_AUTH_SOCK="${SSH_AUTH_SOCK:-/dev/null}"

# Only this directory is mounted, so the container cannot see the repository.
RUN_GIT_COMMIT="$(git rev-parse HEAD)"
RUN_GIT_DIRTY="$(git status --porcelain --untracked-files=no | wc -l)"
export RUN_GIT_COMMIT RUN_GIT_DIRTY

environment=(-e RUN_GIT_COMMIT -e RUN_GIT_DIRTY)
for name in NET DATASET BUDGET EPS POISONKEYS VRUNS VSEED EPOCHS BATCH_SIZE LR SCHEDULERS CONSTANT_LR DROP_EPOCHS CONST_LRS TAIL_LR TAIL_EPOCHS FLOOR_LRS \
  TARGET_MASSES MASS_SCHEDULERS WOLFE_C2 WOLFE_C1 WOLFE_VARIANTS SHAPES FALLBACK_RULES FALLBACK_POWER FALLBACK_BETA FALLBACK_SCHEDULER WEIGHT_DECAY FALLBACK_BASE FALLBACK_OPTIMIZER FALLBACK_FINE FALLBACK_SEARCH_RULE FALLBACK_BOUNDS FALLBACK_RATIO_R FALLBACK_CLIP FALLBACK_BAND FALLBACK_ADV_EVAL FALLBACK_REPLAY GOLDSTEIN_C ARMIJO_DELTA LINESEARCH_EPOCH FULL_GRAD_EVERY SAVE_FINAL_PARAMS \
  PRETRAIN_PATH BREW_ARGS EXTRA_ARGS DRY_RUN DATA_ROOT POISON_DIR TABLE_DIR TABLE_SUBDIR SUMMARY_DIR RUNNER; do
  if [[ -n "${!name+set}" ]]; then
    environment+=(-e "${name}")
  fi
done

# A name lets experiment/gpu_run.sh stop the container when its job is killed.
container=()
if [[ -n "${CONTAINER_NAME:-}" ]]; then
  container=(--name "${CONTAINER_NAME}")
fi

exec docker compose run --rm -T "${container[@]}" "${environment[@]}" poison bash experiment/theory_diagnostics.sh "$@"
