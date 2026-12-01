#!/usr/bin/env bash
# Run a command in a free slot of QUEUE_GPUS, and hold that slot until the command ends.
# Each GPU has SLOTS_PER_GPU slots (default 3): one run uses about 0.5 GB and half of the GPU.
# The command gets the GPU as GPU_DEVICE_ID and a container name as CONTAINER_NAME.
# Queued jobs call this; see experiment/enqueue_theory.sh.
#
# Usage: experiment/gpu_run.sh LOG COMMAND [ARGS ...]
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Only these GPUs may be used on this server.
ALLOWED_GPUS="6 7"
QUEUE_GPUS="${QUEUE_GPUS:-${ALLOWED_GPUS}}"
for gpu in ${QUEUE_GPUS}; do
  if [[ " ${ALLOWED_GPUS} " != *" ${gpu} "* ]]; then
    echo "GPU ${gpu} is not allowed. Allowed: ${ALLOWED_GPUS}." >&2
    exit 2
  fi
done

SLOTS_PER_GPU="${SLOTS_PER_GPU:-3}"

log="$1"
shift
mkdir -p "$(dirname "${log}")"
lock_dir="/tmp/cleanlabel-gpu-locks-$(id -u)"
mkdir -p "${lock_dir}"

stamp() { date '+%F %T'; }

# experiment/gpu_watch.sh writes the GPUs that are free for us to this file (absent: all of QUEUE_GPUS).
available_file="${lock_dir}/available_gpus"

while true; do
  gpus="${QUEUE_GPUS}"
  if [[ -f "${available_file}" ]]; then
    gpus=""
    for gpu in ${QUEUE_GPUS}; do
      if grep -qw "${gpu}" "${available_file}"; then gpus="${gpus} ${gpu}"; fi
    done
  fi
  for slot in $(seq 1 "${SLOTS_PER_GPU}"); do
  for gpu in ${gpus}; do
    exec {lock}>"${lock_dir}/gpu${gpu}-slot${slot}.lock"
    if flock -n "${lock}"; then
      export GPU_DEVICE_ID="${gpu}"
      export CONTAINER_NAME="cleanlabel-q-gpu${gpu}-$$"
      # Killing the job does not stop a container started by docker compose run.
      trap 'docker stop "${CONTAINER_NAME}" >/dev/null 2>&1 || true; echo "[$(stamp)] GPU ${gpu}: stopped" >> "${log}"; exit 143' TERM INT HUP
      echo "[$(stamp)] GPU ${gpu} slot ${slot}: $*" | tee -a "${log}"
      status=0
      "$@" >> "${log}" 2>&1 &
      wait $! || status=$?
      echo "[$(stamp)] GPU ${gpu}: exit ${status}" | tee -a "${log}"
      exit "${status}"
    fi
    exec {lock}>&-
  done
  done
  sleep 1
done
