#!/usr/bin/env bash
# Wait until nobody else uses our GPUs, then set them to the DEFAULT compute mode (so three runs fit on each)
# and open them to the queue (experiment/gpu_run.sh reads available_gpus). Another user's running job is never
# touched: a GPU is opened only when it has no compute process at all. When the queue is empty again, the
# GPUs we opened go back to EXCLUSIVE_PROCESS, the mode the other user had set.
#
# Polls every 2 seconds. Usage: nohup setsid experiment/gpu_watch.sh >> logs/gpu_watch.log 2>&1 &
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
lock_dir="/tmp/cleanlabel-gpu-locks-$(id -u)"; mkdir -p "${lock_dir}"
available="${lock_dir}/available_gpus"; touch "${available}"
# docker GPU id -> UUID (docker id 6 is host index 7 on this machine; we always address GPUs by UUID).
declare -A UUID=([6]="GPU-fed61f6c-f856-e1ff-4705-539a72e61848" [7]="GPU-0388c595-fb53-1000-e6c3-b226f77b8a21")
stamp() { date '+%F %T'; }
# One idle helper container per GPU, kept running so that the mode can be changed at once (docker exec).
# It never initializes CUDA, so it holds no compute context and does not occupy the GPU.
helper() { echo "cleanlabel-gpuhelper-$1"; }
start_helper() {
  docker inspect "$(helper "$1")" >/dev/null 2>&1 && return
  # Changing the compute mode needs CAP_SYS_ADMIN, which docker does not grant by default (root alone is not enough).
  docker run -d --rm --name "$(helper "$1")" --user 0:0 --cap-add SYS_ADMIN --gpus "device=${UUID[$1]}" \
    --entrypoint sleep poison infinity >/dev/null
}
in_container() {  # docker GPU id, command
  start_helper "$1"
  docker exec "$(helper "$1")" sh -c "$2" 2>&1
}
for gpu in 6 7; do start_helper "${gpu}"; done
echo "[$(date '+%F %T')] helpers: $(docker ps --format '{{.Names}}' | grep -c cleanlabel-gpuhelper)"
opened=""
while true; do
  for gpu in 6 7; do
    grep -qw "${gpu}" "${available}" && continue
    procs=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -c "${UUID[$gpu]}")
    # Open a GPU only when it has no compute process and nobody holds our lock of it (another user's supervisor
    # holds gpu{N}.lock between its runs; changing the mode in such a gap would change their setup).
    if [[ "${procs}" == "0" ]] && flock -n "${lock_dir}/gpu${gpu}.lock" true; then
      echo "[$(stamp)] GPU ${gpu} (${UUID[$gpu]}) has no compute process; setting DEFAULT"
      in_container "${gpu}" 'nvidia-smi -i 0 -c DEFAULT; nvidia-smi --query-gpu=compute_mode --format=csv,noheader'
      mode=$(nvidia-smi --query-gpu=uuid,compute_mode --format=csv,noheader | grep "${UUID[$gpu]}" | cut -d, -f2 | tr -d ' ')
      echo "[$(stamp)] GPU ${gpu} mode now: ${mode}"
      echo "${gpu}" >> "${available}"; opened="${opened} ${gpu}"
      echo "[$(stamp)] GPU ${gpu} opened to the queue (available: $(tr '\n' ' ' < "${available}"))"
    fi
  done
  # Everything opened and the queue drained: give the GPUs back in the mode we found them.
  # The queue counts as empty only when the listing itself succeeded (a failed listing printed nothing once).
  listing=$(./experiment/tq -l 2>/dev/null); listed=$?
  if [[ -n "${opened}" && ${listed} -eq 0 ]] && grep -q '^ID' <<< "${listing}" \
      && ! awk 'NR>1 && ($2=="queued" || $2=="running")' <<< "${listing}" | grep -q .; then
    for gpu in ${opened}; do
      echo "[$(stamp)] queue empty; GPU ${gpu} back to EXCLUSIVE_PROCESS"
      in_container "${gpu}" 'nvidia-smi -i 0 -c EXCLUSIVE_PROCESS'
    done
    for gpu in 6 7; do docker stop "$(helper "${gpu}")" >/dev/null 2>&1; done
    : > "${available}"; echo "[$(stamp)] done"; exit 0
  fi
  sleep 2
done
