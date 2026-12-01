#!/usr/bin/env bash
# Last job of experiment/enqueue_theory.sh: wait until the given jobs have ended, report those that
# did not succeed, then rebuild the index and the summary from every stored run.
#
# Usage: experiment/queue_summarize.sh LOG ID [ID ...]
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root}"
log="$1"
shift

# tsp -l columns: ID State Output E-Level ...
job_state() { "${root}/experiment/tq" -l | awk -v id="$1" '$1 == id { print $2, $4 }'; }

failed=()
for id in "$@"; do
  while true; do
    read -r state level <<< "$(job_state "${id}")"
    case "${state}" in
      queued | running | allocating) sleep 60 ;;
      *) break ;;
    esac
  done
  if [[ "${state}" != "finished" || "${level}" != "0" ]]; then
    failed+=("${id}:${state}")
  fi
done

mkdir -p "$(dirname "${log}")"
if [[ ${#failed[@]} -gt 0 ]]; then
  echo "Jobs that did not succeed: ${failed[*]}" | tee -a "${log}"
fi
exec "${root}/experiment/gpu_run.sh" "${log}" "${root}/experiment/docker_theory.sh" index summarize
