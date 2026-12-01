#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export POISONKEYS="${POISONKEYS:-1 2 3}"
export SCHEDULERS="${SCHEDULERS:-cosine linear step reduce_on_plateau}"

"${SCRIPT_DIR}/collect_scheduler_alignment_data.sh"
