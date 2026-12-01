#!/usr/bin/env bash
# Queue the experiments of docs/lr_experiment_plan.md in order of priority. Run this on the host.
#
# Usage: experiment/enqueue_lna.sh PRIORITY [PRIORITY ...]   (1 to 5, or all)
#   1  mu measurement: runs without the search, learning rate beta, with and without poison
#   2  effect of beta: W and AB x const and beta/j x every beta x every k0
#   3  shape of the rate: the other fallback patterns, beta 0.05
#   4  acceptance rules: the other rules, fallback beta/j, beta 0.05
#   5  without poison: W and AB x const and beta/j, beta 0.05
#
# Setting A (no momentum, no weight decay) throughout. Before k0 the learning rate is beta; from k0 on
# it is the accepted step, or the fallback eta_j of beta. One job per target and condition; the jobs
# run in the order queued, six at once. PRINT_ONLY=1 prints the conditions instead of queueing them. Runs with poison go to data_lna, without poison to data_lna_clean.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root}"

if [[ $# -eq 0 ]]; then
  sed -n 2,14p "$0"
  exit 1
fi

KEYS="20058 646 95982 94299 92835 94004 59929 76222 27573 28045"
BETAS="0.01 0.05 0.1 0.2"
BETA_MAIN="0.05"
# Searches start at epochs 0, 25 and 35: LINESEARCH_EPOCH is the epoch before the first search.
LINESEARCH_EPOCHS="-1 24 34"
MU_EPOCHS="0 5 10 15 20 25 30 35 39"
TAG="ResNet18_CIFAR10_b0.01_e16"
POISON="data/poison_cache/${TAG}"
CLEAN="data_fullgrad_clean/poison_cache/${TAG}"

common=(SUMMARIZE=0 VRUNS=1 FULL_GRAD_EVERY=0 FALLBACK_OPTIMIZER=sgd-basic WEIGHT_DECAY=0 FALLBACK_SCHEDULER=none
  POISONKEYS="${KEYS}")

poisoned=(DATA_ROOT=data_lna POISON_DIR="${POISON}")
clean=(DATA_ROOT=data_lna_clean POISON_DIR="${CLEAN}")

queue() {
  if [[ "${PRINT_ONLY:-0}" == "1" ]]; then
    echo "$*"
    return
  fi
  env "${common[@]}" "$@" "${root}/experiment/enqueue_theory.sh" fallback | grep -v '^queued' || true
}

# Rule W: the weak Wolfe search of the stage. Rule AB: backtracking Armijo from beta, ||d|| >= 0.01 ||g||.
search() {  # data, beta, linesearch epoch, rule (W or AB), fallback pattern
  local rule_settings=()
  if [[ "$4" == "AB" ]]; then
    rule_settings=(FALLBACK_SEARCH_RULE=armijo FALLBACK_BOUNDS="1e-8 $2" FALLBACK_RATIO_R=0.01)
  fi
  queue "${!1}" LR="$2" LINESEARCH_EPOCH="$3" FALLBACK_BASE=0 FALLBACK_RULES="$5" "${rule_settings[@]}"
}

priority_1() {
  local data beta
  for data in "poisoned[@]" "clean[@]"; do
    for beta in ${BETAS}; do
      queue "${!data}" LR="${beta}" FALLBACK_RULES=none FALLBACK_BASE=1 \
        EXTRA_ARGS="--diag_mu_epochs ${MU_EPOCHS} --diag_mu_batches 128"
    done
  done
}

priority_2() {
  local k0 beta rule pattern
  for k0 in ${LINESEARCH_EPOCHS}; do
    for beta in ${BETAS}; do
      for rule in W AB; do
        for pattern in inv const; do
          search poisoned[@] "${beta}" "${k0}" "${rule}" "${pattern}"
        done
      done
    done
  done
}

priority_3() {
  local k0 rule pattern
  for k0 in ${LINESEARCH_EPOCHS}; do
    for rule in W AB; do
      for pattern in invsqrt linear cosine zero; do
        search poisoned[@] "${BETA_MAIN}" "${k0}" "${rule}" "${pattern}"
      done
    done
  done
}

priority_4() {
  local k0 low
  low="$(python3 -c "print(${BETA_MAIN} / 10)")"
  for k0 in ${LINESEARCH_EPOCHS}; do
    local base=("${poisoned[@]}" LR="${BETA_MAIN}" LINESEARCH_EPOCH="${k0}" FALLBACK_BASE=0 FALLBACK_RULES=inv)
    queue "${base[@]}" FALLBACK_SEARCH_RULE=strong                                    # SW
    queue "${base[@]}" FALLBACK_SEARCH_RULE=goldstein                                 # G
    queue "${base[@]}" FALLBACK_SEARCH_RULE=armijo FALLBACK_BOUNDS="1e-8 ${BETA_MAIN}"  # AB without the ratio test
    queue "${base[@]}" FALLBACK_SEARCH_RULE=armijo_bounded FALLBACK_BOUNDS="${low} ${BETA_MAIN}" FALLBACK_RATIO_R=0.01  # AW
    queue "${base[@]}" FALLBACK_SEARCH_RULE=weak FALLBACK_BOUNDS="${low} ${BETA_MAIN}"      # BW
    queue "${base[@]}" FALLBACK_SEARCH_RULE=goldstein FALLBACK_BOUNDS="${low} ${BETA_MAIN}" # BG
  done
}

priority_5() {
  local k0 rule pattern
  for k0 in ${LINESEARCH_EPOCHS}; do
    for rule in W AB; do
      for pattern in inv const; do
        search clean[@] "${BETA_MAIN}" "${k0}" "${rule}" "${pattern}"
      done
    done
  done
}

for priority in "$@"; do
  if [[ "${priority}" == "all" ]]; then
    set -- 1 2 3 4 5
    for each in "$@"; do "priority_${each}"; done
    break
  fi
  "priority_${priority}"
done
"${root}/experiment/tq" -l | awk '$2 == "queued"' | wc -l | xargs echo "jobs queued:"
