#!/usr/bin/env bash
# Queue the remaining experiments of the LNA paper (setting B: Nesterov 0.9, weight decay 5e-4, LR 0.05,
# augmentation on). L_adv of the search is in train mode (BatchNorm statistics of the target image) unless
# MODE=eval. Run on the host; jobs run six at once on GPUs 6 and 7.
#
# Usage: experiment/enqueue_lna_final.sh PART [PART ...]   (or all)
#   k0        start of the search at epochs 10 and 35: AB + beta/j and always-fallback beta/j, 10 targets
#   k0a       start of the search at epochs 10 and 35: backtracking Armijo + beta/sqrt(j), 10 targets
#   k0w       start of the search at epochs 10 and 35: bounded Wolfe + beta/sqrt(j), 10 targets
#   keys      the 14 other cached CIFAR-10 targets: no search, AB + beta/j, always-fallback beta/j
#   strength  stronger poisons (budget 5%, 10%; eps 32) for targets 20058, 646: no search, AB + beta/j
#   cifar100  CIFAR-100, 8 targets: no search, AB + beta/j, always-fallback beta/j
#   rules     other acceptance rules with beta/j, all with steps in [1e-6, 0.05]: SW, AW, BW, BG, 10 targets
#   main      10 targets: AB + {beta/j^0.7, beta/sqrt(j), const}, unbounded W + {beta/j, beta/j^0.7} (do not use: no upper bound), second seed of AB + beta/j
#   pmix      pmix poisons (keys 0-8): no search, AB + {beta/j, beta/j^0.7}
#   fallback10  the ten fallback schedules x {Armijo, Wolfe, Goldstein, no search}, 10 targets (finished runs are skipped)
#   seeds     runs 1-3 (VRUNS=4) of the ten conditions of the convergence section: {AB, bounded Wolfe} x {0, beta/j, beta/j^0.7, beta/sqrt(j), const}, 10 targets; stored runs are reused
#   placebo   placebos (shuffled learning rates of AB + beta/j) for k0 and cifar100; queue after those finish
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root}"
[[ $# -eq 0 ]] && { sed -n 2,14p "$0"; exit 1; }

K10="20058 646 95982 94299 92835 94004 59929 76222 27573 28045"
K14="1724 24750 42167 44215 53022 66091 66313 68340 75326 83288 84815 859 90125 99629"
K100="20058 59929 646 76222 92835 94004 94299 95982"
AB=(FALLBACK_SEARCH_RULE=armijo FALLBACK_BOUNDS="1e-8 0.05" FALLBACK_RATIO_R=0.01)
common=(SUMMARIZE=0 VRUNS=1 FULL_GRAD_EVERY=0 FALLBACK_SCHEDULER=none FALLBACK_OPTIMIZER=sgd WEIGHT_DECAY=5e-4 LR=0.05)
MODE="${MODE:-train}"
ADV=(); SUFFIX=""
if [[ "${MODE}" == eval ]]; then ADV=(FALLBACK_ADV_EVAL=1); SUFFIX="_ev"; fi
SRC_AB=wfm_inv_none_lr0.05_e%s_wd5e-4_fs_rarmijo_bd1e-8-0.05_rr0.01${SUFFIX}

q() { env "${common[@]}" "$@" "${root}/experiment/enqueue_theory.sh" fallback | awk '/^queued/{print $2}'; }
base() { q FALLBACK_RULES=none FALLBACK_BASE=1 "$@"; }
ab() { local k0=$1; shift; q LINESEARCH_EPOCH=$((k0 - 1)) FALLBACK_BASE=0 FALLBACK_RULES=inv "${ADV[@]}" "${AB[@]}" "$@"; }
never() { local k0=$1; shift; q LINESEARCH_EPOCH=$((k0 - 1)) FALLBACK_BASE=0 FALLBACK_RULES=inv "${ADV[@]}" FALLBACK_SEARCH_RULE=never "$@"; }
placebo() { local k0=$1; shift; q FALLBACK_BASE=0 FALLBACK_RULES=none FALLBACK_REPLAY="$(printf "${SRC_AB}" "${k0}")" "$@"; }

P10=(DATA_ROOT=data_lnaB_ev POISON_DIR=data/poison_cache/ResNet18_CIFAR10_b0.01_e16)

part_k0() { for k0 in 10 35; do ab ${k0} "${P10[@]}" POISONKEYS="${K10}"; never ${k0} "${P10[@]}" POISONKEYS="${K10}"; done; }
# Backtracking Armijo with the same fallback as k0w, so the two rules can be compared at each k0.
part_k0a() {
  local k0
  for k0 in 10 35; do
    q LINESEARCH_EPOCH=$((k0 - 1)) FALLBACK_BASE=0 FALLBACK_RULES=invsqrt "${ADV[@]}" "${P10[@]}" POISONKEYS="${K10}" "${AB[@]}"
  done
}
# The condition closest to the corollary at k0=25 (most runs with s < q): bounded Wolfe + beta/sqrt(j).
part_k0w() {
  local k0
  for k0 in 10 35; do
    q LINESEARCH_EPOCH=$((k0 - 1)) FALLBACK_BASE=0 FALLBACK_RULES=invsqrt "${ADV[@]}" "${P10[@]}" POISONKEYS="${K10}" \
      FALLBACK_SEARCH_RULE=weak FALLBACK_BOUNDS="1e-6 0.05"
  done
}
part_keys() { base "${P10[@]}" POISONKEYS="${K14}"; ab 25 "${P10[@]}" POISONKEYS="${K14}"; never 25 "${P10[@]}" POISONKEYS="${K14}"; }
part_strength() {
  local spec budget eps
  local restarts
  # The cached poisons of budget 5% and 10% were brewed with 2 restarts (the cache check compares it).
  for spec in "0.05 16 2" "0.1 16 2" "0.01 32 8"; do
    read -r budget eps restarts <<< "${spec}"
    local s=(DATA_ROOT=data_lnaB_ev_strength BUDGET=${budget} EPS=${eps} POISON_DIR=data/poison_cache/ResNet18_CIFAR10_b${budget}_e${eps} POISONKEYS="20058 646" EXTRA_ARGS="--restarts ${restarts}")
    base "${s[@]}"; ab 25 "${s[@]}"
  done
}
P100=(DATA_ROOT=data_lnaB_ev_c100 DATASET=CIFAR100 POISON_DIR=data/poison_cache/ResNet18_CIFAR100_b0.01_e16 POISONKEYS="${K100}")
part_cifar100() { base "${P100[@]}"; ab 25 "${P100[@]}"; never 25 "${P100[@]}"; }
part_rules() {
  local r=(LINESEARCH_EPOCH=24 FALLBACK_BASE=0 FALLBACK_RULES=inv "${ADV[@]}" "${P10[@]}" POISONKEYS="${K10}")
  # Every search has an upper bound on the step (no unbounded line search); the lower end is nearly 0.
  q "${r[@]}" FALLBACK_SEARCH_RULE=strong FALLBACK_BOUNDS="1e-6 0.05"
  q "${r[@]}" FALLBACK_SEARCH_RULE=armijo_bounded FALLBACK_BOUNDS="1e-6 0.05" FALLBACK_RATIO_R=0.01
  q "${r[@]}" FALLBACK_SEARCH_RULE=weak FALLBACK_BOUNDS="1e-6 0.05"
  q "${r[@]}" FALLBACK_SEARCH_RULE=goldstein FALLBACK_BOUNDS="1e-6 0.05"
}
part_main() {
  local s=(LINESEARCH_EPOCH=24 FALLBACK_BASE=0 "${ADV[@]}" "${P10[@]}" POISONKEYS="${K10}" FALLBACK_POWER=0.7)
  q "${s[@]}" FALLBACK_RULES=invpow "${AB[@]}"
  q "${s[@]}" FALLBACK_RULES=invsqrt "${AB[@]}"
  q "${s[@]}" FALLBACK_RULES=const "${AB[@]}"
  q "${s[@]}" FALLBACK_RULES=inv
  q "${s[@]}" FALLBACK_RULES=invpow
  ab 25 "${P10[@]}" POISONKEYS="${K10}" VRUNS=2
}
part_pmix() {
  local s=(DATA_ROOT=data_lnaB_pmix POISON_DIR=data/poison_cache_pmix/ResNet18_CIFAR10_b0.01_e16 POISONKEYS="0 1 2 3 4 5 6 7 8")
  base "${s[@]}"; ab 25 "${s[@]}"
  q LINESEARCH_EPOCH=24 FALLBACK_BASE=0 "${ADV[@]}" "${s[@]}" FALLBACK_RULES=invpow FALLBACK_POWER=0.7 "${AB[@]}"
}
# The ten fallback learning rates of the corollary (a)-(i), with q = 1, 0.7, 0.5 for beta/j^q:
# zero, geometric (rho 0.999), inv, invpow 0.7, invsqrt, const, previous, step, linear, cosine.
# fallback10: the missing ones for Armijo (backtracking, cap 0.05), Wolfe and Goldstein (interval [1e-6, 0.05]),
# and the same schedules without search (rule never). Existing runs are skipped by the run store.
part_fallback10() {
  local s=(LINESEARCH_EPOCH=24 FALLBACK_BASE=0 "${ADV[@]}" "${P10[@]}" POISONKEYS="${K10}")
  local pat
  for pat in zero geometric inv invpow invsqrt const previous step linear cosine; do
    local pw=(); [[ ${pat} == invpow ]] && pw=(FALLBACK_POWER=0.7); [[ ${pat} == geometric ]] && pw=(FALLBACK_POWER=0.999)
    q "${s[@]}" FALLBACK_RULES=${pat} "${pw[@]}" "${AB[@]}"
    q "${s[@]}" FALLBACK_RULES=${pat} "${pw[@]}" FALLBACK_SEARCH_RULE=weak FALLBACK_BOUNDS="1e-6 0.05"
    q "${s[@]}" FALLBACK_RULES=${pat} "${pw[@]}" FALLBACK_SEARCH_RULE=goldstein FALLBACK_BOUNDS="1e-6 0.05"
    q "${s[@]}" FALLBACK_RULES=${pat} "${pw[@]}" FALLBACK_SEARCH_RULE=never
  done
}
# Four runs per target for the convergence section. Run 0 (and run 1 of AB + beta/j) are stored and loaded, not repeated.
part_seeds() {
  local s=(LINESEARCH_EPOCH=24 FALLBACK_BASE=0 "${ADV[@]}" "${P10[@]}" POISONKEYS="${K10}" VRUNS=4)
  local pat
  for pat in zero inv invpow invsqrt const; do
    local pw=(); [[ ${pat} == invpow ]] && pw=(FALLBACK_POWER=0.7)
    q "${s[@]}" FALLBACK_RULES=${pat} "${pw[@]}" "${AB[@]}"
    q "${s[@]}" FALLBACK_RULES=${pat} "${pw[@]}" FALLBACK_SEARCH_RULE=weak FALLBACK_BOUNDS="1e-6 0.05"
  done
}
part_placebo() {
  for k0 in 10 25 35; do placebo ${k0} "${P10[@]}" POISONKEYS="${K10}"; done
  placebo 25 "${P10[@]}" POISONKEYS="${K10}" VRUNS=2
  placebo 25 "${P100[@]}"
}

parts=("$@"); [[ "${parts[0]}" == all ]] && parts=(main pmix k0 keys strength cifar100 rules)
for p in "${parts[@]}"; do "part_${p}"; done
