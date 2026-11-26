#!/usr/bin/env bash
# Step 1: first-round states and BC probes for a setting (evaluation environment: vLLM 0.19, one GPU per shard).
#
#   scripts/precompute.sh SETTING                 # every shard, one after another
#   scripts/precompute.sh SETTING PART SHARD      # one shard, e.g. `maths_q4b dsr4bprepx 2` (run shards in parallel)
#
# Output: $WORK/SETTING/precompute/<part><shard>/{states.jsonl.gz,probes.npz,meta.json}
# The paper's shards can be downloaded instead (README), which skips this step.
set -euo pipefail
source "$(dirname "$0")/settings.sh" "$1"
ONLY_PART="${2:-}"; ONLY_SHARD="${3:-}"
COMMON="--chunk 4096 --keep 128 --budget 512 --kp 8 --probe-len 1024 --seed 777"
[ "${KIND}" = maths ] && COMMON+=" --exclude ${REPO}/data/train/deepscaler_excluded_ids.json --eval-n 1000"
for part in ${PRE_PARTS}; do
  IFS=: read -r name nsh num skip <<< "${part}"
  [ -n "${ONLY_PART}" ] && [ "${ONLY_PART}" != "${name}" ] && continue
  for s in $(seq 0 $((nsh - 1))); do
    [ -n "${ONLY_SHARD}" ] && [ "${ONLY_SHARD}" != "${s}" ] && continue
    out="${WORK}/${SETTING}/precompute/${name}${s}"
    if [ -f "${out}/meta.json" ]; then echo "done already: ${out}"; continue; fi
    (cd "${REPO}" && python -m trusuco.train.precompute --out "${out}" ${PRE_ARGS} ${COMMON} \
        --num-problems "${num}" --skip "${skip}" --nshards "${nsh}" --shard "${s}")
  done
done
