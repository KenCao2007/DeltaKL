#!/usr/bin/env bash
# Step 2 (mathematics only): choose the training states of freshly made precompute shards.
#
#   scripts/select_states.sh SETTING        -> $WORK/SETTING/state_select.json
#
# With the paper's downloaded shards this is not needed: data/train/state_select/ holds the paper's selections (this
# script reproduces them exactly from those shards).
set -euo pipefail
source "$(dirname "$0")/settings.sh" "$1"
[ "${KIND}" = maths ] || { echo "${SETTING}: Reasoning Gym states are not filtered"; exit 0; }
PRE="${PRECOMPUTE_ROOT:-${WORK}/${SETTING}/precompute}"
DIRS=()
for part in ${PRE_PARTS}; do
  IFS=: read -r name nsh num skip <<< "${part}"
  for s in $(seq 0 $((nsh - 1))); do DIRS+=("${PRE}/${name}${s}"); done
done
TOK=$(python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('${SOLVER}', 'tokenizer.json'))")
(cd "${REPO}" && python -m trusuco.train.select_states --precompute "$(IFS=,; echo "${DIRS[*]}")" --tokenizer "${TOK}" \
    --total "${SELECT_TOTAL}" --out "${WORK}/${SETTING}/state_select.json")
