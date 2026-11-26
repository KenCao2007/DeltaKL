#!/usr/bin/env bash
# Step 5: grade every run and print the setting's rows of Table 1 (scoring environment: requirements/score.txt, CPU).
#
#   scripts/score.sh SETTING [BUDGET]      # BUDGET defaults to 32768 (Table 1); any multiple of 8192 up to 131072 works
#
# Mathematics: integer answers compared as integers (AIME, BeyondAIME), HMMT with math-verify; Reasoning Gym: the
# task's own verifier. A run that has not ended by the budget is scored on its forced answer (Table 1's accuracy); the
# strict variant (unfinished = wrong, Figure 6) is printed by `python -m trusuco.score.final_table` without --lenient.
set -euo pipefail
source "$(dirname "$0")/settings.sh" "$1"
B="${2:-32768}"
E="${WORK}/${SETTING}/eval"
DATA_ARGS=(); [ "${KIND}" = rg ] && DATA_ARGS=(--data ${EVAL_DATA})
for g in main single; do
  [ -d "${E}/${g}" ] || { echo "missing ${E}/${g} (scripts/eval.sh ${SETTING} ${g})" >&2; exit 1; }
  (cd "${REPO}" && python -m trusuco.score.grid_scores --kind "${KIND}" "${DATA_ARGS[@]}" --rows "${E}/rows_${g}.jsonl" \
      "${E}/${g}"/shard_* > "${E}/grid_${g}.txt")
done
TABLE=(--kind "${KIND}" --budget "${B}" --arm single=Single --arm base=Base --arm rc=RC --arm delethink=Delethink
       --arm trained=Trained --delta-vs single base --lenient)
cd "${REPO}"
if [ "${KIND}" = maths ]; then
  for grp in AIME BeyondAIME HMMT; do
    echo "== ${SETTING} ${grp}, budget ${B}"
    python -m trusuco.score.final_table "${E}/rows_main.jsonl" "${E}/rows_single.jsonl" "${TABLE[@]}" --group "${grp}"
  done
fi
echo "== ${SETTING} all problems, budget ${B}"
python -m trusuco.score.final_table "${E}/rows_main.jsonl" "${E}/rows_single.jsonl" "${TABLE[@]}"
