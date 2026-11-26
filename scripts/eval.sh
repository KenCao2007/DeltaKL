#!/usr/bin/env bash
# Step 4: multi-round evaluation, avg@32 (evaluation environment: vLLM 0.19, one GPU per shard; the paper used H100 80GB).
#
#   TRAINED=DIR_OR_HUB_ID scripts/eval.sh SETTING main [SHARD]   # Base, Trained, Delethink and RC, paired in one job
#   scripts/eval.sh SETTING single [SHARD]                       # Single (vanilla reasoning), a job of its own
#   scripts/eval.sh SETTING copy [SHARD]                         # Copy (tail only), the control of Section 5.1
#
# Without SHARD every shard runs in turn; the paper ran the shards in parallel (one GPU each). The seeds and shard counts
# are the paper's, so every run (problem, sample) gets the paper's per-run seed; vLLM numerics still differ across
# hardware and batch composition, so rollouts are not token-identical, only statistically equivalent.
# Each run goes to 128k solver tokens with a forced answer at every multiple of 8192; Table 1 is read at 32k
# (scripts/score.sh). For Table 1 alone, BUDGET=32768 cuts the cost about fourfold (RC: rc:2 instead of rc:8).
#
# SAVE_SEGMENTS=1 also stores every round's text (needed for the trajectory analyses, not for Table 1); EVAL_EXTRA is
# appended to the command line (e.g. "--num-problems 2 --k 2" for a smoke test).
# Output: $WORK/SETTING/eval/GROUP/shard_<i>/{rollouts.jsonl.gz,summary.json,config.json}
set -euo pipefail
source "$(dirname "$0")/settings.sh" "$1"
GROUP="${2:?group: main | single | copy}"; ONLY="${3:-}"
case "${GROUP}" in
  main)
    TRAINED="${TRAINED:?set TRAINED to the trained summariser (a local hf/step_80 dir or its Hub id, see README)}"
    ARGS="${EVAL_MAIN}"
    ARMS="base=${SUMMARISER}:${MODE} trained=${TRAINED}@${SUMMARISER}:${MODE} ${ARMS_MAIN}" ;;
  single) ARGS="${EVAL_SINGLE}"; ARMS="single" ;;
  copy)   ARGS="${EVAL_MAIN}";   ARMS="copy=copy_append" ;;
  *) echo "unknown group ${GROUP}" >&2; exit 1 ;;
esac
if [ -n "${BUDGET:-}" ]; then
  ARGS="$(sed -E "s/--budget [0-9]+/--budget ${BUDGET}/" <<< "${ARGS}")"
  ARMS="$(sed -E "s/rc=rc:8/rc=rc:$((BUDGET / 16384))/" <<< "${ARMS}")"
fi
NSH="$(grep -oE -- '--nshards [0-9]+' <<< "${ARGS}" | cut -d' ' -f2)"
for s in $(seq 0 $((NSH - 1))); do
  [ -n "${ONLY}" ] && [ "${ONLY}" != "${s}" ] && continue
  out="${WORK}/${SETTING}/eval/${GROUP}/shard_${s}"
  if [ -f "${out}/rollouts.jsonl.gz" ]; then echo "done already: ${out}"; continue; fi
  # --ckpt: an interrupted shard resumes from its last finished round
  (cd "${REPO}" && python -m trusuco.eval_rounds --out "${out}" --datasets ${EVAL_DATA} ${ARGS} ${EVAL_COMMON} \
      --shard "${s}" --arms ${ARMS} ${SAVE_SEGMENTS:+--save-segments} ${EVAL_EXTRA:-})
done
