#!/usr/bin/env bash
# Step 3: GRPO on the summariser against the frozen solver's BC reward (training environment: docker/train.Dockerfile,
# verl 083da9a, vLLM 0.8.5.post1). The paper's runs: H100 80GB, 4B summariser on 3 GPUs (2 for verl, 1 for the
# scorer), 1.7B summariser on 2 GPUs (1 + 1).
#
#   scripts/train.sh SETTING
#
# Inputs: precompute shards in $PRECOMPUTE_ROOT (default $WORK/SETTING/precompute; for the paper's own shards point it at
# the downloaded copy) and, for mathematics, the state selection $KEEP_ROWS (default: $WORK/SETTING/state_select.json if
# present, else the paper's selection in data/train/state_select/, which fits only the paper's shards).
# Output: $OUT (default $WORK/SETTING/train): checkpoints/ (verl, resumable), hf/step_80 (the summariser used in the paper),
# samples.jsonl (every scored summary with its reward).
set -euo pipefail
source "$(dirname "$0")/settings.sh" "$1"
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${REPO}${PYTHONPATH:+:${PYTHONPATH}}"

PRE="${PRECOMPUTE_ROOT:-${WORK}/${SETTING}/precompute}"
DIRS=()
for part in ${PRE_PARTS}; do
  IFS=: read -r name nsh num skip <<< "${part}"
  for s in $(seq 0 $((nsh - 1))); do DIRS+=("${PRE}/${name}${s}"); done
done
PRECOMPUTE="$(IFS=,; echo "${DIRS[*]}")"
if [ "${KIND}" = maths ]; then
  if [ -z "${KEEP_ROWS_OVERRIDE:-}" ] && [ -f "${WORK}/${SETTING}/state_select.json" ]; then
    KEEP_ROWS="${WORK}/${SETTING}/state_select.json"
  fi
  KEEP_ROWS="${KEEP_ROWS_OVERRIDE:-${KEEP_ROWS}}"
fi
OUT="${OUT:-${WORK}/${SETTING}/train}"
TOTAL_STEPS="${TOTAL_STEPS:-80}"
# Checkpoints (the paper: every 10 steps, model + optimizer, about 48 GB each for a 4B summariser and two at a time while
# the newer one is written). CKPT_CONTENTS="['model','extra']" keeps about 16 GB; a resume then restarts Adam's moments.
SAVE_FREQ="${SAVE_FREQ:-10}"; CKPT_CONTENTS="${CKPT_CONTENTS:-['model','optimizer','extra']}"
GROUP_SIZE=8 BATCH=32 LR=1e-6 MAX_PROMPT=8704 MAX_RESPONSE=500
mkdir -p "${OUT}/checkpoints" "${OUT}/hf"
echo "setting=${SETTING} policy=${SUMMARISER} steps=${TOTAL_STEPS} trainer_gpus=${TRAINER_GPUS} (+1 for the scorer)"
echo "precompute=${PRECOMPUTE}"
echo "keep_rows=${KEEP_ROWS:-all} out=${OUT}"

# The policy: a copy of the summariser whose default chat template renders the evaluated prompt (verl cannot pass
# enable_thinking=False). Weights are symlinked.
POLICY="${OUT}/policy_model"
python -m trusuco.train.make_policy_model --key "${SUMMARISER}" --out "${POLICY}"

DATA="${OUT}/data"
KEEP_ARGS=(); [ -n "${KEEP_ROWS:-}" ] && KEEP_ARGS=(--keep-rows "${KEEP_ROWS}")
python -m trusuco.train.prepare_data --precompute "${PRECOMPUTE}" --out "${DATA}" "${KEEP_ARGS[@]}"

# reward: BC (variant A, capped, first 1024 probe tokens) - 1.0 * truncated; the scorer is the frozen solver, as a Ray
# actor on a GPU of its own
export TRUSUCO_PRECOMPUTE="${PRECOMPUTE}" TRUSUCO_POLICY="${POLICY}" TRUSUCO_MAX_RESPONSE="${MAX_RESPONSE}"
export TRUSUCO_WINDOW=1024 TRUSUCO_BC_CAP=1 TRUSUCO_SCORER_GPU_MEM=0.70 TRUSUCO_SCORER_SEED=42
export TRUSUCO_SAMPLE_LOG="${OUT}/samples.jsonl"
# The precompute meta.json names the solver by the path it was loaded from (on the paper's shards, a cluster path);
# the scorer loads TRUSUCO_SOLVER instead: the setting's Hub id, or a local copy.
export TRUSUCO_SOLVER="${TRUSUCO_SOLVER:-${SOLVER}}"
export WANDB_MODE="${WANDB_MODE:-offline}" WANDB_DIR="${OUT}/wandb"; mkdir -p "${WANDB_DIR}"

python -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    algorithm.norm_adv_by_std_in_grpo=True \
    data.train_files="${DATA}/train.parquet" \
    data.val_files="${DATA}/validation.parquet" \
    data.train_batch_size=${BATCH} \
    data.val_batch_size=64 \
    data.max_prompt_length=${MAX_PROMPT} \
    data.max_response_length=${MAX_RESPONSE} \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    +data.seed=42 \
    actor_rollout_ref.model.path="${POLICY}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=${LR} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${BATCH} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MICRO} \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.checkpoint.save_contents="${CKPT_CONTENTS}" \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${OPT_OFFLOAD} \
    +actor_rollout_ref.actor.fsdp_config.model_dtype=fp32 \
    actor_rollout_ref.ref.strategy=fsdp2 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${LOGP_MICRO} \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.dtype=bfloat16 \
    actor_rollout_ref.rollout.n=${GROUP_SIZE} \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_MEM} \
    actor_rollout_ref.rollout.max_num_batched_tokens=${ROLLOUT_MNBT} \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${LOGP_MICRO} \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    critic.enable=False \
    critic.strategy=fsdp2 \
    reward_model.strategy=fsdp2 \
    reward_model.reward_manager=batch \
    custom_reward_function.path="${REPO}/trusuco/train/bc_reward.py" \
    +custom_reward_function.reward_kwargs.trunc_penalty=1.0 \
    trainer.logger="['console','wandb']" \
    trainer.project_name=trusuco \
    trainer.experiment_name="${SETTING}" \
    trainer.n_gpus_per_node=${TRAINER_GPUS} \
    trainer.nnodes=1 \
    trainer.val_before_train=True \
    trainer.test_freq=10 \
    trainer.save_freq=${SAVE_FREQ} \
    trainer.max_actor_ckpt_to_keep=1 \
    trainer.resume_mode=auto \
    trainer.total_epochs=100 \
    trainer.total_training_steps=${TOTAL_STEPS} \
    trainer.default_local_dir="${OUT}/checkpoints" \
    trainer.critic_warmup=0 \
    trainer.balance_batch=False

# the final checkpoint as a Hugging Face model, with the policy's tokenizer and chat template
STEP="$(cat "${OUT}/checkpoints/latest_checkpointed_iteration.txt")"
HF="${OUT}/hf/step_${STEP}"
if [ ! -d "${HF}" ]; then
  rm -rf "${HF}.partial"
  python -m verl.model_merger merge --backend fsdp --local_dir "${OUT}/checkpoints/global_step_${STEP}/actor" \
      --target_dir "${HF}.partial"
  cp "${POLICY}"/tokenizer* "${HF}.partial/"
  cp "${POLICY}"/*.jinja "${HF}.partial/" 2>/dev/null || true
  mv "${HF}.partial" "${HF}"
fi
echo "trained summariser: ${HF}"
