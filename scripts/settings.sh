# The paper's five settings. Sourced by the other scripts: `source scripts/settings.sh SETTING`.
#
#   maths_r1     DeepSeek-R1-Distill-Qwen-1.5B solver, Qwen3-1.7B summariser, sink8      (Table 1a)
#   maths_q4b    Qwen3-4B-Instruct-2507 solver,  Qwen3-4B-Instruct-2507 summariser, sink8 (Table 1b)
#   zebra        Qwen3-4B-Instruct-2507 solver and summariser, sink8                      (Table 1c)
#   sokoban      the same, append                                                        (Table 1c)
#   futoshiki    the same, append                                                        (Table 1c)
#
# Every value below is the one the paper's runs used (training: read back from each run's logged verl config; the
# micro-batch sizes change how the token-mean loss is weighted, the rest only memory and speed).

SETTING="${1:?setting: maths_r1 | maths_q4b | zebra | sokoban | futoshiki}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Hub ids, or local copies through the same variables trusuco/common.py reads (README, Environments)
R1="${TRUSUCO_R1_PATH:-deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}"
Q4B="${TRUSUCO_QWEN3_4B_PATH:-Qwen/Qwen3-4B-Instruct-2507}"
MATHS_DATA="${REPO}/data/eval/aime24.jsonl ${REPO}/data/eval/aime25.jsonl ${REPO}/data/eval/aime26.jsonl ${REPO}/data/eval/beyondaime.jsonl ${REPO}/data/eval/hmmt25.jsonl"
# Qwen3-4B-Instruct-2507's recommended sampling; it has no thinking mode (--solver-thinking 0)
Q4B_SAMPLING="--solver-t 0.7 --solver-top-p 0.8 --solver-top-k 20"
# Every evaluation: 32 runs per problem, K = 4096, k = 128, summaries <= 512 solver tokens ("Use at most 250 words"),
# a forced answer at every multiple of 8192 solver tokens (one run gives the accuracy at 8k, 16k, ..., 128k)
EVAL_COMMON="--num-problems 0 --k 32 --chunk 4096 --keep 128 --b 512 --words 250 --probe-every 8192 --ckpt"

case "${SETTING}" in
  maths_r1)
    KIND=maths; SOLVER=${R1}; SUMMARISER=qwen3-1.7b; MODE=sink8
    # precompute: two parts of the shuffled DeepScaleR pool (4 x 1000 problems, then 3 x 1000 more after skipping 4000)
    PRE_PARTS="dsr15bprep:4:1000:0 dsr15bprepx:3:1000:4000"
    PRE_ARGS="--solver-path ${R1}"
    SELECT_TOTAL=2514; KEEP_ROWS="${REPO}/data/train/state_select/dsr15bprep_x_ans10_n2514.json"
    TRAINER_GPUS=1; OPT_OFFLOAD=False; PPO_MICRO=4; LOGP_MICRO=8; ROLLOUT_MEM=0.45; ROLLOUT_MNBT=10240
    EVAL_DATA="${MATHS_DATA}"
    # Delethink 4K runs under its authors' settings for R1: their prompt ("mt") and T 0.6, top-p 1.0
    EVAL_MAIN="--budget 131072 --seed 3013 --nshards 36 --solver-path ${R1} --solver-mem 0.35 --summariser-mem 0.18 \
--rc-think 16384 --rc-summary 2048 --solver-variant mt --sv-arms delethink --arm-sampling delethink=0.6:1.0:-1"
    ARMS_MAIN="delethink=delethink:4096:2048 rc=rc:8@qwen3-1.7b"
    # R1's position limit is 131,072 tokens including the prompt and the forced answer
    EVAL_SINGLE="--budget 126976 --seed 3013 --nshards 36 --solver-path ${R1} --solver-mem 0.85"
    ;;
  maths_q4b)
    KIND=maths; SOLVER=${Q4B}; SUMMARISER=qwen3-4b; MODE=sink8
    PRE_PARTS="dsr4bprep:4:2100:0 dsr4bprepx:4:2000:8400"
    PRE_ARGS="--solver-path ${Q4B} ${Q4B_SAMPLING}"
    SELECT_TOTAL=2490; KEEP_ROWS="${REPO}/data/train/state_select/dsr4bprep_x_ans10_n2490.json"
    TRAINER_GPUS=2; OPT_OFFLOAD=True; PPO_MICRO=2; LOGP_MICRO=4; ROLLOUT_MEM=0.45; ROLLOUT_MNBT=8192
    EVAL_DATA="${MATHS_DATA}"
    EVAL_MAIN="--budget 131072 --seed 3001 --nshards 30 --solver-path ${Q4B} ${Q4B_SAMPLING} --solver-thinking 0 \
--solver-mem 0.60 --summariser-mem 0.22 --summariser-mml 12288 --rc-think 16384 --rc-summary 2048"
    ARMS_MAIN="delethink=delethink:8192:4096 rc=rc:8"
    EVAL_SINGLE="--budget 131072 --seed 3002 --nshards 28 --solver-path ${Q4B} ${Q4B_SAMPLING} --solver-thinking 0 --solver-mem 0.85"
    ;;
  zebra|sokoban|futoshiki)
    KIND=rg; SOLVER=${Q4B}; SUMMARISER=qwen3-4b
    case "${SETTING}" in
      zebra)     MODE=sink8;  PRE=zebraprep; TRAIN_DATA=rg_zebra_train_L12_shuf.jsonl;     EVAL_FILE=rg_zebra_test_L23.jsonl;     SEED=3021; NSH=48 ;;
      sokoban)   MODE=append; PRE=skprep;    TRAIN_DATA=rg_sokoban_train_L01_shuf.jsonl;   EVAL_FILE=rg_sokoban_test_L01.jsonl;   SEED=3031; NSH=46 ;;
      futoshiki) MODE=append; PRE=fuprep;    TRAIN_DATA=rg_futoshiki_train_L01_shuf.jsonl; EVAL_FILE=rg_futoshiki_test_L01.jsonl; SEED=3041; NSH=46 ;;
    esac
    PRE_PARTS="${PRE}:4:600:0"
    PRE_ARGS="--solver-path ${Q4B} ${Q4B_SAMPLING} --datasets ${REPO}/data/train/${TRAIN_DATA}"
    SELECT_TOTAL=0; KEEP_ROWS=""          # Reasoning Gym states are not filtered
    TRAINER_GPUS=2; OPT_OFFLOAD=True; PPO_MICRO=2; LOGP_MICRO=4; ROLLOUT_MEM=0.40; ROLLOUT_MNBT=10240
    EVAL_DATA="${REPO}/data/eval/${EVAL_FILE}"
    EVAL_MAIN="--budget 131072 --seed ${SEED} --nshards ${NSH} --solver-path ${Q4B} ${Q4B_SAMPLING} --solver-thinking 0 \
--solver-mem 0.50 --summariser-mem 0.35 --summariser-mml 20480 --rc-think 16384 --rc-summary 2048"
    ARMS_MAIN="delethink=delethink:8192:4096 rc=rc:8"
    # Single on Reasoning Gym runs to 32k only: Qwen3-4B-Instruct either ends by about 15k tokens or loops to the budget
    EVAL_SINGLE="--budget 32768 --seed $((SEED + 1)) --nshards 26 --solver-path ${Q4B} ${Q4B_SAMPLING} --solver-thinking 0 --solver-mem 0.85"
    ;;
  *) echo "unknown setting ${SETTING}" >&2; return 1 2>/dev/null || exit 1 ;;
esac
# PRE_PARTS: NAME:NSHARDS:PROBLEMS_PER_SHARD:SKIP per precompute part; shard i of a part is the directory NAME<i> (the
# paper's names, which the shipped state selections refer to). Training concatenates the parts in this order.
WORK="${WORK:-${REPO}/work}"
