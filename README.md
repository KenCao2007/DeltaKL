# DeltaKL: Self-Improving Long-Horizon Reasoning by Learning Summaries from Local Continuations

[Paper (arXiv:2611.31621)](https://arxiv.org/abs/2611.31621)

Code, data and recipes for the paper's five main settings: training a summarizer with the **Delta-KL** reward and
evaluating **TruSuCo** (truncate, summarize, continue) against vanilla reasoning (Single), an untrained summarizer
(Base), Delethink and Reasoning Cache (RC), avg@32 at budgets up to 128k solver tokens.

| Setting     | Solver                        | Summarizer                | Summary layout | Training states       | Paper    | Released summarizer                                          |
| ----------- | ----------------------------- | ------------------------- | -------------- | --------------------- | -------- | ------------------------------------------------------------ |
| `maths_r1`  | DeepSeek-R1-Distill-Qwen-1.5B | Qwen3-1.7B (non-thinking) | sink8          | 2,514 (DeepScaleR)    | Table 1a | [`KenCao2007/DeltaKL-summarizer-qwen3-1.7b-r1-math`](https://huggingface.co/KenCao2007/DeltaKL-summarizer-qwen3-1.7b-r1-math) |
| `maths_q4b` | Qwen3-4B-Instruct-2507        | Qwen3-4B-Instruct-2507    | sink8          | 2,490 (DeepScaleR)    | Table 1b | [`KenCao2007/DeltaKL-summarizer-qwen3-4b-math`](https://huggingface.co/KenCao2007/DeltaKL-summarizer-qwen3-4b-math) |
| `zebra`     | Qwen3-4B-Instruct-2507        | Qwen3-4B-Instruct-2507    | sink8          | 2,383 (Reasoning Gym) | Table 1c | [`KenCao2007/DeltaKL-summarizer-qwen3-4b-zebra`](https://huggingface.co/KenCao2007/DeltaKL-summarizer-qwen3-4b-zebra) |
| `sokoban`   | Qwen3-4B-Instruct-2507        | Qwen3-4B-Instruct-2507    | append         | 1,932 (Reasoning Gym) | Table 1c | [`KenCao2007/DeltaKL-summarizer-qwen3-4b-sokoban`](https://huggingface.co/KenCao2007/DeltaKL-summarizer-qwen3-4b-sokoban) |
| `futoshiki` | Qwen3-4B-Instruct-2507        | Qwen3-4B-Instruct-2507    | append         | 2,351 (Reasoning Gym) | Table 1c | [`KenCao2007/DeltaKL-summarizer-qwen3-4b-futoshiki`](https://huggingface.co/KenCao2007/DeltaKL-summarizer-qwen3-4b-futoshiki) |

Detailed values for hyperparameters are in [`scripts/settings.sh`](scripts/settings.sh).

## Quick start: evaluate the trained summarizer

Our recommended starting point is to download a trained summarizer and evaluate it against the baselines. In the evaluation
environment (below), on one GPU per shard (the paper used H100 80GB):

```bash
TRAINED=KenCao2007/DeltaKL-summarizer-qwen3-4b-zebra BUDGET=32768 scripts/eval.sh zebra main   # Base, Trained, Delethink, RC
BUDGET=32768 scripts/eval.sh zebra single                                                        # Single
scripts/score.sh zebra                                                       # scoring environment: Table 1 rows at 32k
```

`BUDGET=32768` is Table 1's budget (about a quarter of the cost of a 128k run); without it every run goes to 128k with a
forced answer at every multiple of 8,192, which gives the scaling curves of Figures 5 and 6. `EVAL_EXTRA="--k 8"` takes 8
samples per problem instead of 32 for a quicker check. Each group is split into shards (`scripts/eval.sh SETTING GROUP
SHARD` runs one) that can run on separate GPUs; outputs go to `work/SETTING/eval/` (`WORK` changes the root). Use a fresh
`WORK` for every new model or budget: a shard that already has results is skipped.

## Released artifacts

| Artifact                                                     | Where                                                        |
| ------------------------------------------------------------ | ------------------------------------------------------------ |
| Trained summarizers (step 80 of each run, bf16), one per setting | Hugging Face Hub, see the table above                        |
| Evaluation sets: AIME 2024/2025/2026 (90), BeyondAIME (100), HMMT Feb 2025 (30), Zebra / Sokoban / Futoshiki test sets (192 each) | `data/eval/`, and the Hugging Face dataset [`KenCao2007/DeltaKL-eval`](https://huggingface.co/datasets/KenCao2007/DeltaKL-eval) (with each source's license) |
| Reasoning Gym training pools (2,400 puzzles each, with generator config and seed per row) | `data/train/`                                                |
| DeepScaleR problems held out of training, and the paper's state selections | `data/train/`                                                |

The precompute shards the paper trained on are not released; `scripts/precompute.sh` rebuilds them (a few GPU-hours per
setting).

## Environments

The paper used three environments.

| Environment | Used for                           | Recipe                                                       |
| ----------- | ---------------------------------- | ------------------------------------------------------------ |
| evaluation  | precompute, multi-round evaluation | `requirements/eval.txt` (+ `eval-constraints.txt`, every resolved version): Python 3.11, vLLM 0.19.0, torch 2.10.0, transformers 4.57.1 |
| training    | GRPO with verl                     | `docker/train.Dockerfile`: verl at commit `083da9a`, vLLM 0.8.5.post1, torch 2.6.0, transformers 4.51.1 |
| scoring     | grading, tables (CPU)              | `requirements/score.txt`: math-verify 0.9.0, reasoning-gym 0.1.25 |

In each environment run `pip install -e . --no-deps` in this directory. Models are loaded from the Hugging Face Hub by
default; set `TRUSUCO_R1_PATH`, `TRUSUCO_QWEN3_4B_PATH` or `TRUSUCO_QWEN3_1P7B_PATH` to use local copies.

## Evaluate

```bash
# evaluation environment, one GPU (the paper: H100 80GB); every shard can run on its own GPU in parallel
TRAINED=<hub id or local dir> scripts/eval.sh maths_q4b main      # Base, Trained, Delethink and RC, paired
scripts/eval.sh maths_q4b single                                  # Single
# scoring environment
scripts/score.sh maths_q4b                                        # Table 1 rows at 32k; `scripts/score.sh maths_q4b 131072` for 128k
```

`scripts/eval.sh SETTING GROUP SHARD` runs one shard. Each run goes to 128k solver tokens with a forced answer at every
multiple of 8,192, so one evaluation gives the accuracy at every budget from 8k to 128k. `BUDGET=32768` stops at 32k
(Table 1 only, about a quarter of the cost). `TRAINED` is a Hub id from the table above or a local `hf/step_80` from
`scripts/train.sh`.

## Train a summarizer

```bash
scripts/precompute.sh SETTING        # 1. evaluation env: first-round states + Delta-KL probes, one GPU per shard
scripts/select_states.sh SETTING     # 2. mathematics only: drop most states whose solver already answers
scripts/train.sh SETTING             # 3. training env: GRPO, 80 steps -> work/SETTING/train/hf/step_80
```

Step 2 writes `work/SETTING/state_select.json`, which step 3 uses. (`data/train/state_select/` holds the paper's two
selections; they index the paper's own shards, which are not released, so a fresh precompute needs step 2.)

Training as in the paper: GRPO, group 8, 32 prompts per step (one mini-batch), learning rate 1e-6 constant, KL loss
0.001 (low-var), fp32 master weights, rollouts at T = 1.0, top-p 1.0, at most 500 summary tokens, 80 steps.
Reward: Delta-KL (`trusuco/train/bc_scorer.py`) minus 1.0 if the summary hits the length cap. The frozen solver that
computes the reward runs on a GPU of its own. The paper's runs used H100 80GB: 3 GPUs for a 4B summarizer
(2 for verl, 1 for the reward), 2 for the 1.7B summarizer. (The Reasoning Gym runs were trained for 120 steps and
step 80 is the released checkpoint; the learning rate is constant, so this is the same as stopping at 80.)

## Compute (H100 80GB, from the paper's runs)

| Step                | Cost                                                         |
| ------------------- | ------------------------------------------------------------ |
| precompute          | about 1 GPU-hour per shard; 4–8 shards per setting           |
| training (80 steps) | 4B summarizer: about 5–6 hours on 3 GPUs; 1.7B summarizer: about 4 hours on 2 GPUs |
| evaluation to 128k  | shards sized for about 4 GPU-hours each: main 30–48 shards, Single 26–36 shards per setting |

## Code

| Path                                         | What it does                                                 |
| -------------------------------------------- | ------------------------------------------------------------ |
| `trusuco/common.py`                          | solver and summarizer prompts (byte-identical to the paper's), sampling, answer extraction |
| `trusuco/eval_rounds.py`                     | multi-round evaluation: Single, Copy, Base/Trained (append, sinkM), Delethink, RC; paired seeds, budget-grid forced answers, resumable |
| `trusuco/train/precompute.py`                | first-round states, continuation probes and their log-probs under the full context and the copy reference |
| `trusuco/train/select_states.py`             | the mathematics state selection (all clean states plus about 10% answering ones) |
| `trusuco/train/prepare_data.py`              | precompute shards → verl parquet (the evaluation's summary prompt) |
| `trusuco/train/make_policy_model.py`         | the policy copy whose chat template renders the evaluated prompt |
| `trusuco/train/bc_scorer.py`, `bc_reward.py` | the Delta-KL reward (frozen solver as a Ray actor) and the verl reward function |
| `trusuco/score/`                             | grading (integers, math-verify for HMMT, Reasoning Gym verifiers), budget-grid scores, Table 1 |
| `scripts/`                                   | one script per step; `settings.sh` holds every setting's values |

## Citation

```bibtex
@article{trusuco2026,
  title   = {Self-Improving Long-Horizon Reasoning by Learning Summaries from Local Continuations},
  author  = {Cao, Haoqun and Xie, Tengyang},
  journal = {arXiv preprint arXiv:2611.31621},
  year    = {2026}
}
```

## License

The code and the released models are under the [Apache License 2.0](LICENSE). The evaluation sets in `data/eval/`
keep their sources' licenses (see the [dataset card](https://huggingface.co/datasets/KenCao2007/DeltaKL-eval)): AIME 2025,
AIME 2026 and HMMT February 2025 (MathArena) are CC BY-NC-SA 4.0, BeyondAIME (ByteDance Seed) is CC0 1.0, the AIME 2024
source states no license, and the Reasoning Gym sets generated for this paper are CC BY 4.0. The RC baseline prompts in
`trusuco/rc_prompts/` are adapted from [Reasoning Cache](https://github.com/IanYHWu/rc) (one word changed).