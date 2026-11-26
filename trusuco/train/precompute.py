#!/usr/bin/env python3
"""Training data for the summariser: first-round states and everything the Delta-KL reward needs that does not depend
on the summary.

The solver is frozen, so for each state the continuation probes and their log-probs under the full prefix and under
the copy reference are fixed for the whole run. Computing them once leaves the online reward one teacher-forced pass
per summary.

Per state (C = --chunk solver tokens of reasoning, K = --keep kept verbatim, B = --budget summary tokens):
    FULL     = chat(x) + R[:C]
    probes   y_1..y_KP, PROBE_LEN tokens each, sampled from FULL (T=1, top_p=1)
    b        log p(y | FULL)                        teacher-forced
    c_copy   log p(y | chat(x) + R[C-(B+K):C])      the copy reference s_tail (640 tokens)
The summariser compresses R[:C-K]; the solver continues from chat(x) + summary + R[C-K:C]. A state is kept only if
the solver is still reasoning at token C (no </think>, no EOS).

Maths (DeepScaleR): integer-answer rows, minus --exclude and a further --eval-n held-out problems, shuffled with --seed.
Reasoning Gym: --datasets with id / question / answer rows (data/train/rg_*_train_*.jsonl).

    python -m trusuco.train.precompute --out DIR --datasets data/train/rg_sokoban_train_L01_shuf.jsonl --num-problems 600 \
        --shard 0 --nshards 4 --solver-path Qwen/Qwen3-4B-Instruct-2507 --solver-t 0.7 --solver-top-p 0.8 --solver-top-k 20
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from trusuco import common as C


DEEPSCALER = dict(repo_id="agentica-org/DeepScaleR-Preview-Dataset", filename="deepscaler.json", repo_type="dataset",
                  revision="b6ae8c60f5c1f2b594e2140b91c49c9ad0949e29")
DEEPSCALER_SHA256 = "4e9e7b18248d982b4498a54a6bdb37b1bb653cf5f77bc309fa67a6c2533c8ba4"


def deepscaler_path(path):
    """The local deepscaler.json, or the paper's revision from the Hugging Face Hub (checked by its sha256)."""
    if path:
        return path
    import hashlib
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(**DEEPSCALER)
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if digest != DEEPSCALER_SHA256:
        raise SystemExit(f"status=failed {path} has sha256 {digest}, not the paper's {DEEPSCALER_SHA256}")
    return path


def integer_rows(path):
    data = json.load(open(deepscaler_path(path)))
    return [dict(id=f"deepscaler:{i}", question=d["problem"], answer=str(C.normalise_int(d["answer"])))
            for i, d in enumerate(data) if C.normalise_int(d["answer"]) is not None]


def eval_ids(rows, exclude_ids, n, seed):
    """Problems held out of training (a development set used while building the method): a seeded shuffle after
    removing the excluded ids, first n. Kept so that the training pool is exactly the paper's."""
    ev = [r for r in rows if r["id"] not in exclude_ids]
    random.Random(seed).shuffle(ev)
    return {r["id"] for r in ev[:n]}


def first_round(llm, tok, mine, P, args, TP, CH):
    """The first round: CH tokens of reasoning from chat(x); a state only if the solver is still reasoning."""
    from vllm import SamplingParams
    t0 = time.time()
    extra = {} if args.solver_top_k == -1 else dict(top_k=args.solver_top_k)
    outs = llm.generate([TP(p) for p in P],
                        [SamplingParams(n=1, max_tokens=CH, temperature=args.solver_t, top_p=args.solver_top_p,
                                        seed=args.seed + 1009 * (args.shard * 100_000 + i), **extra)
                         for i in range(len(mine))], use_tqdm=False)
    states = []
    for r, p, out in zip(mine, P, outs):
        o = out.outputs[0]
        if o.finish_reason != "length" or len(o.token_ids) < CH or "</think>" in o.text:
            continue
        states.append(dict(r, prompt_ids=p, r_ids=list(o.token_ids)))
    print(f"round 1: {len(mine)} problems -> {len(states)} states still reasoning at {CH} "
          f"t={time.time() - t0:.0f}s", flush=True)
    return states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--deepscaler", default=None,
                    help="DeepScaleR-Preview deepscaler.json (maths training pool; default: downloaded, the paper's revision)")
    ap.add_argument("--exclude", default=None, help="JSON list of DeepScaleR ids left out (data/train/deepscaler_excluded_ids.json)")
    ap.add_argument("--eval-n", type=int, default=1000, help="this many further problems are held out (see eval_ids)")
    ap.add_argument("--eval-seed", type=int, default=1234)
    ap.add_argument("--num-problems", type=int, default=1000, help="training problems tried by this shard")
    ap.add_argument("--skip", type=int, default=0,
                    help="skip the first N problems of the shuffled pool (extra problems for a set that already used "
                         "pool[:N], e.g. the 4B set's first part, 4 x 2100 = 8400)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--keep", type=int, default=128)
    ap.add_argument("--budget", type=int, default=512, help="summary budget B (copy reference = last B+K)")
    ap.add_argument("--kp", type=int, default=8, help="probes per state")
    ap.add_argument("--probe-len", type=int, default=1024)
    ap.add_argument("--score-batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--gpu-mem", type=float, default=0.70)   # prompt_logprobs needs headroom outside vLLM's pool
    ap.add_argument("--datasets", nargs="+", default=None, help="jsonl rows (id, question, answer) instead of DeepScaleR")
    ap.add_argument("--solver-path", default=C.SOLVER_PATH)
    ap.add_argument("--solver-t", type=float, default=C.SOLVER_T)
    ap.add_argument("--solver-top-p", type=float, default=C.SOLVER_TOP_P)
    ap.add_argument("--solver-top-k", type=int, default=-1)
    ap.add_argument("--random-baseline", type=int, default=0,
                    help="1: also store c_random, the log-probs under a random middle span (not used by the reward; the "
                         "paper's shards were made with 1, which changes nothing else)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"config={json.dumps(vars(args), default=str)}", flush=True)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    def TP(x):
        return TokensPrompt(prompt_token_ids=[int(t) for t in x])

    if args.datasets:
        rows = [r for p in args.datasets for r in C.read_jsonl(p)]
        skip, held = set(), set()
    else:
        rows = integer_rows(args.deepscaler)
        skip = set(json.load(open(args.exclude))) if args.exclude else set()
        held = eval_ids(rows, skip, args.eval_n, args.eval_seed)
    pool = [r for r in rows if r["id"] not in skip and r["id"] not in held]
    random.Random(args.seed).shuffle(pool)
    pool = pool[args.skip:]
    mine = pool[:args.num_problems * args.nshards][args.shard::args.nshards]
    print(f"integer rows={len(rows)} validation={len(skip)} eval_reserved={len(held)} "
          f"train_pool={len(pool)} (after --skip {args.skip}) this shard={len(mine)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.solver_path)
    L, K, B, CH = args.probe_len, args.keep, args.budget, args.chunk
    P = [C.ids(tok, C.solver_prompt(tok, r["question"])) for r in mine]
    llm = LLM(model=args.solver_path, max_model_len=CH + L + max(4096, max(map(len, P)) + 64),
              gpu_memory_utilization=args.gpu_mem,
              seed=args.seed, max_num_batched_tokens=4096, enable_prefix_caching=True)

    states = first_round(llm, tok, mine, P, args, TP, CH)
    fulls = [s["prompt_ids"] + s["r_ids"] for s in states]
    # 2. forward probes from FULL
    t0 = time.time()
    pouts = llm.generate([TP(f) for f in fulls for _ in range(args.kp)],
                         [SamplingParams(n=1, max_tokens=L, temperature=1.0, top_p=1.0, logprobs=0,
                                         seed=args.seed + 50_021 * (args.shard * 100_000 + i) + j)
                          for i in range(len(states)) for j in range(args.kp)], use_tqdm=False)
    probes = [list(o.outputs[0].token_ids) for o in pouts]
    print(f"probes: {len(probes)} t={time.time() - t0:.0f}s", flush=True)

    # 3. teacher-forced log-probs under FULL and under the copy reference
    def score(ctxs, prs):
        res = []
        for s in range(0, len(ctxs), args.score_batch):
            cb, pb = ctxs[s:s + args.score_batch], prs[s:s + args.score_batch]
            o = llm.generate([TP(c + p) for c, p in zip(cb, pb)],
                             SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0), use_tqdm=False)
            for out, c, p in zip(o, cb, pb):
                lp = out.prompt_logprobs
                res.append(np.array([lp[len(c) + j][t].logprob for j, t in enumerate(p)], dtype=np.float32))
        return res

    t0 = time.time()
    ctx_full, ctx_copy, ctx_rand, prs = [], [], [], []
    for i, s in enumerate(states):
        copy = s["prompt_ids"] + s["r_ids"][CH - (B + K):]
        if args.random_baseline:
            # step2_dkl.py's "random" reference: a middle span of the compressed part, as text
            old = s["r_ids"][:CH - K]
            rng = random.Random(args.seed + 7 + 1_000_003 * args.shard + i)
            s0 = rng.randint(B, max(B, len(old) - 2 * B))
            s["random_s0"] = s0
            rand = s["prompt_ids"] + C.ids(tok, tok.decode(old[s0:s0 + B]).rstrip() + "\n\n") + s["r_ids"][CH - K:CH]
        for j in range(args.kp):
            ctx_full.append(fulls[i]); ctx_copy.append(copy); prs.append(probes[i * args.kp + j])
            if args.random_baseline:
                ctx_rand.append(rand)
    b = score(ctx_full, prs)
    cc = score(ctx_copy, prs)
    cr = score(ctx_rand, prs) if args.random_baseline else None
    print(f"scored {(3 if args.random_baseline else 2) * len(prs)} t={time.time() - t0:.0f}s", flush=True)
    al = [float(np.mean(np.abs(x - np.array([o.outputs[0].logprobs[k][t].logprob
                                              for k, t in enumerate(o.outputs[0].token_ids)]))))
          for x, o in zip(b[:64], pouts[:64]) if len(x)]
    print(f"alignment teacher-forced vs sampling |dlogp| mean (first 64 probes): {np.mean(al):.5f}", flush=True)

    n = len(states)
    ids = np.full((n, args.kp, L), -1, dtype=np.int32)
    B_ = np.full((n, args.kp, L), np.nan, dtype=np.float32)
    CC = np.full((n, args.kp, L), np.nan, dtype=np.float32)
    CR = np.full((n, args.kp, L), np.nan, dtype=np.float32) if args.random_baseline else None
    for i in range(n):
        for j in range(args.kp):
            k = i * args.kp + j
            m = len(probes[k])
            ids[i, j, :m] = probes[k]; B_[i, j, :m] = b[k]; CC[i, j, :m] = cc[k]
            if CR is not None:
                CR[i, j, :m] = cr[k]
    arrays = dict(probe_ids=ids, b=B_, c_copy=CC)
    if CR is not None:
        arrays["c_random"] = CR
    np.savez_compressed(args.out / "probes.npz", **arrays)
    rows_out = []
    for i, s in enumerate(states):
        rows_out.append(dict(row=i, id=s["id"], question=s["question"], answer=s["answer"],
                             prompt_ids=s["prompt_ids"], r_ids=s["r_ids"],
                             latest=tok.decode(s["r_ids"][:CH - K]),
                             **({"random_s0": s["random_s0"]} if "random_s0" in s else {})))
    C.write_jsonl(args.out / "states.jsonl.gz", rows_out)
    (args.out / "meta.json").write_text(json.dumps(dict(
        chunk=CH, keep=K, budget=B, kp=args.kp, probe_len=L, n_states=n, shard=args.shard,
        nshards=args.nshards, solver=args.solver_path, eval_n=args.eval_n, eval_seed=args.eval_seed,
        validation_excluded=len(skip), datasets=args.datasets, random_baseline=bool(args.random_baseline),
        states_from=None,
        solver_sampling=dict(t=args.solver_t, top_p=args.solver_top_p, top_k=args.solver_top_k)), indent=1))
    w = np.clip(B_ - CC, 0, None)
    print(f"states={n} mean BC weight per probe token={np.nanmean(w):.4f} "
          f"share of tokens with w>0={np.nanmean(w > 0):.3f}", flush=True)
    print(f"status=done output_dir={args.out}", flush=True)


if __name__ == "__main__":
    main()
