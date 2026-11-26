#!/usr/bin/env python3
"""The frozen solver that scores summaries during RL, as a Ray actor on a GPU of its own.

It is a module of its own so that Ray workers can import it by name (verl loads the reward file as an anonymous
module that other processes cannot import).

For a summary S of state `row` (precompute.py), with the chunk R = r_ids[:CHUNK] and tail k = KEEP:
    ctx_S = chat(x) + ids(finish_summary(S).rstrip() + "\\n\\n") + R[CHUNK-k:CHUNK]
    c_S   = log p(y_j | ctx_S) per token of the state's probes y_j (teacher-forced)
    b     = log p(y_j | chat(x) + R)                      full context, precomputed
    c_copy= log p(y_j | chat(x) + R[CHUNK-(B+k):CHUNK])   precomputed: the last B+k = 640 raw tokens, no summary
    w     = max(0, b - c_copy)                            per token
    BC    = mean_j  sum_t w * min(c_S - b, 0) / sum_t w   over the first WINDOW probe tokens; probes with sum w = 0
                                                          are skipped, and BC is NaN if every probe is skipped
bc_raw (logged only) is the same without the min(., 0) cap.

Environment (train.sh sets it): TRUSUCO_PRECOMPUTE (comma-separated shard dirs, in the order prepare_data was given),
TRUSUCO_WINDOW (1024), TRUSUCO_BC_CAP (1), TRUSUCO_SCORER_GPU_MEM (0.70), TRUSUCO_SCORER_SEED (42),
TRUSUCO_SCORER_BATCH (64), TRUSUCO_SOLVER (default: the solver named in the shards' meta.json),
TRUSUCO_SCORER_LOCAL=1 (no Ray, for tests).
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import numpy as np

from trusuco import common as C


def _env(name, default=None, cast=str):
    v = os.environ.get(name)
    return default if v is None or v == "" else cast(v)


def load_states(dirs):
    """Concatenate precompute shards; the global row is the order of concatenation (prepare_data uses the same)."""
    states, ids, b, cc = [], [], [], []
    for d in dirs:
        d = Path(d)
        with gzip.open(d / "states.jsonl.gz", "rt") as f:
            states += [json.loads(l) for l in f]
        z = np.load(d / "probes.npz")
        ids.append(z["probe_ids"]); b.append(z["b"]); cc.append(z["c_copy"])
    return states, np.concatenate(ids), np.concatenate(b), np.concatenate(cc)


def _pin_assigned_gpu():
    """Make only Ray's assigned GPU visible before CUDA is touched. verl may run Ray with
    RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES, in which case this actor would otherwise see every GPU and vLLM
    would land on cuda:0, the trainer's GPU."""
    try:
        import ray
        ids = ray.get_gpu_ids()
    except Exception:
        ids = []
    if ids:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(int(float(i))) for i in ids)
    print(f"[bc-scorer] ray gpu ids={ids} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)


class BCScorer:
    def __init__(self):
        _pin_assigned_gpu()
        from transformers import AutoTokenizer
        from vllm import LLM
        dirs = _env("TRUSUCO_PRECOMPUTE").split(",")
        self.states, self.pid, self.b, self.cc = load_states(dirs)
        metas = [json.loads((Path(d) / "meta.json").read_text()) for d in dirs]
        if len({(m["chunk"], m["keep"], m["probe_len"], m["solver"]) for m in metas}) != 1:
            raise SystemExit("status=failed precompute shards differ in chunk, keep, probe length or solver")
        meta = metas[0]
        self.C, self.K = meta["chunk"], meta["keep"]
        solver = _env("TRUSUCO_SOLVER", meta["solver"])
        self.window = _env("TRUSUCO_WINDOW", 1024, int)
        self.batch = _env("TRUSUCO_SCORER_BATCH", 64, int)
        self.cap = _env("TRUSUCO_BC_CAP", 1, int) == 1
        self.tok = AutoTokenizer.from_pretrained(solver)
        # Probes are sampled at T=1 over the model's padded vocabulary, so a probe can (rarely) hold an id that has no
        # token, which vLLM rejects in a prompt. Such a probe is cut before its first out-of-vocabulary id. (None of
        # the paper's shards has one.)
        bad = self.pid >= len(self.tok)
        if bad.any():
            first = np.where(bad.any(axis=2), bad.argmax(axis=2), self.pid.shape[2])
            cut = np.arange(self.pid.shape[2])[None, None, :] >= first[:, :, None]
            self.pid = np.where(cut, -1, self.pid)
            print(f"[bc-scorer] {int(bad.any(axis=2).sum())} probes cut at an out-of-vocabulary id", flush=True)
        # per-token weights, fixed for the run (the probes do not depend on the summary)
        self.w = np.nan_to_num(np.clip(self.b - self.cc, 0, None)[:, :, :self.window])
        print(f"[bc-scorer] {len(self.states)} states from {len(dirs)} shards, window={self.window}, "
              f"cap={self.cap}, solver {solver}", flush=True)
        self.llm = LLM(model=solver, seed=_env("TRUSUCO_SCORER_SEED", 42, int),
                       max_model_len=self.C + 4096 + meta["probe_len"],
                       gpu_memory_utilization=_env("TRUSUCO_SCORER_GPU_MEM", 0.70, float),
                       enable_prefix_caching=True, max_num_batched_tokens=8192)

    def ping(self):
        return len(self.states)

    def score(self, rows, summaries):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        jobs, info = [], []
        for i, (row, raw) in enumerate(zip(rows, summaries)):
            s = self.states[row]
            text = C.finish_summary(raw or "")
            sid = C.ids(self.tok, text.rstrip() + "\n\n") if text.strip() else []
            ctx = list(s["prompt_ids"]) + sid + list(s["r_ids"][self.C - self.K:self.C])
            for j in range(self.pid.shape[1]):
                p = [int(t) for t in self.pid[row, j][: self.window] if t >= 0]
                if p:
                    jobs.append((i, j, ctx, p))
            info.append(dict(n_tokens=len(sid), boxed=float("\\boxed" in (raw or "")),
                             empty=float(not (raw or "").strip())))
        cs = {}
        for st in range(0, len(jobs), self.batch):
            jb = jobs[st:st + self.batch]
            outs = self.llm.generate([TokensPrompt(prompt_token_ids=c + p) for _, _, c, p in jb],
                                     SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0),
                                     use_tqdm=False)
            for (i, j, c, p), out in zip(jb, outs):
                lp = out.prompt_logprobs
                cs[(i, j)] = np.array([lp[len(c) + k][t].logprob for k, t in enumerate(p)], dtype=np.float32)
        clip = (lambda d: np.minimum(d, 0)) if self.cap else (lambda d: d)
        res = []
        for i, row in enumerate(rows):
            vals, raw = [], []
            for j in range(self.pid.shape[1]):
                if (i, j) not in cs:
                    continue
                c = cs[(i, j)]; n = len(c)
                w, b = self.w[row, j, :n], np.nan_to_num(self.b[row, j, :n])
                if w.sum() > 0:
                    vals.append(float(np.sum(w * clip(c - b)) / w.sum()))
                    raw.append(float(np.sum(w * (c - b)) / w.sum()))
            res.append(dict(info[i], bc=float(np.mean(vals)) if vals else float("nan"),
                            bc_raw=float(np.mean(raw)) if raw else float("nan"), n_probes=len(vals)))
        return res


class _Local:
    def __init__(self):
        self.s = BCScorer()

    def score(self, rows, summaries):
        return self.s.score(rows, summaries)


class _RayHandle:
    def __init__(self, name, num_gpus):
        import ray
        self._ray = ray
        try:
            self.actor = ray.get_actor(name)
        except Exception:
            self.actor = ray.remote(num_gpus=num_gpus)(BCScorer).options(
                name=name, lifetime="detached", get_if_exists=True).remote()
        n = ray.get(self.actor.ping.remote())
        print(f"[bc-scorer] ray actor {name!r} ready with {n} states", flush=True)

    def score(self, rows, summaries):
        return self._ray.get(self.actor.score.remote(rows, summaries))


def get_handle():
    if _env("TRUSUCO_SCORER_LOCAL", "0") == "1":
        return _Local()
    return _RayHandle("trusuco_bc_scorer", 1)
