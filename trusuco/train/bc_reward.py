#!/usr/bin/env python3
"""The RL reward, in the shape verl's batch reward manager calls:

    reward_model.reward_manager=batch
    custom_reward_function.path=trusuco/train/bc_reward.py

    reward = BC - trunc_penalty * truncated

BC comes from the frozen solver (bc_scorer.py, a GPU of its own). truncated: the summary hit the generation cap
(TRUSUCO_MAX_RESPONSE policy tokens, counted by re-tokenising the text; >= cap - 1). GRPO normalises within each
group, so BC is used raw. A summary whose probes carry no BC weight gets its group's mean BC (zero advantage), never a
made-up number.

Environment: TRUSUCO_POLICY (the policy model dir, for its tokenizer), TRUSUCO_MAX_RESPONSE (500),
TRUSUCO_SAMPLE_LOG (optional jsonl: every scored summary with its reward parts).
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np

_SCORER = None
_TOK = None
CAP = int(os.environ.get("TRUSUCO_MAX_RESPONSE", "500") or 500)
SAMPLE_LOG = os.environ.get("TRUSUCO_SAMPLE_LOG", "")
_CALLS = 0


def get_scorer():
    global _SCORER
    if _SCORER is None:
        from trusuco.train import bc_scorer
        _SCORER = bc_scorer.get_handle()
    return _SCORER


def policy_len(texts):
    """Response length in policy tokens, to tell a summary that hit the cap."""
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(os.environ["TRUSUCO_POLICY"])
    return [len(_TOK(t, add_special_tokens=False).input_ids) for t in texts]


def compute_score(data_sources, solution_strs, ground_truths, extra_infos, trunc_penalty: float = 1.0, **kwargs):
    n = len(solution_strs)
    extra_infos = [None] * n if extra_infos is None else list(extra_infos)
    rows = [int((e or {})["row"]) for e in extra_infos]
    texts = list(solution_strs)
    parts = get_scorer().score(rows, texts)
    plen = policy_len(texts)
    by_row = defaultdict(list)
    for i, r in enumerate(rows):
        by_row[r].append(i)
    out = [None] * n
    for r, idx in by_row.items():
        bcs = np.array([parts[i]["bc"] for i in idx], dtype=float)
        fill = np.nanmean(bcs) if np.isfinite(bcs).any() else 0.0
        for i in idx:
            p = parts[i]
            bc = p["bc"] if np.isfinite(p["bc"]) else fill
            trunc = float(CAP > 0 and plen[i] >= CAP - 1)
            out[i] = {"score": float(bc - trunc_penalty * trunc), "bc": float(bc),
                      "bc_raw": float(p.get("bc_raw", p["bc"])), "bc_nan": float(not np.isfinite(p["bc"])),
                      "truncated": trunc, "summary_tokens": float(p["n_tokens"]), "boxed": p["boxed"],
                      "empty": p["empty"]}
    _log(out)
    if SAMPLE_LOG:
        _dump(rows, texts, out, extra_infos)
    return out


def _dump(rows, texts, out, extra_infos):
    global _CALLS
    _CALLS += 1
    keys = ("score", "bc", "bc_raw", "truncated", "summary_tokens")
    try:
        with open(SAMPLE_LOG, "a") as f:
            for r, t, o, e in zip(rows, texts, out, extra_infos):
                f.write(json.dumps(dict(call=_CALLS, split=(e or {}).get("split"), row=r, id=(e or {}).get("id"),
                                        text=t, **{k: o[k] for k in keys})) + "\n")
    except OSError as err:                 # logging must never stop training
        print(f"[bc-reward] sample log failed: {err}", flush=True)


def _log(out):
    """One line per batch (verl plots reward_extra_info only at validation)."""
    if not out:
        return
    m = lambda k: float(np.mean([o[k] for o in out]))
    toks = sorted(o["summary_tokens"] for o in out)
    print(f"[bc-reward] n={len(out)} score={m('score'):+.4f} bc={m('bc'):+.4f} "
          f"tokens p10={toks[len(toks) // 10]:.0f} med={toks[len(toks) // 2]:.0f} p90={toks[9 * len(toks) // 10]:.0f} "
          f"truncated={m('truncated'):.3f} boxed={m('boxed'):.3f} empty={m('empty'):.3f} bc_nan={m('bc_nan'):.3f}",
          flush=True)
