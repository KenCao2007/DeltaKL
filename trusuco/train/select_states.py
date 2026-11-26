#!/usr/bin/env python3
"""Choose which precompute states the summariser trains on (2026-10-26).

A state is "answering" when the solver has already written an answer in the chunk, or when any of its probes
(the BC targets: PROBE_LEN tokens sampled from FULL) ends (EOS, padded with -1), closes the reasoning
(</think>), or writes an answer. Answer = "\\boxed", "final answer" or "the answer is" (case-insensitive).
precompute.py only guarantees the solver is still going at token C, so on DeepScaleR 43% (R1-1.5B) and 49% (4B)
of the states are answering, and their BC target is the solver wrapping up.

Keeps every clean state plus a seeded random sample of answering states, so that answering states make up
--answering-share of the result (about 10%: a few states near the end of a solution are kept on purpose, since
training covers only the first round). Writes the kept global rows (shards concatenated in the order given, as
prepare_data.py and bc_scorer.py number them) to a JSON file that prepare_data.py --keep-rows reads.

    python -m trusuco.train.select_states --precompute D0,D1,... --tokenizer TOKENIZER.json --out FILE.json \
        [--answering-share 0.10] [--seed 0] [--total N]

The paper's maths sets: the 4B set from shards dsr4bprep0-3 + dsr4bprepx0-3 with --total 2490 (the size of the
unfiltered first part), the R1 set from dsr15bprep0-3 + dsr15bprepx0-2 with --total 2514; the selections are shipped in
data/train/state_select/. Reasoning Gym sets are not filtered.

The file records the shard names, which must be passed to training in the same order.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import re
from pathlib import Path

import numpy as np

ANSWER = re.compile(r"\\boxed|final answer|the answer is", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precompute", required=True, help="local shard dirs, comma-separated, in training order")
    ap.add_argument("--tokenizer", required=True, help="the solver's tokenizer.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--answering-share", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--answer-re", default=ANSWER.pattern, help="what counts as writing an answer")
    ap.add_argument("--total", type=int, default=0,
                    help="keep exactly this many states (clean and answering both sampled), e.g. the size of the "
                         "unfiltered set, when extra shards supply more clean states than needed")
    args = ap.parse_args()
    answer = re.compile(args.answer_re, re.I)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    end = [-1] + [t for t in [tok.token_to_id("</think>")] if t is not None]
    answering, shards, g = [], [], 0
    for d in map(Path, args.precompute.split(",")):
        states = [json.loads(l) for l in gzip.open(d / "states.jsonl.gz", "rt")]
        ids = np.load(d / "probes.npz")["probe_ids"]
        assert len(ids) == len(states), d
        meta = json.load(open(d / "meta.json"))
        shards.append(dict(name=d.name, states=len(states), solver=meta.get("solver")))
        for s, p in zip(states, ids):
            texts = [tok.decode([int(t) for t in probe if t >= 0]) for probe in p]
            answering.append(bool(answer.search(s["latest"])) or bool(np.isin(p, end).any())
                             or any(answer.search(t) for t in texts))
            g += 1
    clean = [i for i, a in enumerate(answering) if not a]
    bad = [i for i, a in enumerate(answering) if a]
    rng = random.Random(args.seed)
    if args.total:
        n_bad = round(args.total * args.answering_share)
        assert args.total - n_bad <= len(clean), f"only {len(clean)} clean states for {args.total - n_bad}"
        clean = sorted(rng.sample(clean, args.total - n_bad))
    else:
        n_bad = round(len(clean) * args.answering_share / (1 - args.answering_share))
    kept_bad = sorted(rng.sample(bad, min(n_bad, len(bad))))
    rows = sorted(clean + kept_bad)
    stats = dict(states=g, clean_kept=len(clean), answering=len(bad), kept_answering=len(kept_bad), kept=len(rows),
                 answering_share=round(len(kept_bad) / len(rows), 4))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(shards=shards, answering_share_target=args.answering_share, seed=args.seed, answer_re=args.answer_re, stats=stats,
                   rows=rows), open(args.out, "w"))
    print(json.dumps(stats), "->", args.out, flush=True)


if __name__ == "__main__":
    main()
