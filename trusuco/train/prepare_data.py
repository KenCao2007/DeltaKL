#!/usr/bin/env python3
"""Precompute shards -> the parquet verl trains on.

One row per state. The prompt is common.summary_prompt, the function the multi-round evaluation uses, so the policy is
trained and evaluated under one prompt. extra_info["row"] is the global state index (shards concatenated in the order
given), which is how the reward finds the state's probes and groups the rollouts; position in the batch is not a
substitute. 64 states (seed 42) are held out for verl's validation pass.

    python -m trusuco.train.prepare_data --precompute DIR1,DIR2,... --out DIR [--keep-rows FILE.json]

--keep-rows: train only on the global rows listed by select_states.py. The file names the shards it was built from;
they must match --precompute in order and size.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
from pathlib import Path

from trusuco import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precompute", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--words", type=int, default=C.SUMMARY_WORDS, help="the summary prompt's word limit")
    ap.add_argument("--val", type=int, default=64, help="states held out for verl's validation pass")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-rows", type=Path, default=None, help="JSON from trusuco.train.select_states")
    args = ap.parse_args()
    keep = None
    if args.keep_rows:
        sel = json.load(open(args.keep_rows))
        keep = set(sel["rows"])
    rows, g, sizes = [], 0, []
    for d in args.precompute.split(","):
        n0 = g
        for s in map(json.loads, gzip.open(Path(d) / "states.jsonl.gz", "rt")):
            if keep is not None and g not in keep:
                g += 1                        # the global row still counts: the reward indexes probes by it
                continue
            content = C.summary_prompt(s["question"], s["latest"], words=args.words)
            rows.append({"data_source": "trusuco_bc", "prompt": [{"role": "user", "content": content}],
                         "ability": "math", "reward_model": {"style": "rule", "ground_truth": s["answer"]},
                         "extra_info": {"row": g, "id": s["id"], "split": "train"}})
            g += 1
        sizes.append((Path(d).name, g - n0))
    if keep is not None:
        assert sizes == [(x["name"], x["states"]) for x in sel["shards"]], f"--keep-rows built from other shards: {sizes}"
        assert len(rows) == len(keep), (len(rows), len(keep))
        print(f"keep-rows {args.keep_rows.name}: {len(rows)} of {g} states {json.dumps(sel['stats'])}", flush=True)
    idx = list(range(len(rows))); random.Random(args.seed).shuffle(idx)
    val_idx = set(idx[:args.val])
    train = [r for i, r in enumerate(rows) if i not in val_idx]
    val = [dict(r, extra_info=dict(r["extra_info"], split="val")) for i, r in enumerate(rows) if i in val_idx]
    args.out.mkdir(parents=True, exist_ok=True)
    from datasets import Dataset
    Dataset.from_list(train).to_parquet(str(args.out / "train.parquet"))
    Dataset.from_list(val).to_parquet(str(args.out / "validation.parquet"))
    pl = sorted(len(r["prompt"][0]["content"]) for r in rows)
    print(f"states={len(rows)} train={len(train)} val={len(val)} prompt chars median={pl[len(pl) // 2]} "
          f"max={pl[-1]} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
