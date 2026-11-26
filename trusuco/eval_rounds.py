#!/usr/bin/env python3
"""TruSuCo (truncate, summarise, continue) evaluation, with the paper's baselines, in one job with paired seeds.

Protocol: the solver generates; whenever its local window (the retained tail plus the new reasoning) reaches CHUNK
tokens, the trace is cut. The summariser rewrites the window minus its last KEEP tokens into at most B tokens; the
solver continues from

    chat(question) + summaries + "\\n\\n" + the last KEEP tokens verbatim

The first cut is at CHUNK generated tokens, later cuts after CHUNK - KEEP new tokens. BUDGET caps the tokens the
solver generates (summaries are not counted); at the cap the reasoning is closed with common.FORCE_CLOSE and an answer
of at most common.ANSWER_TOKENS is generated.

Arms (NAME=SPEC):
  single                 no truncation, one pass of BUDGET tokens (vanilla reasoning)
  copy_append            truncate; the "summary" is the last B tokens before the kept part, verbatim, and every earlier
                         one is kept (the paper's Copy)
  NAME=KEY:MODE          a summariser: KEY is a key of common.SUMMARISERS, or PATH@KEY for a checkpoint that uses KEY's
                         chat handling and sampling (e.g. trained_summariser_dir@qwen3-4b). MODE:
                           append   every summary is kept (Sokoban and Futoshiki in the paper)
                           sink<M>  the first summary plus the last M - 1 (sink8: mathematics and Zebra)
                         Each summary covers only its own window; earlier summaries are never shown to the summariser.
  NAME=delethink:C:M     Delethink (Markovian Thinker), untrained: the first chunk is C tokens, every later chunk C - M
                         new tokens from chat(question) + the first chunk's first 100 tokens + the last M tokens of the
                         previous chunk; no summary. At the budget the answer is forced as in every other arm.
  NAME=rc:N              Reasoning Cache, untrained: N attempts of up to --rc-think tokens from RC's reasoning prompt
                         (question + the cache of the previous attempt); after each attempt the solver writes the cache
                         with RC's summarisation prompt, up to --rc-summary tokens (rc_prompts/). Attempt j is stored as
                         arm NAME_s<j>, scored on its own; NAME_s2 with --rc-think 16384 is the 32k-token point.
  NAME=rc:N@KEY          the same with a separate cache writer (common.SUMMARISERS[KEY], e.g. qwen3-1.7b for R1).

--probe-every N: at every multiple of N solver tokens below the budget, a run that has not ended is paused there, a
forced answer is generated from that exact context and stored in r['probes'], and the run continues unchanged: one
run gives the accuracy at every budget N, 2N, ... (rl/score/grid_scores.py). RC: an attempt that hits --rc-think
gets a forced answer in r['forced_answer'].

    python -m trusuco.eval_rounds --datasets data/eval/aime24.jsonl --out OUT --k 32 --budget 32768 \\
        --solver-path Qwen/Qwen3-4B-Instruct-2507 --solver-t 0.7 --solver-top-p 0.8 --solver-top-k 20 --solver-thinking 0 \\
        --arms single base=qwen3-4b:sink8 trained=CKPT@qwen3-4b:sink8 dt8=delethink:8192:4096 rc=rc:2
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import time
from pathlib import Path

from . import common as C

APPEND_MODES = ("append", "sink")   # each summary covers only its own window


def load_problems(args):
    rows = []
    for p in args.datasets:
        rows += C.read_jsonl(p)
    rows = rows[:args.num_problems] if args.num_problems else rows
    return rows[args.shard::args.nshards]


def own_text(r):
    """The solver's own text at the end of a rollout: the final context minus the summary state in front."""
    f = r["final"] or ""
    if r["notes"]:
        last = r["notes"][-1].strip()[-200:]
        i = f.rfind(last) if last else -1
        if i >= 0:
            f = f[i + len(last):]
    return f


def scored_text(r):
    """The part of own_text an answer is read from for a non-thinking solver: after the forced </think> when the rollout
    was force-closed, otherwise all of it (a \\boxed{} written before the budget does not count for a forced rollout)."""
    t = own_text(r)
    return t.split("</think>")[-1] if "</think>" in t else t


def parse_arm(a):
    """NAME=single | NAME=copy_append | NAME=KEY:MODE | NAME=PATH@KEY:MODE | NAME=delethink:C:M | NAME=rc:N[@KEY]."""
    if a in ("single", "copy_append"):
        return a, None
    name, spec = a.split("=", 1)
    if spec in ("single", "copy_append") or spec.startswith(("rc:", "delethink:")):
        return name, spec
    spec, _, variant = spec.partition("%")      # accepted for compatibility: the paper's prompt is the only prompt
    assert variant in ("", "recap"), f"unknown prompt variant {variant!r}"
    spec, _, mode = spec.partition(":")
    path, key = (spec.split("@", 1) + [None])[:2] if "@" in spec else (None, spec)
    s = dict(C.SUMMARISERS[key])
    if path:
        s["path"] = path
    mode = mode or "append"
    if mode.startswith("sink"):
        s["window"] = int(mode[4:] or 8)
        mode = "sink"
        assert s["window"] >= 2, s["window"]
    assert mode in APPEND_MODES, mode
    s["mode"] = mode
    return name, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+", required=True, help="jsonl rows with id, question, answer")
    ap.add_argument("--num-problems", type=int, default=0, help="the first N problems (0: all)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--k", type=int, default=32, help="samples per problem")
    ap.add_argument("--budget", type=int, default=32768, help="solver tokens per run (summaries not counted)")
    ap.add_argument("--chunk", type=int, default=4096, help="reasoning window K")
    ap.add_argument("--keep", type=int, default=128, help="retained raw tail k")
    ap.add_argument("--b", type=int, default=512, help="summary cap in solver tokens, including the opener")
    ap.add_argument("--words", type=int, default=C.SUMMARY_WORDS, help="the summary prompt's word limit")
    ap.add_argument("--solver-variant", default=None, choices=sorted(C.SOLVER_TEMPLATES),
                    help="whole-prompt template for the arms named in --sv-arms (mt: Delethink with R1)")
    ap.add_argument("--sv-arms", nargs="*", default=[])
    ap.add_argument("--arm-sampling", nargs="*", default=[],
                    help="NAME=T:TOP_P:TOP_K per-arm solver sampling (Delethink with its authors' settings: dt4=0.6:1.0:-1); "
                         "other arms use --solver-t / --solver-top-p / --solver-top-k")
    ap.add_argument("--rc-think", type=int, default=16384, help="rc arms: tokens per attempt")
    ap.add_argument("--rc-summary", type=int, default=2048, help="rc arms: cache tokens")
    ap.add_argument("--solver-mem", type=float, default=0.35)
    ap.add_argument("--summariser-mem", type=float, default=0.15)
    ap.add_argument("--summariser-mml", type=int, default=0, help="summariser max_model_len (default chunk + 4096)")
    ap.add_argument("--solver-path", default=C.SOLVER_PATH)
    ap.add_argument("--solver-t", type=float, default=C.SOLVER_T)
    ap.add_argument("--solver-top-p", type=float, default=C.SOLVER_TOP_P)
    ap.add_argument("--solver-top-k", type=int, default=-1)
    ap.add_argument("--solver-thinking", type=int, default=1,
                    help="0 for a non-thinking solver (no </think>): the answer is the last \\boxed{} of its own last generation")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--save-segments", action="store_true",
                    help="store every round's own solver generation (no summaries) as r['segments']")
    ap.add_argument("--probe-every", type=int, default=0, help="budget-grid forced answers every N solver tokens")
    ap.add_argument("--ckpt", action="store_true",
                    help="checkpoint/resume: save every run's state to OUT/ckpt.json.gz after a round (at most every "
                         "--ckpt-every s) and after each RC attempt, and continue from it when the job restarts")
    ap.add_argument("--ckpt-every", type=int, default=300, help="seconds between round checkpoints (0: every round)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=1))
    print(f"config={json.dumps(vars(args), default=str)}", flush=True)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    def TP(x):
        return TokensPrompt(prompt_token_ids=[int(t) for t in x])

    problems = load_problems(args)
    arms = {}
    for a in args.arms:
        name, spec = parse_arm(a)
        arms[name] = spec
    kind = {n: (s if isinstance(s, str) else ("summ" if s else n)) for n, s in arms.items()}   # single/copy_append/summ/...

    def rc_parse(k):
        """'rc:N' -> (N, None); 'rc:N@KEY' / 'rc:N@PATH@KEY' -> (N, cache-writer spec)."""
        n, _, rest = k[3:].partition("@")
        if not rest:
            return int(n), None
        path, key = rest.rsplit("@", 1) if "@" in rest else (None, rest)
        spec = dict(C.SUMMARISERS[key])
        if path:
            spec["path"] = path
        return int(n), spec
    rc_specs = {k: rc_parse(k)[1] for k in kind.values() if k.startswith("rc:") and rc_parse(k)[1]}
    arms = {n: (s if isinstance(s, dict) else None) for n, s in arms.items()}
    print(f"problems={len(problems)} k={args.k} arms={list(arms)}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.solver_path)

    def summariser_engine(spec, mml=None):
        return (LLM(model=spec["path"], max_model_len=max(args.summariser_mml or args.chunk + 4096, mml or 0),
                    gpu_memory_utilization=args.summariser_mem, seed=args.seed, enable_prefix_caching=True),
                AutoTokenizer.from_pretrained(spec["path"]))

    engines = {}                                       # model path -> (LLM, tokenizer)
    q_max = max(len(C.ids(tok, C.solver_prompt(tok, p["question"], args.solver_variant))) for p in problems)
    if any(kind[n] == "single" for n in arms):
        solver_mml = args.budget + max(4096, q_max + C.ANSWER_TOKENS + 256)
    else:                       # truncating arms only: question + the largest state (append keeps every summary) + a chunk
        solver_mml = q_max + (args.budget // (args.chunk - args.keep) + 2) * args.b + args.chunk + C.ANSWER_TOKENS + 512
    for k in kind.values():                            # Delethink: question + 100 persisted tokens + a whole chunk
        if k.startswith("delethink:"):
            solver_mml = max(solver_mml, q_max + 100 + int(k.split(":")[1]) + C.ANSWER_TOKENS + 512)
    if any(k.startswith("rc:") for k in kind.values()):   # RC cache prompt: question + cache + a whole attempt
        solver_mml = max(solver_mml, q_max + args.rc_think + 2 * args.rc_summary + 1536)
    print(f"longest prompt={q_max} solver max_model_len={solver_mml}", flush=True)
    solver_llm = LLM(model=args.solver_path, max_model_len=solver_mml, gpu_memory_utilization=args.solver_mem,
                     seed=args.seed, max_num_batched_tokens=8192, enable_prefix_caching=True)
    rc_mml = q_max + args.rc_think + 2 * args.rc_summary + 2048
    rc_paths = {sp["path"] for sp in rc_specs.values()}
    for spec in list(arms.values()) + list(rc_specs.values()):
        if spec is None or spec["path"] in engines:
            continue
        if spec["path"] == args.solver_path:           # the solver's own model summarises: one engine
            engines[spec["path"]] = (solver_llm, AutoTokenizer.from_pretrained(spec["path"]))
        else:
            engines[spec["path"]] = summariser_engine(spec, rc_mml if spec["path"] in rc_paths else None)
    opener_len = len(C.ids(tok, C.VOICE_OPENER))
    K, CH, B = args.keep, args.chunk, args.b

    def seed_for(r, rnd):
        return args.seed + 1_000_003 * r["pi"] + 7_919 * r["sample"] + 101 * rnd

    ros, rc = [], []
    for pi, p in enumerate(problems):
        base = C.ids(tok, C.solver_prompt(tok, p["question"]))
        base_v = C.ids(tok, C.solver_prompt(tok, p["question"], args.solver_variant)) if args.solver_variant else base
        for s in range(args.k):
            for a in arms:
                if kind[a].startswith("rc:"):
                    rc.append(dict(id=p["id"], pi=pi, sample=s, arm=a, solver="base", kind=kind[a], gold=p["answer"],
                                   question=p["question"], summary="", steps=[], step_tokens=[], step_finish=[], summaries=[]))
                    continue
                ch, kp = ((int(kind[a].split(":")[1]), int(kind[a].split(":")[2])) if kind[a].startswith("delethink:")
                          else (args.chunk, args.keep))
                ros.append(dict(id=p["id"], pi=pi, sample=s, arm=a, solver="base", kind=kind[a], CH=ch, K=kp, persist=[],
                                gold=p["answer"], question=p["question"],
                                base=base_v if a in args.sv_arms else base, state=None, kept=[], tokens=0, round=0,
                                done=False, forced=False, final=None, notes=[], note_tokens=[], note_finish=[], cuts=[]))

    # --ckpt: the round counter is part of every seed (seed_for), so it is saved with the runs; a resumed round sees the
    # same active runs, prompts and seeds as it would have without the interruption.
    ckpt_path = args.out / "ckpt.json.gz"
    ckpt_fp = {k: v for k, v in sorted(vars(args).items()) if k not in ("out", "ckpt", "ckpt_every")}
    ckpt_fp = json.loads(json.dumps(ckpt_fp, default=str))
    start_rnd, start_rc, last_ckpt = 0, 0, time.time()
    if args.ckpt and ckpt_path.exists():
        with gzip.open(ckpt_path, "rt") as f:
            ck = json.load(f)
        if ck["fp"] != ckpt_fp:
            diff = sorted(k for k in set(ck["fp"]) | set(ckpt_fp) if ck["fp"].get(k) != ckpt_fp.get(k))
            raise SystemExit(f"status=failed ckpt {ckpt_path} was written with other arguments: {diff}")
        ros, rc, start_rnd, start_rc = ck["ros"], ck["rc"], ck["rnd"], ck["rc_j"]
        print(f"resumed from {ckpt_path}: phase={ck['phase']} round={start_rnd} rc_attempt={start_rc} "
              f"done={sum(r['done'] for r in ros)}/{len(ros)} saved={ck['time']}", flush=True)

    def save_ckpt(phase, rnd, rc_j, force=False):
        nonlocal last_ckpt
        if not args.ckpt or (not force and time.time() - last_ckpt < args.ckpt_every):
            return
        t = time.time()
        strip = lambda rows: [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
        tmp = ckpt_path.with_name(ckpt_path.name + ".tmp")
        with gzip.open(tmp, "wt", compresslevel=3) as f:
            json.dump(dict(fp=ckpt_fp, phase=phase, rnd=rnd, rc_j=rc_j, time=time.strftime("%Y-%m-%d %H:%M:%S"),
                           ros=strip(ros), rc=strip(rc)), f, default=lambda o: int(o) if hasattr(o, "__index__") else str(o))
        os.replace(tmp, ckpt_path)                     # atomic: an interruption mid-write leaves the previous checkpoint
        last_ckpt = time.time()
        print(f"ckpt phase={phase} round={rnd} rc_attempt={rc_j} {ckpt_path.stat().st_size / 1e6:.1f}MB "
              f"{last_ckpt - t:.1f}s", flush=True)

    def prompt_of(r):
        x = list(r["base"]) + r["persist"]                 # persist: Delethink's first 100 tokens, [] otherwise
        if r["state"]:                                   # the state ends with a blank line before the kept raw tokens
            x += C.ids(tok, r["state"].rstrip() + "\n\n")
        return x + r["kept"]

    def gen_len(r):
        nxt = next_probe(r)                            # --probe-every: stop exactly at the next grid point
        if r["kind"] == "single":
            return (nxt if nxt else args.budget) - r["tokens"]
        room = r["CH"] - len(r["kept"])                # tokens until the raw part reaches CHUNK
        return max(1, min(room, args.budget - r["tokens"], (nxt - r["tokens"]) if nxt else room))

    def gen(items):
        """Run the solver on [(run, prompt, params)] and return the outputs in the input order."""
        if not items:
            return []
        return solver_llm.generate([it[1] for it in items], [it[2] for it in items], use_tqdm=False)

    arm_samp = {}
    for x in args.arm_sampling:
        name, v = x.split("=", 1)
        t_, p_, k_ = v.split(":")
        arm_samp[name] = (float(t_), float(p_), int(k_))

    def solver_sp(r, max_tokens, seed):
        t_, p_, k_ = arm_samp.get(r["arm"], (args.solver_t, args.solver_top_p, args.solver_top_k))
        return SamplingParams(n=1, max_tokens=max_tokens, temperature=t_, top_p=p_, top_k=k_, seed=seed)

    def next_probe(r):
        """The next budget-grid point strictly after the run's tokens and below its budget, or None."""
        if not args.probe_every:
            return None
        b = (r["tokens"] // args.probe_every + 1) * args.probe_every
        return b if b < args.budget else None

    force_close_ids = C.ids(tok, C.FORCE_CLOSE)

    def run_probes(pending):
        """Forced answers at budget-grid points; the runs themselves go on unchanged."""
        outs = gen([(r, TP(ctx), solver_sp(r, C.ANSWER_TOKENS, seed_for(r, 5000 + b // max(1, args.probe_every))))
                    for r, ctx, b in pending])
        for (r, ctx, b), out in zip(pending, outs):
            o = out.outputs[0]
            r.setdefault("probes", []).append(dict(b=b, text=o.text, tokens=len(o.token_ids), finish=o.finish_reason))

    def run_answers(pending):
        outs = gen([(r, TP(ctx), solver_sp(r, C.ANSWER_TOKENS, seed_for(r, 999))) for r, ctx in pending])
        for (r, ctx), out in zip(pending, outs):
            r["final"] = tok.decode(ctx[len(r["base"]):]) + out.outputs[0].text
            if args.save_segments:
                r.setdefault("segments", []).append(out.outputs[0].text)
            r["done"] = True

    def run_rc(rc, start=0):
        """Reasoning Cache (arm kind rc:N): N attempts, each summarised into the cache for the next one; every attempt
        becomes a rollout of arm NAME_s<j>, scored like a single pass (its own text). start: the first attempt to run
        (--ckpt resume); the runs carry the earlier attempts and caches."""
        here = Path(__file__).resolve().parent / "rc_prompts"
        r_tpl, s_tpl = (here / "reasoning_prompt.txt").read_text(), (here / "summarization_prompt.txt").read_text()

        def chat(text):
            return C.ids(tok, tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                      add_generation_prompt=True))

        def sp(r, n, salt):
            return solver_sp(r, n, seed_for(r, salt))
        steps = lambda r: rc_parse(r["kind"])[0]
        for j in range(start, max(map(steps, rc))):
            t0 = time.time()
            act = [r for r in rc if j < steps(r)]
            prompts_rc = [chat(r_tpl.format(problem=r["question"], curr_summary=r["summary"])) for r in act]
            outs = gen([(r, TP(x), solver_sp(r, args.rc_think, seed_for(r, 500 + j))) for r, x in zip(act, prompts_rc)])
            capped = []
            for r, x, out in zip(act, prompts_rc, outs):
                o = out.outputs[0]
                r["steps"].append(o.text); r["step_tokens"].append(len(o.token_ids)); r["step_finish"].append(o.finish_reason)
                text = o.text.split("</think>")[0] if "</think>" in o.text else o.text     # RC summarises the thinking only
                r["_reasoning"] = text.replace("<think>", "").strip()
                r.setdefault("forced_answers", []).append(None)
                if args.probe_every and o.finish_reason == "length":   # the budget of this attempt ends here
                    capped.append((r, x + list(o.token_ids) + force_close_ids))
            if capped:
                fouts = gen([(r, TP(ctx), sp(r, C.ANSWER_TOKENS, 900 + j)) for r, ctx in capped])
                for (r, ctx), fo in zip(capped, fouts):
                    r["forced_answers"][j] = fo.outputs[0].text
            t1 = time.time()
            nxt = [r for r in act if j + 1 < steps(r)]                    # the last attempt's cache would be unused
            own = [r for r in nxt if r["kind"] not in rc_specs]           # the solver writes its own cache
            outs = gen([(r, TP(chat(s_tpl.format(problem=r["question"], existing_summary=r["summary"],
                                                 reasoning=r["_reasoning"]))),
                         sp(r, args.rc_summary, 700 + j)) for r in own])
            done = list(zip(own, outs))
            for path in sorted({rc_specs[r["kind"]]["path"] for r in nxt if r["kind"] in rc_specs}):
                grp = [r for r in nxt if r["kind"] in rc_specs and rc_specs[r["kind"]]["path"] == path]
                eng, stk = engines[path]
                ps = [TP(C.ids(stk, C.summariser_prompt(stk, rc_specs[r["kind"]], s_tpl.format(
                    problem=r["question"], existing_summary=r["summary"], reasoning=r["_reasoning"])))) for r in grp]
                pars = [SamplingParams(n=1, max_tokens=args.rc_summary, temperature=rc_specs[r["kind"]]["T"],
                                       top_p=rc_specs[r["kind"]]["top_p"], top_k=rc_specs[r["kind"]]["top_k"],
                                       seed=seed_for(r, 700 + j)) for r in grp]
                done += list(zip(grp, eng.generate(ps, pars, use_tqdm=False)))
            for r, out in done:
                text = out.outputs[0].text
                text = text.split("</think>")[1] if "</think>" in text else text
                r["summary"] = text.replace("<think>", "").strip()
                r["summaries"].append(r["summary"])
            print(f"rc attempt={j + 1} active={len(act)} t_gen={t1 - t0:.0f}s capped={sum(r['step_finish'][-1] == 'length' for r in act)} "
                  f"summarised={len(nxt)} t_sum={time.time() - t1:.0f}s", flush=True)
            save_ckpt("rc", rnd, j + 1, force=True)
        for r in rc:
            for j, (text, n, fin) in enumerate(zip(r["steps"], r["step_tokens"], r["step_finish"])):
                ros.append(dict(id=r["id"], pi=r["pi"], sample=r["sample"], arm=f"{r['arm']}_s{j + 1}", solver=r["solver"],
                                kind=r["kind"], gold=r["gold"], question=r["question"], base=[], kept=[],
                                tokens=sum(r["step_tokens"][:j + 1]), round=j + 1, done=True, forced=fin == "length",
                                final=text, notes=[], note_tokens=[], note_finish=[], cuts=[],
                                rc_summary_in=r["summaries"][j - 1] if j else "",
                                **({"forced_answer": r["forced_answers"][j]} if r.get("forced_answers") and j < len(r["forced_answers"])
                                   and r["forced_answers"][j] is not None else {}),
                                **({"rc_summaries": r["summaries"]} if j + 1 == len(r["steps"]) else {})))

    rnd = start_rnd
    while True:
        active = [r for r in ros if not r["done"]]
        if not active:
            break
        t0 = time.time()
        prompts = [prompt_of(r) for r in active]
        outs = gen([(r, TP(x), solver_sp(r, gen_len(r), seed_for(r, rnd))) for r, x in zip(active, prompts)])
        answers, to_sum, probes = [], [], []
        for r, prompt, out in zip(active, prompts, outs):
            o = out.outputs[0]
            new = list(o.token_ids)
            r["tokens"] += len(new)
            if args.save_segments:                      # a call that resumes after a grid pause extends its round's segment
                if r.get("paused") and r.get("segments"):
                    r["segments"][-1] += o.text
                else:
                    r.setdefault("segments", []).append(o.text)
            r["paused"] = False
            ctx = prompt + new
            if r["kind"].startswith("delethink:") and r["round"] == 0:
                r["persist"] = new[:100]                   # kept in every later chunk's prompt, as Delethink does
            if o.finish_reason == "stop":
                r["final"] = tok.decode(ctx[len(r["base"]):]); r["done"] = True
            elif "</think>" in o.text:
                answers.append((r, ctx))
            elif r["tokens"] >= args.budget:
                r["forced"] = True
                answers.append((r, ctx + C.ids(tok, C.FORCE_CLOSE)))
            elif args.probe_every and r["tokens"] % args.probe_every == 0 and (
                    r["kind"] == "single" or len(r["kept"]) + len(new) < r["CH"]):
                probes.append((r, ctx + force_close_ids, r["tokens"]))   # a grid pause inside a round: no cut,
                r["kept"] = r["kept"] + new                                 # the next call continues this round
                r["paused"] = True
            else:
                if args.probe_every and r["tokens"] % args.probe_every == 0:
                    probes.append((r, ctx + force_close_ids, r["tokens"]))   # the grid point falls on a chunk end
                whole = r["kept"] + new
                r["_latest"], r["_kept"] = whole[:len(whole) - r["K"]], whole[len(whole) - r["K"]:]
                r["cuts"].append(r["tokens"])
                to_sum.append(r)
            r["round"] += 1
        t_gen = time.time() - t0
        run_answers(answers)
        run_probes(probes)
        t1 = time.time()
        # the new state of every cut run: summaries grouped by engine; copy and Delethink by rule
        by_engine = {}
        for r in to_sum:
            spec = arms[r["arm"]]
            if spec is None:
                if r["kind"].startswith("delethink:"):
                    r["_note"] = ("", 0, "none")
                else:                                   # copy_append
                    span = r["_latest"][-B:]
                    r["_note"] = (tok.decode(span), len(span), "copy")
                continue
            by_engine.setdefault(spec["path"], []).append(r)
        for path, rs in by_engine.items():
            eng, stk = engines[path]
            prompts_s, params = [], []
            for r in rs:
                spec = arms[r["arm"]]
                latest = tok.decode(r["_latest"])
                cap = B - opener_len
                content = C.summary_prompt(r["question"], latest, words=args.words)
                prompts_s.append(TP(C.ids(stk, C.summariser_prompt(stk, spec, content))))
                params.append(SamplingParams(n=1, max_tokens=cap, temperature=spec["T"], top_p=spec["top_p"],
                                             top_k=spec["top_k"], seed=seed_for(r, rnd) + 55_555))
            for r, so in zip(rs, eng.generate(prompts_s, params, use_tqdm=False)):
                o = so.outputs[0]
                r["_note"] = (C.finish_summary(o.text), len(o.token_ids), o.finish_reason)
        capped = 0
        for r in to_sum:
            text, ntok, fin = r.pop("_note")
            capped += fin == "length"
            r["notes"].append(text); r["note_tokens"].append(ntok); r["note_finish"].append(fin)
            aspec = arms[r["arm"]]
            if aspec and aspec["mode"] == "sink":       # append over the kept window: the oldest summaries but the first dropped
                kept, M = [t for t in r["notes"] if t], aspec["window"]
                if len(kept) > M:
                    kept = kept[:1] + kept[len(kept) - (M - 1):]
                r["state"] = "\n\n".join([t.rstrip() for t in kept[:-1]] + kept[-1:])   # = append's string when nothing is dropped
            elif ((aspec and aspec["mode"] == "append") or r["kind"] == "copy_append") and r["state"]:
                if text:                                # keep every earlier summary
                    r["state"] = r["state"].rstrip() + "\n\n" + text
            else:
                r["state"] = text
            r["kept"] = r.pop("_kept")
            r.pop("_latest", None)
        print(f"round={rnd} active={len(active)} t_gen={t_gen:.0f}s answers={len(answers)} "
              f"summarised={len(to_sum)} capped={capped} t_sum={time.time() - t1:.0f}s", flush=True)
        rnd += 1
        save_ckpt("rounds", rnd, 0)

    if rc:
        if start_rc == 0:
            save_ckpt("rc", rnd, 0, force=True)       # the rounds are done: a restart goes straight to RC
        run_rc(rc, start_rc)
    for r in ros:
        r["pred"] = (C.extract_answer(r["final"] or "") if args.solver_thinking
                     else C.extract_answer(own_text(r), thinking=False))
        r["correct"] = C.is_correct(r["pred"], r["gold"])
        del r["base"], r["kept"]
        r.pop("persist", None); r.pop("CH", None); r.pop("K", None)
    stats = {"arms": {}, "per_problem": {}}
    for a in dict.fromkeys(r["arm"] for r in ros):
        rs = [r for r in ros if r["arm"] == a]
        nt = [t for r in rs for t in r["note_tokens"]]
        stats["arms"][a] = dict(
            n=len(rs), acc=sum(r["correct"] for r in rs) / len(rs), forced=sum(r["forced"] for r in rs),
            no_answer=sum(r["pred"] is None for r in rs), mean_tokens=sum(r["tokens"] for r in rs) / len(rs),
            reached_summary=sum(bool(r["notes"]) for r in rs), n_summaries=len(nt),
            mean_summary_tokens=(sum(nt) / len(nt) if nt else None),
            summaries_capped=sum(f == "length" for r in rs for f in r["note_finish"]),
            summaries_with_boxed=sum("\\boxed" in n for r in rs for n in r["notes"]))
        print(f"arm={a} {json.dumps(stats['arms'][a])}", flush=True)
    for r in ros:
        stats["per_problem"].setdefault(r["id"], {}).setdefault(r["arm"], []).append(int(r["correct"]))
    (args.out / "summary.json").write_text(json.dumps(stats, indent=1))
    C.write_jsonl(args.out / "rollouts.jsonl.gz", ros)
    if ckpt_path.exists():
        ckpt_path.unlink()
    print("status=done", flush=True)


if __name__ == "__main__":
    main()
