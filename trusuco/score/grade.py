"""Answer grading as in the paper's tables.

The prediction is the last \\boxed{} of the solver's own scored text (eval_rounds.scored_text: summaries stripped; after
the forced </think> for a forced run), falling back to <answer>...</answer>. Mathematics: AIME and BeyondAIME as integers,
HMMT with math-verify. Reasoning Gym: the task's own verifier (score >= 1); grid answers (Futoshiki) are parsed out of
their LaTeX and compared cell by cell first.
"""
from __future__ import annotations

import json
import re

from .. import common as C

# Grid answers arrive as LaTeX (\begin{array}, &, \\, "\ "); RG's own scorer caps any non-standard format below 1.
GRID_TASKS = {"futoshiki", "sudoku", "mini_sudoku", "kakurasu"}


def last_boxed(s):
    i = s.rfind("\\boxed")
    j = s.find("{", i) if i >= 0 else -1
    if j < 0:
        m = re.findall(r"<answer>(.*?)</answer>", s, re.S)
        return m[-1].strip() if m else None
    depth = 0
    for k in range(j, len(s)):
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        if depth == 0:
            return s[j + 1:k].strip()
    return None


def clean(a):
    if a is None:
        return None
    a = re.sub(r"\\text\{([^}]*)\}", r"\1", a)
    # "\ " is a LaTeX space, but not when it is the second backslash of a row break "\\ "
    return re.sub(r"(?<!\\)\\ ", " ", a.replace("\\,", " ")).strip()


def latex_grid(a):
    if a is None:
        return None
    a = re.sub(r"\\begin\{[a-z*]*\}(\{[^}]*\})?|\\end\{[a-z*]*\}", "", a)
    a = a.replace("&", " ").replace("\\\\", "\n").replace("\\ ", " ").replace("\\,", " ")
    return "\n".join(l.strip() for l in a.strip().split("\n") if l.strip())


def grid_score(ds, task, pred, e):
    g = latex_grid(pred)
    if task in ("futoshiki", "sudoku", "mini_sudoku"):
        sol = e["metadata"]["solution"]; n = len(sol[0])
        rows = [[int(c) for c in ln if c in "123456789"] for ln in g.split("\n")]
        rows = [r for r in rows if len(r) == n]
        if rows[:len(sol)] == [list(r) for r in sol]:
            return 1.0
    return float(ds.score_answer(answer=g, entry=e))


def make_grader(kind, data=None):
    """grade(run, text) -> bool. kind 'maths' (rows need id and gold) or 'rg' (data: the RG jsonl with each item's
    generator config in r['rg'])."""
    if kind == "maths":
        mv = {}

        def grade(r, text):
            pred = last_boxed(text or "")
            if pred is None:
                return False
            if r["id"].lower().startswith("hmmt"):
                from math_verify import parse, verify
                g = mv.setdefault(r["gold"], parse("$" + r["gold"] + "$"))
                return bool(verify(g, parse("$" + pred + "$")))
            return C.is_correct(pred, r["gold"])
        return grade
    import reasoning_gym as rg
    meta = {json.loads(l)["id"]: json.loads(l)["rg"] for l in open(data)}
    dcache, memo = {}, {}

    def grade(r, text):
        pred = clean(last_boxed(text or ""))
        if pred is None:
            return False
        k = (r["id"], pred)
        if k not in memo:
            m = meta[r["id"]]; dk = (m["task"], json.dumps(m["cfg"], sort_keys=True), m["seed"], m["size"])
            if dk not in dcache:
                dcache[dk] = rg.create_dataset(m["task"], size=m["size"], seed=m["seed"], **m["cfg"])
            ds = dcache[dk]; e = ds[m["idx"]]
            try:
                sc = grid_score(ds, m["task"], pred, e) if m["task"] in GRID_TASKS else float(ds.score_answer(answer=pred, entry=e))
            except Exception:
                sc = 0.0
            memo[k] = sc >= 1.0
        return memo[k]
    return grade


def group_of(q, kind):
    """Table column of a problem id: the RG level (L0..L3) or the maths set."""
    if kind == "rg":
        return q.split(":")[0].split("_")[-1]
    p = q.split(":")[0].lower()
    return "AIME" if p.startswith("aime") else "HMMT" if "hmmt" in p else "BeyondAIME"
