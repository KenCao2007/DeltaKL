#!/usr/bin/env python3
"""Accuracy of every method at one budget, strict and lenient, from grid_scores.py --rows.

  strict   the run ended on its own by the budget, with the right answer
  lenient  ended by the budget: its answer; else the forced answer at the budget (the run's own final answer at its budget)
  RC       the attempt whose budget k x rc_think equals --budget: strict = not capped and right; lenient = its forced answer
A run whose own budget is below --budget is scored at its own budget (R1 Single at 128k: 126,976, its position limit;
RG Single: 32k, as in the paper). Per problem, a method's score is the mean over its samples; a set's score is the mean over
problems. Default output: per group, mean [95% CI] (problem-level bootstrap). With --delta-vs: the paper's Table 1 format,
accuracy +- 1 SE over problems and the paired gain over each --delta-vs arm +- paired SE (--group for one set).

    python -m trusuco.score.final_table ROWS.jsonl [SINGLE_ROWS.jsonl] --kind maths --budget 32768 --lenient \
        --arm single=Single --arm base=Base --arm rc=RC --arm dt8=Delethink --arm trained=Trained \
        --delta-vs single base [--group AIME]
"""
import argparse, collections, json
import numpy as np

from .grade import group_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", nargs="+")
    ap.add_argument("--kind", choices=["rg", "maths"], required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--arm", action="append", required=True, help="ARM=Label, in table order")
    ap.add_argument("--groups", nargs="*", default=None, help="column order (default: sorted) ; 'All' is always added")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--delta-vs", nargs="*", default=None,
                    help="pooled table instead (all problems together): accuracy and the paired gain over each of these arms")
    ap.add_argument("--lenient", action="store_true", help="with --delta-vs: lenient instead of strict")
    ap.add_argument("--group", default=None, help="with --delta-vs: only this group's problems (e.g. AIME, BeyondAIME, HMMT, L0)")
    a = ap.parse_args()
    B = a.budget
    labels = dict(x.split("=", 1) for x in a.arm)
    # score[arm][problem] -> list of (strict, lenient); eff[arm] -> set of budgets actually used
    score = collections.defaultdict(lambda: collections.defaultdict(list))
    eff = collections.defaultdict(set)
    for f in a.rows:
        for x in map(json.loads, open(f)):
            if x["arm"] not in labels:
                continue
            if a.group and group_of(x["id"], a.kind) != a.group:
                continue
            if "k" in x:                                            # RC attempt row
                if x["budget"] != B:
                    continue
                score[x["arm"]][x["id"]].append((not x["capped"] and bool(x["ok"]), bool(x["lenient_ok"])))
                eff[x["arm"]].add(B)
                continue
            b = min(B, x["budget"])
            ended = x["natural"] and x["tokens"] <= b
            if ended or b == x["budget"]:
                len_ok = bool(x["ok"])
            else:
                len_ok = bool(x["probes"][str(b)] if str(b) in x["probes"] else x["probes"][b])
            score[x["arm"]][x["id"]].append((ended and bool(x["ok"]), len_ok))
            eff[x["arm"]].add(b)
    if a.delta_vs:
        return pooled_delta(a, labels, score, eff, B)
    groups = a.groups or sorted({group_of(q, a.kind) for d in score.values() for q in d})
    rng = np.random.default_rng(0)

    def cell(arm, g, i):
        qs = sorted(q for q in score[arm] if g == "All" or group_of(q, a.kind) == g)
        if not qs:
            return "", 0, 0
        v = np.array([np.mean([t[i] for t in score[arm][q]]) for q in qs]) * 100
        bs = v[rng.integers(0, len(v), size=(a.boot, len(v)))].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        k = {len(score[arm][q]) for q in qs}
        return f"{v.mean():.1f} [{lo:.1f}, {hi:.1f}]", len(qs), max(k)

    cols = groups + ["All"]
    out = []
    for i, name in ((0, "Strict"), (1, "Lenient")):
        out.append(f"\n**{name} accuracy (%) at {B // 1024}k, mean [95% CI]**\n")
        out.append("| Method | " + " | ".join(cols) + " |")
        out.append("|---|" + "---|" * len(cols))
        meta = {}
        for arm in labels:
            cs = []
            for g in cols:
                c, n, k = cell(arm, g, i)
                cs.append(c); meta.setdefault(g, set()).add((n, k))
            note = "" if eff[arm] == {B} else f" ({'/'.join(f'{b // 1024}k' if b % 1024 == 0 else str(b) for b in sorted(eff[arm]))})"
            out.append(f"| {labels[arm]}{note} | " + " | ".join(cs) + " |")
    ns = {g: sorted({n for n, _ in v}) for g, v in meta.items()}
    ks = sorted({k for v in meta.values() for _, k in v})
    out.append("\nProblems per column: " + ", ".join(f"{g} {'/'.join(map(str, ns[g]))}" for g in cols) +
               f"; samples per problem: {'/'.join(map(str, ks))}.")
    print("\n".join(out))


def pooled_delta(a, labels, score, eff, B):
    """All problems pooled: accuracy +- SE (over problems) and the paired gain over each --delta-vs arm +- paired SE
    (SE of the per-problem differences, problems both arms ran). Best value per column in bold."""
    i = 1 if a.lenient else 0
    per = {arm: {q: 100 * np.mean([t[i] for t in v]) for q, v in score[arm].items()} for arm in labels}
    rows = {}
    for arm in labels:
        v = np.array(list(per[arm].values()))
        r = {"acc": (v.mean(), v.std(ddof=1) / np.sqrt(len(v)), len(v))}
        for ref in a.delta_vs:
            if ref == arm:
                continue
            qs = sorted(set(per[arm]) & set(per[ref]))
            d = np.array([per[arm][q] - per[ref][q] for q in qs])
            r[ref] = (d.mean(), d.std(ddof=1) / np.sqrt(len(d)), len(d))
        rows[arm] = r
    best = {c: max(r[c][0] for r in rows.values() if c in r) for c in ["acc"] + a.delta_vs}
    fmt = lambda m, s, c: (f"**{m:+.1f} ± {s:.1f}**" if c != "acc" else f"**{m:.1f} ± {s:.1f}**") if abs(m - best[c]) < 1e-9 \
        else (f"{m:+.1f} ± {s:.1f}" if c != "acc" else f"{m:.1f} ± {s:.1f}")
    name = "Lenient" if a.lenient else "Strict"
    head = ["Method", f"{name} acc. (%)"] + [f"Δ vs {labels[r]}" for r in a.delta_vs]
    out = ["| " + " | ".join(head) + " |", "|---|" + "---|" * (len(head) - 1)]
    for arm, r in rows.items():
        note = "" if eff[arm] == {B} else f" ({'/'.join(f'{b // 1024}k' if b % 1024 == 0 else f'{b:,}' for b in sorted(eff[arm]))})"
        cs = [fmt(*r["acc"][:2], "acc")] + [fmt(*r[ref][:2], ref) if ref in r else "—" for ref in a.delta_vs]
        out.append(f"| {labels[arm]}{note} | " + " | ".join(cs) + " |")
    n = sorted({r["acc"][2] for r in rows.values()})
    out.append(f"\n{name} accuracy at {B // 1024}k, all sets pooled ({'/'.join(map(str, n))} problems). ± = 1 SE over problems; "
               f"Δ ± = paired SE (per-problem differences).")
    print("\n".join(out))


if __name__ == "__main__":
    main()
