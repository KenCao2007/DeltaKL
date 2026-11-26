#!/usr/bin/env python3
"""Strict / lenient accuracy on the budget grid of runs made with eval_rounds --probe-every.

Per run and grid point b (every --probe-every tokens up to the run's budget):
  strict(b)      the run ended on its own (EOS or </think>) by b, with the right final answer
  lenient(b)     ended by b: its final answer; else the forced answer generated at b (r['probes']); at the budget itself the
                 forced answer is the run's own final answer. Exactly what a run with budget b is scored on.
RC (arm NAME_sK, attempt k, budget k x --rc-think): strict = the attempt ended on its own and is right; lenient = the same
when it ended, else its forced answer.
Writes one JSON line per run (--rows; the input of final_table.py) and prints the grid per arm and group.

    python -m trusuco.score.grid_scores --kind maths --rows ROWS.jsonl OUT_DIR [OUT_DIR ...]
    python -m trusuco.score.grid_scores --kind rg --data data/eval/rg_sokoban_test_L01.jsonl --rows ROWS.jsonl OUT_DIR ...
"""
import argparse, collections, gzip, json
from pathlib import Path

from ..eval_rounds import scored_text
from .grade import make_grader, group_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["maths", "rg"], required=True)
    ap.add_argument("--data", default=None, help="rg: the evaluated jsonl (generator configs)")
    ap.add_argument("--rows", default=None, help="write one JSON line per run here")
    ap.add_argument("dirs", nargs="+")
    a = ap.parse_args()
    grade = make_grader(a.kind, a.data)
    runs, rcs, cfg = [], [], None
    for d in a.dirs:
        c = json.load(open(Path(d) / "config.json"))
        cfg = cfg or c
        assert c["probe_every"] and c["budget"] == cfg["budget"], d
        for r in map(json.loads, gzip.open(Path(d) / "rollouts.jsonl.gz", "rt")):
            final_ok = grade(r, scored_text(r))
            if r["arm"].rsplit("_s", 1)[-1].isdigit() and r["kind"].startswith("rc:"):
                k = int(r["arm"].rsplit("_s", 1)[1])
                capped = bool(r["forced"])
                forced_ok = grade(r, r["forced_answer"]) if capped and r.get("forced_answer") else (None if capped else final_ok)
                rcs.append(dict(id=r["id"], sample=r["sample"], arm=r["arm"].rsplit("_s", 1)[0], k=k, budget=k * c["rc_think"],
                                capped=capped, ok=final_ok, lenient_ok=forced_ok))
            else:
                probes = {p["b"]: grade(r, p["text"]) for p in r.get("probes", [])}
                runs.append(dict(id=r["id"], sample=r["sample"], arm=r["arm"], tokens=r["tokens"], natural=not r["forced"],
                                 ok=final_ok, budget=c["budget"], probes=probes))
    if a.rows:
        with open(a.rows, "w") as f:
            for x in runs + rcs:
                f.write(json.dumps(x) + "\n")
    step = cfg["probe_every"]
    missing = 0
    by = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    for x in runs:
        for b in list(range(step, x["budget"], step)) + [x["budget"]]:
            ended = x["natural"] and x["tokens"] <= b
            if ended or b == x["budget"]:
                len_ok = x["ok"]
            elif b in x["probes"]:
                len_ok = x["probes"][b]
            else:
                len_ok = False; missing += 1
            by[x["arm"]][b][x["id"]].append((ended and x["ok"], len_ok, not ended))
    for x in rcs:
        by[x["arm"]][x["budget"]][x["id"]].append((not x["capped"] and x["ok"], bool(x["lenient_ok"]), x["capped"]))
    groups = sorted({group_of(q, a.kind) for d in by.values() for bb in d.values() for q in bb}) + ["All"]
    pp = lambda d, i: 100 * sum(sum(t[i] for t in v) / len(v) for v in d.values()) / len(d)
    for g in groups:
        print(f"\n## {g}   (cell = strict / lenient / unfinished %)\n")
        arms = sorted(by)
        budgets = sorted({b for d in by.values() for b in d})
        print("| budget | " + " | ".join(arms) + " |\n|---|" + "---|" * len(arms))
        for b in budgets:
            cells = []
            for arm in arms:
                d = {q: v for q, v in by[arm].get(b, {}).items() if g == "All" or group_of(q, a.kind) == g}
                cells.append(f"{pp(d, 0):.1f} / {pp(d, 1):.1f} / {pp(d, 2):.0f}%" if d else "")
            print(f"| {b // 1024}k | " + " | ".join(cells) + " |")
    print(f"\nruns {len(runs)}, RC attempt rows {len(rcs)}, grid points without a probe (scored wrong): {missing}")


if __name__ == "__main__":
    main()
