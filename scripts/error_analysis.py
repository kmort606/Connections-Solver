"""Hand error analysis: baseline (st_single) vs trained scorer, greedy + hints, val.

Three steps:
  1. trace   (Colab, needs the models) replay both systems on val and log EVERY guess
             python -m scripts.error_analysis trace --model_path $DRIVE/trained_hard
             -> results/traces/<system>_val.json
  2. sheet   build the labeling sheet: 20 val puzzles the trained scorer lost, one row
             per true group that at least one system missed
             python -m scripts.error_analysis sheet
             -> analysis/error_analysis_val.csv   (Kevin fills the `cause` column)
  3. summary count causes by color and by system
             python -m scripts.error_analysis summary
             -> results/error_summary.md

`fooled_by_*` columns: that system's WRONG guesses that used 2+ words of this group,
i.e. where its words got pulled into a false group (red-herring evidence).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from src.data import load_split
from src.eval import play
from src.puzzle import LEVELS

ROOT = Path(__file__).resolve().parent.parent
TRACES = ROOT / "results" / "traces"
SHEET = ROOT / "analysis" / "error_analysis_val.csv"
SUMMARY = ROOT / "results" / "error_summary.md"
SYSTEMS = {"st_single": "st_single_greedy_hintson", "trained": "trained_hard_greedy_hintson"}
CAUSES = ["wordplay", "red_herring", "rare_word", "multi_word", "trivia", "vague_category", "other"]


# --------------------------------------------------------------------------- #
# 1. trace
# --------------------------------------------------------------------------- #
class Recorder:
    """Wraps any Solver and records (guess, result) for each turn."""

    def __init__(self, solver):
        self.solver, self.log = solver, []

    def reset(self, words):
        self.log = []
        self.solver.reset(words)

    def next_guess(self, remaining):
        return self.solver.next_guess(remaining)

    def feedback(self, guess, result):
        self.log.append([list(guess), result])
        self.solver.feedback(guess, result)


def trace(solver, puzzles) -> dict:
    """{puzzle id: [[guess words], result], ...]} for every puzzle."""
    rec, out = Recorder(solver), {}
    for p in puzzles:
        play(rec, p)
        out[str(p.id)] = rec.log
    return out


def run_trace(model_path: str, split: str = "val"):
    from src.baseline import make_scorer
    from src.policy import ScorerPolicy
    from src.scorer import TrainedScorer
    puzzles = load_split(split)
    TRACES.mkdir(parents=True, exist_ok=True)
    for name, scorer in [("st_single", make_scorer("st_single")), ("trained", TrainedScorer(model_path))]:
        t = trace(ScorerPolicy(scorer, method="greedy", use_one_away=True), puzzles)
        (TRACES / f"{name}_{split}.json").write_text(json.dumps(t, indent=1))
        print(f"[trace] {name}: {len(t)} puzzles -> {TRACES / f'{name}_{split}.json'}")


# --------------------------------------------------------------------------- #
# 2. sheet
# --------------------------------------------------------------------------- #
def _fooled_by(group_words, log) -> str:
    g = set(group_words)
    hits = [f"{'/'.join(guess)} ({res})" for guess, res in log
            if res in ("wrong", "one_away") and len(g & set(guess)) >= 2]
    return "; ".join(hits)


def build_rows(puzzles, results: dict, traces: dict, n: int = 20, seed: int = 0) -> list[dict]:
    """results/traces: {system: {puzzle id(str): per_puzzle row / guess log}}."""
    lost = [p for p in puzzles if not results["trained"][str(p.id)]["won"]]
    pick = sorted(random.Random(seed).sample(lost, min(n, len(lost))), key=lambda p: p.date)
    rows = []
    for p in pick:
        for g in sorted(p.groups, key=lambda g: g.level):
            solved = {s: results[s][str(p.id)]["groups_correct"][g.level] for s in SYSTEMS}
            if all(solved.values()):
                continue
            rows.append({"puzzle_id": p.id, "date": p.date, "color": LEVELS[g.level],
                         "group_name": g.name, "words": ", ".join(g.words),
                         "st_single_solved": solved["st_single"], "trained_solved": solved["trained"],
                         "fooled_by_st_single": _fooled_by(g.words, traces["st_single"].get(str(p.id), [])),
                         "fooled_by_trained": _fooled_by(g.words, traces["trained"].get(str(p.id), [])),
                         "all_16_words": ", ".join(p.words), "cause": "", "notes": ""})
    return rows


def run_sheet(n: int, split: str = "val"):
    puzzles = load_split(split)
    results, traces = {}, {}
    for s, run in SYSTEMS.items():
        r = json.loads((ROOT / "results" / f"{run}_{split}.json").read_text())
        results[s] = {str(x["id"]): x for x in r["per_puzzle"]}
        f = TRACES / f"{s}_{split}.json"
        traces[s] = json.loads(f.read_text()) if f.exists() else {}
        if not f.exists():
            print(f"[sheet] no trace for {s} (fooled_by column will be empty): run `trace` first")
    rows = build_rows(puzzles, results, traces, n)
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    if SHEET.exists() and any(r["cause"] for r in csv.DictReader(SHEET.open(encoding="utf-8"))):
        raise SystemExit(f"{SHEET} already has labels; not overwriting. Delete it first if you mean to.")
    with SHEET.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[sheet] {len(rows)} missed groups from {len({r['puzzle_id'] for r in rows})} puzzles -> {SHEET}")
    print("        cause codes: " + ", ".join(CAUSES))


# --------------------------------------------------------------------------- #
# 3. summary
# --------------------------------------------------------------------------- #
def summarize(rows) -> str:
    bad = sorted({r["cause"] for r in rows} - set(CAUSES) - {""})
    unlabeled = sum(1 for r in rows if not r["cause"].strip())
    out = [f"# Error analysis: {len(rows)} missed groups, {len({r['puzzle_id'] for r in rows})} val puzzles\n"]
    if unlabeled:
        out.append(f"**{unlabeled} rows still unlabeled.**\n")
    if bad:
        out.append(f"**Unknown cause codes: {bad}** (allowed: {', '.join(CAUSES)})\n")
    for title, cond in [("Missed by st_single (pretrained)", lambda r: r["st_single_solved"] == "0"),
                        ("Missed by trained", lambda r: r["trained_solved"] == "0"),
                        ("Fixed by training (st_single missed, trained solved)",
                         lambda r: r["st_single_solved"] == "0" and r["trained_solved"] == "1"),
                        ("Broken by training (st_single solved, trained missed)",
                         lambda r: r["st_single_solved"] == "1" and r["trained_solved"] == "0")]:
        sub = [r for r in rows if cond(r) and r["cause"]]
        c = Counter((r["cause"], r["color"]) for r in sub)
        out.append(f"\n## {title} ({len(sub)} labeled)\n")
        out.append("| cause | " + " | ".join(LEVELS) + " | total |\n|---|---|---|---|---|---|")
        for cause in CAUSES:
            tot = sum(c[(cause, col)] for col in LEVELS)
            if tot:
                out.append(f"| {cause} | " + " | ".join(str(c[(cause, col)]) for col in LEVELS) + f" | {tot} |")
    return "\n".join(out) + "\n"


def run_summary():
    rows = list(csv.DictReader(SHEET.open(encoding="utf-8")))
    text = summarize(rows)
    SUMMARY.write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trace")
    t.add_argument("--model_path", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--n", type=int, default=20)
    sub.add_parser("summary")
    a = ap.parse_args()
    if a.cmd == "trace":
        run_trace(a.model_path)
    elif a.cmd == "sheet":
        run_sheet(a.n)
    else:
        run_summary()


if __name__ == "__main__":
    main()
