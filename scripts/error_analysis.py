# AI attribution: code written with Claude (Anthropic) from specs our team designed
# (interfaces in PROJECT_CONTEXT.md). Design decisions, experiments, and testing on
# real data by Kevin Mortenson.
"""Hand error analysis: baseline (st_single) vs trained scorer, greedy + hints, val.

Three steps:
  1. trace   (Colab, needs the models) replay both systems on val and log EVERY guess
             python -m scripts.error_analysis trace --model_path $DRIVE/trained_hard
             -> results/traces/<system>_val.json
  2. sheet   build the labeling sheet: 20 val puzzles the trained scorer lost, one row
             per true group that at least one system missed
             python -m scripts.error_analysis sheet
             -> analysis/error_analysis_val.xlsx  (Kevin picks `cause` from the dropdown)
  3. summary count causes by color and by system
             python -m scripts.error_analysis summary
             -> results/error_summary.md

`fooled_by_*` columns: that system's WRONG guesses that used 2+ words of this group,
i.e. where its words got pulled into a false group (red-herring evidence).
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from src.data import load_split
from src.eval import play
from src.puzzle import LEVELS

ROOT = Path(__file__).resolve().parent.parent
TRACES = ROOT / "results" / "traces"
SHEET = ROOT / "analysis" / "error_analysis_val.xlsx"
SUMMARY = ROOT / "results" / "error_summary.md"
SYSTEMS = {"st_single": "st_single_greedy_hintson", "trained": "trained_hard_greedy_hintson"}
CAUSES = {
    "wordplay": "link is about spelling/sound, not meaning (hidden word, homophone, anagram, ___ + word)",
    "trivia": "needs specific knowledge (teams, brands, people, pop culture)",
    "red_herring": "clear category, but its words fit another plausible group and fooled_by shows the system fell for it",
    "rare_word": "an uncommon word, or a word used in an unusual sense",
    "multi_word": "phrases or compound items (SLOT MACHINE)",
    "vague_category": "loose category; many board words 'kind of' fit",
    "other": "none of the above; say why in notes (e.g. 'not reached')",
}
COLOR_FILL = {"yellow": "F9DF6D", "green": "A0C35A", "blue": "B0C4EF", "purple": "BA81C5"}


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


COLUMNS = [  # (key, header, width)
    ("puzzle_id", "puzzle", 8), ("date", "date", 11), ("color", "color", 8),
    ("group_name", "group name", 24), ("words", "group words", 30),
    ("st_single_solved", "st_single solved", 9), ("trained_solved", "trained solved", 9),
    ("cause", "CAUSE (pick)", 16), ("notes", "notes", 28),
    ("fooled_by_st_single", "fooled by (st_single wrong guesses)", 40),
    ("fooled_by_trained", "fooled by (trained wrong guesses)", 40),
    ("all_16_words", "all 16 words", 60),
]


def write_xlsx(rows, path: Path):
    """Readable labeling workbook: colored by level, banded by puzzle, cause dropdown,
    frozen header, and a 'codes' sheet explaining each cause."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "label"
    ws.append([h for _, h, _ in COLUMNS])
    for i, (_, _, w) in enumerate(COLUMNS, start=1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = w
    for c in ws[1]:
        c.font = Font(bold=True)
        c.alignment = Alignment(wrap_text=True, vertical="center")
        c.fill = PatternFill("solid", fgColor="DDDDDD")
    ws.row_dimensions[1].height = 32
    ws.freeze_panes = "E2"                                   # header + puzzle/group columns stay visible

    band = [PatternFill("solid", fgColor="FFFFFF"), PatternFill("solid", fgColor="F2F2F2")]
    cause_fill = PatternFill("solid", fgColor="FFF2CC")
    top = Border(top=Side(style="medium"))
    keys = [k for k, _, _ in COLUMNS]
    prev, b = None, 1
    for r in rows:
        ws.append([r[k] for k in keys])
        row = ws.max_row
        new_puzzle = r["puzzle_id"] != prev
        if new_puzzle:
            b, prev = 1 - b, r["puzzle_id"]
        for j, k in enumerate(keys, start=1):
            c = ws.cell(row, j)
            c.alignment = Alignment(wrap_text=k not in ("all_16_words",), vertical="top")
            c.fill = band[b]
            if new_puzzle:
                c.border = top
        ws.cell(row, keys.index("color") + 1).fill = PatternFill("solid", fgColor=COLOR_FILL[r["color"]])
        ws.cell(row, keys.index("cause") + 1).fill = cause_fill

    dv = DataValidation(type="list", formula1=f"=codes!$A$2:$A${len(CAUSES) + 1}", allow_blank=True,
                        showErrorMessage=True, errorTitle="Unknown code", error="Pick a cause from the list.")
    col = ws.cell(1, keys.index("cause") + 1).column_letter
    dv.add(f"{col}2:{col}{ws.max_row}")
    ws.add_data_validation(dv)
    ws.auto_filter.ref = ws.dimensions

    codes = wb.create_sheet("codes")
    codes.append(["cause", "use when (check in this order, take the first that fits)"])
    for k, v in CAUSES.items():
        codes.append([k, v])
    codes.column_dimensions["A"].width = 16
    codes.column_dimensions["B"].width = 100
    for c in codes[1]:
        c.font = Font(bold=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def read_xlsx(path: Path) -> list[dict]:
    from openpyxl import load_workbook
    ws = load_workbook(path, read_only=True)["label"]
    rows = list(ws.iter_rows(values_only=True))
    header = {h: k for k, h, _ in COLUMNS}
    keys = [header[h] for h in rows[0]]
    return [{k: ("" if v is None else str(v).strip()) for k, v in zip(keys, r)} for r in rows[1:] if any(r)]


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
    if SHEET.exists() and any(r["cause"] for r in read_xlsx(SHEET)):
        raise SystemExit(f"{SHEET} already has labels; not overwriting. Delete it first if you mean to.")
    write_xlsx(rows, SHEET)
    print(f"[sheet] {len(rows)} missed groups from {len({r['puzzle_id'] for r in rows})} puzzles -> {SHEET}")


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
    # "Not attempted": the system missed the group and never made a wrong guess using 2+ of
    # its words, i.e. it ran out of mistakes before getting there (computed, not hand-labeled).
    out.append("\n## Missed groups never attempted (no wrong guess used 2+ of its words)\n")
    out.append("| system | missed | never attempted |\n|---|---|---|")
    for sys_ in SYSTEMS:
        missed = [r for r in rows if r[f"{sys_}_solved"] == "0"]
        never = [r for r in missed if not r.get(f"fooled_by_{sys_}", "").strip()]
        out.append(f"| {sys_} | {len(missed)} | {len(never)} ({len(never) / max(len(missed), 1):.0%}) |")
    return "\n".join(out) + "\n"


def run_summary():
    rows = read_xlsx(SHEET)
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
