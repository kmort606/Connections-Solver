# AI attribution: code written with Claude (Anthropic) from specs our team designed
# (interfaces in PROJECT_CONTEXT.md). Design decisions, experiments, and testing on
# real data by Kevin Mortenson.
"""Checks for the analysis scripts. Run:  python -m pytest -q"""
import numpy as np

from scripts.analyze import binom_two_sided, paired
from scripts.error_analysis import Recorder, build_rows, summarize, trace
from src.baseline import EmbeddingScorer
from src.policy import ScorerPolicy
from tests.fixtures import FIXTURE_A as P


def _res(rows):
    return {"per_puzzle": [{"id": i, "won": w, "groups_correct": g} for i, (w, g) in enumerate(rows)]}


def test_binomial_p_values():
    assert binom_two_sided(5, 10) == 1.0
    assert abs(binom_two_sided(0, 5) - 2 / 32) < 1e-12
    assert binom_two_sided(0, 0) == 1.0


def test_paired_counts_and_ci():
    a = _res([(True, [1, 1, 1, 1]), (False, [1, 0, 0, 0]), (False, [0, 0, 0, 0])])
    b = _res([(False, [1, 0, 0, 0]), (False, [1, 0, 0, 0]), (False, [0, 1, 0, 0])])
    m = paired(a, b, n_boot=500)
    assert (m["groups_a"], m["groups_b"]) == (5, 3)
    assert (m["a_better"], m["b_better"]) == (1, 1) and (m["only_a_won"], m["only_b_won"]) == (1, 0)
    assert abs(m["mean_diff"] - 2 / 3) < 1e-9 and m["ci"][0] <= m["mean_diff"] <= m["ci"][1]


class OneHot(EmbeddingScorer):
    def _embed_puzzle(self, words):
        gi = {w: i for i, g in enumerate(P.groups) for w in g.words}
        return np.stack([np.eye(4)[gi[w]] + 0.01 for w in words])


def test_trace_records_every_guess():
    t = trace(ScorerPolicy(OneHot(), method="greedy"), [P])
    log = t[str(P.id)]
    assert [res for _, res in log] == ["correct"] * 3            # 4th group auto-solves
    assert all(len(g) == 4 for g, _ in log)


def test_sheet_rows_and_fooled_by():
    pid = str(P.id)
    results = {"st_single": {pid: {"won": False, "groups_correct": [1, 0, 0, 0]}},
               "trained": {pid: {"won": False, "groups_correct": [1, 1, 0, 0]}}}
    traces = {"st_single": {pid: [[["RED", "BLUE", "SALMON", "TWO"], "wrong"]]},
              "trained": {pid: [[["BASS", "DRUM", "GUITAR", "PIANO"], "one_away"]]}}
    rows = build_rows([P], results, traces, n=5)
    assert [r["color"] for r in rows] == ["green", "blue", "purple"]   # yellow solved by both
    green = rows[0]
    assert (green["st_single_solved"], green["trained_solved"]) == (0, 1)
    assert "RED/BLUE/SALMON/TWO (wrong)" in green["fooled_by_st_single"]
    assert "one_away" in rows[1]["fooled_by_trained"] and rows[2]["fooled_by_trained"] == ""


def test_summary_counts_labels():
    rows = [{"puzzle_id": "1", "color": "purple", "cause": "wordplay", "st_single_solved": "0", "trained_solved": "0"},
            {"puzzle_id": "1", "color": "blue", "cause": "red_herring", "st_single_solved": "0", "trained_solved": "1"},
            {"puzzle_id": "2", "color": "green", "cause": "", "st_single_solved": "1", "trained_solved": "0"}]
    text = summarize(rows)
    assert "1 rows still unlabeled" in text and "| wordplay | 0 | 0 | 0 | 1 | 1 |" in text
    assert "Fixed by training (st_single missed, trained solved) (1 labeled)" in text
    assert "| st_single | 2 | 2 (100%) |" in text and "| trained | 2 | 2 (100%) |" in text


def test_recorder_passes_through():
    class S:
        def reset(self, w): self.r = True
        def next_guess(self, rem): return tuple(rem[:4])
        def feedback(self, g, r): self.last = r
    s = S(); rec = Recorder(s)
    rec.reset(P.words); g = rec.next_guess(P.words); rec.feedback(g, "wrong")
    assert s.last == "wrong" and rec.log == [[list(g), "wrong"]]


def test_xlsx_roundtrip_with_labels(tmp_path):
    from scripts.error_analysis import read_xlsx, write_xlsx
    pid = str(P.id)
    results = {"st_single": {pid: {"won": False, "groups_correct": [1, 0, 0, 0]}},
               "trained": {pid: {"won": False, "groups_correct": [1, 1, 0, 0]}}}
    rows = build_rows([P], results, {"st_single": {}, "trained": {}}, n=5)
    rows[0]["cause"] = "red_herring"
    f = tmp_path / "sheet.xlsx"
    write_xlsx(rows, f)
    back = read_xlsx(f)
    assert len(back) == 3 and back[0]["cause"] == "red_herring" and back[1]["cause"] == ""
    assert back[0]["st_single_solved"] == "0" and back[0]["trained_solved"] == "1"
    assert "| red_herring | 0 | 1 | 0 | 0 | 1 |" in summarize(back)
