# AI ATTRIBUTION: This file was written with the help of Claude (Anthropic's AI assistant).
# Claude drafted the code at Emme's direction; Emme reviewed, ran, and tested it.
"""Evaluation: play solvers through ConnectionsGame and log results JSON.

    from src.eval import evaluate
    evaluate(solver, puzzles, "baseline_st_single_greedy", {"scorer": "st_single"}, split="test")

Metrics (PROJECT_CONTEXT.md §6): solve rate, group accuracy by level, average mistakes.
Group accuracy by level = fraction of puzzles where that color group was solved
(the auto-solved last group counts as solved, as in the real game).
"""
from __future__ import annotations

import json
from pathlib import Path

from src.game import ConnectionsGame
from src.policy import RandomSolver  # noqa: F401  (re-exported for convenience)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
MAX_TURNS = 60  # safety cap: a solver stuck on invalid/repeat guesses gives up


def play(solver, puzzle, max_mistakes: int = 4) -> dict:
    game = ConnectionsGame(puzzle, max_mistakes=max_mistakes)
    solver.reset(puzzle.words)
    wasted = 0  # invalid / repeat guesses (cost nothing in-game but we log them)
    for _ in range(MAX_TURNS):
        if game.done:
            break
        guess = solver.next_guess(game.remaining_words)
        result = game.guess(guess)
        solver.feedback(guess, result)
        if result in ("invalid", "repeat"):
            wasted += 1
    correct = [0, 0, 0, 0]
    for g in game.solved:
        correct[g.level] = 1
    row = {"id": puzzle.id, "won": game.won, "groups_correct": correct,
           "mistakes": game.mistakes, "wasted_turns": wasted}
    if hasattr(solver, "stats"):  # e.g. LLMSolver: unparseable / invalid reply counts
        row.update(solver.stats())
    return row


def summarize(per_puzzle: list[dict]) -> dict:
    n = len(per_puzzle)
    return {
        "solve_rate": sum(r["won"] for r in per_puzzle) / n,
        "group_acc_by_level": [sum(r["groups_correct"][i] for r in per_puzzle) / n for i in range(4)],
        "avg_mistakes": sum(r["mistakes"] for r in per_puzzle) / n,
    }


def evaluate(solver, puzzles, run_name: str, config: dict | None = None, split: str = "test",
             out_dir: Path | str | None = RESULTS_DIR, progress: bool = True) -> dict:
    """Play every puzzle, return the results dict and (if out_dir) write it to
    `<out_dir>/<run_name>_<split>.json`."""
    it = puzzles
    if progress:
        try:
            from tqdm import tqdm
            it = tqdm(puzzles, desc=run_name, leave=False)
        except ImportError:
            pass
    per_puzzle = [play(solver, p) for p in it]
    out = {"run": run_name, "config": config or {}, "split": split,
           "summary": summarize(per_puzzle), "per_puzzle": per_puzzle}
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{run_name}_{split}.json").write_text(json.dumps(out, indent=1))
    return out
