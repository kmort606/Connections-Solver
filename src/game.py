# AI ATTRIBUTION: This file was written with the help of Claude (Anthropic's AI assistant).
# Claude drafted the code at Emme's direction; Emme reviewed, ran, and tested it.
"""Connections game simulator (spec: PROJECT_CONTEXT.md §5).

Rules implemented:
  * guess(group) -> "correct" | "one_away" | "wrong" | "repeat" | "invalid"
  * "one_away" = exactly 3 of the 4 words belong to one still-unsolved true group
  * "wrong" and "one_away" each cost a mistake; "repeat" and "invalid" are free
  * game ends at `max_mistakes` mistakes or when all groups are solved
  * once 3 groups are solved the last group is solved automatically (as in the real game)
"""
from __future__ import annotations

from src.puzzle import Group, Puzzle


class ConnectionsGame:
    def __init__(self, puzzle: Puzzle, max_mistakes: int = 4):
        self.puzzle = puzzle
        self.max_mistakes = max_mistakes
        self.remaining_words: tuple[str, ...] = tuple(puzzle.words)
        self.solved: list[Group] = []
        self.mistakes: int = 0
        self._guessed: set[frozenset[str]] = set()

    # -- state ---------------------------------------------------------
    @property
    def won(self) -> bool:
        return len(self.solved) == len(self.puzzle.groups)

    @property
    def done(self) -> bool:
        return self.won or self.mistakes >= self.max_mistakes

    # -- play ----------------------------------------------------------
    def guess(self, group) -> str:
        if self.done:
            return "invalid"
        words = tuple(str(w).strip().upper() for w in group)
        gset = frozenset(words)
        if len(words) != 4 or len(gset) != 4 or not gset <= set(self.remaining_words):
            return "invalid"
        if gset in self._guessed:
            return "repeat"
        self._guessed.add(gset)

        unsolved = [g for g in self.puzzle.groups if g not in self.solved]
        for g in unsolved:
            if gset == frozenset(g.words):
                self._solve(g)
                return "correct"

        best_overlap = max(len(gset & set(g.words)) for g in unsolved)
        self.mistakes += 1
        return "one_away" if best_overlap == 3 else "wrong"

    def _solve(self, g: Group) -> None:
        self.solved.append(g)
        self.remaining_words = tuple(w for w in self.remaining_words if w not in g.words)
        # Real game: with 3 groups found, the final one is revealed automatically.
        if len(self.solved) == len(self.puzzle.groups) - 1:
            last = next(x for x in self.puzzle.groups if x not in self.solved)
            self.solved.append(last)
            self.remaining_words = ()
