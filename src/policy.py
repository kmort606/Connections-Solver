# AI ATTRIBUTION: This file was written with the help of Claude (Anthropic's AI assistant).
# Claude drafted the code at Emme's direction; Emme reviewed, ran, and tested it.
"""Game policy: turns group scores into guesses and uses game feedback.

`ScorerPolicy` implements the Solver protocol (PROJECT_CONTEXT.md §5):
    reset(words) / next_guess(remaining_words) / feedback(guess, result)

How feedback is used when use_one_away=True
-------------------------------------------
Every true, still-unsolved group G* has |G* & guess| in {0, 1, 3} after a
"one_away" on `guess` (3 words from one true group + 1 word from another),
and in {0, 1, 2} after a plain "wrong". So:
  * after one_away(G): candidates sharing exactly 2 words with G are impossible,
    and candidates sharing exactly 3 words with G (one word swapped) go first.
  * after wrong(G):    candidates sharing 3+ words with G are impossible.
With use_one_away=False the solver cannot tell "wrong" from "one_away"
(the ablation): it only avoids repeating a guess.

Candidates are ranked by `rank_groups` (greedy / beam / exhaustive), so any
search method Kevin adds in search.py plugs in via the `method` argument.
"""
from __future__ import annotations

import itertools
import math

from src.search import rank_groups


class _MemoScorer:
    """Caches scores so repeated rank_groups calls never re-run the model."""

    def __init__(self, scorer):
        self.scorer = scorer
        self._cache: dict[tuple, float] = {}

    def score(self, words, group):
        key = (tuple(words), tuple(group))
        if key not in self._cache:
            self._cache[key] = self.scorer.score(words, group)
        return self._cache[key]


class ScorerPolicy:
    def __init__(self, scorer, method: str = "greedy", use_one_away: bool = True):
        self.scorer = scorer
        self.method = method
        self.use_one_away = use_one_away
        self.words: tuple[str, ...] = ()
        self._memo: _MemoScorer | None = None
        self.tried: set[frozenset[str]] = set()
        self.one_away: list[frozenset[str]] = []
        self.wrong: list[frozenset[str]] = []

    # -- Solver protocol -----------------------------------------------
    def reset(self, words) -> None:
        self.words = tuple(words)
        self._memo = _MemoScorer(self.scorer)  # fresh cache per puzzle
        self.tried, self.one_away, self.wrong = set(), [], []

    def next_guess(self, remaining_words) -> tuple[str, str, str, str]:
        remaining = tuple(remaining_words)
        k = math.comb(len(remaining), 4)
        ranked = [g for g, _ in rank_groups(remaining, self._memo, self.method, k=k, context=self.words)]
        cands = [g for g in ranked if frozenset(g) not in self.tried and self._feasible(g)]
        if not cands:  # constraints too strict (e.g. noisy hints): fall back to any untried group
            cands = [g for g in ranked if frozenset(g) not in self.tried]
        if not cands:
            cands = ranked
        if self.use_one_away and self.one_away:
            # Prefer the one-word-swap neighbours of an earlier one-away guess.
            near = [g for g in cands if any(len(frozenset(g) & a) == 3 for a in self.one_away)]
            if near:
                cands = near
        return tuple(cands[0])

    def feedback(self, guess, result: str) -> None:
        g = frozenset(guess)
        if result in ("correct", "one_away", "wrong", "repeat"):
            self.tried.add(g)
        if self.use_one_away:
            if result == "one_away":
                self.one_away.append(g)
            elif result == "wrong":
                self.wrong.append(g)

    # -- helpers ---------------------------------------------------------
    def _feasible(self, group) -> bool:
        if not self.use_one_away:
            return True
        c = frozenset(group)
        if any(len(c & a) == 2 for a in self.one_away):
            return False
        if any(len(c & w) >= 3 for w in self.wrong):
            return False
        return True


class RandomSolver:
    """Sanity floor: guess a random untried 4-subset of the remaining words."""

    def __init__(self, seed: int = 0):
        import random
        self.rng = random.Random(seed)
        self.tried: set[frozenset[str]] = set()

    def reset(self, words) -> None:
        self.tried = set()

    def next_guess(self, remaining_words):
        subsets = [c for c in itertools.combinations(sorted(remaining_words), 4) if frozenset(c) not in self.tried]
        return self.rng.choice(subsets or list(itertools.combinations(sorted(remaining_words), 4)))

    def feedback(self, guess, result: str) -> None:
        self.tried.add(frozenset(guess))
