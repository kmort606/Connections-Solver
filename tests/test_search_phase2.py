# AI attribution: code written with Claude (Anthropic) from specs our team designed
# (interfaces in PROJECT_CONTEXT.md). Design decisions, experiments, and testing on
# real data by Kevin Mortenson.
"""Exhaustive + beam search checks. Run:  python -m pytest -q"""
import itertools
import random
import time

import pytest

from src.eval import play
from src.policy import ScorerPolicy
from src.search import (beam_partition_scores, best_partition, best_partition_scores,
                        rank_groups, score_all_subsets)
from tests.fixtures import FIXTURE_A as P


def all_partitions(words):
    """Brute force: every way to split `words` into groups of 4."""
    words = list(words)
    if not words:
        yield []
        return
    first, rest = words[0], words[1:]
    for others in itertools.combinations(rest, 3):
        g = tuple(sorted((first,) + others, key=words.index))
        left = [w for w in rest if w not in others]
        for p in all_partitions(left):
            yield [g] + p


def random_table(words, seed=0):
    rng = random.Random(seed)
    return {g: rng.random() for g in itertools.combinations(words, 4)}


@pytest.mark.parametrize("n", [8, 12])
def test_exhaustive_matches_brute_force(n):
    words = tuple(f"W{i}" for i in range(n))
    table = random_table(words, seed=n)
    dp = best_partition_scores(words, table)
    brute = {g: float("-inf") for g in table}
    for p in all_partitions(words):
        total = sum(table[g] for g in p)
        for g in p:
            brute[g] = max(brute[g], total)
    assert all(dp[g] == pytest.approx(brute[g]) for g in table)


def test_best_partition_is_a_valid_split():
    words = tuple(f"W{i}" for i in range(12))
    table = random_table(words)
    part = best_partition(words, table)
    assert sorted(w for g, _ in part for w in g) == sorted(words)
    best_total = max(sum(table[g] for g in p) for p in all_partitions(words))
    assert sum(s for _, s in part) == pytest.approx(best_total)


def test_beam_with_huge_width_equals_exhaustive():
    words = tuple(f"W{i}" for i in range(12))
    table = random_table(words, seed=3)
    ex, bm = best_partition_scores(words, table), beam_partition_scores(words, table, beam_width=10**6)
    assert all(bm[g] == pytest.approx(ex[g]) for g in table)


class DecoyTable:
    """True groups score 0.6; a tempting decoy (3 fish + PINK) scores 0.9.
    Everything else 0. Greedy grabs the decoy; exhaustive sees that the decoy
    leaves the rest unsolvable and prefers a true group."""
    def __init__(self, puzzle):
        self.true = {frozenset(g.words) for g in puzzle.groups}
    def score(self, words, group):
        g = frozenset(group)
        if g == frozenset({"BASS", "TROUT", "COD", "PINK"}):
            return 0.9
        return 0.6 if g in self.true else 0.0


def test_exhaustive_avoids_greedy_trap():
    sc = DecoyTable(P)
    greedy_top = rank_groups(P.words, sc, "greedy", k=1)[0][0]
    exh_top = rank_groups(P.words, sc, "exhaustive", k=1)[0][0]
    assert set(greedy_top) == {"BASS", "TROUT", "COD", "PINK"}
    assert frozenset(exh_top) in sc.true


@pytest.mark.parametrize("method", ["greedy", "beam", "exhaustive"])
def test_rank_groups_returns_full_sorted_list(method):
    ranked = rank_groups(P.words, DecoyTable(P), method, k=1820, context=P.words)
    assert len(ranked) == 1820 and len({frozenset(g) for g, _ in ranked}) == 1820
    assert all(ranked[i][1] >= ranked[i + 1][1] for i in range(1819))


@pytest.mark.parametrize("method", ["beam", "exhaustive"])
def test_plugs_into_emmes_policy_and_wins(method):
    r = play(ScorerPolicy(DecoyTable(P), method=method), P)
    assert r["won"] and r["mistakes"] == 0   # greedy would burn a mistake on the decoy


def test_exhaustive_is_fast_enough():
    words = tuple(f"W{i}" for i in range(16))
    table = random_table(words)
    t0 = time.time()
    best_partition_scores(words, table)
    assert time.time() - t0 < 5.0
