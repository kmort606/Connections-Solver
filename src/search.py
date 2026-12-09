# AI attribution: code written with Claude (Anthropic) from specs our team designed
# (interfaces in PROJECT_CONTEXT.md). Design decisions, experiments, and testing on
# real data by Kevin Mortenson.
"""Search over groupings: greedy, beam, exhaustive.

Key trick: a board of n words has C(n,4) candidate groups (1,820 for 16). Score
each ONCE into a table; every search method then just reads the table.

A *partition* = the remaining words split into groups of 4. Its score = the SUM
of its group scores. (For the trained scorer, use log-probabilities so the sum
means "probability that all groups are right".)

How each method ranks a single group (what rank_groups returns):
  greedy      the group's own score.
  exhaustive  the score of the BEST full partition that contains the group.
              The top group is therefore a group from the single most plausible
              complete solution -- not just the tightest-looking 4 words.
  beam        same idea, but only partitions that survive a beam of width B are
              considered (cheaper, approximate). Groups no surviving partition
              uses are ranked after, by their own score.
"""
from __future__ import annotations

import itertools
from functools import lru_cache

Group4 = tuple[str, str, str, str]


def score_all_subsets(words, scorer, context=None) -> dict[Group4, float]:
    """Score every 4-word subset of `words`.

    `context` = the word list handed to scorer.score (defaults to `words`).
    Pass the full 16 to keep the original puzzle as context after groups are solved.
    """
    words = tuple(words)
    ctx = tuple(context) if context is not None else words
    return {g: scorer.score(ctx, g) for g in itertools.combinations(words, 4)}


def _top_k(table: dict, k: int):
    return sorted(table.items(), key=lambda kv: (-kv[1], kv[0]))[:k]


# --------------------------------------------------------------------------- #
# Bitmask helpers: word i <-> bit i, a group <-> a 4-bit mask
# --------------------------------------------------------------------------- #
def _masks(words, table):
    idx = {w: i for i, w in enumerate(words)}
    to_mask = lambda g: sum(1 << idx[w] for w in g)
    by_mask = {to_mask(g): (g, s) for g, s in table.items()}
    # groups that contain word i, as masks (used to expand partitions canonically)
    with_word = [[m for m in by_mask if m >> i & 1] for i in range(len(words))]
    return by_mask, with_word


def _lowest_bit(mask: int) -> int:
    return (mask & -mask).bit_length() - 1


# --------------------------------------------------------------------------- #
# Exhaustive: dynamic programming over sets of words
# --------------------------------------------------------------------------- #
def best_partition_scores(words, table) -> dict[Group4, float]:
    """For every group g: s(g) + best score of partitioning the OTHER words.

    best(mask) = best partition score of the words in `mask`. Every partition has
    exactly one group holding mask's lowest word, so
        best(mask) = max over groups g containing that word: s(g) + best(mask - g)
    Memoised, this visits each word-set once (~300k steps for 16 words) instead
    of enumerating all 2,627,625 partitions.
    """
    words = tuple(words)
    by_mask, with_word = _masks(words, table)

    @lru_cache(maxsize=None)
    def best(mask: int) -> float:
        if mask == 0:
            return 0.0
        i = _lowest_bit(mask)
        return max(by_mask[m][1] + best(mask ^ m) for m in with_word[i] if m & mask == m)

    full = (1 << len(words)) - 1
    return {g: s + best(full ^ m) for m, (g, s) in by_mask.items()}


def best_partition(words, table) -> list[tuple[Group4, float]]:
    """The single best full partition (groups best-first by own score)."""
    remaining, out = list(words), []
    while remaining:
        sub = {g: s for g, s in table.items() if set(g) <= set(remaining)}
        g = _top_k(best_partition_scores(remaining, sub), 1)[0][0]
        out.append((g, table[g]))
        remaining = [w for w in remaining if w not in g]
    return sorted(out, key=lambda kv: -kv[1])


# --------------------------------------------------------------------------- #
# Beam search
# --------------------------------------------------------------------------- #
def beam_partition_scores(words, table, beam_width: int = 50) -> dict[Group4, float]:
    """Build partitions one group at a time, keeping only the top `beam_width`
    partial partitions (by summed score) after each step. Each step adds a group
    containing the lowest remaining word, so the same partition is never built
    twice in a different order."""
    words = tuple(words)
    by_mask, with_word = _masks(words, table)
    full = (1 << len(words)) - 1
    beam = [(0.0, 0, ())]  # (score so far, used-words mask, chosen group masks)
    for _ in range(len(words) // 4):
        nxt = []
        for score, used, chosen in beam:
            free = full ^ used
            i = _lowest_bit(free)
            for m in with_word[i]:
                if m & free == m:
                    nxt.append((score + by_mask[m][1], used | m, chosen + (m,)))
        nxt.sort(key=lambda t: -t[0])
        beam = nxt[:beam_width]

    best: dict[Group4, float] = {}
    for score, _, chosen in beam:  # complete partitions
        for m in chosen:
            g = by_mask[m][0]
            best[g] = max(best.get(g, float("-inf")), score)
    # groups in no surviving partition: rank below all of those, by own score
    floor = min(best.values()) if best else 0.0
    lo, hi = min(table.values()), max(table.values())
    span = (hi - lo) or 1.0
    for g, s in table.items():
        if g not in best:
            best[g] = floor - 1.0 - (hi - s) / span  # in (floor-2, floor-1], keeps own-score order
    return best


# --------------------------------------------------------------------------- #
# Public API (PROJECT_CONTEXT.md §5)
# --------------------------------------------------------------------------- #
def greedy_partition(words, scorer, context=None) -> list[tuple[Group4, float]]:
    """Pick the best group, remove its words, repeat -> 4 groups (best first)."""
    remaining = list(words)
    table = score_all_subsets(remaining, scorer, context)
    picks = []
    while len(remaining) >= 4:
        live = {g: s for g, s in table.items() if set(g) <= set(remaining)}
        g, s = _top_k(live, 1)[0]  # ties broken alphabetically -> deterministic
        picks.append((g, s))
        remaining = [w for w in remaining if w not in g]
    return picks


def rank_groups(words, scorer, method: str = "greedy", k: int = 20, context=None,
                beam_width: int = 50):
    """Ranked candidate groups (best first) among `words`, as (group, rank_score).

    rank_score is the group's own score for greedy, and the best partition score
    containing it for exhaustive / beam (see module docstring).
    """
    words = tuple(words)
    table = score_all_subsets(words, scorer, context)
    if method == "greedy":
        return _top_k(table, k)
    if method == "exhaustive":
        return _top_k(best_partition_scores(words, table), k)
    if method == "beam":
        return _top_k(beam_partition_scores(words, table, beam_width), k)
    raise ValueError(f"unknown method {method!r}")
