# AI attribution: code written with Claude (Anthropic) from specs our team designed
# (interfaces in PROJECT_CONTEXT.md). Design decisions, experiments, and testing on
# real data by Kevin Mortenson.
"""Training examples for the trained group scorer: positives + negatives.

Each example is a 4-word group with label 1 (a true group) or 0 (not one).
Every negative comes from the SAME puzzle as its positives, so the model learns
to tell the true group apart from the words sitting right next to it on the board.

Negative types (named by how the 4 words split across the true groups):
    "3+1"     3 words from one true group + 1 intruder  -> exactly a "one away" guess
    "2+2"     2 + 2 from two different groups
    "random"  any 4 board words that aren't a true group (mostly 2+1+1 / 1+1+1+1)

mode="hard"   -> mix of 3+1 / 2+2 / some random   (default MIX_HARD)
mode="random" -> all random                         (the comparison variation)

Usage:
    from src.negatives import build_examples, to_text
    ex = build_examples(load_split("train"), mode="hard", neg_ratio=4, seed=0)
    python -m src.negatives --mode hard --ratio 4      # counts + one puzzle's examples
"""
from __future__ import annotations

import argparse
import itertools
import random
from collections import Counter
from dataclasses import dataclass

from src.puzzle import Puzzle

Group4 = tuple[str, str, str, str]

# Fraction of negatives of each kind. Hard mode keeps some random negatives so the
# model still sees the "obviously wrong" groups that make up most of the 1,820
# subsets search will score.
MIX_HARD = {"3+1": 0.4, "2+2": 0.4, "random": 0.2}
MIX_RANDOM = {"random": 1.0}


@dataclass(frozen=True)
class Example:
    group: Group4      # word order already shuffled
    label: int         # 1 = true group, 0 = not
    kind: str          # "pos" | "3+1" | "2+2" | "random"
    puzzle_id: int
    level: int         # true group's level (0-3) for positives, -1 for negatives


def to_text(group) -> str:
    """The string the cross-encoder reads: 'W1, W2, W3, W4'."""
    return ", ".join(group)


def structure(group, puzzle: Puzzle) -> str:
    """How a 4-word group splits over the true groups: '4', '3+1', '2+2', '2+1+1', '1+1+1+1'."""
    where = {w: i for i, g in enumerate(puzzle.groups) for w in g.words}
    counts = sorted(Counter(where[w] for w in group).values(), reverse=True)
    return "+".join(map(str, counts))


# --------------------------------------------------------------------------- #
# Samplers: each returns one 4-word group (unshuffled) from puzzle p
# --------------------------------------------------------------------------- #
def _pair(rng, a=None):
    """(base group, other group) indices; base fixed to `a` if given."""
    if a is None:
        return tuple(rng.sample(range(4), 2))
    return a, rng.choice([i for i in range(4) if i != a])


def sample_3plus1(p: Puzzle, rng: random.Random, a: int | None = None) -> Group4:
    a, b = _pair(rng, a)                             # base group, intruder group
    return tuple(rng.sample(p.groups[a].words, 3) + [rng.choice(p.groups[b].words)])


def sample_2plus2(p: Puzzle, rng: random.Random, a: int | None = None) -> Group4:
    a, b = _pair(rng, a)
    return tuple(rng.sample(p.groups[a].words, 2) + rng.sample(p.groups[b].words, 2))


def sample_random(p: Puzzle, rng: random.Random, a: int | None = None) -> Group4:
    true = {frozenset(g.words) for g in p.groups}
    while True:
        g = tuple(rng.sample(p.words, 4))
        if frozenset(g) not in true:
            return g


SAMPLERS = {"3+1": sample_3plus1, "2+2": sample_2plus2, "random": sample_random}


def _shuffled(group, rng) -> Group4:
    g = list(group)
    rng.shuffle(g)
    return tuple(g)


def _counts(n: int, mix: dict[str, float]) -> dict[str, int]:
    """Split n negatives by the mix fractions, rounding so the total is exactly n."""
    raw = {k: n * f for k, f in mix.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[: n - sum(out.values())]:
        out[k] += 1
    return out


# --------------------------------------------------------------------------- #
# Build examples
# --------------------------------------------------------------------------- #
def puzzle_examples(p: Puzzle, mode: str = "hard", neg_ratio: int = 4,
                    rng: random.Random | None = None, mix: dict | None = None) -> list[Example]:
    """4 positives + 4*neg_ratio distinct negatives for one puzzle, word order shuffled."""
    rng = rng or random.Random(0)
    if mix is None:
        mix = {"hard": MIX_HARD, "random": MIX_RANDOM}[mode]

    out = [Example(_shuffled(g.words, rng), 1, "pos", p.id, g.level) for g in p.groups]
    seen = {frozenset(g.words) for g in p.groups}
    for kind, n in _counts(4 * neg_ratio, mix).items():
        made, tries = 0, 0
        while made < n and tries < 1000:            # avoid duplicate negatives
            tries += 1
            g = SAMPLERS[kind](p, rng)
            if frozenset(g) in seen:
                continue
            seen.add(frozenset(g))
            out.append(Example(_shuffled(g, rng), 0, kind, p.id, -1))
            made += 1
    return out


def build_examples(puzzles, mode: str = "hard", neg_ratio: int = 4, seed: int = 0,
                   mix: dict | None = None) -> list[Example]:
    """Examples for all puzzles, shuffled together.

    Call with a new seed each epoch (e.g. seed=epoch) to get FRESH negatives and
    word orders every epoch -> more variety from the same 478 puzzles.
    """
    if mode not in ("hard", "random"):
        raise ValueError(f"mode must be 'hard' or 'random', got {mode!r}")
    rng = random.Random(seed)
    out = list(itertools.chain.from_iterable(
        puzzle_examples(p, mode, neg_ratio, rng, mix) for p in puzzles))
    rng.shuffle(out)
    return out


def build_lineups(puzzles, mode: str = "hard", lineup: int = 8, seed: int = 0,
                  mix: dict | None = None) -> list[list[Example]]:
    """For the ranking loss: one lineup per true group = [that group, lineup-1 negatives].

    Hard negatives are built FROM that group (3+1: three of its words + an intruder;
    2+2: two of its words + two from another group), i.e. its own look-alikes.
    The true group is always at index 0 (each text is scored on its own, so the
    model can't see positions). Lineups are shuffled; a new seed gives fresh ones.
    """
    if mode not in ("hard", "random"):
        raise ValueError(f"mode must be 'hard' or 'random', got {mode!r}")
    mix = mix or {"hard": MIX_HARD, "random": MIX_RANDOM}[mode]
    rng = random.Random(seed)
    out = []
    for p in puzzles:
        true = {frozenset(g.words) for g in p.groups}
        for a, g in enumerate(p.groups):
            row = [Example(_shuffled(g.words, rng), 1, "pos", p.id, g.level)]
            seen = set(true)
            for kind, n in _counts(lineup - 1, mix).items():
                made, tries = 0, 0
                while made < n and tries < 1000:
                    tries += 1
                    neg = SAMPLERS[kind](p, rng, a)
                    if frozenset(neg) in seen:
                        continue
                    seen.add(frozenset(neg))
                    row.append(Example(_shuffled(neg, rng), 0, kind, p.id, -1))
                    made += 1
            out.append(row)
    rng.shuffle(out)
    return out


def summarize(examples) -> dict:
    kinds = Counter(e.kind for e in examples)
    pos = kinds.get("pos", 0)
    return {"n": len(examples), "pos": pos, "neg": len(examples) - pos,
            "ratio": f"1:{(len(examples) - pos) / max(pos, 1):.1f}", "kinds": dict(kinds)}


def main():
    from src.data import load_split
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="hard", choices=["hard", "random"])
    ap.add_argument("--ratio", type=int, default=4)
    ap.add_argument("--split", default="train")
    a = ap.parse_args()

    puzzles = load_split(a.split)
    ex = build_examples(puzzles, a.mode, a.ratio, seed=0)
    print(f"[negatives] {a.split}: {len(puzzles)} puzzles, mode={a.mode}")
    print(summarize(ex))
    p = puzzles[0]
    print(f"\npuzzle {p.id}: " + " | ".join(f"{g.name}: {to_text(g.words)}" for g in p.groups))
    for e in sorted(puzzle_examples(p, a.mode, a.ratio, random.Random(0)), key=lambda e: -e.label):
        print(f"  {e.label}  {e.kind:6s}  {structure(e.group, p):8s}  {to_text(e.group)}")


if __name__ == "__main__":
    main()
