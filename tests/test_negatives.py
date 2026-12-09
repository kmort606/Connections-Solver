# AI attribution: code written with Claude (Anthropic) from specs our team designed
# (interfaces in PROJECT_CONTEXT.md). Design decisions, experiments, and testing on
# real data by Kevin Mortenson.
"""Step 5 checks for negative mining. Run:  python -m pytest -q"""
import random
from collections import Counter

from src.negatives import (build_examples, build_lineups, puzzle_examples, sample_2plus2, sample_3plus1,
                           sample_random, structure, summarize, to_text)
from src.puzzle import Group, Puzzle

GROUPS = [["BASS", "PIKE", "SOLE", "TROUT"], ["DRUM", "HARP", "OBOE", "TUBA"],
          ["NA", "NAN", "NONE", "NULL"], ["100", "11", "42", "7"]]
P = Puzzle(1, "2024-01-02", tuple(w for g in GROUPS for w in g),
           tuple(Group(tuple(g), f"G{i}", i) for i, g in enumerate(GROUPS)))
P2 = Puzzle(2, "2024-01-03", P.words, P.groups)


def test_structure_labels():
    assert structure(("BASS", "PIKE", "SOLE", "TROUT"), P) == "4"
    assert structure(("BASS", "PIKE", "SOLE", "DRUM"), P) == "3+1"
    assert structure(("BASS", "PIKE", "DRUM", "HARP"), P) == "2+2"
    assert structure(("BASS", "DRUM", "NA", "7"), P) == "1+1+1+1"


def test_samplers_make_the_right_shape():
    rng = random.Random(0)
    for _ in range(200):
        assert structure(sample_3plus1(P, rng), P) == "3+1"
        assert structure(sample_2plus2(P, rng), P) == "2+2"
        assert structure(sample_random(P, rng), P) != "4"


def test_puzzle_examples_counts_and_labels():
    ex = puzzle_examples(P, "hard", neg_ratio=4, rng=random.Random(1))
    assert len(ex) == 4 + 16
    assert sum(e.label for e in ex) == 4
    assert all((e.label == 1) == (structure(e.group, P) == "4") for e in ex)  # labels are right
    assert Counter(e.kind for e in ex) == {"pos": 4, "3+1": 7, "2+2": 6, "random": 3}  # 40/40/20 of 16
    assert len({frozenset(e.group) for e in ex}) == len(ex)                  # no duplicates
    assert {e.level for e in ex if e.label} == {0, 1, 2, 3}


def test_random_mode_has_only_random_negatives():
    ex = puzzle_examples(P, "random", neg_ratio=3, rng=random.Random(2))
    assert {e.kind for e in ex} == {"pos", "random"} and len(ex) == 16


def test_build_examples_deterministic_and_fresh_per_seed():
    a = build_examples([P, P2], seed=0)
    assert a == build_examples([P, P2], seed=0)
    assert a != build_examples([P, P2], seed=1)
    s = summarize(a)
    assert s["pos"] == 8 and s["neg"] == 32 and s["ratio"] == "1:4.0"


def test_to_text():
    assert to_text(("A", "B", "C", "D")) == "A, B, C, D"


def test_lineups_true_first_and_negatives_are_its_lookalikes():
    lus = build_lineups([P], "hard", lineup=8, seed=0)
    assert len(lus) == 4 and all(len(r) == 8 for r in lus)
    for row in lus:
        pos, negs = row[0], row[1:]
        assert pos.label == 1 and all(e.label == 0 for e in negs)
        assert len({frozenset(e.group) for e in row}) == 8
        for e in negs:
            if e.kind in ("3+1", "2+2"):          # built FROM this lineup's true group
                shared = len(set(e.group) & set(pos.group))
                assert shared == (3 if e.kind == "3+1" else 2)
    assert {r[0].level for r in lus} == {0, 1, 2, 3}
    assert build_lineups([P], seed=0) == lus and build_lineups([P], seed=1) != lus
