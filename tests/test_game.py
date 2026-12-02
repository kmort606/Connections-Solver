from src.game import ConnectionsGame
from tests.fixtures import FIXTURE_A as P

NUMS = ("ONE", "TWO", "THREE", "FOUR")
COLORS = ("RED", "BLUE", "GREEN", "PINK")
INSTR = ("DRUM", "GUITAR", "PIANO", "FLUTE")
FISH = ("BASS", "TROUT", "SALMON", "COD")


def test_correct_removes_words():
    g = ConnectionsGame(P)
    assert g.guess(NUMS) == "correct"
    assert len(g.remaining_words) == 12 and "ONE" not in g.remaining_words
    assert len(g.solved) == 1 and g.mistakes == 0


def test_word_order_and_case_irrelevant():
    g = ConnectionsGame(P)
    assert g.guess(("four", "one", " Three", "two")) == "correct"


def test_one_away_costs_mistake():
    g = ConnectionsGame(P)
    assert g.guess(("ONE", "TWO", "THREE", "RED")) == "one_away"
    assert g.mistakes == 1 and len(g.remaining_words) == 16


def test_wrong_2_2_costs_mistake():
    g = ConnectionsGame(P)
    assert g.guess(("ONE", "TWO", "RED", "BLUE")) == "wrong"
    assert g.mistakes == 1


def test_repeat_is_free():
    g = ConnectionsGame(P)
    g.guess(("ONE", "TWO", "RED", "BLUE"))
    assert g.guess(("BLUE", "RED", "TWO", "ONE")) == "repeat"
    assert g.mistakes == 1


def test_invalid_is_free():
    g = ConnectionsGame(P)
    assert g.guess(("ONE", "ONE", "TWO", "THREE")) == "invalid"   # duplicate
    assert g.guess(("ONE", "TWO", "THREE")) == "invalid"          # too few
    assert g.guess(("ONE", "TWO", "THREE", "NOPE")) == "invalid"  # not on board
    assert g.mistakes == 0
    g.guess(NUMS)
    assert g.guess(("ONE", "RED", "BLUE", "GREEN")) == "invalid"  # ONE already solved
    assert g.mistakes == 0


def test_one_away_ignores_solved_groups():
    g = ConnectionsGame(P)
    g.guess(NUMS)
    # fish group still unsolved: 3 fish + a color is one away
    assert g.guess(("BASS", "TROUT", "COD", "RED")) == "one_away"


def test_loss_at_four_mistakes():
    g = ConnectionsGame(P)
    for w in [("ONE", "RED", "BASS", "DRUM"), ("TWO", "BLUE", "TROUT", "GUITAR"),
              ("THREE", "GREEN", "COD", "PIANO"), ("FOUR", "PINK", "SALMON", "FLUTE")]:
        assert g.guess(w) == "wrong"
    assert g.done and not g.won and g.mistakes == 4
    assert g.guess(NUMS) == "invalid"  # no play after game over


def test_win_with_autosolve_last_group():
    g = ConnectionsGame(P)
    for grp in (NUMS, COLORS):
        assert g.guess(grp) == "correct"
    assert not g.done
    assert g.guess(INSTR) == "correct"
    assert g.done and g.won and len(g.solved) == 4 and g.remaining_words == ()
    assert g.mistakes == 0


def test_win_after_mistakes():
    g = ConnectionsGame(P)
    g.guess(("ONE", "TWO", "THREE", "RED"))
    for grp in (NUMS, COLORS, INSTR):
        g.guess(grp)
    assert g.won and g.mistakes == 1
