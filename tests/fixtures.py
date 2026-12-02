"""Hand-made fixture puzzles for tests."""
from src.puzzle import Group, Puzzle


def _g(words, name, level):
    return Group(tuple(words), name, level)


FIXTURE_A = Puzzle(
    id=-1,
    date="2000-01-01",
    words=(
        "BASS", "TROUT", "SALMON", "COD",          # fish
        "RED", "BLUE", "GREEN", "PINK",            # colors (SALMON/PINK red herring)
        "DRUM", "GUITAR", "PIANO", "FLUTE",        # instruments (BASS herring)
        "ONE", "TWO", "THREE", "FOUR",             # numbers
    ),
    groups=(
        _g(["ONE", "TWO", "THREE", "FOUR"], "NUMBERS", 0),
        _g(["RED", "BLUE", "GREEN", "PINK"], "COLORS", 1),
        _g(["DRUM", "GUITAR", "PIANO", "FLUTE"], "INSTRUMENTS", 2),
        _g(["BASS", "TROUT", "SALMON", "COD"], "FISH", 3),
    ),
)

FIXTURES = [FIXTURE_A]
