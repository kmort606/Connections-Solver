# AI ATTRIBUTION: This file was written with the help of Claude (Anthropic's AI assistant).
# Claude drafted the code at Emme's direction; Emme reviewed, ran, and tested it.
import json

from src.eval import play
from src.llm import CachedBackend, LLMSolver, build_prompt, format_example, parse_group
from tests.fixtures import FIXTURE_A as P


def oracle_complete(prompt: str) -> str:
    """Fake LLM: reads 'Remaining words' and returns the first true group fully inside them."""
    remaining = set(prompt.split("Remaining words: ")[1].split("\n")[0].split(", "))
    for g in P.groups:
        if set(g.words) <= remaining:
            return "Sure! " + json.dumps({"group": list(g.words)})
    return "{}"


def test_parse_group_variants():
    assert parse_group('{"group": ["a", "b", " c", "d"]}') == ("A", "B", "C", "D")
    assert parse_group('Here you go:\n```json\n{"group": ["a","b","c","d"]}\n```') == ("A", "B", "C", "D")
    assert parse_group("['a', 'b', 'c', 'd']") == ("A", "B", "C", "D")
    assert parse_group("I think it is fish") is None
    assert parse_group('{"group": ["a", "b", "c"]}') is None


def test_prompt_contains_history_and_examples():
    pr = build_prompt(("A", "B"), [(("A", "B", "C", "D"), "one_away")], examples=[P])
    assert "A, B, C, D -> one_away" in pr and "Remaining words: A, B" in pr
    assert "NUMBERS: ONE, TWO, THREE, FOUR" in format_example(P)


def test_oracle_llm_wins_and_shots_are_in_prompt(tmp_path):
    backend = CachedBackend(oracle_complete, "fake", cache_dir=tmp_path)
    r = play(LLMSolver(backend, shots=1, train_puzzles=[P]), P)
    assert r["won"] and r["mistakes"] == 0 and r["unparseable"] == 0


def test_cache_makes_reruns_free(tmp_path):
    b1 = CachedBackend(oracle_complete, "fake", cache_dir=tmp_path)
    play(LLMSolver(b1), P)
    calls = b1.n_calls
    assert calls > 0
    b2 = CachedBackend(lambda p: (_ for _ in ()).throw(AssertionError("should be cached")), "fake", cache_dir=tmp_path)
    play(LLMSolver(b2), P)
    assert b2.n_calls == 0 and b2.n_hits == calls


def test_garbage_replies_are_logged_and_game_still_ends(tmp_path):
    backend = CachedBackend(lambda p: "no idea", "garbage", cache_dir=tmp_path)
    r = play(LLMSolver(backend, max_invalid=3), P)
    assert r["unparseable"] >= 3 and r["fallback"] >= 1
    assert r["mistakes"] <= 4  # random fallback ends the game; it never loops forever
