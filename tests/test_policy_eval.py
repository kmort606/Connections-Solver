import itertools

from src.eval import evaluate, play
from src.policy import RandomSolver, ScorerPolicy
from tests.fixtures import FIXTURE_A as P


class OracleScorer:
    """Scores true groups 1.0, near-misses by overlap, so ranking is informative."""

    def __init__(self, puzzle):
        self.groups = [set(g.words) for g in puzzle.groups]

    def score(self, words, group):
        return max(len(set(group) & g) for g in self.groups) / 4 + (1.0 if set(group) in self.groups else 0.0)


class DecoyScorer(OracleScorer):
    """Ranks a one-away decoy (3 fish + RED) above the true fish group."""

    def score(self, words, group):
        if set(group) == {"BASS", "TROUT", "COD", "RED"}:
            return 5.0
        return super().score(words, group)


def test_oracle_solves_with_no_mistakes():
    r = play(ScorerPolicy(OracleScorer(P)), P)
    assert r["won"] and r["mistakes"] == 0 and r["groups_correct"] == [1, 1, 1, 1]


def test_one_away_feedback_swaps_one_word():
    # Decoy is guessed first (one_away); the policy should then try a 1-word swap and win.
    pol = ScorerPolicy(DecoyScorer(P), use_one_away=True)
    r = play(pol, P)
    assert r["won"] and r["mistakes"] == 1


def test_never_repeats_a_guess_and_terminates():
    pol = ScorerPolicy(DecoyScorer(P), use_one_away=False)
    r = play(pol, P)
    assert r["wasted_turns"] == 0  # no repeat/invalid guesses


def test_one_away_filters_overlap_two():
    pol = ScorerPolicy(OracleScorer(P))
    pol.reset(P.words)
    pol.feedback(("BASS", "TROUT", "COD", "RED"), "one_away")
    assert not pol._feasible(("BASS", "TROUT", "ONE", "TWO"))  # shares exactly 2
    assert pol._feasible(("BASS", "TROUT", "SALMON", "COD"))   # shares 3


def test_random_solver_and_evaluate_writes_json(tmp_path):
    out = evaluate(RandomSolver(seed=1), [P] * 5, "random", {"seed": 1}, split="test", out_dir=tmp_path, progress=False)
    assert (tmp_path / "random_test.json").exists()
    s = out["summary"]
    assert set(s) == {"solve_rate", "group_acc_by_level", "avg_mistakes"} and len(s["group_acc_by_level"]) == 4
    assert len(out["per_puzzle"]) == 5
