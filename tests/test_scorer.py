# AI attribution: code written with Claude (Anthropic) from specs our team designed
# (interfaces in PROJECT_CONTEXT.md). Design decisions, experiments, and testing on
# real data by Kevin Mortenson.
"""Step 6 checks for the trained scorer. Run:  python -m pytest -q

No internet needed: a fake "model" tests the scoring/search plumbing, and a tiny
randomly-initialised BERT built on the spot smoke-tests the real training loop.
"""
import json
import math
import types

import numpy as np
import pytest
import torch

from src.policy import ScorerPolicy
from src.eval import play
from src.scorer import TrainedScorer, _orders, log_sigmoid, train, val_metrics
from src.search import best_partition, rank_groups, score_all_subsets
from src.puzzle import Group, Puzzle

GROUPS = [["BASS", "PIKE", "SOLE", "TROUT"], ["DRUM", "HARP", "OBOE", "TUBA"],
          ["NA", "NAN", "NONE", "NULL"], ["100", "11", "42", "7"]]
P = Puzzle(1, "2024-01-02", tuple(w for g in GROUPS for w in g),
           tuple(Group(tuple(g), f"G{i}", i) for i, g in enumerate(GROUPS)))
TRUE = {frozenset(g) for g in GROUPS}


class FakeModel(torch.nn.Module):
    """Logit +4 for a true group, -4 otherwise. Counts how many texts it scored."""
    def __init__(self):
        super().__init__()
        self.n_texts = 0

    def forward(self, texts):
        self.n_texts += len(texts)
        z = [4.0 if frozenset(t.split(", ")) in TRUE else -4.0 for t in texts]
        return types.SimpleNamespace(logits=torch.tensor(z).unsqueeze(-1))


def fake_scorer(**kw):
    """Tokenizer stand-in just hands the raw texts to FakeModel."""
    m = FakeModel()
    tok = lambda texts, **k: types.SimpleNamespace(to=lambda dev: {"texts": texts})
    return TrainedScorer(model=m, tokenizer=tok, device="cpu", **kw), m


def test_log_sigmoid_matches_formula_and_is_stable():
    z = np.array([-3.0, 0.0, 2.0])
    assert np.allclose(log_sigmoid(z), np.log(1 / (1 + np.exp(-z))))
    assert np.isfinite(log_sigmoid([-1000.0, 1000.0])).all()


def test_orders_deterministic_and_sorted_first():
    o = _orders(("TROUT", "BASS", "PIKE", "SOLE"), 3)
    assert o[0] == ("BASS", "PIKE", "SOLE", "TROUT") and o == _orders(("SOLE", "PIKE", "BASS", "TROUT"), 3)
    assert all(sorted(x) == list(o[0]) for x in o)


def test_score_is_log_prob_order_invariant_and_batched_once():
    sc, m = fake_scorer()
    s_true = sc.score(P.words, ("TROUT", "BASS", "PIKE", "SOLE"))
    assert m.n_texts == 1820                              # whole board scored in one go
    assert math.isclose(s_true, math.log(1 / (1 + math.exp(-4))))
    assert s_true == sc.score(P.words, ("SOLE", "PIKE", "BASS", "TROUT"))
    assert sc.score(P.words, ("BASS", "PIKE", "SOLE", "DRUM")) < s_true <= 0
    score_all_subsets(P.words, sc)
    assert m.n_texts == 1820                              # everything else came from the cache


def test_n_orders_scores_each_group_n_times():
    sc, m = fake_scorer(n_orders=3)
    sc.score(P.words, tuple(GROUPS[0]))
    assert m.n_texts == 3 * 1820


def test_exhaustive_search_and_policy_use_it_unchanged():
    sc, _ = fake_scorer()
    table = score_all_subsets(P.words, sc)
    assert {frozenset(g) for g, _ in best_partition(P.words, table)} == TRUE
    ranked = rank_groups(P.words, sc, method="exhaustive", k=4)
    assert {frozenset(g) for g, _ in ranked} == TRUE
    r = play(ScorerPolicy(sc, method="exhaustive"), P)
    assert r["won"] and r["mistakes"] == 0


def test_val_metrics_perfect_model():
    sc, _ = fake_scorer()
    m = val_metrics(sc, [P])
    assert m == {"top1_true": 1.0, "partition_acc": 1.0, "partition_solve": 1.0}


# --------------------------------------------------------------------------- #
# Real training loop on a tiny random BERT (seconds on CPU)
# --------------------------------------------------------------------------- #
@pytest.fixture
def tiny_base(tmp_path):
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ","] + [w.lower() for w in P.words]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab) + "\n")
    try:                                   # transformers 5 takes the vocab dict...
        tok = BertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)})
    except TypeError:                      # ...transformers 4 takes the file
        tok = BertTokenizerFast(vocab_file=str(tmp_path / "vocab.txt"))
    assert "[UNK]" not in tok.tokenize("BASS, NULL, 7")
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=32, max_position_embeddings=64, num_labels=1)
    base = tmp_path / "base"
    BertForSequenceClassification(cfg).save_pretrained(base)
    tok.save_pretrained(base)
    return base


def test_train_smoke_saves_loadable_checkpoint(tiny_base, tmp_path):
    out = tmp_path / "trained"
    log = train(out, base_model=str(tiny_base), epochs=2, lr=1e-3, batch_size=8,
                train_puzzles=[P] * 4, val_puzzles=[P], device="cpu", progress=False)
    assert [e["epoch"] for e in log["epochs"]] == [0, 1, 2] and log["best_epoch"] in (1, 2)
    assert json.loads((out / "train_log.json").read_text())["config"]["negatives"] == "hard"
    sc = TrainedScorer(str(out), device="cpu")
    s = sc.score(P.words, tuple(GROUPS[0]))
    assert s <= 0 and math.isfinite(s)


def test_train_mean_pooling_saves_and_reloads(tiny_base, tmp_path):
    out = tmp_path / "trained_mean"
    log = train(out, base_model=str(tiny_base), epochs=1, lr=1e-3, batch_size=8, pooling="mean",
                train_puzzles=[P] * 4, val_puzzles=[P], device="cpu", progress=False)
    assert log["config"]["pooling"] == "mean" and (out / "mean_head.pt").exists()
    a = TrainedScorer(str(out), device="cpu").score(P.words, tuple(GROUPS[0]))
    b = TrainedScorer(str(out), device="cpu").score(P.words, tuple(GROUPS[0]))
    assert a == b and a <= 0                      # reload gives identical scores (head restored)


def test_train_rank_loss_smoke(tiny_base, tmp_path):
    out = tmp_path / "trained_rank"
    log = train(out, base_model=str(tiny_base), epochs=1, lr=1e-3, batch_size=16, pooling="mean",
                loss="rank", lineup=8, train_puzzles=[P] * 4, val_puzzles=[P], device="cpu", progress=False)
    assert log["config"]["loss"] == "rank" and log["config"]["lineup"] == 8
    assert math.isfinite(log["epochs"][1]["train_loss"])
    assert TrainedScorer(str(out), device="cpu").score(P.words, tuple(GROUPS[0])) <= 0
