# AI attribution: code written with Claude (Anthropic) from specs our team designed
# (interfaces in PROJECT_CONTEXT.md). Design decisions, experiments, and testing on
# real data by Kevin Mortenson.
"""Trained group scorer: a cross-encoder fine-tuned on same-puzzle negatives.

The model reads one 4-word group as text ("BASS, PIKE, SOLE, TROUT") and outputs
one number z (a logit). Training pushes z up for true groups, down for negatives
(binary cross-entropy). At inference:

    score(words, group) = log P(true group) = log sigmoid(z)        (always <= 0)

so a partition's summed score = log P(all 4 groups right), which is what
exhaustive search maximises.

Pooling (how the 4-word input becomes one vector before the head):
    cls  - the [CLS] token (standard BertForSequenceClassification)
    mean - average of all token vectors, which is how all-MiniLM-L6-v2 was trained

Train (Colab GPU):
    python -m src.scorer train --out /content/drive/MyDrive/connections/trained_hard --negatives hard --pooling mean
Use (anywhere):
    from src.scorer import TrainedScorer
    sc = TrainedScorer("models/trained_hard")
    python -m scripts.run_eval --scorer trained --model_path models/trained_hard --method exhaustive
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import time
import types
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.negatives import build_examples, build_lineups, to_text

DEFAULT_BASE = "sentence-transformers/all-MiniLM-L6-v2"   # same encoder as the st_single baseline


def _device(device=None) -> str:
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def log_sigmoid(z):
    """log(1 / (1 + e^-z)), computed without overflow."""
    return -np.logaddexp(0.0, -np.asarray(z, dtype=np.float64))


def _orders(group, n_orders: int) -> list[tuple[str, ...]]:
    """n word orders for one group: sorted first, then seeded shuffles.

    Seed comes from crc32 of the words (Python's hash() changes every run), so the
    same group always gets the same orders -> deterministic scores.
    """
    base = tuple(sorted(group))
    out = [base]
    rng = random.Random(zlib.crc32("|".join(base).encode()))
    for _ in range(n_orders - 1):
        g = list(base)
        rng.shuffle(g)
        out.append(tuple(g))
    return out


class MeanPoolClassifier(nn.Module):
    """Encoder -> average of real (non-padding) token vectors -> Linear -> 1 logit.

    Returns an object with `.logits` so it is a drop-in for the HF classifier.
    """
    HEAD_FILE = "mean_head.pt"

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask, **kw):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask, **kw).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)                 # 1 for real tokens, 0 for padding
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return types.SimpleNamespace(logits=self.head(pooled))

    def save_pretrained(self, out_dir):
        self.encoder.save_pretrained(out_dir)
        torch.save(self.head.state_dict(), Path(out_dir) / self.HEAD_FILE)


def load_model(path_or_name, pooling: str = "cls", fresh: bool = False):
    """Load a classifier. fresh=True: new head on a base encoder (start of training).
    fresh=False: a saved checkpoint (pooling detected from the files)."""
    from transformers import AutoModel, AutoModelForSequenceClassification
    if not fresh:
        pooling = "mean" if (Path(path_or_name) / MeanPoolClassifier.HEAD_FILE).exists() else "cls"
    if pooling == "cls":
        kw = {"num_labels": 1} if fresh else {}
        return AutoModelForSequenceClassification.from_pretrained(path_or_name, **kw)
    if pooling == "mean":
        model = MeanPoolClassifier(AutoModel.from_pretrained(path_or_name))
        if not fresh:
            model.head.load_state_dict(torch.load(Path(path_or_name) / MeanPoolClassifier.HEAD_FILE,
                                                  map_location="cpu"))
        return model
    raise ValueError(f"pooling must be 'cls' or 'mean', got {pooling!r}")


# --------------------------------------------------------------------------- #
# Inference: the GroupScorer used by search / policy / run_eval
# --------------------------------------------------------------------------- #
class TrainedScorer:
    """score(words, group) -> log P(group is a true group).

    Speed trick: the first time we see a board, we score ALL C(n,4) subsets of
    `words` in big batches and cache them. Search asks for those same subsets
    anyway, so the model runs once per board instead of 1,820 separate calls.
    The score depends only on the 4 group words (the model never sees the other 12).
    """

    def __init__(self, model_path=None, model=None, tokenizer=None, device=None,
                 batch_size: int = 512, n_orders: int = 1, max_len: int = 32):
        if model is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = load_model(model_path)
        self.device = _device(device)
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.batch_size, self.n_orders, self.max_len = batch_size, n_orders, max_len
        self._cache: dict[frozenset, float] = {}

    @torch.no_grad()
    def logits(self, groups) -> np.ndarray:
        """Raw logit z per group, averaged over n_orders word orders."""
        texts = [to_text(o) for g in groups for o in _orders(g, self.n_orders)]
        out = []
        for i in range(0, len(texts), self.batch_size):
            enc = self.tokenizer(texts[i:i + self.batch_size], padding=True, truncation=True,
                                 max_length=self.max_len, return_tensors="pt").to(self.device)
            out.append(self.model(**enc).logits.squeeze(-1).float().cpu().numpy())
        z = np.concatenate(out) if out else np.zeros(0)
        return z.reshape(len(groups), self.n_orders).mean(axis=1)

    def score_many(self, groups) -> np.ndarray:
        return log_sigmoid(self.logits(groups))

    def score(self, words, group) -> float:
        key = frozenset(group)
        if key not in self._cache:
            if len(self._cache) > 200_000:
                self._cache.clear()
            todo = [g for g in itertools.combinations(words, 4) if frozenset(g) not in self._cache]
            if key not in {frozenset(g) for g in todo}:      # group not drawn from `words`
                todo.append(tuple(group))
            for g, s in zip(todo, self.score_many(todo)):
                self._cache[frozenset(g)] = float(s)
        return self._cache[key]


# --------------------------------------------------------------------------- #
# Validation metrics (used to pick epoch / learning rate)
# --------------------------------------------------------------------------- #
def val_metrics(scorer: TrainedScorer, puzzles, val_examples=None) -> dict:
    """top1_true:     best of all 1,820 subsets is a true group
    partition_acc:  fraction of true groups in the exhaustive best partition (no game)
    partition_solve: all 4 right
    val_loss:       BCE on a fixed set of val examples (if given)"""
    from src.search import best_partition, score_all_subsets
    top1 = groups_right = solved = 0
    for p in puzzles:
        truth = {frozenset(g.words) for g in p.groups}
        table = score_all_subsets(p.words, scorer)
        best = max(table, key=table.get)
        top1 += frozenset(best) in truth
        right = sum(frozenset(g) in truth for g, _ in best_partition(p.words, table))
        groups_right += right
        solved += right == 4
    n = len(puzzles)
    out = {"top1_true": top1 / n, "partition_acc": groups_right / (4 * n), "partition_solve": solved / n}
    if val_examples:
        z = torch.tensor(scorer.logits([e.group for e in val_examples]))
        y = torch.tensor([float(e.label) for e in val_examples], dtype=z.dtype)
        out["val_loss"] = float(nn.functional.binary_cross_entropy_with_logits(z, y))
    return out


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(out_dir, base_model: str = DEFAULT_BASE, negatives: str = "hard", neg_ratio: int = 4,
          epochs: int = 4, lr: float = 2e-5, batch_size: int = 32, warmup: float = 0.1,
          max_len: int = 32, seed: int = 0, pooling: str = "cls", loss: str = "bce",
          lineup: int = 8, bce_weight: float = 1.0, train_puzzles=None, val_puzzles=None,
          device=None, progress: bool = True) -> dict:
    """Fine-tune `base_model` as a 1-logit classifier; keep the best epoch (by val
    partition_acc, then val_loss) in `out_dir`. Returns the training log.

    loss="bce":  each group judged alone (label 1/0), batches of `batch_size` groups.
    loss="rank": lineups of 1 true group + (lineup-1) of its own look-alikes; softmax
                 cross-entropy says "pick the true one" (InfoNCE), plus bce_weight * BCE
                 so sigma(z) stays a real probability for exhaustive search.
                 Each step = batch_size // lineup lineups.
    """
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    from src.data import load_split

    torch.manual_seed(seed)
    dev = _device(device)
    train_puzzles = train_puzzles if train_puzzles is not None else load_split("train")
    val_puzzles = val_puzzles if val_puzzles is not None else load_split("val")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(base_model)
    # A fresh linear "head" on top of the pretrained encoder that outputs one logit.
    model = load_model(base_model, pooling, fresh=True).to(dev)

    if loss not in ("bce", "rank"):
        raise ValueError(f"loss must be 'bce' or 'rank', got {loss!r}")
    per_step = max(1, batch_size // lineup)                       # lineups per step (rank)
    n_groups = len(train_puzzles) * 4                             # true groups per epoch
    steps = epochs * (math.ceil(n_groups * (1 + neg_ratio) / batch_size) if loss == "bce"
                      else math.ceil(n_groups / per_step))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(warmup * steps), steps)
    loss_fn = nn.BCEWithLogitsLoss()
    val_ex = build_examples(val_puzzles, "hard", neg_ratio, seed=12345)   # fixed across runs

    config = dict(base_model=base_model, negatives=negatives, neg_ratio=neg_ratio, epochs=epochs,
                  lr=lr, batch_size=batch_size, warmup=warmup, max_len=max_len, seed=seed,
                  pooling=pooling, loss=loss, lineup=lineup if loss == "rank" else None,
                  bce_weight=bce_weight if loss == "rank" else None)
    log = {"config": config, "epochs": [], "best_epoch": None}
    scorer = TrainedScorer(model=model, tokenizer=tok, device=dev, max_len=max_len)

    def evaluate(epoch, train_loss):
        model.eval()
        scorer._cache.clear()
        m = {"epoch": epoch, "train_loss": train_loss, **val_metrics(scorer, val_puzzles, val_ex)}
        log["epochs"].append(m)
        print(f"[scorer] epoch {epoch}: " + " ".join(f"{k}={v:.4f}" for k, v in m.items() if k != "epoch"))
        return m

    evaluate(0, float("nan"))                 # epoch 0 = untrained head (sanity floor)
    best = None
    for epoch in range(1, epochs + 1):
        model.train()
        ep_seed = seed * 1000 + epoch                             # fresh negatives every epoch
        if loss == "bce":
            ex = build_examples(train_puzzles, negatives, neg_ratio, seed=ep_seed)
            batches = [ex[i:i + batch_size] for i in range(0, len(ex), batch_size)]
        else:
            lu = build_lineups(train_puzzles, negatives, lineup, seed=ep_seed)
            batches = [lu[i:i + per_step] for i in range(0, len(lu), per_step)]
        if progress:
            from tqdm.auto import tqdm
            batches = tqdm(batches, desc=f"epoch {epoch}", leave=False)
        total, n_seen, t0 = 0.0, 0, time.time()
        for b in batches:
            flat = b if loss == "bce" else [e for row in b for e in row]
            enc = tok([to_text(e.group) for e in flat], padding=True, truncation=True,
                      max_length=max_len, return_tensors="pt").to(dev)
            y = torch.tensor([float(e.label) for e in flat], device=dev)
            z = model(**enc).logits.squeeze(-1)
            batch_loss = loss_fn(z, y)
            if loss == "rank":
                # rows = lineups, column 0 = the true group -> "pick column 0"
                rank_loss = nn.functional.cross_entropy(
                    z.view(len(b), lineup), torch.zeros(len(b), dtype=torch.long, device=dev))
                batch_loss = rank_loss + bce_weight * batch_loss
            batch_loss.backward()
            opt.step(); sched.step(); opt.zero_grad()
            total += batch_loss.item() * len(b)
            n_seen += len(b)
        m = evaluate(epoch, total / n_seen)
        m["seconds"] = round(time.time() - t0, 1)
        if best is None or (m["partition_acc"], -m["val_loss"]) > (best["partition_acc"], -best["val_loss"]):
            best = m
            log["best_epoch"] = epoch
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
        (out_dir / "train_log.json").write_text(json.dumps(log, indent=2))
    print(f"[scorer] best epoch {log['best_epoch']} -> {out_dir}")
    return log


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--base_model", default=DEFAULT_BASE)
    t.add_argument("--negatives", default="hard", choices=["hard", "random"])
    t.add_argument("--neg_ratio", type=int, default=4)
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--batch_size", type=int, default=32)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--pooling", default="cls", choices=["cls", "mean"])
    t.add_argument("--loss", default="bce", choices=["bce", "rank"])
    t.add_argument("--lineup", type=int, default=8, help="rank loss: 1 true + lineup-1 negatives")
    v = sub.add_parser("val", help="val metrics for a saved checkpoint")
    v.add_argument("model_path")
    v.add_argument("--n_orders", type=int, default=1)
    a = ap.parse_args()

    if a.cmd == "train":
        train(a.out, a.base_model, a.negatives, a.neg_ratio, a.epochs, a.lr, a.batch_size,
              seed=a.seed, pooling=a.pooling, loss=a.loss, lineup=a.lineup)
    else:
        from src.data import load_split
        print(val_metrics(TrainedScorer(a.model_path, n_orders=a.n_orders), load_split("val")))


if __name__ == "__main__":
    main()
