# AI attribution: code written with Claude (Anthropic) from specs our team designed
# (interfaces in PROJECT_CONTEXT.md). Design decisions, experiments, and testing on
# real data by Kevin Mortenson.
"""Results tables + paired significance tests -> results/analysis.md

    python -m scripts.analyze

Why PAIRED tests: every system plays the SAME puzzles, so compare them puzzle by
puzzle (A minus B on each puzzle) instead of comparing two averages. Puzzle
difficulty then cancels out, which makes small samples (100 test puzzles) usable.

For each comparison A vs B on one split:
  groups diff   mean of (groups A solved - groups B solved) per puzzle, with a 95%
                paired-bootstrap confidence interval (resample puzzles 10,000x)
  sign test     on puzzles where A and B solved a different number of groups:
                how often A did better; exact two-sided binomial p-value vs 50/50
  solve diff    puzzles only A won vs only B won, exact McNemar p-value
"""
from __future__ import annotations

import glob
import json
import math
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
COLORS = ["yellow", "green", "blue", "purple"]

# (label, A, B): "does A beat B?"   names = results/<name>_<split>.json without the split
COMPARISONS = [
    ("trained vs pretrained (main)",      "trained_hard_greedy_hintson",   "st_single_greedy_hintson"),
    ("trained: hints on vs off",          "trained_hard_greedy_hintson",   "trained_hard_greedy_hintsoff"),
    ("pretrained: hints on vs off",       "st_single_greedy_hintson",      "st_single_greedy_hintsoff"),
    ("hard vs random negatives",          "trained_hard_greedy_hintson",   "trained_random_greedy_hintson"),
    ("trained: greedy vs exhaustive",     "trained_hard_greedy_hintson",   "trained_hard_exhaustive_hintson"),
    ("trained: greedy vs beam",           "trained_hard_greedy_hintson",   "trained_hard_beam_hintson"),
    ("pretrained: greedy vs exhaustive",  "st_single_greedy_hintson",      "st_single_exhaustive_hintson"),
    ("st_single vs contextual",           "st_single_greedy_hintson",      "contextual_greedy_hintson"),
    ("st_single vs st_template",          "st_single_greedy_hintson",      "st_template_greedy_hintson"),
]


def load(name: str, split: str) -> dict | None:
    f = RES / f"{name}_{split}.json"
    return json.loads(f.read_text()) if f.exists() else None


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial test p-value for k successes out of n at p=0.5."""
    if n == 0:
        return 1.0
    probs = [math.comb(n, i) / 2 ** n for i in range(n + 1)]
    return min(1.0, sum(p for p in probs if p <= probs[k] + 1e-12))


def paired(a: dict, b: dict, n_boot: int = 10_000, seed: int = 0) -> dict:
    ra = {r["id"]: r for r in a["per_puzzle"]}
    rb = {r["id"]: r for r in b["per_puzzle"]}
    ids = sorted(set(ra) & set(rb))
    d = np.array([sum(ra[i]["groups_correct"]) - sum(rb[i]["groups_correct"]) for i in ids])
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    better, worse = int((d > 0).sum()), int((d < 0).sum())
    only_a = sum(ra[i]["won"] and not rb[i]["won"] for i in ids)
    only_b = sum(rb[i]["won"] and not ra[i]["won"] for i in ids)
    return {"n": len(ids), "groups_a": int(sum(sum(ra[i]["groups_correct"]) for i in ids)),
            "groups_b": int(sum(sum(rb[i]["groups_correct"]) for i in ids)),
            "mean_diff": float(d.mean()), "ci": (float(lo), float(hi)),
            "a_better": better, "b_better": worse, "sign_p": binom_two_sided(better, better + worse),
            "only_a_won": only_a, "only_b_won": only_b, "mcnemar_p": binom_two_sided(only_a, only_a + only_b)}


def results_table(split: str) -> str:
    rows = []
    for f in sorted(glob.glob(str(RES / f"*_{split}.json"))):
        r = json.loads(Path(f).read_text())
        s = r["summary"]
        n = len(r["per_puzzle"])
        groups = sum(sum(p["groups_correct"]) for p in r["per_puzzle"])
        rows.append((s["solve_rate"], -s["avg_mistakes"],
                     f"| {r['run']} | {n} | {s['solve_rate']:.2f} | {s['avg_mistakes']:.2f} | "
                     + " | ".join(f"{x:.2f}" for x in s["group_acc_by_level"])
                     + f" | {groups}/{4 * n} |"))
    head = ("| run | puzzles | solve | avg mistakes | " + " | ".join(COLORS) + " | groups |\n"
            "|---|---|---|---|---|---|---|---|---|")
    return head + "\n" + "\n".join(r[2] for r in sorted(rows, key=lambda x: x[:2], reverse=True))


def significance_table(split: str) -> str:
    out = ["| comparison (A vs B) | groups A / B | mean diff per puzzle [95% CI] | puzzles A>B / B>A | sign p | solved only A / only B | McNemar p |",
           "|---|---|---|---|---|---|---|"]
    for label, a, b in COMPARISONS:
        ra, rb = load(a, split), load(b, split)
        if ra is None or rb is None:
            continue
        m = paired(ra, rb)
        out.append(f"| {label} | {m['groups_a']} / {m['groups_b']} | {m['mean_diff']:+.2f} "
                   f"[{m['ci'][0]:+.2f}, {m['ci'][1]:+.2f}] | {m['a_better']} / {m['b_better']} | "
                   f"{m['sign_p']:.3f} | {m['only_a_won']} / {m['only_b_won']} | {m['mcnemar_p']:.3f} |")
    return "\n".join(out)


def training_table() -> str:
    logs = sorted((RES / "training_logs").glob("*.json"))
    if not logs:
        return "_No training logs found in results/training_logs/._"
    out = ["| run | negatives | loss | pooling | lr | best epoch | val loss | top1 true | partition acc |",
           "|---|---|---|---|---|---|---|---|---|"]
    for f in logs:
        L = json.loads(f.read_text())
        c = L["config"]
        b = next(e for e in L["epochs"] if e["epoch"] == L["best_epoch"])
        out.append(f"| {f.stem} | {c['negatives']} | {c.get('loss', 'bce')} | {c.get('pooling', 'cls')} | "
                   f"{c['lr']:g} | {L['best_epoch']} | {b['val_loss']:.3f} | {b['top1_true']:.2f} | "
                   f"{b['partition_acc']:.3f} |")
    out.append("\nReference, pretrained st_single on the same metrics (val): top1 true 0.28, partition acc 0.115.")
    return "\n".join(out)


def main():
    parts = ["# Results analysis (generated by `python -m scripts.analyze`)\n",
             "Group accuracy by color = fraction of puzzles where that color was solved. "
             "`groups` = total groups solved. Each test puzzle = 0.01 solve rate.\n",
             "## Test (100 puzzles, run once)\n", results_table("test"),
             "\n\n## Test: paired comparisons\n",
             "Mean diff = extra groups solved per puzzle by A. CI excluding 0 and sign p < 0.05 = reliable difference.\n",
             significance_table("test"),
             "\n\n## Val (50 puzzles, used for all decisions)\n", results_table("val"),
             "\n\n## Val: paired comparisons\n", significance_table("val"),
             "\n\n## Scorer training runs (val metrics, no game)\n", training_table(), "\n"]
    text = "\n".join(parts)
    (RES / "analysis.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
