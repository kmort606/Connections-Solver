"""Turn results/*.json into one comparison table (markdown), for the paper and the TA.

    python -m scripts.summarize                 # all splits
    python -m scripts.summarize --split test    # one split
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.puzzle import LEVELS

RESULTS = Path(__file__).resolve().parent.parent / "results"


def load_rows(split: str | None = None, results_dir: Path = RESULTS) -> list[dict]:
    rows = []
    for f in sorted(results_dir.glob("*.json")):
        d = json.loads(f.read_text())
        if split and d.get("split") != split:
            continue
        s = d["summary"]
        rows.append({"run": d["run"], "split": d.get("split", "?"), "n": len(d.get("per_puzzle", [])),
                     "solve": s["solve_rate"], "mistakes": s["avg_mistakes"], "levels": s["group_acc_by_level"]})
    return rows


def to_markdown(rows: list[dict]) -> str:
    head = "| run | split | n | solve rate | avg mistakes | " + " | ".join(LEVELS) + " |"
    sep = "|" + "---|" * (5 + len(LEVELS))
    lines = [head, sep]
    for r in rows:
        lv = " | ".join(f"{a:.2f}" for a in r["levels"])
        lines.append(f"| {r['run']} | {r['split']} | {r['n']} | {r['solve']:.2f} | {r['mistakes']:.2f} | {lv} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=None)
    args = ap.parse_args()
    print(to_markdown(load_rows(args.split)))


if __name__ == "__main__":
    main()
