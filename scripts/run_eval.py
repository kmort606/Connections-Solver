"""Play scorers (+search, +policy) under real game rules -> results/<run>_<split>.json

    python -m scripts.run_eval --scorer random --split val
    python -m scripts.run_eval --scorer st_single contextual --split val --hints on off
    python -m scripts.run_eval --scorer all --split test --method greedy
    python -m scripts.run_eval --scorer trained --model_path models/trained_hard --method exhaustive

Uses src/game.py + src/eval.py (the source of truth), replacing the stand-in
`_play` in scripts/run_baseline.py. Choose settings on val; run test once.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.baseline import make_scorer
from src.data import load_split
from src.eval import RandomSolver, evaluate
from src.policy import ScorerPolicy

KINDS = ["st_single", "contextual", "st_template", "glove"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", nargs="+", default=["random"], help=f"random, {KINDS} or 'all'")
    ap.add_argument("--split", nargs="+", default=["val"])
    ap.add_argument("--method", default="greedy", choices=["greedy", "beam", "exhaustive"])
    ap.add_argument("--hints", nargs="+", default=["on"], choices=["on", "off"], help="use 'one away' feedback")
    ap.add_argument("--glove_path", default=None)
    ap.add_argument("--n_orders", type=int, default=1)
    ap.add_argument("--model_path", default=None, help="checkpoint dir for --scorer trained")
    args = ap.parse_args()
    kinds = ["random"] + KINDS if args.scorer == ["all"] else args.scorer

    for kind in kinds:
        name = kind
        if kind == "random":
            scorer = None
        elif kind == "trained":
            from src.scorer import TrainedScorer
            scorer = TrainedScorer(args.model_path, n_orders=args.n_orders)
            name = Path(args.model_path).name          # e.g. trained_hard
        else:
            scorer = make_scorer(kind, glove_path=args.glove_path, n_orders=args.n_orders)
        for hints in (["on"] if kind == "random" else args.hints):
            for split in args.split:
                puzzles = load_split(split)
                if kind == "random":
                    solver, run = RandomSolver(seed=0), "random"
                    config = {"solver": "random", "seed": 0}
                else:
                    solver = ScorerPolicy(scorer, method=args.method, use_one_away=(hints == "on"))
                    run = f"{name}_{args.method}_hints{hints}"
                    config = {"scorer": kind, "search": args.method, "use_one_away": hints == "on",
                              "n_orders": args.n_orders if kind in ("contextual", "trained") else None,
                              "model_path": args.model_path if kind == "trained" else None}
                out = evaluate(solver, puzzles, run, config, split=split)
                s = out["summary"]
                print(f"[{run}/{split}] solve={s['solve_rate']:.2f} mistakes={s['avg_mistakes']:.2f} "
                      f"by_level={[round(a, 2) for a in s['group_acc_by_level']]}")


if __name__ == "__main__":
    main()
