# AI ATTRIBUTION: This file was written with the help of Claude (Anthropic's AI assistant).
# Claude drafted the code at Emme's direction; Emme reviewed, ran, and tested it.
"""Run the LLM baseline through the game -> results/llm_<model>_<k>shot_<split>.json

    export GEMINI_API_KEY=...               # or ANTHROPIC_API_KEY / OPENAI_API_KEY (never commit keys)
    python3 -m scripts.run_llm --provider gemini --model <flash-model> --shots 0 --split val --limit 5
    python3 -m scripts.run_llm --provider gemini --model <flash-model> --shots 0 3 --split test

Start with --limit 5 on val to check parsing and cost, then run the full splits.
Responses are cached in data/llm_cache/, so re-running costs nothing.
"""
from __future__ import annotations

import argparse

from src.data import load_split
from src.eval import evaluate
from src.llm import CachedBackend, LLMSolver, make_backend


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True, choices=["gemini", "anthropic", "openai"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--shots", type=int, nargs="+", default=[0], help="0 = zero-shot, 3 = few-shot")
    ap.add_argument("--split", nargs="+", default=["val"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N puzzles (for a cheap trial)")
    args = ap.parse_args()

    backend = CachedBackend(make_backend(args.provider, args.model), args.model)
    train = load_split("train")  # few-shot examples come from train only
    for shots in args.shots:
        for split in args.split:
            puzzles = load_split(split)[: args.limit]
            solver = LLMSolver(backend, shots=shots, train_puzzles=train)
            run = f"llm_{args.model}_{shots}shot" + (f"_first{args.limit}" if args.limit else "")
            config = {"provider": args.provider, "model": args.model, "shots": shots, "temperature": 0,
                      "limit": args.limit}
            out = evaluate(solver, puzzles, run, config, split=split)
            s = out["summary"]
            bad = sum(r.get("unparseable", 0) + r.get("invalid", 0) for r in out["per_puzzle"])
            print(f"[{run}/{split}] solve={s['solve_rate']:.2f} mistakes={s['avg_mistakes']:.2f} "
                  f"by_level={[round(a, 2) for a in s['group_acc_by_level']]} bad_replies={bad} "
                  f"api_calls={backend.n_calls} cache_hits={backend.n_hits}")


if __name__ == "__main__":
    main()
