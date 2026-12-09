# Connections-Solver

DS340 final project (Fall 2026), Kevin Mortenson and Emme Shah.

A solver for the NYT **Connections** puzzle (16 words → 4 hidden groups of 4, 4 mistakes allowed). It combines a **word-group scorer** with **search** over groupings and a **game policy** that uses "one away" feedback. We compare pretrained embeddings, a fine-tuned cross-encoder, and a prompted LLM, all playing under real game rules.

## Main result (test, 100 newest puzzles, greedy search, hints on)

| system | solve rate | yellow | green | blue | purple | groups solved |
|---|---|---|---|---|---|---|
| random | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0/400 |
| pretrained MiniLM (`st_single`) | 0.10 | 0.28 | 0.24 | 0.17 | 0.12 | 81/400 |
| **fine-tuned cross-encoder (`trained_hard`)** | **0.13** | **0.39** | **0.34** | **0.25** | **0.13** | **111/400** |

Fine-tuning adds +0.30 solved groups per puzzle (95% paired-bootstrap CI [+0.05, +0.56], sign test p = 0.04). The gain is in yellow/green/blue; purple (wordplay) is unchanged. The solve-rate difference alone is not significant. Full tables and every paired test: [`results/analysis.md`](results/analysis.md). LLM results (Gemini) are in `results/llm_*`; see the paper for the contamination caveat.

AI use. Most code was written with Claude (Anthropic) following interfaces and specs we designed. We made the design decisions (negative mix, loss and pooling changes, val-only tuning, final settings), ran every experiment, and hand-labeled the error analysis. Each AI-assisted file has an attribution comment at the top.

## Layout

```
src/
  puzzle.py      Group / Puzzle dataclasses (shared interface)
  data.py        load + clean the HF dataset, chronological split (train 478 / val 50 / test 100)
  baseline.py    pretrained embedding scorers: st_single, st_template, contextual, (glove)
  negatives.py   same-puzzle negatives (3+1, 2+2, random) and ranking lineups
  scorer.py      fine-tuned cross-encoder scorer: train + TrainedScorer (score = log P(true group))
  search.py      greedy / beam / exhaustive search over the 1,820 candidate groups
  game.py        ConnectionsGame simulator (real rules)
  policy.py      ScorerPolicy: turns scores into guesses, uses "one away" hints
  llm.py         LLM baseline playing through the same game
  eval.py        play + metrics + results JSON
scripts/
  run_eval.py        play any scorer/search/hint setting -> results/<run>_<split>.json
  run_llm.py         LLM baseline runs
  analyze.py         results tables + paired significance tests -> results/analysis.md
  error_analysis.py  guess traces + hand-labeling sheet + summary
notebooks/
  walkthrough.ipynb  guided tour of every step
  train_colab.ipynb  train the scorer + all val/test runs on a Colab GPU (re-runnable; skips finished work)
results/            one JSON per run, training logs, analysis.md
tests/              unit tests (python -m pytest -q)
```

## Reproduce

Trained model (trained_hard, the final model): https://drive.google.com/drive/folders/1V-42la1wbsI4sbBqbO9gEyPbvuhYb_sL?usp=sharing. Download it into models/trained_hard/ to run the eval commands without retraining.

```bash
pip install -r requirements.txt
python -m pytest -q                       # all tests
python -m src.data                        # download + clean + split (already saved in data/processed/)
python -m scripts.run_eval --scorer st_single --split val --hints on off
python -m src.scorer train --out models/trained_hard --negatives hard --lr 3e-5 --epochs 5 --pooling mean --loss rank
python -m scripts.run_eval --scorer trained --model_path models/trained_hard --method greedy --split test
python -m scripts.analyze
```

Training needs a GPU (about 4 min per run on a Colab T4); `notebooks/train_colab.ipynb` runs the full pipeline. All settings were chosen on val; the test set was run once.
