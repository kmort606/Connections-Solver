# AI ATTRIBUTION: This file was written with the help of Claude (Anthropic's AI assistant).
# Claude drafted the code at Emme's direction; Emme reviewed, ran, and tested it.
"""LLM baseline: a prompted LLM plays Connections through ConnectionsGame.

Fair comparison with our solver: same rules, one group per turn, feedback
("correct" / "one_away" / "wrong") is shown to the LLM on the next turn.

    solver = LLMSolver(make_backend("anthropic", "claude-haiku-4-5"), shots=0)
    evaluate(solver, puzzles, "llm_haiku_0shot", {...}, split="test")

* temperature 0, every response cached on disk (reruns are free + reproducible)
* few-shot examples come from TRAIN puzzles only (never val/test)
* an invalid / unparseable reply is a wasted turn: it is logged, and after
  `max_invalid` in a row the solver falls back to a random untried group so the
  game always finishes. Per-puzzle counts are written to the results JSON.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import re
import time
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "llm_cache"

RULES = """You are playing the NYT game Connections.
There are 16 words that form 4 hidden groups of 4 words that share a connection.
Groups range in difficulty: yellow (easiest), green, blue, purple (hardest, often wordplay).
Beware of red herrings: words that seem to fit more than one group.
You guess ONE group of 4 words at a time. After each guess you are told:
  correct  - the group is right and is removed from the board
  one_away - exactly 3 of your 4 words belong together (one word is wrong)
  wrong    - fewer than 3 belong together
You may make at most 4 mistakes ("one_away" and "wrong" each cost one). Repeating a guess is not allowed."""

FORMAT = 'Reply with ONLY a JSON object like {"group": ["WORD1", "WORD2", "WORD3", "WORD4"]} using words from the remaining words.'


# --------------------------------------------------------------------------- backends
def make_backend(provider: str, model: str, max_tokens: int = 200):
    """Return complete(prompt:str)->str. Keys come from GEMINI_API_KEY / ANTHROPIC_API_KEY / OPENAI_API_KEY."""
    if provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic()

        def complete(prompt: str) -> str:
            r = client.messages.create(model=model, max_tokens=max_tokens, temperature=0,
                                       messages=[{"role": "user", "content": prompt}])
            return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    elif provider == "gemini":  # key from GEMINI_API_KEY (Google AI Studio)
        from google import genai
        from google.genai import types
        client = genai.Client()
        # Gemini "thinking" tokens count toward the output limit, so leave plenty of room.
        cfg = types.GenerateContentConfig(temperature=0, max_output_tokens=max(max_tokens, 8192))

        def complete(prompt: str) -> str:
            r = client.models.generate_content(model=model, contents=prompt, config=cfg)
            return r.text or ""
    elif provider == "openai":  # also works for OpenAI-compatible servers via OPENAI_BASE_URL
        from openai import OpenAI
        client = OpenAI()

        def complete(prompt: str) -> str:
            r = client.chat.completions.create(model=model, max_tokens=max_tokens, temperature=0,
                                               messages=[{"role": "user", "content": prompt}])
            return r.choices[0].message.content or ""
    else:
        raise ValueError(f"unknown provider {provider!r}")
    return complete


class CachedBackend:
    """Wraps complete(); caches every response in a JSONL file keyed by hash(model+prompt)."""

    def __init__(self, complete, model: str, cache_dir: Path | str = CACHE_DIR, retries: int = 6):
        self.complete, self.model, self.retries = complete, model, retries
        self.path = Path(cache_dir) / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', model)}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cache: dict[str, str] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    d = json.loads(line)
                    if d["response"].strip():  # ignore empty replies saved by older runs
                        self.cache[d["key"]] = d["response"]
        self.n_calls = self.n_hits = 0

    def __call__(self, prompt: str) -> str:
        key = hashlib.sha256(f"{self.model}\n{prompt}".encode()).hexdigest()
        if key in self.cache:
            self.n_hits += 1
            return self.cache[key]
        for attempt in range(self.retries):
            try:
                resp = self.complete(prompt)
                if not resp.strip():  # empty reply (e.g. thinking used up the token budget): retry
                    raise ValueError("empty response")
                break
            except Exception as e:  # rate limit / transient network error / empty reply
                if attempt == self.retries - 1:
                    if isinstance(e, ValueError):  # still empty: report it, but never cache it
                        self.n_calls += 1
                        return ""
                    raise
                time.sleep(min(2 ** (attempt + 1), 60))  # free tiers rate-limit: back off
        self.n_calls += 1
        self.cache[key] = resp
        with self.path.open("a") as f:
            f.write(json.dumps({"key": key, "response": resp}) + "\n")
        return resp


# --------------------------------------------------------------------------- prompting
def format_example(puzzle) -> str:
    groups = sorted(puzzle.groups, key=lambda g: g.level)
    lines = [f"  {g.name}: {', '.join(g.words)}" for g in groups]
    return "Words: " + ", ".join(puzzle.words) + "\nSolution (easiest to hardest):\n" + "\n".join(lines)


def pick_examples(train_puzzles, n: int, seed: int = 0) -> list:
    return random.Random(seed).sample(list(train_puzzles), n) if n else []


def build_prompt(remaining, history, examples=()) -> str:
    parts = [RULES]
    if examples:
        parts.append("Here are some solved example puzzles:\n\n" + "\n\n".join(format_example(p) for p in examples))
    parts.append("Remaining words: " + ", ".join(remaining))
    if history:
        parts.append("Your previous guesses this game:\n" + "\n".join(f"  {', '.join(g)} -> {r}" for g, r in history))
    parts.append(FORMAT)
    return "\n\n".join(parts)


def parse_group(text: str):
    """Pull a list of 4 words out of an LLM reply. Returns tuple of 4 uppercase strings or None."""
    for m in re.finditer(r"\{.*?\}", text, flags=re.S):
        try:
            d = json.loads(m.group(0))
        except ValueError:
            continue
        words = d.get("group") if isinstance(d, dict) else None
        if isinstance(words, list) and len(words) == 4 and all(isinstance(w, str) for w in words):
            return tuple(w.strip().upper() for w in words)
    m = re.search(r"\[(.*?)\]", text, flags=re.S)  # bare list fallback
    if m:
        words = re.findall(r"[\"']([^\"']+)[\"']", m.group(1))
        if len(words) == 4:
            return tuple(w.strip().upper() for w in words)
    return None


# --------------------------------------------------------------------------- solver
class LLMSolver:
    def __init__(self, complete, shots: int = 0, train_puzzles=(), max_invalid: int = 3, seed: int = 0):
        self.complete = complete
        self.examples = pick_examples(train_puzzles, shots, seed)
        self.max_invalid = max_invalid
        self.rng = random.Random(seed)
        self.reset(())

    def reset(self, words) -> None:
        self.history: list[tuple[tuple, str]] = []
        self.tried: set[frozenset] = set()
        self.bad_in_row = 0
        self.stats_ = {"llm_calls": 0, "unparseable": 0, "invalid": 0, "repeat": 0, "fallback": 0}

    def next_guess(self, remaining_words):
        remaining = tuple(remaining_words)
        if self.bad_in_row >= self.max_invalid:
            self.bad_in_row = 0
            self.stats_["fallback"] += 1
            options = [c for c in itertools.combinations(sorted(remaining), 4) if frozenset(c) not in self.tried]
            return self.rng.choice(options or list(itertools.combinations(sorted(remaining), 4)))
        text = self.complete(build_prompt(remaining, self.history, self.examples))
        self.stats_["llm_calls"] += 1
        guess = parse_group(text)
        if guess is None:
            self.stats_["unparseable"] += 1
            self.bad_in_row += 1
            # Not a legal guess, so the game returns "invalid" (free, but a wasted turn).
            return tuple(sorted(remaining)[:3]) + ("<UNPARSEABLE>",)
        return guess

    def feedback(self, guess, result: str) -> None:
        if "<UNPARSEABLE>" in guess:  # already counted in next_guess; don't show the placeholder to the model
            return
        if result in ("invalid", "repeat"):
            self.stats_[result] += 1
            self.bad_in_row += 1
        else:
            self.bad_in_row = 0
            self.tried.add(frozenset(guess))
        self.history.append((tuple(guess), result))

    def stats(self) -> dict:
        """Per-puzzle counters; src/eval.py merges these into the results JSON."""
        return dict(self.stats_)
