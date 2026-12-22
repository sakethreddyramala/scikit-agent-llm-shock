from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np

from iterable_dist import IterableDistribution
from llm_data import Cached, CSVColumn, LLMMap

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_MODELS = [
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
]

SYSTEM_PROMPT = (
    "You are a market analyst. Is this headline good for stocks? "
    "Reply in exactly two lines:\n"
    "Reason: <one short sentence in your own words>\n"
    "Verdict: <Yes or No>"
)


def parse_verdict(text: str) -> tuple[bool, str]:
    reason, verdict = "(no reason given)", ""
    for line in text.splitlines():
        lowered = line.strip().lower()
        if lowered.startswith("reason:"):
            reason = line.split(":", 1)[1].strip()
        elif lowered.startswith("verdict:"):
            verdict = line.split(":", 1)[1].strip().lower()
    if verdict.startswith("yes"):
        return True, reason
    if verdict.startswith("no"):
        return False, reason
    raise ValueError(f"LLM reply had no Yes/No verdict: {text!r}")


def gemini_judge(
    headline: str, client=None, models=GEMINI_MODELS, prompt=SYSTEM_PROMPT
):
    if client is None:
        from openai import OpenAI

        client = OpenAI(api_key=os.environ["GEMINI_API_KEY"], base_url=GEMINI_BASE_URL)

    last_error: Exception | None = None
    for model in models:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": headline},
                ],
                temperature=0,
                max_tokens=150,
            )
            return parse_verdict((response.choices[0].message.content or "").strip())
        except Exception as error:
            last_error = error
            print(
                f"  [note] {model} failed ({type(error).__name__}); trying next model"
            )
            time.sleep(2)
    raise RuntimeError("All Gemini models failed") from last_error


def load_headlines(path: str, column: str = "headline") -> list[str]:
    return list(CSVColumn(path, column))


@dataclass
class Draw:
    index: int
    headline: str
    is_good: bool
    reason: str


class HeadlineShock(IterableDistribution):
    def __init__(self, headlines, judge=None, cache=True, rng=None, cache_path=None):
        self.headlines = list(headlines)
        if not self.headlines:
            raise ValueError("HeadlineShock needs at least one headline")
        self.judge = judge if judge is not None else gemini_judge
        if cache:
            tag = f"{SYSTEM_PROMPT}|{GEMINI_MODELS}" if judge is None else ""
            self.judge = Cached(self.judge, path=cache_path, tag=tag)
        super().__init__(LLMMap(self.headlines, self.judge), rng=rng)

    def draw(self, n: int = 1):
        record = self._next_item()
        is_good, reason = record.output
        self.history.append(Draw(self.index, record.item, bool(is_good), reason))
        self.index += 1
        return np.full(n, bool(is_good), dtype=bool)
