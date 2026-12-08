"""
An LLM "headline judge" packaged as a scikit-agent shock.

A scikit-agent DBlock draws its shocks by calling ``shock.draw(n)`` and
expecting back ``n`` values (one per simulated agent). ``HeadlineShock``
follows that contract: every draw reads the *next* headline from a dataset,
asks a judge ("is this good for the market?") and returns a boolean array.

The judge is just a function ``headline -> (is_good: bool, reason: str)``.
The default judge calls Gemini; tests pass a fake judge so nothing needs a
network or an API key.
"""

from __future__ import annotations

import csv
import os
import time
from dataclasses import dataclass

import numpy as np
from skagent.distributions import Distribution

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_MODELS = [
    "gemini-flash-lite-latest",  # lightweight, generous free limits
    "gemini-flash-latest",  # fallback: a bit smarter, tighter limits
]

SYSTEM_PROMPT = (
    "You are a market analyst. Is this headline good for stocks? "
    "Reply in exactly two lines:\n"
    "Reason: <one short sentence in your own words>\n"
    "Verdict: <Yes or No>"
)


# ---------------------------------------------------------------------------
# Judge: headline -> (bool, reason)
# ---------------------------------------------------------------------------
def parse_verdict(text: str) -> tuple[bool, str]:
    """Parse the model's two-line reply. Raises ValueError if it has no verdict.

    Only the ``Verdict:`` line decides True/False, so the word "no" inside the
    reason cannot flip the answer.
    """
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


def gemini_judge(headline: str, client=None, models=GEMINI_MODELS):
    """Ask Gemini whether a headline is good for stocks.

    The client is created lazily so importing this module never needs an API
    key. If every model fails, this RAISES rather than guessing: a silent
    "No" would inject fake bad news into a simulation.
    """
    if client is None:
        from openai import OpenAI  # imported here so tests don't need openai

        client = OpenAI(api_key=os.environ["GEMINI_API_KEY"], base_url=GEMINI_BASE_URL)

    last_error: Exception | None = None
    for model in models:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": headline},
                ],
                temperature=0.9,
                max_tokens=150,
            )
            return parse_verdict((response.choices[0].message.content or "").strip())
        except Exception as error:  # most common on free tier: 429 rate limit
            last_error = error
            print(f"  [note] {model} failed ({type(error).__name__}); trying next model")
            time.sleep(2)
    raise RuntimeError("All Gemini models failed") from last_error


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_headlines(path: str, column: str = "headline") -> list[str]:
    """Read headlines from a CSV that has a ``headline`` column."""
    with open(path, newline="", encoding="utf-8") as f:
        return [row[column].strip() for row in csv.DictReader(f) if row[column].strip()]


# ---------------------------------------------------------------------------
# The shock
# ---------------------------------------------------------------------------
@dataclass
class Draw:
    """One record per draw, kept for humans. The agent never sees this."""

    index: int
    headline: str
    is_good: bool
    reason: str


class HeadlineShock(Distribution):
    """A boolean shock: "is this period's headline good for the market?"

    Each ``draw`` takes the next headline (wrapping around at the end), asks
    ``judge`` once, and broadcasts the answer to all ``n`` agents, i.e. it
    behaves like an economy-wide (aggregate) shock.

    Parameters
    ----------
    headlines : list[str]
        The feed. Draw ``k`` reads ``headlines[k % len(headlines)]``.
    judge : callable, optional
        ``headline -> (bool, reason)``. Defaults to :func:`gemini_judge`.
    cache : bool
        If True, a headline is only judged once and later draws reuse the
        verdict. This makes reruns reproducible and saves API calls.
    """

    def __init__(self, headlines, judge=None, cache=True, rng=None):
        super().__init__(rng=rng)
        if not len(headlines):
            raise ValueError("HeadlineShock needs at least one headline")
        self.headlines = list(headlines)
        self.judge = judge if judge is not None else gemini_judge
        self.cache = cache
        self._verdicts: dict[str, tuple[bool, str]] = {}
        self.index = 0  # which headline the NEXT draw will use
        self.history: list[Draw] = []

    def draw(self, n: int = 1) -> np.ndarray:
        headline = self.headlines[self.index % len(self.headlines)]
        if self.cache and headline in self._verdicts:
            is_good, reason = self._verdicts[headline]
        else:
            is_good, reason = self.judge(headline)
            self._verdicts[headline] = (is_good, reason)
        self.history.append(Draw(self.index, headline, bool(is_good), reason))
        self.index += 1
        return np.full(n, bool(is_good), dtype=bool)

    def reset(self) -> None:
        """Rewind to the first headline and clear the log."""
        self.index = 0
        self.history.clear()

    # --- the rest of scikit-agent's Distribution interface -----------------
    def mean(self):
        return float("nan")  # no closed form: the "distribution" is an LLM

    def std(self):
        return float("nan")

    def discretize(self, **kwargs):
        raise NotImplementedError(
            "HeadlineShock cannot be discretized: its draws come from an LLM "
            "reading a data feed, not from a known probability distribution."
        )
