# Scikit-Agent LLM Chance Variable Prototype

A research prototype integrating Google Gemini (via free-tier cloud API) as an exogenous "chance variable" within a `scikit-agent` `DBlock`. Unstructured news text is processed by a cloud LLM to generate stochastic environment shocks: the LLM evaluates a headline and outputs a market signal (`Yes`/`No`), and the agent acts solely on that boolean to adjust its portfolio shares (`Buy`/`Sell`).

**Tech stack:** `scikit-agent`, Google Gemini Flash / Flash-Lite (via the `openai` Python client), Python.

*Version 2* turns the original single-script prototype into a proper scikit-agent shock that works with the library's own simulation functions and a dataset of headlines. The first version is kept in the git history.

## Overview

A scikit-agent **shock** whose value comes from an LLM reading a news headline.
Each time the shock is drawn it takes the **next headline from a dataset**, asks
an LLM "is this good for stocks?", and returns `True`/`False`. A trading agent
sees only that boolean and buys (+1 share) or sells (-1 share).

```
headlines.csv ──► HeadlineShock.draw(n) ──► good_news (True/False) ──► agent: Buy / Sell
                    (index += 1 each draw)       LLM judge
```

## Files

| File | What it is |
|---|---|
| `llm_shock.py` | `HeadlineShock` (the shock), `gemini_judge` (the LLM call), `load_headlines` |
| `main.py` | Demo: a `DBlock` run by scikit-agent's own `MonteCarloSimulator` |
| `headlines.csv` | Example headline feed (one `headline` column) |
| `test_compat.py` | Compatibility tests against scikit-agent (offline, fake judge) |

## Run it

```bash
pip install scikit-agent openai pytest
export GEMINI_API_KEY="..."        # free key: https://aistudio.google.com/apikey

python main.py                     # step through headlines.csv with Gemini
python main.py --interactive       # type your own headlines
python main.py --mock              # fake judge, no key needed
pytest -v                          # compatibility tests, no key needed
```

## How it plugs into scikit-agent

`DBlock`s draw shocks by calling `shock.draw(n)` and expecting `n` values, one
per simulated agent. `HeadlineShock` subclasses `skagent.distributions.Distribution`
and follows that contract:

- `draw(n)` judges the current headline **once**, then broadcasts the answer to
  all `n` agents (an economy-wide, aggregate-style shock).
- Then the index advances, so period `t` of the simulation sees headline `t`
  (wrapping around if the simulation is longer than the feed).
- The judge is a plain function `headline -> (bool, reason)`, so tests pass a
  fake one. The reason is logged in `shock.history` for humans; the agent never
  sees it.

## Compatibility with existing scikit-agent functions

Checked against the installed scikit-agent. See `test_compat.py`.

| scikit-agent feature | Result | Notes |
|---|---|---|
| `draw_shocks(shocks, n, rng)` | Works | Needs `draw(n)` to return an array of length `n`. The first version returned one scalar, which does not match. |
| `MonteCarloSimulator` | Works | One draw per period; all agents see the same headline. |
| `construct_shocks` with `(class, args)` declaration | Works | e.g. `(HeadlineShock, {"headlines": [...], "judge": fn})`. |
| Subclassing `Distribution` | Works, with stubs | The base class requires `mean`, `std`, `discretize`. Here `mean`/`std` return NaN and `discretize` raises. |
| `shock.rng` set by the simulator | Works, but ignored | The library points `shock.rng` at its generator. An LLM call does not use it, so draws are not seed-reproducible. `cache=True` (default) reuses a headline's verdict to help. |
| `DBlock.discretize`, `discretized_shock_dstn` | **Not compatible (by design)** | They need a discrete approximation of the distribution. LLM draws have no distribution to approximate, so these raise `NotImplementedError`. |
| Simulator state | **Needs care** | `construct_shocks` deep-copies shocks, so the simulator draws from a **copy**. Read the log from `sim.shocks["good_news"]`, not the object you passed in. |

Not tested: `RBlock`, `AgentTypeMonteCarloSimulator`, and the library's solvers.
Solvers that integrate over a shock's distribution would hit the same
`discretize` limitation.

## Notes and limitations

- `gemini_judge` raises if every model fails (rate limit, etc.) rather than
  returning a default, so a failed API call can never silently become fake
  "bad news" in a simulation.
- The OpenAI client is created lazily, so importing the module needs no key.
- The live Gemini path is not covered by the automated tests (they use a fake judge).
