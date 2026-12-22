# scikit-agent LLM shock

A `scikit-agent` shock driven by news headlines. Gemini decides whether each headline is good for stocks, and the agent buys on yes and sells on no.

## Files

- `iterable_dist.py`: `IterableDistribution`, which draws from any re-iterable
- `llm_data.py`: `CSVColumn`, `LLMMap`, `LLMFunction`, `Cached`, `Replayable`
- `llm_shock.py`: `HeadlineShock` and the Gemini call
- `main.py`: demo using `MonteCarloSimulator`
- `test_compat.py`, `test_library.py`: tests, no API key needed

## Run

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="..."

python main.py
python main.py --interactive
python main.py --mock
pytest
```

Gemini verdicts are saved to `verdicts.json`.

## Other data

```python
records = LLMMap(CSVColumn("reviews.csv", "text"), Cached(score_review, "scores.json"))
shock = IterableDistribution(records, value=lambda r: r.output, on_end="raise")
```

## Limitations

- Shocks cannot be discretized, so solvers that need a known distribution will not work.
- The simulator copies shocks. Read history from `sim.shocks["good_news"]`.
- LLM output is not controlled by the simulator's random seed.
