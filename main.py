import argparse

import numpy as np
import skagent as ska
from skagent.distributions import DiscreteDistribution
from skagent.simulation.monte_carlo import MonteCarloSimulator

from iterable_dist import IterableDistribution
from llm_data import Cached, LLMMap
from llm_shock import (
    GEMINI_MODELS,
    SYSTEM_PROMPT,
    gemini_judge,
    is_good,
    load_headlines,
)


def mock_judge(headline: str):
    good = any(w in headline.lower() for w in ("cut", "falls", "record", "cools"))
    return good, "(mock judge: keyword match)"


def build_block(shock: IterableDistribution) -> ska.DBlock:
    return ska.DBlock(
        name="news_trading_stage",
        shocks={"good_news": shock},
        dynamics={
            "action": ska.Control(["good_news"]),
            "shares": lambda shares, action: shares + action,
        },
    )


def decision_rule(good_news):
    return np.where(good_news, 1, -1)


def run(
    shock: IterableDistribution,
    periods: int,
    agents: int = 1,
    start_shares: float = 10.0,
):
    block = build_block(shock)
    initial = {
        "shares": DiscreteDistribution(np.array([start_shares]), np.array([1.0]))
    }
    sim = MonteCarloSimulator(
        calibration={},
        block=block,
        dr={"action": decision_rule},
        initial=initial,
        seed=0,
        sample_count=agents,
        T_sim=periods,
    )
    sim.initialize_sim()
    history = sim.simulate()

    used = sim.shocks["good_news"]

    for t, record in enumerate(used.history):
        good, reason = record.output
        action = "Buy " if np.asarray(history["action"])[t].flat[0] > 0 else "Sell"
        shares = float(np.asarray(history["shares"])[t].flat[0])
        print(f"t={t}  {record.item}")
        print(f"      judge: {reason}")
        print(f"      agent saw good_news={good} -> {action}, shares now {shares:g}")
    return history, used


def build_shock(headlines, judge):
    return IterableDistribution(LLMMap(headlines, judge), value=is_good)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="headlines.csv")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--mock", action="store_true", help="use a fake judge")
    parser.add_argument("--agents", type=int, default=1)
    args = parser.parse_args()
    if args.mock:
        judge = mock_judge
    else:
        judge = Cached(
            gemini_judge,
            path="verdicts.json",
            tag=f"{SYSTEM_PROMPT}|{GEMINI_MODELS}",
        )

    if args.interactive:
        print("Type a headline and press Enter. Empty line to quit.")
        while True:
            text = input("\nHeadline> ").strip()
            if not text:
                break
            run(build_shock([text], judge), periods=1, agents=args.agents)
    else:
        headlines = load_headlines(args.csv)
        shock = build_shock(headlines, judge)
        run(shock, periods=len(headlines), agents=args.agents)


if __name__ == "__main__":
    main()
