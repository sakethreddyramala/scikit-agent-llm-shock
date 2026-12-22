import argparse

import numpy as np
import skagent as ska
from skagent.distributions import DiscreteDistribution
from skagent.simulation.monte_carlo import MonteCarloSimulator

from llm_shock import HeadlineShock, load_headlines


def mock_judge(headline: str):
    good = any(w in headline.lower() for w in ("cut", "falls", "record", "cools"))
    return good, "(mock judge: keyword match)"


def build_block(shock: HeadlineShock) -> ska.DBlock:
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
    shock: HeadlineShock, periods: int, agents: int = 1, start_shares: float = 10.0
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

    for t, d in enumerate(used.history):
        action = "Buy " if np.asarray(history["action"])[t].flat[0] > 0 else "Sell"
        shares = float(np.asarray(history["shares"])[t].flat[0])
        print(f"t={t}  {d.headline}")
        print(f"      judge: {d.reason}")
        print(
            f"      agent saw good_news={d.is_good} -> {action}, shares now {shares:g}"
        )
    return history, used


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="headlines.csv")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--mock", action="store_true", help="use a fake judge")
    parser.add_argument("--agents", type=int, default=1)
    args = parser.parse_args()
    judge = mock_judge if args.mock else None

    if args.interactive:
        print("Type a headline and press Enter. Empty line to quit.")
        while True:
            text = input("\nHeadline> ").strip()
            if not text:
                break
            run(HeadlineShock([text], judge=judge), periods=1, agents=args.agents)
    else:
        headlines = load_headlines(args.csv)
        cache_path = None if args.mock else "verdicts.json"
        run(
            HeadlineShock(headlines, judge=judge, cache_path=cache_path),
            periods=len(headlines),
            agents=args.agents,
        )


if __name__ == "__main__":
    main()
