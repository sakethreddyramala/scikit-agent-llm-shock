"""
Compatibility tests: does HeadlineShock work with scikit-agent's own functions?

Every test uses a fake judge, so no network or API key is needed:
    pip install pytest scikit-agent
    pytest -v
"""

import numpy as np
import pytest
import skagent as ska
from skagent.distributions import DiscreteDistribution
from skagent.simulation.monte_carlo import MonteCarloSimulator, draw_shocks

from llm_shock import HeadlineShock, gemini_judge, parse_verdict

HEADLINES = ["Fed cuts rates", "Bank collapses", "Jobs report beats", "War fears grow"]


def keyword_judge(headline):
    return ("cuts" in headline or "beats" in headline), "fake reason"


class CountingJudge:
    def __init__(self):
        self.calls = 0

    def __call__(self, headline):
        self.calls += 1
        return keyword_judge(headline)


def make_block(shock):
    return ska.DBlock(
        name="news_stage",
        shocks={"good_news": shock},
        dynamics={
            "action": ska.Control(["good_news"]),
            "shares": lambda shares, action: shares + action,
        },
    )


def make_sim(shock, agents=3, periods=4):
    return MonteCarloSimulator(
        calibration={},
        block=make_block(shock),
        dr={"action": lambda good_news: np.where(good_news, 1, -1)},
        initial={"shares": DiscreteDistribution(np.array([10.0]), np.array([1.0]))},
        seed=0,
        sample_count=agents,
        T_sim=periods,
    )


# ---------------------------------------------------------------------------
# The shock itself
# ---------------------------------------------------------------------------
def test_draw_returns_one_bool_per_agent():
    out = HeadlineShock(HEADLINES, judge=keyword_judge).draw(5)
    assert out.shape == (5,) and out.dtype == bool


def test_each_draw_advances_to_next_headline_and_wraps():
    shock = HeadlineShock(HEADLINES, judge=keyword_judge)
    seen = []
    for _ in range(6):
        shock.draw(1)
        seen.append(shock.history[-1].headline)
    assert seen == HEADLINES + HEADLINES[:2]
    assert shock.index == 6


def test_verdicts_follow_headlines():
    shock = HeadlineShock(HEADLINES, judge=keyword_judge)
    assert [bool(shock.draw(1)[0]) for _ in range(4)] == [True, False, True, False]


def test_judge_called_once_per_draw_not_once_per_agent():
    judge = CountingJudge()
    HeadlineShock(HEADLINES, judge=judge).draw(1000)
    assert judge.calls == 1


def test_cache_reuses_verdict_for_repeated_headline():
    judge = CountingJudge()
    shock = HeadlineShock(["same"], judge=judge, cache=True)
    for _ in range(3):
        shock.draw(1)
    assert judge.calls == 1


def test_cache_off_calls_judge_every_time():
    judge = CountingJudge()
    shock = HeadlineShock(["same"], judge=judge, cache=False)
    for _ in range(3):
        shock.draw(1)
    assert judge.calls == 3


def test_reset_rewinds():
    shock = HeadlineShock(HEADLINES, judge=keyword_judge)
    shock.draw(1)
    shock.reset()
    assert shock.index == 0 and shock.history == []


# ---------------------------------------------------------------------------
# scikit-agent: works
# ---------------------------------------------------------------------------
def test_library_draw_shocks_accepts_it_and_sets_rng():
    shock = HeadlineShock(HEADLINES, judge=keyword_judge)
    rng = np.random.default_rng(0)
    out = draw_shocks({"good_news": shock}, n=3, rng=rng)
    assert out["good_news"].shape == (3,)
    assert shock.rng is rng  # the library points shock.rng at its generator


def test_monte_carlo_simulator_end_to_end():
    sim = make_sim(HeadlineShock(HEADLINES, judge=keyword_judge))
    sim.initialize_sim()
    hist = sim.simulate()
    good = np.asarray(hist["good_news"])
    shares = np.asarray(hist["shares"])
    assert good.shape == (4, 3)
    assert good[:, 0].tolist() == [1, 0, 1, 0]  # follows the headline feed
    assert (good == good[:, [0]]).all()  # all agents see the same news
    assert shares[:, 0].tolist() == [11, 10, 11, 10]  # buy, sell, buy, sell


def test_simulator_draws_once_per_period():
    sim = make_sim(HeadlineShock(HEADLINES, judge=keyword_judge), periods=4)
    sim.initialize_sim()
    sim.simulate()
    assert sim.shocks["good_news"].index == 4


def test_shock_can_be_declared_as_class_and_arguments_tuple():
    # The library's usual declaration style: (class, args), built by construct_shocks.
    block = ska.DBlock(
        name="news_stage",
        shocks={"good_news": (HeadlineShock, {"headlines": HEADLINES, "judge": keyword_judge})},
        dynamics={"action": ska.Control(["good_news"])},
    )
    built = block.construct_shocks({})  # returns the built distributions
    assert isinstance(built["good_news"], HeadlineShock)
    assert built["good_news"].headlines == HEADLINES


# ---------------------------------------------------------------------------
# scikit-agent: needs care
# ---------------------------------------------------------------------------
def test_simulator_works_on_a_copy_of_the_shock():
    # construct_shocks deep-copies shocks, so state lives on sim.shocks, not on
    # the object you passed in. Read results from sim.shocks["good_news"].
    original = HeadlineShock(HEADLINES, judge=keyword_judge)
    sim = make_sim(original)
    sim.initialize_sim()
    sim.simulate()
    assert original.index == 0
    assert sim.shocks["good_news"].index == 4


def test_scalar_returning_draw_does_not_match_library_contract():
    # The first version of the shock returned one scalar regardless of n.
    class ScalarShock:
        def draw(self, *_a, **_k):
            return True

    out = draw_shocks({"good_news": ScalarShock()}, n=5)["good_news"]
    assert np.ndim(out) == 0  # library expects shape (5,)


# ---------------------------------------------------------------------------
# scikit-agent: incompatible by design
# ---------------------------------------------------------------------------
def test_shock_cannot_be_discretized():
    shock = HeadlineShock(HEADLINES, judge=keyword_judge)
    with pytest.raises(NotImplementedError):
        shock.discretize(N=2)
    with pytest.raises(NotImplementedError):
        make_block(shock).discretize({"good_news": {"N": 2}})


# ---------------------------------------------------------------------------
# The LLM judge (parsing and failure handling, with fakes)
# ---------------------------------------------------------------------------
def test_parse_verdict_yes_and_no():
    assert parse_verdict("Reason: rates fall.\nVerdict: Yes") == (True, "rates fall.")
    assert parse_verdict("Reason: bad.\nVerdict: No")[0] is False


def test_word_no_in_reason_cannot_flip_verdict():
    is_good, _ = parse_verdict("Reason: there is no downside here.\nVerdict: Yes")
    assert is_good is True


def test_missing_verdict_raises():
    with pytest.raises(ValueError):
        parse_verdict("I think it depends.")


def test_gemini_judge_raises_instead_of_guessing_when_all_models_fail(monkeypatch):
    monkeypatch.setattr("llm_shock.time.sleep", lambda _s: None)

    class FailingClient:
        class chat:
            class completions:
                @staticmethod
                def create(**_kw):
                    raise RuntimeError("429 too many requests")

    with pytest.raises(RuntimeError):
        gemini_judge("anything", client=FailingClient())
