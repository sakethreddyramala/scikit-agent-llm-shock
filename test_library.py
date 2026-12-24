import copy
from types import SimpleNamespace

import numpy as np
import pytest

from iterable_dist import IterableDistribution
from llm_data import Cached, CSVColumn, LLMFunction, LLMMap, Replayable
from llm_shock import HeadlineShock
from test_compat import HEADLINES, CountingJudge, make_sim


def take(dist, k):
    return [dist.draw(1)[0].item() for _ in range(k)]


def test_plain_list_wraps_and_broadcasts():
    dist = IterableDistribution([1.5, 2.5])
    assert dist.draw(3).tolist() == [1.5] * 3
    assert take(dist, 2) == [2.5, 1.5]


def test_raise_at_end_and_reset():
    dist = IterableDistribution([1], on_end="raise")
    assert take(dist, 1) == [1]
    with pytest.raises(RuntimeError):
        dist.draw(1)
    dist.reset()
    assert take(dist, 1) == [1]


def test_empty_and_one_shot_sources_are_rejected():
    with pytest.raises(ValueError):
        IterableDistribution([]).draw(1)
    with pytest.raises(TypeError):
        IterableDistribution(x for x in [1])


def test_copy_midway_continues_from_same_place():
    dist = IterableDistribution(LLMMap([1, 2, 3], str), value=lambda r: r.output)
    take(dist, 1)
    assert take(copy.deepcopy(dist), 2) == ["2", "3"]
    assert take(dist, 2) == ["2", "3"]


def test_one_shot_stream_is_lazy_and_copyable():
    pulled = []
    stream = (pulled.append(i) or i for i in range(5))
    dist = IterableDistribution(Replayable(stream))
    other = copy.deepcopy(dist)
    assert take(dist, 2) == take(other, 2) == [0, 1]
    assert pulled == [0, 1]


def test_csv_column_is_re_iterable(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("text\nx\n\ny\n")
    column = CSVColumn(path, "text")
    assert list(column) == list(column) == ["x", "y"]


def test_cache_persists_to_file_and_respects_tag(tmp_path):
    path = tmp_path / "c.json"
    judge = CountingJudge()
    first = Cached(judge, path)("Fed cuts rates")
    assert Cached(judge, path)("Fed cuts rates") == first
    assert judge.calls == 1
    Cached(judge, path, tag="new prompt")("Fed cuts rates")
    assert judge.calls == 2


def test_cache_is_shared_across_simulator_runs():
    shock = HeadlineShock(HEADLINES, judge=CountingJudge())
    for _ in range(2):
        sim = make_sim(shock)
        sim.initialize_sim()
        sim.simulate()
    assert shock.judge.fn.calls == len(HEADLINES)


def test_non_headline_data_runs_in_simulator():
    records = LLMMap(["a", "bb", "ccc"], len)
    sim = make_sim(
        IterableDistribution(records, value=lambda r: r.output > 1), periods=3
    )
    sim.initialize_sim()
    assert np.asarray(sim.simulate()["good_news"])[:, 0].tolist() == [0, 1, 1]


def test_llm_function_works_for_any_prompt_and_parser():
    seen = {}

    def create(**kwargs):
        seen.update(kwargs)
        message = SimpleNamespace(content=" 4 ")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    score = LLMFunction("Rate 1-5.", parse=int, models=["m"], client=client)
    dist = IterableDistribution(LLMMap(["great"], score), value=lambda r: r.output)
    assert take(dist, 1) == [4]
    assert seen["model"] == "m" and seen["messages"][0]["content"] == "Rate 1-5."


def test_failed_call_retries_the_same_item():
    calls = []

    def flaky(x):
        calls.append(x)
        if calls.count("b") == 1 and x == "b":
            raise RuntimeError("429")
        return x

    dist = IterableDistribution(LLMMap(["a", "b"], flaky), value=lambda r: r.output)
    assert take(dist, 1) == ["a"]
    with pytest.raises(RuntimeError):
        dist.draw(1)
    assert take(dist, 1) == ["b"]


def test_llm_map_rejects_one_shot_source():
    with pytest.raises(TypeError):
        LLMMap((x for x in "ab"), str)
