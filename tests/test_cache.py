import asyncio

import pytest

from llm_gateway.budgets import Budgets
from llm_gateway.cache import ResponseCache, cache_key
from llm_gateway.providers import ChatRequest, ChatResponse, Message, SimulatedProvider
from llm_gateway.router import AllProvidersFailed, Router


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def req(text: str = "hello", max_tokens: int = 64) -> ChatRequest:
    return ChatRequest(model="m", messages=(Message("user", text),), max_tokens=max_tokens)


RESP = ChatResponse("p", "hi", 1, 1, 0.01, 0.0)


def test_key_depends_on_content_not_team() -> None:
    a = ChatRequest(model="m", messages=(Message("user", "x"),), team="a")
    b = ChatRequest(model="m", messages=(Message("user", "x"),), team="b")
    assert cache_key(a) == cache_key(b)
    assert cache_key(req("x")) != cache_key(req("y"))
    assert cache_key(req("x", 64)) != cache_key(req("x", 65))


def test_hit_and_miss_counts() -> None:
    c = ResponseCache()
    assert c.get(req()) is None
    c.put(req(), RESP)
    assert c.get(req()) is RESP
    assert (c.hits, c.misses) == (1, 1)


def test_entries_expire() -> None:
    clock = Clock()
    c = ResponseCache(ttl_s=10, clock=clock)
    c.put(req(), RESP)
    clock.t = 9.9
    assert c.get(req()) is RESP
    clock.t = 10.0
    assert c.get(req()) is None and len(c) == 0


def test_least_recently_used_is_dropped() -> None:
    c = ResponseCache(max_entries=2)
    c.put(req("a"), RESP)
    c.put(req("b"), RESP)
    c.get(req("a"))
    c.put(req("c"), RESP)
    assert c.get(req("b")) is None
    assert c.get(req("a")) is RESP and c.get(req("c")) is RESP


def test_bad_config() -> None:
    with pytest.raises(ValueError):
        ResponseCache(max_entries=0)
    with pytest.raises(ValueError):
        ResponseCache(ttl_s=0)


def test_router_serves_repeat_from_cache_without_charging() -> None:
    p = SimulatedProvider("p", latency_s=0.001, input_price=1.0, output_price=1.0)
    budgets = Budgets({"default": 10.0})
    router = Router([p], budgets=budgets, cache=ResponseCache())

    async def go() -> list[str]:
        outs = [await router.complete(req("same question")) for _ in range(5)]
        return [o.attempts[0].provider for o in outs]

    assert asyncio.run(go()) == ["p", "cache", "cache", "cache", "cache"]
    assert p.calls == 1
    first_cost = (req("same question").prompt_tokens() + 32) / 1000
    assert budgets.spent("default") == pytest.approx(first_cost)


def test_failed_requests_are_not_cached() -> None:
    bad = SimulatedProvider("bad", latency_s=0.001, error_rate=1.0)
    router = Router([bad], cache=ResponseCache())
    for _ in range(2):
        with pytest.raises(AllProvidersFailed):
            asyncio.run(router.complete(req()))
    assert bad.calls == 2


def test_sampled_requests_bypass_the_cache() -> None:
    from dataclasses import replace

    c = ResponseCache()
    hot = replace(req(), temperature=0.7)
    c.put(hot, RESP)
    assert c.get(hot) is None and len(c) == 0
    assert (c.hits, c.misses) == (0, 0)  # not a cache question at all
    cold = replace(req(), temperature=0.0)
    c.put(cold, RESP)
    assert c.get(cold) is RESP
    assert cache_key(cold) != cache_key(req())  # 0 and "upstream default" may differ
