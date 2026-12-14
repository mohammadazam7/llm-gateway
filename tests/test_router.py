import asyncio

import pytest

from llm_gateway.providers import ChatRequest, Message, ProviderError, SimulatedProvider
from llm_gateway.router import AllProvidersFailed, Router

REQ = ChatRequest(model="any", messages=(Message("user", "hello there, gateway"),))


def run(coro):  # type: ignore[no-untyped-def]
    return asyncio.run(coro)


def test_first_healthy_provider_answers() -> None:
    a = SimulatedProvider("a", latency_s=0.001)
    b = SimulatedProvider("b", latency_s=0.001)
    out = run(Router([a, b]).complete(REQ))
    assert out.response.provider == "a"
    assert [x.outcome for x in out.attempts] == ["ok"]
    assert b.calls == 0


def test_error_falls_back_to_next() -> None:
    bad = SimulatedProvider("bad", latency_s=0.001, error_rate=1.0)
    good = SimulatedProvider("good", latency_s=0.001)
    out = run(Router([bad, good]).complete(REQ))
    assert out.response.provider == "good"
    assert [x.outcome for x in out.attempts] == ["error", "ok"]


def test_timeout_falls_back_to_next() -> None:
    slow = SimulatedProvider("slow", latency_s=0.5)
    fast = SimulatedProvider("fast", latency_s=0.001)
    out = run(Router([slow, fast], attempt_timeout_s=0.05).complete(REQ))
    assert out.response.provider == "fast"
    assert out.attempts[0].outcome == "timeout"
    assert out.total_s < 0.4


def test_all_failed_lists_every_attempt() -> None:
    p = [SimulatedProvider(n, latency_s=0.001, error_rate=1.0) for n in ("x", "y")]
    with pytest.raises(AllProvidersFailed) as err:
        run(Router(p).complete(REQ))
    assert [a.provider for a in err.value.attempts] == ["x", "y"]
    assert "x (error)" in str(err.value)


def test_cost_uses_token_prices() -> None:
    p = SimulatedProvider("p", latency_s=0.001, input_price=1.0, output_price=2.0)
    out = run(Router([p]).complete(REQ))
    r = out.response
    assert r.cost_usd == pytest.approx((r.prompt_tokens * 1.0 + r.completion_tokens * 2.0) / 1000)


def test_router_rejects_bad_config() -> None:
    with pytest.raises(ValueError):
        Router([])
    with pytest.raises(ValueError):
        Router([SimulatedProvider("a")], attempt_timeout_s=0)


def test_provider_error_keeps_reason() -> None:
    e = ProviderError("a", "upstream 503")
    assert e.provider == "a" and "503" in str(e)
