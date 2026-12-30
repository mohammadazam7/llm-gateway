import asyncio

import pytest

from llm_gateway.budgets import BudgetExceeded, Budgets
from llm_gateway.providers import ChatRequest, Message, SimulatedProvider
from llm_gateway.router import Router


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def req(team: str) -> ChatRequest:
    return ChatRequest(model="any", messages=(Message("user", "x" * 400),), team=team)


def test_charge_and_check() -> None:
    b = Budgets({"search": 0.01}, clock=Clock())
    b.charge("search", 0.008)
    b.check("search", 0.001)
    with pytest.raises(BudgetExceeded) as err:
        b.check("search", 0.005)
    assert err.value.team == "search" and "0.0080" in str(err.value)


def test_unknown_team_without_default_is_unlimited() -> None:
    b = Budgets({"search": 0.0})
    b.check("other", 1_000.0)


def test_default_limit_applies_to_unlisted_teams() -> None:
    b = Budgets({}, default_limit_usd=0.0)
    with pytest.raises(BudgetExceeded):
        b.check("anyone", 0.0001)


def test_window_resets_spend() -> None:
    clock = Clock()
    b = Budgets({"t": 0.01}, window_s=60, clock=clock)
    b.charge("t", 0.01)
    with pytest.raises(BudgetExceeded):
        b.check("t", 0.001)
    clock.t += 60
    assert b.spent("t") == 0.0
    b.check("t", 0.001)


def test_bad_config() -> None:
    with pytest.raises(ValueError):
        Budgets({"t": -1})
    with pytest.raises(ValueError):
        Budgets({}, window_s=0)


def _serve_until_refused(router: Router, team: str) -> int:
    async def go() -> int:
        served = 0
        for _ in range(10):
            try:
                await router.complete(req(team))
            except BudgetExceeded:
                break
            served += 1
        return served

    return asyncio.run(go())


def test_router_stops_a_team_before_calling_providers() -> None:
    # each request costs (100 prompt + 32 completion tokens) at $1 per 1k = $0.132
    p = SimulatedProvider("p", latency_s=0.001, input_price=1.0, output_price=1.0)
    budgets = Budgets({"agents": 0.2})
    served = _serve_until_refused(Router([p], budgets=budgets), "agents")
    # with no estimate the second request is let through and overshoots to $0.264
    assert served == 2 and p.calls == 2
    assert budgets.spent("agents") == pytest.approx(0.264)


def test_estimate_prevents_overshoot() -> None:
    p = SimulatedProvider("p", latency_s=0.001, input_price=1.0, output_price=1.0)
    budgets = Budgets({"agents": 0.2})
    served = _serve_until_refused(Router([p], budgets=budgets, estimate_usd=0.132), "agents")
    assert served == 1 and budgets.spent("agents") == pytest.approx(0.132)


def test_other_teams_are_not_affected() -> None:
    p = SimulatedProvider("p", latency_s=0.001, input_price=1.0, output_price=1.0)
    budgets = Budgets({"agents": 0.0, "support": 1.0})
    router = Router([p], budgets=budgets)
    with pytest.raises(BudgetExceeded):
        asyncio.run(router.complete(req("agents")))
    out = asyncio.run(router.complete(req("support")))
    assert out.response.provider == "p"


def test_a_negative_default_limit_is_refused() -> None:
    with pytest.raises(ValueError, match="default_usd"):
        Budgets({}, default_limit_usd=-1.0)
