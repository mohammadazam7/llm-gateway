import asyncio

import pytest

from llm_gateway.breaker import CLOSED, HALF_OPEN, OPEN, CircuitBreaker
from llm_gateway.providers import ChatRequest, Message, SimulatedProvider
from llm_gateway.router import Router

REQ = ChatRequest(model="any", messages=(Message("user", "ping"),))


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_opens_after_threshold_failures() -> None:
    b = CircuitBreaker(failure_threshold=2, cooldown_s=10, clock=FakeClock())
    b.record_failure()
    assert b.state == CLOSED
    b.record_failure()
    assert b.state == OPEN and not b.allow()


def test_success_resets_failure_count() -> None:
    b = CircuitBreaker(failure_threshold=2, clock=FakeClock())
    b.record_failure()
    b.record_success()
    b.record_failure()
    assert b.state == CLOSED


def test_half_open_lets_one_trial_through() -> None:
    clock = FakeClock()
    b = CircuitBreaker(failure_threshold=1, cooldown_s=5, clock=clock)
    b.record_failure()
    clock.t = 5.0
    assert b.state == HALF_OPEN
    assert b.allow()
    assert not b.allow()  # second caller waits for the trial


def test_failed_trial_restarts_cooldown() -> None:
    clock = FakeClock()
    b = CircuitBreaker(failure_threshold=1, cooldown_s=5, clock=clock)
    b.record_failure()
    clock.t = 6.0
    assert b.allow()
    b.record_failure()
    assert b.state == OPEN
    clock.t = 10.9
    assert b.state == OPEN
    clock.t = 11.0
    assert b.state == HALF_OPEN


def test_successful_trial_closes() -> None:
    clock = FakeClock()
    b = CircuitBreaker(failure_threshold=1, cooldown_s=5, clock=clock)
    b.record_failure()
    clock.t = 5.0
    assert b.allow()
    b.record_success()
    assert b.state == CLOSED and b.failures == 0


def test_rejects_bad_config() -> None:
    with pytest.raises(ValueError):
        CircuitBreaker(failure_threshold=0)
    with pytest.raises(ValueError):
        CircuitBreaker(cooldown_s=-1)


def test_router_skips_open_provider() -> None:
    down = SimulatedProvider("down", latency_s=0.001, error_rate=1.0)
    up = SimulatedProvider("up", latency_s=0.001)
    router = Router.with_breakers([down, up], failure_threshold=2, cooldown_s=60)

    async def go() -> list[list[str]]:
        outs = [await router.complete(REQ) for _ in range(4)]
        return [[a.outcome for a in o.attempts] for o in outs]

    outcomes = asyncio.run(go())
    assert outcomes[:2] == [["error", "ok"], ["error", "ok"]]
    assert outcomes[2:] == [["skipped", "ok"], ["skipped", "ok"]]
    assert down.calls == 2
