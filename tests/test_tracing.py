import asyncio
import json
from pathlib import Path

import pytest

from llm_gateway.budgets import BudgetExceeded, Budgets
from llm_gateway.cache import ResponseCache
from llm_gateway.providers import ChatRequest, Message, SimulatedProvider
from llm_gateway.router import AllProvidersFailed, Router
from llm_gateway.tracing import Tracer

REQ = ChatRequest(model="m", messages=(Message("user", "hello"),), team="search")


def test_records_fallback_and_cache_hit(tmp_path: Path) -> None:
    bad = SimulatedProvider("bad", latency_s=0.001, error_rate=1.0)
    good = SimulatedProvider("good", latency_s=0.001)
    tracer = Tracer(tmp_path / "trace.jsonl")
    router = Router([bad, good], cache=ResponseCache(), tracer=tracer)
    asyncio.run(router.complete(REQ))
    asyncio.run(router.complete(REQ))
    first, second = (
        json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()
    )
    assert first["status"] == "ok" and first["provider"] == "good"
    assert [a["outcome"] for a in first["attempts"]] == ["error", "ok"]
    assert first["cost_usd"] > 0
    assert second["status"] == "cache_hit" and second["cost_usd"] == 0.0


def test_records_failures_and_budget_refusals() -> None:
    tracer = Tracer()
    bad = SimulatedProvider("bad", latency_s=0.001, error_rate=1.0)
    with pytest.raises(AllProvidersFailed):
        asyncio.run(Router([bad], tracer=tracer).complete(REQ))
    good = SimulatedProvider("good", latency_s=0.001)
    broke = Router([good], budgets=Budgets({"search": 0.0}), tracer=tracer)
    with pytest.raises(BudgetExceeded):
        asyncio.run(broke.complete(REQ))
    assert [r["status"] for r in tracer.records] == ["all_failed", "over_budget"]
    assert tracer.records[0]["attempts"][0]["provider"] == "bad"
    assert good.calls == 0


def test_no_tracer_no_records() -> None:
    out = asyncio.run(Router([SimulatedProvider("p", latency_s=0.001)]).complete(REQ))
    assert out.response.provider == "p"
