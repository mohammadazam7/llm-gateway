from fastapi.testclient import TestClient

from llm_gateway.budgets import Budgets
from llm_gateway.providers import ChatRequest, ChatResponse, RequestRejected, SimulatedProvider
from llm_gateway.router import Router
from llm_gateway.server import create_app

BODY = {"model": "any", "messages": [{"role": "user", "content": "hello there"}]}


def client(router: Router) -> TestClient:
    return TestClient(create_app(router))


def test_openai_shaped_response() -> None:
    c = client(Router([SimulatedProvider("p", latency_s=0.001)]))
    r = c.post("/v1/chat/completions", json=BODY)
    assert r.status_code == 200
    data = r.json()
    assert data["object"] == "chat.completion"
    assert data["choices"][0]["message"]["role"] == "assistant"
    usage = data["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert data["x_gateway"] == {"provider": "p", "attempts": 1}


def test_team_header_reaches_budgets() -> None:
    p = SimulatedProvider("p", latency_s=0.001)
    c = client(Router([p], budgets=Budgets({"agents": 0.0})))
    r = c.post("/v1/chat/completions", json=BODY, headers={"X-Team": "agents"})
    assert r.status_code == 429 and r.json()["error"]["type"] == "budget_exceeded"
    assert c.post("/v1/chat/completions", json=BODY).status_code == 200
    assert p.calls == 1


def test_all_providers_down_is_502() -> None:
    bad = SimulatedProvider("bad", latency_s=0.001, error_rate=1.0)
    r = client(Router([bad])).post("/v1/chat/completions", json=BODY)
    assert r.status_code == 502 and "bad (error)" in r.json()["error"]["message"]


def test_bad_requests_are_422() -> None:
    c = client(Router([SimulatedProvider("p", latency_s=0.001)]))
    assert c.post("/v1/chat/completions", json={"model": "m", "messages": []}).status_code == 422
    assert c.post("/v1/chat/completions", json={"messages": BODY["messages"]}).status_code == 422


def test_health() -> None:
    assert client(Router([SimulatedProvider("p")])).get("/healthz").json() == {
        "status": "ok",
        "providers": [{"name": "p", "breaker": None}],
    }


def test_health_reports_open_breakers() -> None:
    bad = SimulatedProvider("bad", latency_s=0.001, error_rate=1.0)
    good = SimulatedProvider("good", latency_s=0.001)
    router = Router.with_breakers([bad, good], failure_threshold=2, cooldown_s=60)
    c = client(router)
    assert c.get("/healthz").json()["status"] == "ok"
    for _ in range(2):
        assert c.post("/v1/chat/completions", json=BODY).status_code == 200
    health = c.get("/healthz").json()
    assert health["status"] == "degraded"
    assert health["providers"] == [
        {"name": "bad", "breaker": "open"},
        {"name": "good", "breaker": "closed"},
    ]
    alone = Router.with_breakers([bad], failure_threshold=1, cooldown_s=60)
    c = client(alone)
    assert c.post("/v1/chat/completions", json=BODY).status_code == 502
    r = c.get("/healthz")
    assert r.status_code == 503 and r.json()["status"] == "unavailable"


class Refusing:
    name = "strict"
    input_price = 0.0
    output_price = 0.0

    async def complete(self, request: ChatRequest) -> ChatResponse:
        raise RequestRejected(self.name, 400, "max_tokens is too large")


def test_upstream_refusal_is_400_without_fallback() -> None:
    backup = SimulatedProvider("backup", latency_s=0.001)
    r = client(Router([Refusing(), backup])).post("/v1/chat/completions", json=BODY)
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["type"] == "invalid_request_error" and "max_tokens" in err["message"]
    assert backup.calls == 0


def test_temperature_out_of_range_is_422() -> None:
    c = client(Router([SimulatedProvider("p", latency_s=0.001)]))
    assert c.post("/v1/chat/completions", json={**BODY, "temperature": 2.5}).status_code == 422
    assert c.post("/v1/chat/completions", json={**BODY, "temperature": 0.3}).status_code == 200
