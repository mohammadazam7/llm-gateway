"""The provider against a fake OpenAI-compatible server, in process via ASGI."""

import asyncio

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from llm_gateway.http_provider import OpenAICompatibleProvider
from llm_gateway.providers import ChatRequest, Message, ProviderError, RequestRejected
from llm_gateway.router import Router

REQ = ChatRequest(model="any", messages=(Message("user", "hello"),))


def fake(status: int = 200, body: dict | None = None) -> FastAPI:  # type: ignore[type-arg]
    app = FastAPI()
    app.state.seen = []

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> JSONResponse:
        app.state.seen.append((await request.json(), request.headers.get("authorization")))
        default = {
            "choices": [{"message": {"role": "assistant", "content": "hi there"}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
        }
        return JSONResponse(status_code=status, content=body if body is not None else default)

    return app


def provider(app: FastAPI, **kw: object) -> OpenAICompatibleProvider:
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fake")
    return OpenAICompatibleProvider(
        "fake",
        "http://fake/v1",
        "small-model",
        client=client,
        **kw,  # type: ignore[arg-type]
    )


def test_sends_openai_body_and_reads_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_KEY", "sk-test")
    app = fake()
    p = provider(app, api_key_env="FAKE_KEY", input_price=1.0, output_price=2.0)
    out = asyncio.run(p.complete(REQ))
    assert out.content == "hi there" and (out.prompt_tokens, out.completion_tokens) == (7, 3)
    assert out.cost_usd == pytest.approx((7 * 1.0 + 3 * 2.0) / 1000)
    sent, auth = app.state.seen[0]
    assert sent["model"] == "small-model" and sent["messages"][0]["content"] == "hello"
    assert auth == "Bearer sk-test"


@pytest.mark.parametrize("status", [429, 500, 503])
def test_retryable_errors_become_provider_errors(status: int) -> None:
    with pytest.raises(ProviderError, match=str(status)):
        asyncio.run(provider(fake(status)).complete(REQ))


def test_bad_request_is_not_retried() -> None:
    with pytest.raises(RequestRejected, match="400"):
        asyncio.run(provider(fake(400, {"error": "bad"})).complete(REQ))


def test_missing_key_and_malformed_body() -> None:
    with pytest.raises(ProviderError, match="NOPE_KEY"):
        asyncio.run(provider(fake(), api_key_env="NOPE_KEY").complete(REQ))
    with pytest.raises(ProviderError, match="no choices"):
        asyncio.run(provider(fake(200, {"choices": []})).complete(REQ))


def test_router_falls_back_from_a_failing_http_provider() -> None:
    from llm_gateway.providers import SimulatedProvider

    down = provider(fake(503))
    up = SimulatedProvider("sim", latency_s=0.001)
    out = asyncio.run(Router([down, up]).complete(REQ))
    assert out.response.provider == "sim"
    assert [a.outcome for a in out.attempts] == ["error", "ok"]


def test_temperature_is_sent_only_when_given() -> None:
    from dataclasses import replace

    app = fake()
    asyncio.run(provider(app).complete(REQ))
    asyncio.run(provider(app).complete(replace(REQ, temperature=0.2)))
    first, second = (body for body, _ in app.state.seen)
    assert "temperature" not in first and second["temperature"] == 0.2
