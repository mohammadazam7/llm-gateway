"""The gateway, built from config, in front of fake upstreams on a real local port.

The provider tests run the fake in process. These go over a real TCP socket, so
timeouts and refused connections behave as they would against a hosted API.
"""

import asyncio
import socket
import threading
import time
from collections.abc import Iterator

import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_gateway.config import build_router
from llm_gateway.server import create_app

BODY = {"model": "any", "messages": [{"role": "user", "content": "hello"}]}


def _upstream() -> FastAPI:
    app = FastAPI()

    def answer(text: str) -> dict[str, object]:
        return {
            "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }

    @app.post("/fast/v1/chat/completions")
    async def fast() -> dict[str, object]:
        return answer("from fast")

    @app.post("/slow/v1/chat/completions")
    async def slow() -> dict[str, object]:
        await asyncio.sleep(2.0)
        return answer("from slow")

    return app


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def upstream() -> Iterator[str]:
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(_upstream(), host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("fake upstream did not start")
        time.sleep(0.02)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=5)


def gateway(*providers: dict[str, object]) -> TestClient:
    config = {
        "router": {"attempt_timeout_s": 0.3},
        "providers": [{"kind": "openai_compatible", "model": "m", **p} for p in providers],
    }
    return TestClient(create_app(build_router(config)))


def test_answer_comes_from_the_local_upstream(upstream: str) -> None:
    r = gateway({"name": "fast", "base_url": f"{upstream}/fast/v1"}).post(
        "/v1/chat/completions", json=BODY
    )
    assert r.status_code == 200
    data = r.json()
    assert data["choices"][0]["message"]["content"] == "from fast"
    assert data["usage"]["total_tokens"] == 7


def test_slow_upstream_times_out_and_falls_back(upstream: str) -> None:
    c = gateway(
        {"name": "slow", "base_url": f"{upstream}/slow/v1"},
        {"name": "fast", "base_url": f"{upstream}/fast/v1"},
    )
    start = time.perf_counter()
    r = c.post("/v1/chat/completions", json=BODY)
    assert r.status_code == 200
    assert r.json()["x_gateway"] == {"provider": "fast", "attempts": 2}
    assert time.perf_counter() - start < 1.5  # did not wait for the slow answer


def test_refused_connection_falls_back(upstream: str) -> None:
    closed = f"http://127.0.0.1:{_free_port()}/v1"
    c = gateway(
        {"name": "down", "base_url": closed}, {"name": "fast", "base_url": f"{upstream}/fast/v1"}
    )
    r = c.post("/v1/chat/completions", json=BODY)
    assert r.status_code == 200 and r.json()["x_gateway"]["provider"] == "fast"


def test_every_upstream_down_is_502(upstream: str) -> None:
    closed = f"http://127.0.0.1:{_free_port()}/v1"
    r = gateway({"name": "down", "base_url": closed}).post("/v1/chat/completions", json=BODY)
    assert r.status_code == 502 and "down" in r.json()["error"]["message"]
