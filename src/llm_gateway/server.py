"""An OpenAI-compatible HTTP endpoint in front of the router.

POST /v1/chat/completions accepts the OpenAI chat request shape, so existing
clients only change their base URL. The team is read from the X-Team header
(default "default") for budgets and tracing. A team over budget gets 429, a
request the upstream refused as invalid gets 400 and a request no provider
could answer gets 502, all with an OpenAI-style error body.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from fastapi import FastAPI, Header
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from llm_gateway.budgets import BudgetExceeded
from llm_gateway.providers import ChatRequest, Message, RequestRejected
from llm_gateway.router import AllProvidersFailed, Router


class ChatMessageIn(BaseModel):
    role: str
    content: str


class ChatCompletionIn(BaseModel):
    model: str
    messages: list[ChatMessageIn] = Field(min_length=1)
    max_tokens: int = Field(default=256, ge=1)


def _error(status: int, kind: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"type": kind, "message": message}})


def create_app(router: Router) -> FastAPI:
    app = FastAPI(title="llm-gateway")

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/chat/completions", response_model=None)
    async def chat(
        body: ChatCompletionIn, x_team: str = Header(default="default")
    ) -> dict[str, Any] | JSONResponse:
        request = ChatRequest(
            model=body.model,
            messages=tuple(Message(m.role, m.content) for m in body.messages),
            max_tokens=body.max_tokens,
            team=x_team,
        )
        try:
            out = await router.complete(request)
        except BudgetExceeded as err:
            return _error(429, "budget_exceeded", str(err))
        except RequestRejected as err:
            return _error(400, "invalid_request_error", str(err))
        except AllProvidersFailed as err:
            return _error(502, "upstream_unavailable", str(err))
        r = out.response
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": r.content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "total_tokens": r.prompt_tokens + r.completion_tokens,
            },
            "x_gateway": {"provider": r.provider, "attempts": len(out.attempts)},
        }

    return app
