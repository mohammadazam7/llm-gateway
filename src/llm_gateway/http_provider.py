"""A provider for any OpenAI-compatible chat completions API.

Works with hosted APIs and local servers that speak the same format (for example
llama.cpp's server or vLLM). The API key is read from an environment variable
named in the config, never from the config file itself.

HTTP 429 and 5xx answers, timeouts and connection errors raise ProviderError,
so the router falls back to the next provider. Other 4xx answers mean the
request itself is wrong and are raised as RequestRejected, without fallback.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import httpx

from llm_gateway.providers import ChatRequest, ChatResponse, ProviderError, RequestRejected


@dataclass
class OpenAICompatibleProvider:
    name: str
    base_url: str
    model: str
    api_key_env: str | None = None
    input_price: float = 0.0
    output_price: float = 0.0
    timeout_s: float = 30.0
    client: httpx.AsyncClient | None = field(default=None, repr=False)

    def _headers(self) -> dict[str, str]:
        if not self.api_key_env:
            return {}
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ProviderError(self.name, f"environment variable {self.api_key_env} is not set")
        return {"Authorization": f"Bearer {key}"}

    async def complete(self, request: ChatRequest) -> ChatResponse:
        body = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "max_tokens": request.max_tokens,
        }
        if request.temperature is not None:
            body["temperature"] = request.temperature
        client = self.client or httpx.AsyncClient(timeout=self.timeout_s)
        start = time.perf_counter()
        try:
            r = await client.post(
                f"{self.base_url.rstrip('/')}/chat/completions", json=body, headers=self._headers()
            )
        except httpx.TimeoutException:
            raise ProviderError(self.name, "timed out") from None
        except httpx.HTTPError as err:
            raise ProviderError(self.name, f"connection failed: {type(err).__name__}") from None
        finally:
            if self.client is None:
                await client.aclose()
        elapsed = time.perf_counter() - start
        if r.status_code == 429 or r.status_code >= 500:
            raise ProviderError(self.name, f"upstream {r.status_code}")
        if r.status_code >= 400:
            raise RequestRejected(self.name, r.status_code, r.text[:200])
        data = r.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise ProviderError(self.name, "response has no choices[0].message.content") from None
        usage = data.get("usage") or {}
        prompt = int(usage.get("prompt_tokens", request.prompt_tokens()))
        completion = int(usage.get("completion_tokens", 0))
        cost = (prompt * self.input_price + completion * self.output_price) / 1000
        return ChatResponse(self.name, content, prompt, completion, cost, elapsed)
