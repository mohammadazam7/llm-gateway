"""Model providers behind the gateway.

A provider takes a chat request and returns a completion. The real adapters
(OpenAI-compatible HTTP, local llama.cpp server) come later; SimulatedProvider
stands in for them so routing can be tested against slow and failing upstreams
without network access or API keys.
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class Message:
    role: str
    content: str


@dataclass(frozen=True)
class ChatRequest:
    model: str
    messages: tuple[Message, ...]
    max_tokens: int = 256
    team: str = "default"
    temperature: float | None = None  # None leaves the upstream's default

    def prompt_tokens(self) -> int:
        # Rough count, four characters per token. Good enough for budgets;
        # providers report the exact number in their response.
        chars = sum(len(m.content) for m in self.messages)
        return max(1, chars // 4)


@dataclass(frozen=True)
class ChatResponse:
    provider: str
    content: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_s: float


class ProviderError(Exception):
    """The upstream failed in a way worth retrying elsewhere."""

    def __init__(self, provider: str, reason: str) -> None:
        super().__init__(f"{provider}: {reason}")
        self.provider = provider
        self.reason = reason


class RequestRejected(ValueError):
    """The upstream refused the request itself (a 4xx other than 429).

    Another provider would refuse it too, so the router does not fall back, and
    the HTTP endpoint answers 400 rather than 500.
    """

    def __init__(self, provider: str, status: int, detail: str) -> None:
        super().__init__(f"{provider} refused the request ({status}): {detail}")
        self.provider = provider
        self.status = status


class Provider(Protocol):
    @property
    def name(self) -> str: ...

    async def complete(self, request: ChatRequest) -> ChatResponse: ...


@dataclass
class SimulatedProvider:
    """A provider with a latency distribution, an error rate and a price.

    latency_s is the median; tail_factor multiplies it on a slow request,
    which happens with probability tail_prob. Prices are per 1,000 tokens.
    """

    name: str
    latency_s: float = 0.05
    error_rate: float = 0.0
    tail_prob: float = 0.0
    tail_factor: float = 10.0
    input_price: float = 0.0005
    output_price: float = 0.0015
    seed: int = 0
    calls: int = 0
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    async def complete(self, request: ChatRequest) -> ChatResponse:
        self.calls += 1
        delay = self.latency_s * self._rng.lognormvariate(0.0, 0.25)
        if self._rng.random() < self.tail_prob:
            delay *= self.tail_factor
        failed = self._rng.random() < self.error_rate
        await asyncio.sleep(delay)
        if failed:
            raise ProviderError(self.name, "upstream 503")
        prompt = request.prompt_tokens()
        completion = min(request.max_tokens, 32)
        cost = (prompt * self.input_price + completion * self.output_price) / 1000
        return ChatResponse(
            provider=self.name,
            content=f"[{self.name}] reply to {len(request.messages)} message(s)",
            prompt_tokens=prompt,
            completion_tokens=completion,
            cost_usd=cost,
            latency_s=delay,
        )
