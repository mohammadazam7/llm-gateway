"""Ordered fallback across providers.

Each request tries the providers in order. An attempt ends when the provider
answers, raises ProviderError, or runs past the per-attempt timeout; the last
two move on to the next provider. Every attempt is recorded so a caller can
see where the time went.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from llm_gateway.providers import ChatRequest, ChatResponse, Provider, ProviderError


@dataclass(frozen=True)
class Attempt:
    provider: str
    outcome: str  # "ok", "error" or "timeout"
    elapsed_s: float


@dataclass(frozen=True)
class RoutedResponse:
    response: ChatResponse
    attempts: tuple[Attempt, ...]
    total_s: float


class AllProvidersFailed(Exception):
    def __init__(self, attempts: Sequence[Attempt]) -> None:
        tried = ", ".join(f"{a.provider} ({a.outcome})" for a in attempts)
        super().__init__(f"no provider answered: {tried}")
        self.attempts = tuple(attempts)


@dataclass
class Router:
    providers: Sequence[Provider]
    attempt_timeout_s: float = 1.0
    attempts_log: list[Attempt] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        if not self.providers:
            raise ValueError("a router needs at least one provider")
        if self.attempt_timeout_s <= 0:
            raise ValueError("attempt_timeout_s must be positive")

    async def complete(self, request: ChatRequest) -> RoutedResponse:
        start = time.perf_counter()
        attempts: list[Attempt] = []
        for provider in self.providers:
            t0 = time.perf_counter()
            try:
                response = await asyncio.wait_for(
                    provider.complete(request), timeout=self.attempt_timeout_s
                )
            except ProviderError:
                attempts.append(Attempt(provider.name, "error", time.perf_counter() - t0))
                continue
            except TimeoutError:
                attempts.append(Attempt(provider.name, "timeout", time.perf_counter() - t0))
                continue
            attempts.append(Attempt(provider.name, "ok", time.perf_counter() - t0))
            self.attempts_log.extend(attempts)
            return RoutedResponse(response, tuple(attempts), time.perf_counter() - start)
        self.attempts_log.extend(attempts)
        raise AllProvidersFailed(attempts)
