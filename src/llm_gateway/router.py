"""Ordered fallback across providers.

Each request tries the providers in order. An attempt ends when the provider
answers, raises ProviderError, or runs past the per-attempt timeout; the last
two move on to the next provider. Every attempt is recorded so a caller can
see where the time went.

When breakers are on, a provider whose breaker is open is skipped without
waiting, and recorded as "skipped".
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from llm_gateway.breaker import CircuitBreaker
from llm_gateway.budgets import BudgetExceeded, Budgets
from llm_gateway.cache import ResponseCache
from llm_gateway.providers import (
    ChatRequest,
    ChatResponse,
    Provider,
    ProviderError,
    RequestRejected,
)
from llm_gateway.tracing import Tracer


@dataclass(frozen=True)
class Attempt:
    provider: str
    outcome: str  # "ok", "error", "timeout" or "skipped"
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
    breakers: dict[str, CircuitBreaker] | None = None
    budgets: Budgets | None = None
    # Upper bound used for the pre-check, in USD per request. The actual cost is
    # charged after the response.
    estimate_usd: float = 0.0
    cache: ResponseCache | None = None
    tracer: Tracer | None = None
    attempts_log: list[Attempt] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        if not self.providers:
            raise ValueError("a router needs at least one provider")
        if self.attempt_timeout_s <= 0:
            raise ValueError("attempt_timeout_s must be positive")

    @classmethod
    def with_breakers(
        cls,
        providers: Sequence[Provider],
        attempt_timeout_s: float = 1.0,
        failure_threshold: int = 3,
        cooldown_s: float = 5.0,
    ) -> Router:
        breakers = {p.name: CircuitBreaker(failure_threshold, cooldown_s) for p in providers}
        return cls(providers, attempt_timeout_s, breakers)

    async def complete(self, request: ChatRequest) -> RoutedResponse:
        try:
            out = await self._complete(request)
        except AllProvidersFailed as err:
            self._trace(request, "all_failed", err.attempts, None)
            raise
        except BudgetExceeded:
            self._trace(request, "over_budget", (), None)
            raise
        except RequestRejected:
            self._trace(request, "rejected", (), None)
            raise
        status = "cache_hit" if out.attempts and out.attempts[0].provider == "cache" else "ok"
        self._trace(request, status, out.attempts, out)
        return out

    def _trace(
        self,
        request: ChatRequest,
        status: str,
        attempts: tuple[Attempt, ...] | list[Attempt],
        out: RoutedResponse | None,
    ) -> None:
        if self.tracer is None:
            return
        self.tracer.emit(
            {
                "team": request.team,
                "model": request.model,
                "status": status,
                "attempts": [
                    {
                        "provider": a.provider,
                        "outcome": a.outcome,
                        "ms": round(a.elapsed_s * 1000, 2),
                    }
                    for a in attempts
                ],
                "provider": out.response.provider if out else None,
                "cost_usd": out.response.cost_usd if out and status == "ok" else 0.0,
                "total_ms": round(out.total_s * 1000, 2) if out else None,
            }
        )

    async def _complete(self, request: ChatRequest) -> RoutedResponse:
        if self.cache is not None:
            cached = self.cache.get(request)
            if cached is not None:
                return RoutedResponse(cached, (Attempt("cache", "ok", 0.0),), 0.0)
        if self.budgets is not None:
            self.budgets.check(request.team, self.estimate_usd)
        start = time.perf_counter()
        attempts: list[Attempt] = []
        for provider in self.providers:
            breaker = self.breakers.get(provider.name) if self.breakers else None
            if breaker is not None and not breaker.allow():
                attempts.append(Attempt(provider.name, "skipped", 0.0))
                continue
            t0 = time.perf_counter()
            try:
                response = await asyncio.wait_for(
                    provider.complete(request), timeout=self.attempt_timeout_s
                )
            except (ProviderError, TimeoutError) as exc:
                outcome = "error" if isinstance(exc, ProviderError) else "timeout"
                attempts.append(Attempt(provider.name, outcome, time.perf_counter() - t0))
                if breaker is not None:
                    breaker.record_failure()
                continue
            attempts.append(Attempt(provider.name, "ok", time.perf_counter() - t0))
            if breaker is not None:
                breaker.record_success()
            if self.budgets is not None:
                self.budgets.charge(request.team, response.cost_usd)
            if self.cache is not None:
                self.cache.put(request, response)
            self.attempts_log.extend(attempts)
            return RoutedResponse(response, tuple(attempts), time.perf_counter() - start)
        self.attempts_log.extend(attempts)
        raise AllProvidersFailed(attempts)
