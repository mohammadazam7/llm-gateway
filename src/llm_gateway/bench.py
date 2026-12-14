"""Failover benchmark against simulated providers.

The primary provider goes down for the middle third of the run. The same
request stream is sent through three setups:

- primary only: no fallback, so requests during the outage fail
- fallback: try primary, then secondary, paying the timeout on each failure
- fallback + breaker: skip the primary while its breaker is open

All providers are simulated (seeded latency, error rate and prices); no
network calls are made.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
from collections.abc import Callable
from dataclasses import dataclass

from llm_gateway.providers import ChatRequest, ChatResponse, Message, SimulatedProvider
from llm_gateway.router import AllProvidersFailed, Router


@dataclass
class OutageProvider:
    """Wraps a provider and makes it hang while `down` is set.

    The benchmark sets `down` from the request index, so the outage covers the
    same requests in every setup, whether or not the router calls this provider.
    """

    inner: SimulatedProvider
    hang_s: float = 5.0
    down: bool = False

    @property
    def name(self) -> str:
        return self.inner.name

    async def complete(self, request: ChatRequest) -> ChatResponse:
        if self.down:
            await asyncio.sleep(self.hang_s)
        return await self.inner.complete(request)


@dataclass(frozen=True)
class Result:
    setup: str
    requests: int
    failed: int
    p50_ms: float
    p99_ms: float
    wasted_s: float
    cost_usd: float


def _pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    k = min(len(ordered) - 1, round(q * (len(ordered) - 1)))
    return ordered[k]


async def _run(
    router: Router, primary: OutageProvider, n: int, start: int, end: int, setup: str
) -> Result:
    req = ChatRequest(model="any", messages=(Message("user", "summarise this ticket " * 8),))
    latencies: list[float] = []
    failed = 0
    cost = 0.0
    for i in range(n):
        primary.down = start <= i < end
        try:
            out = await router.complete(req)
        except AllProvidersFailed:
            failed += 1
            continue
        latencies.append(out.total_s * 1000)
        cost += out.response.cost_usd
    wasted = sum(a.elapsed_s for a in router.attempts_log if a.outcome != "ok")
    return Result(
        setup,
        n,
        failed,
        statistics.median(latencies) if latencies else float("nan"),
        _pct(latencies, 0.99),
        wasted,
        cost,
    )


def run_all(n: int = 300, timeout_s: float = 0.2, seed: int = 7) -> list[Result]:
    start, end = n // 3, 2 * n // 3

    def make() -> tuple[OutageProvider, SimulatedProvider]:
        primary = OutageProvider(
            SimulatedProvider("primary", latency_s=0.01, input_price=0.0004, seed=seed)
        )
        secondary = SimulatedProvider(
            "secondary", latency_s=0.02, input_price=0.0010, output_price=0.003, seed=seed + 1
        )
        return primary, secondary

    builds: list[tuple[str, Callable[[OutageProvider, SimulatedProvider], Router]]] = [
        ("primary only", lambda p, s: Router([p], attempt_timeout_s=timeout_s)),
        ("fallback", lambda p, s: Router([p, s], attempt_timeout_s=timeout_s)),
        (
            "fallback + breaker",
            lambda p, s: Router.with_breakers(
                [p, s], attempt_timeout_s=timeout_s, failure_threshold=3, cooldown_s=0.5
            ),
        ),
    ]
    results = []
    for name, build in builds:
        primary, secondary = make()
        router = build(primary, secondary)
        results.append(asyncio.run(_run(router, primary, n, start, end, name)))
    return results


def format_table(results: list[Result]) -> str:
    lines = [
        "| setup | requests | failed | p50 ms | p99 ms | s lost to failed attempts | cost USD |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r.setup} | {r.requests} | {r.failed} | {r.p50_ms:.1f} | {r.p99_ms:.1f} "
            f"| {r.wasted_s:.1f} | {r.cost_usd:.4f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Failover benchmark on simulated providers.")
    ap.add_argument("--requests", type=int, default=300)
    ap.add_argument("--timeout", type=float, default=0.2, help="per-attempt timeout, seconds")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    print(format_table(run_all(args.requests, args.timeout, args.seed)))


if __name__ == "__main__":
    main()
