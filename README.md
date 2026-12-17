# llm-gateway

One chat endpoint in front of several model providers. A request tries the
providers in order and moves to the next one when an upstream errors or runs
past its timeout. Every attempt is recorded, so you can see where the time went.

A per-provider circuit breaker stops the router from waiting on a provider
that is down: after three failures in a row it is skipped for a cooldown,
then one trial request checks whether it is back.

Per-team budgets cap what each team (or agent) can spend in a window, a day
by default. The router checks the budget before calling any provider and
charges the actual cost after the response, so a team that has run out is
refused without an upstream call. Set `estimate_usd` to a per-request upper
bound to stop the last request from going over; without it, one request can
overshoot the limit by its own cost.

An exact-match response cache returns the earlier answer when the same
model, messages and max_tokens come in again, which is common with agent
retries and loops. Entries expire after a TTL and the least recently used
are dropped past `max_entries`. A cache hit makes no upstream call and is not
charged to the team's budget; failed requests are never cached.

Pass a `Tracer` to record one JSON line per request: team, model, status
(`ok`, `cache_hit`, `all_failed` or `over_budget`), every provider tried with
its outcome and time, the provider that answered and the cost.

This is an early version. An OpenAI-compatible HTTP server is next.

## Failover benchmark

`llm-gateway-bench` sends 300 requests one after another. The primary
provider hangs for the middle 100; the per-attempt timeout is 200 ms and the
breaker cooldown is 0.5 s. All providers are simulated (seeded latency,
prices per 1,000 tokens), so the costs are illustrative, not real prices.

| setup | requests | failed | p50 ms | p99 ms | s lost to failed attempts | cost USD |
|---|---:|---:|---:|---:|---:|---:|
| primary only | 300 | 100 | 10.3 | 19.2 | 20.0 | 0.0131 |
| fallback | 300 | 0 | 12.2 | 230.9 | 20.0 | 0.0271 |
| fallback + breaker | 300 | 0 | 14.1 | 219.8 | 1.4 | 0.0286 |

Fallback turns 100 failed requests into 0, but every request in the outage
still waits out the 200 ms timeout first. With the breaker the router stops
trying the primary after three failures and only re-checks it once per
cooldown, so time lost to the dead provider drops from 20.0 s to 1.4 s. The
p99 barely moves because the re-checks still pay the timeout; a shorter
timeout or a longer cooldown trades that against noticing recovery later.

Measured on a 2 vCPU Intel Xeon at 2.30 GHz, Python 3.12, about 53 s for the
whole run.

## Quick start

```bash
pip install -r requirements-dev.lock && pip install -e . --no-deps
pytest
```

Tests run against simulated providers with set latency, error rates and
prices, so no API keys or network access are needed.

## License

MIT
