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
charged to the team's budget; failed requests are never cached, and neither are
requests that ask for sampling with a `temperature` above 0, which is passed on
to the upstream as sent.

Pass a `Tracer` to record one JSON line per request: team, model, status
(`ok`, `cache_hit`, `all_failed` or `over_budget`), every provider tried with
its outcome and time, the provider that answered and the cost.

## HTTP endpoint

`server.create_app(router)` returns a FastAPI app with
`POST /v1/chat/completions` in the OpenAI chat format, so an existing OpenAI
client only needs a new base URL. The `X-Team` header names the team for
budgets and tracing. A team over budget gets 429, a request an upstream
refused as invalid gets 400 and a request no provider could answer gets 502,
each with an OpenAI-style error body; malformed requests get 422. `GET /healthz`
lists each provider with its breaker state; it reports `degraded` while any breaker
is open and answers 503 `unavailable` when all of them are, for a load balancer. `opentelemetry-api` is held below 1.46 in `constraints.txt`.

## Run it

```bash
llm-gateway --config gateway.example.toml --check   # validate and show the setup
llm-gateway --config gateway.example.toml --port 8080
curl -s localhost:8080/v1/chat/completions -H 'X-Team: search' \
  -d '{"model": "any", "messages": [{"role": "user", "content": "hello"}]}'
```

The TOML file lists the providers in fallback order and turns on the breaker,
budgets, cache and tracing; leave a section out to turn that feature off. A
typo in a key or a duplicate provider name is reported when the file loads.
The example uses simulated providers so it runs without API keys. A provider of
kind `openai_compatible` calls any OpenAI-compatible chat API, hosted or local,
with its key read from the environment variable named by `api_key_env`; 429s,
5xx answers, timeouts and connection errors fall back to the next provider,
while other 4xx answers come back to the client as 400 because retrying
elsewhere would not fix the request. `tests/test_end_to_end.py` builds the
gateway from config in front of fake upstreams on a real local port, so a slow
upstream times out and a refused connection falls back as they would against a
hosted API.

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
