# llm-gateway

One chat endpoint in front of several model providers. A request tries the
providers in order and moves to the next one when an upstream errors or runs
past its timeout. Every attempt is recorded, so you can see where the time went.

This is an early version. Routing and fallback work now; budgets, a response
cache, tracing and an OpenAI-compatible HTTP server are next.

## Quick start

```bash
pip install -r requirements-dev.lock && pip install -e . --no-deps
pytest
```

Tests run against simulated providers with set latency, error rates and
prices, so no API keys or network access are needed.

## License

MIT
