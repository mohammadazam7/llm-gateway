"""Build a router from a TOML file and serve it.

Example (gateway.example.toml)::

    [router]
    attempt_timeout_s = 2.0
    breaker = { failure_threshold = 3, cooldown_s = 30 }

    [[providers]]
    name = "primary"
    kind = "simulated"
    latency_s = 0.05

    [budgets]
    window_s = 86400
    default_usd = 5.0
    teams = { search = 20.0 }

    [cache]
    ttl_s = 300
    max_entries = 1024

    [tracing]
    path = "traces.jsonl"

Providers of kind "openai_compatible" call any OpenAI-compatible chat API::

    [[providers]]
    name = "local"
    kind = "openai_compatible"
    base_url = "http://localhost:8000/v1"
    model = "my-model"
    api_key_env = "LOCAL_API_KEY"   # optional; the key itself never goes in the file
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path
from typing import Any

from llm_gateway.breaker import CircuitBreaker
from llm_gateway.budgets import Budgets
from llm_gateway.cache import ResponseCache
from llm_gateway.http_provider import OpenAICompatibleProvider
from llm_gateway.providers import Provider, SimulatedProvider
from llm_gateway.router import Router
from llm_gateway.tracing import Tracer

_HTTP_KEYS = {"base_url", "model", "api_key_env", "input_price", "output_price", "timeout_s"}
_SIM_KEYS = {
    "latency_s",
    "error_rate",
    "tail_prob",
    "tail_factor",
    "input_price",
    "output_price",
    "seed",
}


class ConfigError(ValueError):
    pass


def _provider(entry: dict[str, Any]) -> Provider:
    name = entry.get("name")
    if not isinstance(name, str) or not name:
        raise ConfigError("every provider needs a name")
    kind = entry.get("kind", "simulated")
    allowed = {"simulated": _SIM_KEYS, "openai_compatible": _HTTP_KEYS}.get(kind)
    if allowed is None:
        raise ConfigError(
            f"provider {name}: unknown kind {kind!r} (use 'simulated' or 'openai_compatible')"
        )
    unknown = set(entry) - allowed - {"name", "kind"}
    if unknown:
        raise ConfigError(f"provider {name}: unknown keys {sorted(unknown)}")
    args = {k: v for k, v in entry.items() if k in allowed}
    if kind == "simulated":
        return SimulatedProvider(name, **args)
    missing = [k for k in ("base_url", "model") if k not in args]
    if missing:
        raise ConfigError(f"provider {name}: missing {missing}")
    return OpenAICompatibleProvider(name, **args)


def build_router(data: dict[str, Any], base: Path = Path(".")) -> Router:
    entries = data.get("providers")
    if not isinstance(entries, list) or not entries:
        raise ConfigError("add at least one [[providers]] entry")
    providers = [_provider(e) for e in entries]
    names = [p.name for p in providers]
    if len(set(names)) != len(names):
        raise ConfigError(f"provider names must be unique: {names}")

    _known(data, "the config", {"providers", "router", "budgets", "cache", "tracing"})
    router_cfg = data.get("router", {})
    _known(router_cfg, "[router]", {"attempt_timeout_s", "estimate_usd", "breaker"})
    for table, keys in (
        ("budgets", {"teams", "window_s", "default_usd"}),
        ("cache", {"max_entries", "ttl_s"}),
        ("tracing", {"path"}),
    ):
        if table in data:
            _known(data[table], f"[{table}]", keys)
    if "breaker" in router_cfg:
        _known(router_cfg["breaker"], "[router.breaker]", {"failure_threshold", "cooldown_s"})
    try:
        return _assemble(data, router_cfg, providers, names, base)
    except (TypeError, ValueError) as err:
        # A bad value anywhere (a negative TTL, a word where a number goes) is a config
        # error with the section's own message, not a traceback.
        raise ConfigError(str(err)) from err


def _known(table: object, where: str, allowed: set[str]) -> None:
    """Refuse keys the gateway would otherwise ignore, so a typo is not silently dropped."""
    if not isinstance(table, dict):
        raise ConfigError(f"{where} must be a table")
    unknown = set(table) - allowed
    if unknown:
        raise ConfigError(f"{where}: unknown keys {sorted(unknown)}")


def _assemble(
    data: dict[str, Any],
    router_cfg: dict[str, Any],
    providers: list[Provider],
    names: list[str],
    base: Path,
) -> Router:
    breakers = None
    if "breaker" in router_cfg:
        b = router_cfg["breaker"]
        breakers = {
            n: CircuitBreaker(int(b.get("failure_threshold", 3)), float(b.get("cooldown_s", 5.0)))
            for n in names
        }
    budgets = None
    if "budgets" in data:
        bc = data["budgets"]
        budgets = Budgets(
            {str(k): float(v) for k, v in bc.get("teams", {}).items()},
            window_s=float(bc.get("window_s", 86_400)),
            default_limit_usd=bc.get("default_usd"),
        )
    cache = None
    if "cache" in data:
        cc = data["cache"]
        cache = ResponseCache(int(cc.get("max_entries", 1024)), float(cc.get("ttl_s", 300)))
    tracer = None
    if "tracing" in data:
        path = data["tracing"].get("path")
        tracer = Tracer(base / path if path else None)
    return Router(
        providers,
        attempt_timeout_s=float(router_cfg.get("attempt_timeout_s", 1.0)),
        breakers=breakers,
        budgets=budgets,
        estimate_usd=float(router_cfg.get("estimate_usd", 0.0)),
        cache=cache,
        tracer=tracer,
    )


def load(path: Path) -> Router:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as err:
        raise ConfigError(f"{path}: {err}") from err
    return build_router(data, path.parent)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Serve the LLM gateway from a TOML config.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument(
        "--check",
        action="store_true",
        help="load the config, print what it sets up and exit without serving (for CI)",
    )
    args = ap.parse_args(argv)
    try:
        router = load(args.config)
    except (OSError, ConfigError) as err:
        print(f"llm-gateway: {args.config}: {err}", file=sys.stderr)
        raise SystemExit(2) from None
    if args.check:
        print(describe(router))
        return
    import uvicorn

    from llm_gateway.server import create_app

    uvicorn.run(create_app(router), host=args.host, port=args.port)


def _budgets(router: Router) -> str:
    b = router.budgets
    if b is None:
        return "off"
    teams = ", ".join(f"{team} ${limit:g}" for team, limit in sorted(b.limits_usd.items()))
    other = "no limit" if b.default_limit_usd is None else f"${b.default_limit_usd:g}"
    return f"on, per {b.window_s:g} s: {teams or 'no named teams'}; other teams {other}"


def describe(router: Router) -> str:
    """What a loaded config sets up, in the order a request meets it."""
    lines = [
        "providers, in fallback order: " + ", ".join(p.name for p in router.providers),
        f"attempt timeout: {router.attempt_timeout_s:g} s",
        "breaker: " + ("on" if router.breakers else "off"),
        "budgets: " + _budgets(router),
        "cache: " + ("on" if router.cache is not None else "off"),
        "tracing: " + ("on" if router.tracer is not None else "off"),
    ]
    return "\n".join(lines)
