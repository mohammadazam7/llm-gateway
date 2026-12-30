from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from llm_gateway.config import ConfigError, build_router, load
from llm_gateway.server import create_app

EXAMPLE = Path(__file__).resolve().parent.parent / "gateway.example.toml"


def test_example_config_builds_a_full_router(tmp_path: Path) -> None:
    cfg = tmp_path / "g.toml"
    cfg.write_text(EXAMPLE.read_text())
    router = load(cfg)
    assert [p.name for p in router.providers] == ["primary", "backup"]
    assert router.breakers is not None and set(router.breakers) == {"primary", "backup"}
    assert router.budgets is not None and router.budgets.limit_for("search") == 20.0
    assert router.budgets.limit_for("other") == 5.0
    assert router.cache is not None and router.tracer is not None
    assert router.tracer.path == tmp_path / "traces.jsonl"


def test_served_app_answers_and_traces(tmp_path: Path) -> None:
    cfg = tmp_path / "g.toml"
    cfg.write_text(EXAMPLE.read_text())
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    r = TestClient(create_app(load(cfg))).post("/v1/chat/completions", json=body)
    assert r.status_code == 200
    assert (tmp_path / "traces.jsonl").read_text().count("\n") == 1


def test_minimal_config_has_no_extras() -> None:
    router = build_router({"providers": [{"name": "only"}]})
    assert router.breakers is None and router.budgets is None and router.cache is None


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({}, "at least one"),
        ({"providers": [{"kind": "simulated"}]}, "needs a name"),
        ({"providers": [{"name": "a", "kind": "grpc"}]}, "unknown kind"),
        ({"providers": [{"name": "a", "kind": "openai_compatible"}]}, "missing"),
        ({"providers": [{"name": "a", "latncy_s": 1}]}, "unknown keys"),
        ({"providers": [{"name": "a"}, {"name": "a"}]}, "unique"),
        ({"providers": [{"name": "a"}], "router": {"attempt_timeout_s": 0}}, "positive"),
        ({"providers": [{"name": "a"}], "router": {"atempt_timeout_s": 2}}, r"\[router\]: unknown"),
        (
            {"providers": [{"name": "a"}], "cache": {"ttl": 60}},
            r"\[cache\]: unknown keys \['ttl'\]",
        ),
        ({"providers": [{"name": "a"}], "budget": {"teams": {}}}, "the config: unknown keys"),
        (
            {"providers": [{"name": "a"}], "router": {"breaker": {"threshold": 2}}},
            r"\[router.breaker\]: unknown",
        ),
        ({"providers": [{"name": "a"}], "cache": {"ttl_s": "soon"}}, "could not convert"),
        ({"providers": [{"name": "a"}], "tracing": "trace.jsonl"}, r"\[tracing\] must be a table"),
    ],
)
def test_bad_configs_say_what_is_wrong(data: dict[str, object], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        build_router(data)  # type: ignore[arg-type]


def test_bad_toml(tmp_path: Path) -> None:
    f = tmp_path / "bad.toml"
    f.write_text("[[providers]\nname = 1")
    with pytest.raises(ConfigError):
        load(f)


def test_http_provider_from_config() -> None:
    from llm_gateway.http_provider import OpenAICompatibleProvider

    router = build_router(
        {
            "providers": [
                {
                    "name": "local",
                    "kind": "openai_compatible",
                    "base_url": "http://localhost:8000/v1",
                    "model": "m",
                    "api_key_env": "LOCAL_KEY",
                }
            ]
        }
    )
    (p,) = router.providers
    assert isinstance(p, OpenAICompatibleProvider) and p.api_key_env == "LOCAL_KEY"


def test_check_prints_the_setup_and_bad_files_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from llm_gateway.config import main

    example = Path(__file__).parent.parent / "gateway.example.toml"
    main(["--config", str(example), "--check"])
    out = capsys.readouterr().out
    assert out.startswith("providers, in fallback order: ")
    assert "breaker: on" in out
    assert "budgets: on, per " in out and "other teams" in out
    bad = tmp_path / "bad.toml"
    bad.write_text('[[providers]]\nname = "a"\n[cache]\nttl = 5\n')
    with pytest.raises(SystemExit) as exit_info:
        main(["--config", str(bad), "--check"])
    assert exit_info.value.code == 2
    assert "unknown keys" in capsys.readouterr().err
