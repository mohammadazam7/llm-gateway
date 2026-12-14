from llm_gateway.bench import format_table, run_all


def test_breaker_cuts_time_lost_to_outage() -> None:
    only, fallback, breaker = run_all(n=30, timeout_s=0.08)
    assert only.failed == 10  # the middle third
    assert fallback.failed == 0 and breaker.failed == 0
    assert breaker.wasted_s < fallback.wasted_s / 2


def test_table_has_a_row_per_setup() -> None:
    table = format_table(run_all(n=6, timeout_s=0.08))
    assert table.count("\n") == 4
    assert "fallback + breaker" in table
