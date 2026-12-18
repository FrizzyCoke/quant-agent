import pytest

from agent.budget import BudgetTracker, estimate_cost, price_for


def test_price_lookup_uses_longest_prefix():
    assert price_for("claude-sonnet-5-5")[2] == 0.10
    assert price_for("claude-sonnet-5")[2] == 0.20
    assert price_for("claude-haiku-5-5-20260901") == price_for("claude-haiku-5-5")
    assert price_for("some-other-model") is None
    assert price_for(None) is None


def test_estimate_cost_counts_all_token_kinds():
    usage = {
        "input_tokens": 1_000_000,
        "output_tokens": 1_000_000,
        "cache_read_input_tokens": 1_000_000,
        "cache_creation_input_tokens": 1_000_000,
    }
    assert estimate_cost("claude-haiku-5-5", usage) == pytest.approx(0.10 + 0.50 + 0.01 + 0.125)
    assert estimate_cost("unknown", usage) is None
    assert estimate_cost("claude-haiku-5-5", None) is None
    assert estimate_cost("claude-haiku-5-5", {"input_tokens": None, "output_tokens": "x"}) == 0.0


def test_same_message_id_is_counted_once():
    budget = BudgetTracker(max_runs=3, max_usd=1.0)
    usage = {"input_tokens": 1000, "output_tokens": 2000}
    for _ in range(3):
        budget.record_usage("msg_1", "claude-haiku-5-5", usage)
    budget.record_usage("msg_2", "claude-haiku-5-5", usage)
    one = estimate_cost("claude-haiku-5-5", usage)
    assert budget.estimated_usd == pytest.approx(2 * one)
    assert budget.tokens == (2000, 4000)


def test_reported_cost_takes_over_when_larger():
    budget = BudgetTracker(max_runs=3, max_usd=1.0)
    budget.record_usage("m", "claude-haiku-5-5", {"output_tokens": 100_000})
    assert budget.spent_usd == pytest.approx(0.05)
    budget.record_reported_cost(0.30)
    assert budget.spent_usd == pytest.approx(0.30)
    assert budget.usd_left == pytest.approx(0.70)
    budget.record_reported_cost(None)
    budget.record_reported_cost(-1)
    assert budget.reported_usd == pytest.approx(0.30)


def test_unknown_model_is_flagged_not_priced():
    budget = BudgetTracker(max_runs=3, max_usd=1.0)
    budget.record_usage("m", "mystery-model", {"output_tokens": 10**9})
    budget.record_usage("m", "mystery-model", {"output_tokens": 10**9})
    assert budget.estimated_usd == 0.0 and budget.unpriced_messages == 1
    assert not budget.dollars_exhausted


def test_run_and_dollar_limits():
    budget = BudgetTracker(max_runs=2, max_usd=1.0)
    assert budget.training_blocked_reason() is None
    budget.use_run()
    assert budget.runs_left == 1 and budget.training_blocked_reason() is None
    budget.use_run()
    assert "Run budget exhausted" in budget.training_blocked_reason()

    budget = BudgetTracker(max_runs=2, max_usd=1.0)
    budget.record_reported_cost(0.94)
    assert budget.training_blocked_reason() is None
    budget.record_reported_cost(0.96)
    assert "Dollar budget" in budget.training_blocked_reason()
    assert not budget.dollars_exhausted
    budget.record_reported_cost(1.0)
    assert budget.dollars_exhausted
    assert "$1.000 of $1.00" in budget.status_line()
