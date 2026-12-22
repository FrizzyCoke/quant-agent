import pytest

from agent.budget import BudgetTracker, estimate_cost, price_for


def test_price_lookup_uses_longest_prefix():
    assert price_for("claude-sonnet-5-5")[2] == 0.10
    assert price_for("claude-sonnet-5")[2] == 0.20
    assert price_for("claude-haiku-5-5-20260901") == price_for("claude-haiku-5-5")
    # The 5.6 models have rows of their own and are not priced as Opus 5 or Sonnet 5.
    assert price_for("claude-opus-5-6") == (4.00, 20.00, 0.20) != price_for("claude-opus-5")
    assert price_for("claude-sonnet-5-6") == (2.00, 10.00, 0.10) != price_for("claude-sonnet-5")
    assert price_for("some-other-model") is None
    assert price_for(None) is None


def test_estimate_cost_counts_all_token_kinds():
    usage = {
        "input_tokens": 10_000,
        "output_tokens": 10_000,
        "cache_read_input_tokens": 10_000,
        "cache_creation_input_tokens": 10_000,
    }
    assert estimate_cost("claude-haiku-5-5", usage) == pytest.approx(
        (0.10 + 0.50 + 0.01 + 0.125) / 100
    )
    assert estimate_cost("unknown", usage) is None
    assert estimate_cost("claude-haiku-5-5", None) is None
    assert estimate_cost("claude-haiku-5-5", {"input_tokens": None, "output_tokens": "x"}) == 0.0


def test_haiku_costs_five_times_as_much_on_a_long_prompt():
    short = {"input_tokens": 100_000, "output_tokens": 1_000_000}
    assert price_for("claude-haiku-5-5", 100_000) == (0.10, 0.50, 0.01)
    assert estimate_cost("claude-haiku-5-5", short) == pytest.approx(0.01 + 0.50)

    # One token over the line and the whole response, output included, is on
    # the higher rate card.
    long = {"input_tokens": 100_001, "output_tokens": 1_000_000}
    assert price_for("claude-haiku-5-5", 100_001) == (0.50, 2.50, 0.05)
    assert estimate_cost("claude-haiku-5-5", long) == pytest.approx(0.0500005 + 2.50)
    assert estimate_cost("claude-haiku-5-5-20260901", long) == estimate_cost(
        "claude-haiku-5-5", long
    )


def test_cached_tokens_count_towards_the_length_of_the_prompt():
    # A late call in a long session: almost everything is read from the cache,
    # and the prompt is long all the same.
    usage = {
        "input_tokens": 2_000,
        "cache_read_input_tokens": 90_000,
        "cache_creation_input_tokens": 9_000,
        "output_tokens": 1_000,
    }
    expected = (2_000 * 0.50 + 90_000 * 0.05 + 9_000 * 0.50 * 1.25 + 1_000 * 2.50) / 1e6
    assert estimate_cost("claude-haiku-5-5", usage) == pytest.approx(expected)
    just_under = {**usage, "cache_read_input_tokens": 89_000}
    cheap = (2_000 * 0.10 + 89_000 * 0.01 + 9_000 * 0.10 * 1.25 + 1_000 * 0.50) / 1e6
    assert estimate_cost("claude-haiku-5-5", just_under) == pytest.approx(cheap)


def test_other_models_cost_the_same_at_any_prompt_length():
    for model in ("claude-opus-5-5", "claude-sonnet-5-6", "claude-fable-5-2", "claude-haiku-4-5"):
        assert price_for(model, 900_000) == price_for(model)
        usage = {"input_tokens": 1_000_000}
        assert estimate_cost(model, usage) == pytest.approx(price_for(model)[0])


def test_each_response_is_priced_on_its_own_prompt():
    budget = BudgetTracker(max_runs=3, max_usd=1.0)
    early = {"input_tokens": 20_000, "output_tokens": 1_000}
    late = {"input_tokens": 1_000, "cache_read_input_tokens": 150_000, "output_tokens": 1_000}
    budget.record_usage("msg_1", "claude-haiku-5-5", early)
    budget.record_usage("msg_2", "claude-haiku-5-5", late)
    assert budget.estimated_usd == pytest.approx(
        (20_000 * 0.10 + 1_000 * 0.50) / 1e6 + (1_000 * 0.50 + 150_000 * 0.05 + 1_000 * 2.50) / 1e6
    )
    # The prompt length is known from the first stream event; the output
    # tokens that arrive later are priced on the same card.
    budget = BudgetTracker(max_runs=3, max_usd=1.0)
    budget.record_stream_event(
        {
            "type": "message_start",
            "message": {
                "id": "msg_3",
                "model": "claude-haiku-5-5",
                "usage": {"input_tokens": 500, "cache_read_input_tokens": 120_000},
            },
        }
    )
    budget.record_stream_event({"type": "message_delta", "usage": {"output_tokens": 4_000}})
    assert budget.estimated_usd == pytest.approx((500 * 0.50 + 120_000 * 0.05 + 4_000 * 2.50) / 1e6)
    assert budget.unpriced_messages == 0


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
