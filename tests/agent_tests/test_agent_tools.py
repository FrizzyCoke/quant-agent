"""The tool handlers, called directly the way the MCP server calls them."""

import asyncio

import pytest

from agent.config import ALLOWED_TOOLS, RESEARCH_TOOLS, mcp_tool_name
from agent.tools import (
    EVALUATE_SCHEMA,
    LOAD_DATA_SCHEMA,
    READ_LOG_SCHEMA,
    TRAIN_MODEL_SCHEMA,
    WRITE_LOG_SCHEMA,
    ResearchTools,
    build_server,
)
from agent.training import ensure_baseline
from agent_tests.helpers import MOMENTUM, write_strategy


def call(coro):
    return asyncio.run(coro)


def text(result):
    return result["content"][0]["text"]


@pytest.fixture
def tools(session):
    return ResearchTools(session)


def test_load_data_describes_without_dumping(tools, session):
    result = call(tools.load_data({}))
    body = text(result)
    assert "is_error" not in result
    assert "12 tickers" in body and "close" in body and "sealed" in body
    assert "Universe: individual stocks only" in body
    assert len(body) < 4000
    last_shown = body.split("This selection: ")[1].split(",")[0].split(" to ")[1]
    assert last_shown <= session.splits.validation_end


@pytest.mark.parametrize(
    "args", [{"end": "2024-01-01"}, {"end": "2025-01-01"}, {"start": "2024-06-01"}]
)
def test_load_data_refuses_the_test_period(tools, session, args):
    result = call(tools.load_data(args))
    assert result["is_error"] and "sealed" in text(result)
    blocked = session.log.blocked()
    assert len(blocked) == 1 and "sealed" in blocked[0]["reason"]


def test_load_data_bad_requests(tools):
    assert call(tools.load_data({"end": "soon"}))["is_error"]
    assert call(tools.load_data({"start": "2023-06-01", "end": "2023-01-01"}))["is_error"]
    assert "is_error" not in call(
        tools.load_data({"start": "2020-01-01", "end": "2020-12-31", "preview_rows": 0})
    )


def test_load_data_never_shows_a_ticker_name(tools, session):
    assert "tickers" not in LOAD_DATA_SCHEMA["properties"]
    real = set(session.prices().index.get_level_values("ticker"))
    for args in ({}, {"preview_rows": 20}, {"start": "2016-01-01", "end": "2016-03-01"}):
        body = text(call(tools.load_data(args)))
        assert "names are hidden" in body and "id0" in body
        assert not [name for name in real if name in body]


def test_full_research_round(tools, session):
    baseline = ensure_baseline(session)
    strategy = write_strategy(session, "mom.py", MOMENTUM)
    trained = call(
        tools.train_model(
            {"strategy_file": strategy, "model": "ridge", "hypothesis": "momentum plus reversal"}
        )
    )
    body = text(trained)
    assert "is_error" not in trained, body
    assert "Trained r002" in body and 'run_id="r002"' in body and "Look-ahead check: passed" in body
    assert "Price-level check: passed" in body
    assert "1/5 training runs used" in body
    assert "features at 5 cut dates; 2 of them are days inside the scored periods" in body
    assert "validation_fit" not in body
    # No backtest result of any kind is in the training output.
    assert "sharpe" not in body.lower()

    scored = call(tools.evaluate({"run_id": "r002"}))
    body = text(scored)
    assert "is_error" not in scored, body
    # These prices begin in 2015, so the last dev period is the only one a model can be fitted for.
    assert session.dev_start() == "2017-01-01"
    assert f"r002 on dev ({session.dev_start()} to {session.splits.dev_end})" in body
    assert "sharpe" in body and "turnover" in body
    assert f"Baseline {baseline.run_id}" in body and "Best so far" in body
    assert "rank correlation of these scores with the baseline" in body
    assert "scored on the same dev data" in body
    # One try next to the baseline: there is no best of several yet, so no figure for it.
    assert "is what luck alone produces" not in body
    assert "You will not see those results" in body
    # The run has scores stored for validation, but nothing has looked at them.
    record = session.log.runs()["r002"]
    assert record.evaluated and not record.validated
    assert (session.config.runs_dir / "r002" / "validation_predictions.parquet").is_file()

    noted = call(
        tools.write_research_log(
            {"note": "Ridge on momentum and reversal.", "run_id": "r002", "verdict": "inconclusive"}
        )
    )
    assert text(noted) == "Noted."
    log_text = text(call(tools.read_research_log({})))
    assert "r002" in log_text and "[baseline]" in log_text
    assert "Ridge on momentum and reversal." in log_text and "hypothesis inconclusive" in log_text


def test_train_output_says_what_the_settings_did(tools, session):
    strategy = write_strategy(session, "mom.py", MOMENTUM)
    # A fitted model names its label; the ridge run above shows the same line.
    net = call(
        tools.train_model(
            {
                "strategy_file": strategy,
                "model": "mlp",
                "params": {"max_iter": 10, "hidden_layer_sizes": [4]},
                "horizon": 10,
                "hypothesis": "a small net",
            }
        )
    )
    body = text(net)
    assert "is_error" not in net, body
    assert "target xs_demean, horizon 10 days" in body
    assert "Early stopping: trained on the first" in body and "10 days apart" in body
    assert "The watched days are not trained on." in body

    # The signal model fits nothing, and the output does not pretend otherwise.
    signal = {"strategy_file": strategy, "model": "signal", "hypothesis": "plain momentum"}
    body = text(call(tools.train_model(signal)))
    assert "nothing is fitted, so target and horizon are not used" in body
    assert "Early stopping" not in body
    # Asking again with another horizon is answered from the log, with the reason.
    repeat = call(tools.train_model({**signal, "horizon": 5, "target": "raw"}))
    body = text(repeat)
    assert "is_error" not in repeat and "already trained as r002" in body
    assert "target and horizon do not change its scores" in body
    assert "2/5 training runs used" in body


def test_train_model_errors_are_readable(tools, session):
    missing = call(
        tools.train_model(
            {"strategy_file": "strategies/none.py", "model": "ridge", "hypothesis": "h"}
        )
    )
    assert missing["is_error"] and "not found" in text(missing)

    strategy = write_strategy(session, "bad.py", "import os\n" + MOMENTUM)
    rejected = call(
        tools.train_model({"strategy_file": strategy, "model": "ridge", "hypothesis": "h"})
    )
    assert rejected["is_error"] and "import of 'os' is not allowed" in text(rejected)

    strategy = write_strategy(session, "mom.py", MOMENTUM)
    bad_param = call(
        tools.train_model(
            {"strategy_file": strategy, "model": "ridge", "params": {"depth": 3}, "hypothesis": "h"}
        )
    )
    assert bad_param["is_error"] and "alpha" in text(bad_param)
    assert session.budget.runs_used == 0


def test_training_stops_at_the_run_budget(tools, session):
    session.budget.runs_used = session.config.max_runs
    strategy = write_strategy(session, "mom.py", MOMENTUM)
    result = call(
        tools.train_model({"strategy_file": strategy, "model": "ridge", "hypothesis": "h"})
    )
    assert result["is_error"] and "Run budget exhausted" in text(result)


def test_evaluate_errors(tools):
    assert call(tools.evaluate({"run_id": "r404"}))["is_error"]
    assert call(tools.evaluate({}))["is_error"]


@pytest.mark.parametrize("asked", ["test", "validation", "train"])
def test_evaluate_only_ever_scores_dev(tools, session, asked):
    """Whatever is passed, the tools only ever call the referee with split='dev'."""
    seen = []
    real = session.backend.evaluate_fn

    def spy(predictions, split="validation", **kwargs):
        seen.append((split, predictions.index.get_level_values("date").max()))
        return real(predictions, split=split, **kwargs)

    session.backend.evaluate_fn = spy
    ensure_baseline(session)
    body = text(call(tools.evaluate({"run_id": "r001", "split": asked})))
    assert "r001 on dev" in body
    assert [s for s, _ in seen] == ["dev"]
    assert all(str(d.date()) <= session.splits.dev_end for _, d in seen)
    assert not session.log.runs()["r001"].validated


def test_invalid_run_is_flagged_and_not_ranked(tools, session):
    real = session.backend.evaluate_fn

    def flagging(predictions, split="validation", **kwargs):
        out = real(predictions, split=split, **kwargs)
        out.update(valid=False, flags=["suspected look-ahead"], sharpe=99.0)
        return out

    session.backend.evaluate_fn = flagging
    strategy = write_strategy(session, "mom.py", MOMENTUM)
    call(tools.train_model({"strategy_file": strategy, "model": "ridge", "hypothesis": "h"}))
    body = text(call(tools.evaluate({"run_id": "r001"})))
    assert "FLAGGED THIS RUN AS INVALID" in body and "suspected look-ahead" in body
    assert "ranks" not in body
    assert "Flagged invalid" in text(call(tools.read_research_log({})))


def test_write_log_validation(tools, session):
    assert call(tools.write_research_log({"note": "  "}))["is_error"]
    assert call(tools.write_research_log({"note": "x", "verdict": "supported"}))["is_error"]
    assert call(tools.write_research_log({"note": "x", "run_id": "r001", "verdict": "maybe"}))[
        "is_error"
    ]
    long = call(tools.write_research_log({"note": "y" * 5000}))
    assert "truncated" in text(long)
    assert len(session.log.notes()[-1]["text"]) == 2000


def test_parallel_training_calls_get_distinct_runs(tools, session):
    a = write_strategy(session, "a.py", MOMENTUM)
    b = write_strategy(session, "b.py", MOMENTUM + "\n# variant\n")

    async def both():
        import anyio

        results = {}

        async def one(name, path):
            results[name] = await tools.train_model(
                {"strategy_file": path, "model": "signal", "hypothesis": name}
            )

        async with anyio.create_task_group() as group:
            group.start_soon(one, "a", a)
            group.start_soon(one, "b", b)
        return results

    results = asyncio.run(both())
    assert all("is_error" not in r for r in results.values()), results
    assert sorted(session.log.runs()) == ["r001", "r002"]
    assert session.budget.runs_used == 2


def test_server_exposes_exactly_the_research_tools(session):
    server, _ = build_server(session)
    assert server["type"] == "sdk" and server["name"] == "quant"
    assert set(ALLOWED_TOOLS) >= {mcp_tool_name(t) for t in RESEARCH_TOOLS}
    for schema in (
        LOAD_DATA_SCHEMA,
        TRAIN_MODEL_SCHEMA,
        EVALUATE_SCHEMA,
        READ_LOG_SCHEMA,
        WRITE_LOG_SCHEMA,
    ):
        assert schema["type"] == "object" and schema["additionalProperties"] is False
    # The evaluate tool has no split parameter at all.
    assert set(EVALUATE_SCHEMA["properties"]) == {"run_id"}


def test_an_unexpected_error_is_reported_not_raised(tools, session, monkeypatch):
    """A bug in the harness must not end the session; it is logged for the human."""
    import agent.tools

    def boom(*args, **kwargs):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(agent.tools, "train", boom)
    strategy = write_strategy(session, "mom.py", MOMENTUM)
    result = call(tools.train_model({"strategy_file": strategy, "model": "ridge"}))
    assert (
        result["is_error"] and "Internal error" in text(result) and "disk on fire" in text(result)
    )
    errors = [e for e in session.log.events() if e["kind"] == "tool_error"]
    assert len(errors) == 1 and "RuntimeError" in errors[0]["error"]


def test_the_data_layers_own_refusal_is_reported_as_blocked(tools, session):
    from data.loader import load_prices

    def leaky_describe(args):
        return load_prices(include_test=True)

    tools._describe_data = leaky_describe
    result = call(tools.load_data({}))
    assert result["is_error"] and text(result).startswith("Blocked:")
    assert len(session.log.blocked()) == 1
