"""One session ranks one kind of asset, and a new download is a new dataset."""

import pandas as pd
import pytest

from agent.config import UNIVERSE_NOTES, AgentConfig
from agent.demo_data import make_demo_prices
from agent.interfaces import BackendError
from agent.research_log import on_data
from agent.run import data_settings, main, parse_args
from agent.session import Session
from agent.tools import ResearchTools
from agent.training import TrainRequest, evaluate_run, load_predictions, train
from agent_tests.helpers import MOMENTUM, add_run, make_config, write_strategy
from data import store

# Three of the simulated tickers stand in for funds, under names the universe knows.
FUNDS = {"S09": "GLD", "S10": "SPY", "S11": "TLT"}
STOCKS = [f"S{i:02d}" for i in range(9)]


def mixed_panel() -> pd.DataFrame:
    """Twelve simulated tickers: nine stocks and three ETFs."""
    return make_demo_prices(n_tickers=12).rename(index=FUNDS, level="ticker").sort_index()


@pytest.fixture
def mixed_cache(tmp_path, monkeypatch):
    """A price cache holding stocks and ETFs, the way the real download does."""
    directory = tmp_path / "cache"
    store.save_prices(mixed_panel(), directory)
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(directory))
    return directory


def real_session(tmp_path, **overrides) -> Session:
    """A session on the cache the environment points at, not on the demo cache."""
    values = dict(demo=False, tickers=None)
    values.update(overrides)
    return Session.create(make_config(tmp_path, **values))


def tickers_of(prices: pd.DataFrame) -> list[str]:
    return sorted(prices.index.get_level_values("ticker").unique())


def test_a_session_holds_stocks_only_by_default(mixed_cache, tmp_path):
    session = real_session(tmp_path)
    assert session.config.universe == "stocks"
    assert tickers_of(session.prices()) == STOCKS
    # The file strategy code reads is the same panel: it never sees a fund.
    assert tickers_of(pd.read_parquet(session.prices_file())) == STOCKS


def test_the_etfs_are_a_universe_of_their_own(mixed_cache, tmp_path):
    session = real_session(tmp_path, universe="etfs")
    assert tickers_of(session.prices()) == sorted(FUNDS.values())


def test_naming_a_ticker_of_the_other_kind_is_refused(mixed_cache, tmp_path):
    with pytest.raises(ValueError, match=r"TLT.*not stocks"):
        real_session(tmp_path / "a", tickers=["S00", "S01", "TLT"]).prices()
    with pytest.raises(ValueError, match=r"S00.*not etfs"):
        real_session(tmp_path / "b", universe="etfs", tickers=["S00", "GLD"]).prices()
    # Tickers of the right kind narrow the universe as before.
    narrowed = real_session(tmp_path / "c", tickers=["S00", "S01"])
    assert tickers_of(narrowed.prices()) == ["S00", "S01"]


def test_a_cache_without_the_universe_is_a_clear_error(tmp_path):
    # The demo cache holds simulated stocks and no funds.
    session = Session.create(make_config(tmp_path, tickers=None, universe="etfs"))
    with pytest.raises(BackendError, match="no etfs"):
        session.prices()


def test_universe_is_validated_and_on_the_command_line():
    with pytest.raises(ValueError, match="universe"):
        AgentConfig(goal="g", universe="bonds")
    assert parse_args(["--goal", "g"]).universe is None  # which means stocks
    assert AgentConfig(goal="g").universe == "stocks"
    assert parse_args(["--goal", "g", "--universe", "etfs"]).universe == "etfs"
    with pytest.raises(SystemExit):
        parse_args(["--goal", "g", "--universe", "everything"])


def test_the_researcher_is_told_what_the_universe_is(mixed_cache, tmp_path):
    import asyncio

    session = real_session(tmp_path)
    body = asyncio.run(ResearchTools(session).load_data({}))["content"][0]["text"]
    assert "9 tickers" in body and f"Universe: {UNIVERSE_NOTES['stocks']}" in body
    assert not [name for name in FUNDS.values() if name in body]


def test_scores_never_rank_a_fund_against_a_stock(mixed_cache, tmp_path):
    """End to end on a mixed cache: the stored scores and the referee's book hold stocks only."""
    session = real_session(tmp_path)
    request = TrainRequest(
        strategy_file=write_strategy(session, "mom.py", MOMENTUM),
        model="signal",
        hypothesis="momentum persists",
    )
    outcome = train(session, request)
    assert outcome.ok, outcome.message
    for split in ("dev", "validation"):
        scores = load_predictions(session, outcome.record.run_id, split)
        assert sorted(scores.index.get_level_values("ticker").unique()) == STOCKS
    record, _ = evaluate_run(session, outcome.record.run_id)
    assert record.valid
    assert not [w for w in record.metrics["warnings"] if "ETF" in w]


def test_runs_on_different_universes_are_never_compared(mixed_cache, tmp_path):
    stocks = real_session(tmp_path)
    etfs = real_session(tmp_path, universe="etfs")
    assert stocks.data_tag() != etfs.data_tag()
    add_run(stocks.log, "r001", 0.5, data_tag=stocks.data_tag())
    assert list(on_data(etfs.log.runs(), etfs.data_tag())) == []


# --- the data tag follows the prices, not only their shape ----------------------
def rescaled(panel: pd.DataFrame, ticker: str, factor: float) -> pd.DataFrame:
    """The panel as a later download returns it once ``ticker`` has paid a dividend.

    Its whole adjusted history is multiplied by one factor. No date, row or
    column changes.
    """
    out = panel.copy()
    rows = out.index.get_level_values("ticker") == ticker
    for column in ("open", "high", "low", "close"):
        out.loc[rows, column] = out.loc[rows, column] * factor
    return out


def test_the_data_tag_is_stable_on_the_same_prices(mixed_cache, tmp_path):
    first = real_session(tmp_path).data_tag()
    assert real_session(tmp_path).data_tag() == first
    # Written again unchanged, as a download with no new dividend would be.
    store.save_prices(mixed_panel(), mixed_cache)
    assert real_session(tmp_path).data_tag() == first


def test_a_new_download_changes_the_data_tag(mixed_cache, tmp_path):
    before = real_session(tmp_path)
    tag = before.data_tag()
    old_shape = before.prices().shape

    store.save_prices(rescaled(mixed_panel(), "S03", 0.985), mixed_cache)
    after = real_session(tmp_path)
    assert after.prices().shape == old_shape
    assert list(after.prices().index) == list(before.prices().index)
    assert after.data_tag() != tag

    # A change to a ticker outside the session's universe is not a change to its data.
    store.save_prices(rescaled(mixed_panel(), "TLT", 0.985), mixed_cache)
    assert real_session(tmp_path).data_tag() == tag


def test_a_run_on_the_old_download_is_not_handed_back(mixed_cache, tmp_path):
    def request(session: Session) -> TrainRequest:
        return TrainRequest(
            strategy_file=write_strategy(session, "mom.py", MOMENTUM),
            model="signal",
            hypothesis="momentum persists",
        )

    before = real_session(tmp_path)
    first = train(before, request(before))
    assert first.ok and not first.reused
    assert train(before, request(before)).reused

    store.save_prices(rescaled(mixed_panel(), "S03", 0.985), mixed_cache)
    after = real_session(tmp_path)  # same workspace, same research log
    again = train(after, request(after))
    assert again.ok and not again.reused and again.record.run_id != first.record.run_id
    # The old run stays in the log and out of every ranking on the new data.
    assert first.record.run_id in after.log.runs()
    assert list(on_data(after.log.runs(), after.data_tag())) == [again.record.run_id]
    # The strategy process was given the new prices, not a copy left from before.
    stored = pd.read_parquet(after.config.prices_path)
    assert stored["close"].equals(after.prices()["close"])


def started(session: Session) -> None:
    """The log entry a research session writes when it starts."""
    session.log.append("session", event="start", data=data_settings(session.config))


def test_a_report_rebuilt_later_is_on_the_data_the_session_used(mixed_cache, tmp_path, capsys):
    session = real_session(tmp_path, universe="etfs", start="2012-01-03")
    started(session)
    add_run(session.log, "run_001", 0.4, baseline=True, data_tag=session.data_tag())
    add_run(session.log, "run_002", 0.6, data_tag=session.data_tag())
    workdir = str(session.config.workdir)

    # No --universe and no --start: the command picks up what the session ran on,
    # so the runs are found and the report is not replaced by an empty one.
    assert main(["--workdir", workdir, "--report-only"]) == 0
    report = session.config.report_path.read_text()
    assert f"- Universe: {UNIVERSE_NOTES['etfs']}." in report
    assert "run_002" in report
    assert "universe etfs" in capsys.readouterr().out

    # Said on the command line, a setting is taken as given. This workspace has
    # no run on stocks, so there is nothing to report, and the report stays.
    assert main(["--workdir", workdir, "--report-only", "--universe", "stocks", "--quiet"]) == 2
    assert "none of the 2 run(s)" in capsys.readouterr().err
    assert session.config.report_path.read_text() == report


def test_a_demo_workspace_is_still_a_demo_workspace_later(tmp_path):
    session = Session.create(make_config(tmp_path))
    started(session)
    add_run(session.log, "run_001", 0.4, baseline=True, data_tag=session.data_tag())

    # Without --demo, --tickers and --start, and with no price cache to fall back on.
    assert main(["--workdir", str(session.config.workdir), "--report-only", "--quiet"]) == 0
    assert "run_001" in session.config.report_path.read_text()


def test_a_workspace_with_no_recorded_settings_uses_the_defaults(mixed_cache, tmp_path):
    session = real_session(tmp_path, start=None)
    add_run(session.log, "run_001", 0.4, baseline=True, data_tag=session.data_tag())
    assert main(["--workdir", str(session.config.workdir), "--report-only", "--quiet"]) == 0
    report = session.config.report_path.read_text()
    assert f"- Universe: {UNIVERSE_NOTES['stocks']}." in report
    assert "run_001" in report


def test_all_tickers_and_all_history_are_recorded_settings_too(mixed_cache, tmp_path, capsys):
    """A narrower setting added to the settings file later does not move an old workspace."""
    session = real_session(tmp_path, start=None)
    started(session)
    add_run(session.log, "run_001", 0.4, baseline=True, data_tag=session.data_tag())
    settings = tmp_path / "settings.toml"
    settings.write_text('[data]\nstart = "2012-01-03"\ntickers = ["S00", "S01", "S02"]\n')

    arguments = ["--settings", str(settings), "--workdir", str(session.config.workdir)]
    assert main([*arguments, "--report-only"]) == 0
    assert "run_001" in session.config.report_path.read_text()
    printed = capsys.readouterr().out
    assert "all tickers" in printed and "all history" in printed


def test_another_universe_by_flag_does_not_inherit_the_last_sessions_tickers(
    mixed_cache, tmp_path, capsys
):
    funds = real_session(tmp_path, universe="etfs", start=None)
    started(funds)
    add_run(funds.log, "run_001", 0.4, baseline=True, data_tag=funds.data_tag())
    stocks = real_session(tmp_path, tickers=STOCKS[:4], start=None)
    started(stocks)
    add_run(stocks.log, "run_002", 0.5, baseline=True, data_tag=stocks.data_tag())
    workdir = str(funds.config.workdir)

    # The last session was on four stocks. Its tickers are not carried into a
    # command that asks for the funds.
    assert main(["--workdir", workdir, "--report-only", "--universe", "etfs", "--quiet"]) == 0
    report = funds.config.report_path.read_text()
    assert f"- Universe: {UNIVERSE_NOTES['etfs']}." in report and "run_001" in report
    # With no flag, the command is on the last session's data.
    assert main(["--workdir", workdir, "--report-only", "--quiet"]) == 0
    assert "run_002" in funds.config.report_path.read_text()
    capsys.readouterr()


def test_a_workspace_whose_data_changed_keeps_its_report(
    mixed_cache, tmp_path, capsys, monkeypatch
):
    """After a re-download, or with runs from an older version, the old report is not lost."""
    import agent.run as run_module

    session = real_session(tmp_path, start=None, baseline=False)
    add_run(session.log, "run_001", 0.4, baseline=True, data_tag="made-by-an-older-version")
    add_run(session.log, "run_002", 0.7, data_tag="made-by-an-older-version")
    report = session.config.report_path
    report.write_text("the report of the first real run\n")
    workdir = str(session.config.workdir)

    # A command that only reads the workspace changes nothing and says why.
    for command in ("--report-only", "--score-shortlist"):
        assert main(["--workdir", workdir, command, "--quiet"]) == 2
        assert "none of the 2 run(s)" in capsys.readouterr().err
        assert report.read_text() == "the report of the first real run\n"

    # A new session sets the old report aside before it writes its own.
    async def finished(session, transport, console):
        return {"stop_reason": "the agent finished", "failed": False}

    monkeypatch.setattr(run_module, "run_session", finished)
    run_module.run_research(session.config)
    kept = report.with_name("report_earlier_data.md")
    assert kept.read_text() == "the report of the first real run\n"
    assert report.read_text().startswith("# Research report")
    assert "- Earlier data: 2 other run(s)" in report.read_text()
