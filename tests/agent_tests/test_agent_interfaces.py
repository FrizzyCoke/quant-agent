"""The adapter around the data layer and the referee."""

import importlib
import json

import numpy as np
import pandas as pd
import pytest

import data.seal
from agent.column_groups import SPECS
from agent.demo_data import (
    make_demo_announcements,
    make_demo_events,
    make_demo_fundamentals,
    make_demo_prices,
)
from agent.interfaces import (
    BackendError,
    SealedTestError,
    load_backend,
    validate_prices,
)
from data import store


@pytest.fixture
def backend(tmp_path):
    return load_backend(tmp_path / "demo_cache")


def test_prices_stop_at_validation_end(backend):
    prices = backend.load_prices(tickers=["S00", "S01"])
    dates = prices.index.get_level_values("date")
    assert dates.max() <= pd.Timestamp(backend.splits.validation_end)
    assert list(prices.index.names) == ["date", "ticker"] and "close" in prices.columns
    assert prices.index.is_monotonic_increasing


@pytest.mark.parametrize(
    "kwargs", [{"end": "2024-01-01"}, {"end": "2030-01-01"}, {"start": "2024-01-02"}]
)
def test_test_period_requests_raise(backend, kwargs):
    with pytest.raises(SealedTestError):
        backend.load_prices(**kwargs)


def test_bad_dates_raise_value_error(backend):
    with pytest.raises(ValueError):
        backend.load_prices(end="whenever")


def test_a_leaky_loader_is_still_cut(backend):
    """Even if the data layer returned test rows, the adapter drops them."""
    leaky = type(backend)(
        name="leaky",
        synthetic=True,
        splits=backend.splits,
        load_fn=lambda tickers=None, start=None, end=None: make_demo_prices(n_tickers=4).copy(),
        evaluate_fn=backend.evaluate_fn,
    )
    dates = leaky.load_prices().index.get_level_values("date")
    assert dates.max() <= pd.Timestamp(backend.splits.validation_end)


def test_evaluate_only_sends_validation_dates(backend):
    seen = {}

    def spy(predictions, split="validation", **kwargs):
        seen["split"] = split
        seen["dates"] = predictions.index.get_level_values("date")
        return {
            "Sharpe": np.float64(1.5),
            "IC": np.float32(0.02),
            "valid": np.bool_(True),
            "flags": ["a"],
            "cagr": float("nan"),
            "n_days": np.int64(10),
            "start": "2020-01-01",
        }

    spied = type(backend)(
        name="spy", synthetic=True, splits=backend.splits, load_fn=backend.load_fn, evaluate_fn=spy
    )
    panel = make_demo_prices(n_tickers=4)  # includes training and test dates
    scores = pd.Series(1.0, index=panel.index)
    spied.evaluate(scores, "dev")
    assert seen["split"] == "dev"
    assert seen["dates"].min() >= pd.Timestamp(backend.splits.dev_start)
    assert seen["dates"].max() <= pd.Timestamp(backend.splits.dev_end)
    metrics = spied.evaluate(scores, "validation")
    assert seen["split"] == "validation"
    assert seen["dates"].min() >= pd.Timestamp(backend.splits.validation_start)
    assert seen["dates"].max() <= pd.Timestamp(backend.splits.validation_end)
    # Keys are lower-cased, numpy scalars become plain values, NaN becomes None.
    assert metrics == {
        "sharpe": 1.5,
        "ic": pytest.approx(0.02),
        "valid": True,
        "flags": ["a"],
        "cagr": None,
        "n_days": 10,
        "start": "2020-01-01",
    }
    assert type(metrics["valid"]) is bool and type(metrics["n_days"]) is int


def test_evaluate_has_the_referee_save_daily_returns_only_when_asked(backend, tmp_path):
    asked = []

    def spy(predictions, split="validation", **kwargs):
        asked.append(kwargs)
        return {"sharpe": 1.0, "valid": True}

    spied = type(backend)(
        name="spy", synthetic=True, splits=backend.splits, load_fn=backend.load_fn, evaluate_fn=spy
    )
    scores = pd.Series(1.0, index=make_demo_prices(n_tickers=4).index)
    spied.evaluate(scores, "dev")
    spied.evaluate(scores, "dev", returns_path=tmp_path / "kept.parquet")
    assert asked == [{}, {"returns_path": tmp_path / "kept.parquet"}]

    # The real referee writes the file, and it holds the days of that window only.
    backend.evaluate(scores.rename("score") * 0 + np.arange(len(scores)), "dev", tmp_path / "d.pq")
    saved = pd.read_parquet(tmp_path / "d.pq")
    assert list(saved.columns) == ["date", "gross", "net", "traded"]
    assert saved["date"].min() >= pd.Timestamp(backend.splits.dev_start)
    assert saved["date"].max() <= pd.Timestamp(backend.splits.dev_end)


def test_evaluate_rejects_bad_input(backend):
    with pytest.raises(TypeError):
        backend.evaluate([1, 2, 3], "dev")
    before_dev = backend.load_prices(end="2010-06-30")["close"]
    with pytest.raises(BackendError):
        backend.evaluate(before_dev, "dev")
    train_only = backend.load_prices(end="2019-01-01")["close"]
    with pytest.raises(BackendError):
        backend.evaluate(train_only, "validation")


def test_evaluate_only_knows_dev_and_validation(backend):
    scores = backend.load_prices()["close"]
    with pytest.raises(SealedTestError):
        backend.evaluate(scores, "test")
    for split in ("train", "fit", "all", ""):
        with pytest.raises(ValueError):
            backend.evaluate(scores, split)


def test_validate_prices(backend):
    good = backend.load_prices(tickers=["S00"])
    assert validate_prices(good) is not None
    for bad in (
        [1],
        good.reset_index(),
        good.rename(columns={"close": "adj_close"}),
        good.rename_axis(index=["day", "symbol"]),
        pd.concat([good, good]),
    ):
        with pytest.raises(BackendError):
            validate_prices(bad)


def test_the_backend_is_the_real_data_layer_and_referee(backend, tmp_path):
    from data.loader import load_prices
    from referee.evaluate import evaluate
    from referee.splits import TEST_START, get_split_dates

    assert backend.load_fn is load_prices and backend.evaluate_fn is evaluate
    assert SealedTestError is data.seal.SealedTestError
    dates = get_split_dates()
    assert backend.splits.train_start == str(dates["train"][0])[:10]
    assert backend.splits.fit_end == str(dates["fit"][1])[:10]
    assert backend.splits.dev_start == str(dates["dev"][0])[:10]
    assert backend.splits.dev_end == backend.splits.train_end == str(dates["train"][1])[:10]
    assert backend.splits.validation_end == str(dates["validation"][1])[:10]
    assert backend.splits.test_start == TEST_START.date().isoformat()
    # The demo cache holds test-period rows, behind the data layer's own seal.
    assert (tmp_path / "demo_cache" / store.TEST_PRICES_FILE).is_file()
    assert store.data_dir() == tmp_path / "demo_cache"
    assert (tmp_path / "demo_cache").resolve() in backend.protected_dirs
    with pytest.raises(SealedTestError):
        load_prices(include_test=True)


def test_the_referee_scores_what_the_backend_sends(backend):
    """A perfect-foresight score must look excellent to the referee, and be flagged."""
    prices = backend.load_prices()
    close = prices["close"].unstack("ticker")
    future = close.shift(-2) / close.shift(-1) - 1  # the return the referee pays on
    scores = future.stack().rename("score")
    scores.index.names = ["date", "ticker"]
    good = backend.evaluate(scores, "validation")
    bad = backend.evaluate(-scores, "validation")
    assert good["split"] == "validation"
    assert backend.evaluate(scores, "dev")["split"] == "dev"
    assert good["ic"] > 0.9 and bad["ic"] < -0.9
    assert good["sharpe"] > 5 > -5 > bad["sharpe"]
    assert good["valid"] is False and good["flags"]  # too good to be true


def test_refuses_to_start_when_the_test_period_is_unsealed(monkeypatch, tmp_path):
    monkeypatch.setenv(data.seal.UNSEAL_ENV_VAR, "1")
    with pytest.raises(BackendError, match="sealed test period"):
        load_backend(tmp_path / "demo_cache")


def test_without_a_price_cache_the_loader_says_what_to_do(monkeypatch, tmp_path):
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(tmp_path / "empty"))
    backend = load_backend()
    assert not backend.synthetic
    with pytest.raises(FileNotFoundError, match=r"data\.download"):
        backend.load_prices()


# --- what a message tells the reader to run ------------------------------------------------
SAVE = {
    "fundamentals": (make_demo_fundamentals, store.save_fundamentals),
    "events": (make_demo_events, store.save_events),
    "announcements": (make_demo_announcements, store.save_announcements),
}


@pytest.fixture
def real_cache(tmp_path, monkeypatch):
    """A price cache that is not the demo's, without any table next to the prices."""
    directory = tmp_path / "cache"
    store.save_prices(make_demo_prices(n_tickers=12), directory)
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(directory))
    return directory


def for_other_prices(key: str, directory) -> None:
    """Put the table of a group into the cache, built for prices that end earlier."""
    prices = make_demo_prices(n_tickers=12)
    make, save = SAVE[key]
    save(
        make(prices[prices.index.get_level_values("date") < "2019-01-01"], n_tickers=12), directory
    )


@pytest.mark.parametrize("key", list(SPECS))
def test_every_command_a_message_names_is_one_its_module_accepts(
    key, tmp_path, monkeypatch, capsys
):
    """A wrong flag ends in the parser's usage text, not in what the reader was promised."""
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(tmp_path / "no_cache"))
    spec = SPECS[key]
    for command in (spec.build, spec.rebuild):
        python, dash_m, module, *flags = command.split()
        assert (python, dash_m) == ("python", "-m")
        # Kept away from the repository's own folders, and from the network.
        if module == "data.sharadar":
            flags += ["--skip-download", "--raw-dir", str(tmp_path)]
        else:
            flags += ["--raw", str(tmp_path), "--archive", str(tmp_path / "archive.sqlite")]
        # The parser leaves with SystemExit on a flag it does not know. With
        # no cache to work on, the command itself says so and returns 2.
        assert importlib.import_module(module).main(flags) == 2
        assert "There is no Sharadar price cache" in capsys.readouterr().err


@pytest.mark.parametrize("key", list(SPECS))
def test_a_missing_or_outdated_group_names_its_own_source_and_command(key, real_cache):
    spec = SPECS[key]
    backend = load_backend()
    with pytest.raises(BackendError) as caught:
        backend.load_prices(groups=(key,))
    said = str(caught.value)
    assert f"They are built from {spec.built_from}: `{spec.build}`." in said
    assert ("Sharadar" in said) == (key != "announcements")

    for_other_prices(key, real_cache)
    with pytest.raises(BackendError, match="built for other prices") as caught:
        load_backend().load_prices(groups=(key,))
    assert str(caught.value).endswith(f"Build them again: `{spec.rebuild}`.")
    assert ("--skip-download" in str(caught.value)) == (key != "announcements")


@pytest.mark.parametrize("key", ["fundamentals", "events"])
def test_for_daily_predictions_the_way_out_is_the_update_not_the_research_cache(key, real_cache):
    """The cache predictions are made from is filled by --update; --add-... acts on another."""
    spec = SPECS[key]
    backend = load_backend(with_recent=True)
    for read in (backend.load_recent_prices, backend.load_prices):
        with pytest.raises(BackendError) as caught:
            read(groups=(key,))
        said = str(caught.value)
        assert "has none" in said
        assert "run `python -m agent.predict --workdir <workdir> --update` again" in said
        # The command of the research cache comes only with the folder it must be pointed at.
        assert f"`{spec.build}` with {store.DATA_DIR_ENV_VAR} set to that folder" in said
        assert "Build them again" not in said and "They are built" not in said

    for_other_prices(key, real_cache)
    backend = load_backend(with_recent=True)
    for read in (backend.load_recent_prices, backend.load_prices):
        with pytest.raises(BackendError, match="built for other prices") as caught:
            read(groups=(key,))
        assert "agent.predict --workdir <workdir> --update` again" in str(caught.value)


def test_the_rebuild_of_an_unfinished_cache_names_the_list_it_was_built_with(tmp_path, monkeypatch):
    """Without them the loader builds its default list: other stocks than the cache has."""
    directory = tmp_path / "cache"
    prices = make_demo_prices(n_tickers=12)
    store.save_prices(prices.assign(**{store.DOLLAR_VOLUME_COLUMN: 1e8}), directory)
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(directory))
    built_with = {"start": "2012-01-01", "universe_size": 300, "watchlist_size": 450}
    (directory / store.META_FILE).write_text(json.dumps({"source": "Sharadar", **built_with}))
    with pytest.raises(BackendError, match="unfinished version of the loader") as caught:
        load_backend()
    assert (
        "`python -m data.sharadar --skip-download --start 2012-01-01 --size 300 --watchlist 450`"
        in str(caught.value)
    )

    # A cache that does not record them: the reader is told to repeat them.
    (directory / store.META_FILE).write_text(json.dumps({"source": "Sharadar"}))
    with pytest.raises(BackendError, match="unfinished version of the loader") as caught:
        load_backend()
    said = str(caught.value)
    assert "with the --start, --size and --watchlist the cache was built with" in said
    assert "--size None" not in said
