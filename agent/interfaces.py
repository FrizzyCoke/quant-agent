"""The place that knows the shape of the data layer and the referee.

Everything in the agent that loads prices or scores predictions goes through
:class:`Backend`, so if ``data.loader`` or ``referee.evaluate`` change, this is
the file to edit. (Two modules use other parts of the referee directly, neither
of which loads or scores anything: ``agent.runner`` its replay check, and
``agent.paired`` the saved daily returns and the tests in
``referee.significance``.)

What it relies on:

* ``data.loader.load_prices(tickers=None, start=None, end=None)`` returns a
  DataFrame indexed by (date, ticker) with at least a ``close`` column, and
  refuses dates in the sealed test period.
* ``referee.evaluate.evaluate(predictions, split=...)`` takes a Series of
  scores indexed by (date, ticker), higher is better, and returns a flat dict
  of metrics including ``valid`` and ``flags``. It accepts ``"dev"`` and
  ``"validation"``. Given ``returns_path=...`` it also saves the daily returns
  behind the metrics there, for ``referee.evaluate.read_daily_returns``.
  Given ``rules=...`` (trade rules, see ``referee.portfolio``) it builds the
  book those describe instead of its own, and the result has ``rules`` and
  ``book``.
* ``referee.splits`` exports ``TEST_START`` and ``get_split_dates()``, whose
  result has the keys ``train``, ``fit``, ``dev`` and ``validation``, and
  ``get_walk_forward()``, which lists the periods of ``dev`` and of
  ``validation`` with the end of the window each period's model is fitted on.
  ``evaluate(..., split="dev", start=...)`` scores dev from a later period on,
  and every result has a ``periods`` list with the result of each period.
* ``data.store.data_dir()`` is where the price cache lives, and
  ``data.seal.UNSEAL_ENV_VAR`` names the variable that opens the test period.
* ``data.universe.in_group(ticker, group)`` says whether a ticker is one of
  the ``"stocks"`` or one of the ``"etfs"``, and ``data.universe.ASSET_GROUPS``
  lists those two names.
* A cache whose stock list changes over time has an ``in_universe`` column in
  its prices (``data.store.UNIVERSE_COLUMN``) and says so in ``meta.json``,
  read with ``data.store.read_meta()``: ``kind`` is ``"point_in_time"`` and
  ``universe_note`` describes the list in a sentence.
* A cache whose prices have a ``dollar_volume`` column
  (``data.store.has_dollar_volume()``) is scored with a trading cost per
  stock, and ``referee.costs.describe()`` gives the rule in one sentence.
  Without the column every trade costs the same.
* A cache may hold more tables with one row per price row: company financials
  and company events (``agent.column_groups`` lists them). For the
  financials, ``data.store.has_fundamentals()`` says whether the cache has
  them, ``data.loader.load_fundamentals`` takes the arguments of
  ``load_prices`` and returns a float table on the same (date, ticker) rows,
  and ``data.fundamentals`` has ``COLUMNS`` (name to meaning) and ``RULE``
  (one sentence on when a report reaches a row). ``meta.json`` names their
  source under ``fundamentals``. The events are the same with ``events`` in
  place of ``fundamentals``.
* For daily predictions only (``agent.predict``): ``data.loader.load_recent(
  table, tickers=None, start=None)`` returns a cached table (``"prices"`` or
  the name of a group) up to its latest day, test period included, and
  ``referee.splits.live_period(day)`` says which window the model that makes
  the scores of a day after validation is fitted on. Neither scores anything.
* For messages only: ``data.sharadar.rebuild_command(meta)`` gives the command
  that builds a Sharadar cache again with the stock list ``meta.json`` records.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

# One exception class for "that is the sealed test period", shared with the
# data layer, so a refusal from either side is handled the same way.
from data.seal import SealedTestError
from data.store import DATA_DIR_ENV_VAR

from .column_groups import SPECS, GroupSpec
from .config import (
    COLUMN_GROUPS,
    DEFAULT_UNIVERSE,
    UNIVERSE_CHOICES,
    UNIVERSE_NOTES,
    Period,
    Splits,
)


class BackendError(RuntimeError):
    """The data layer or referee is missing or returned something unexpected."""


def validate_prices(prices: Any) -> pd.DataFrame:
    """Check the price panel has the agreed shape and return it sorted."""
    if not isinstance(prices, pd.DataFrame):
        raise BackendError(f"load_prices returned {type(prices).__name__}, expected a DataFrame")
    index = prices.index
    if not isinstance(index, pd.MultiIndex) or list(index.names) != ["date", "ticker"]:
        raise BackendError("load_prices must return a MultiIndex named (date, ticker)")
    if "close" not in prices.columns:
        raise BackendError("load_prices must return a 'close' column")
    if not pd.api.types.is_datetime64_any_dtype(index.levels[0]):
        raise BackendError("the date level of the price index must be datetime64")
    if index.has_duplicates:
        raise BackendError("the price index has duplicate (date, ticker) rows")
    return prices.sort_index()


def _clean_metric(value: Any) -> Any:
    """Turn numpy scalars into plain Python values so metrics serialise as JSON."""
    if isinstance(value, (list, tuple)):
        return [_clean_metric(v) for v in value]
    if isinstance(value, dict):  # the result of one period
        return {str(key): _clean_metric(v) for key, v in value.items()}
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except (ValueError, AttributeError):
            return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)


def _every_ticker_is_a_stock(ticker: str, group: str) -> bool:
    return group == "stocks"


@dataclass(frozen=True)
class ColumnGroup:
    """A group of columns the cache has, ready to be joined to the prices.

    The loader takes the arguments of ``load_fn`` of the backend and returns
    a table on the same rows. ``columns`` maps each column to its meaning and
    ``rule`` says, in a sentence, what keeps them free of look-ahead.
    """

    spec: GroupSpec
    load_fn: Callable[..., pd.DataFrame]
    source: str
    columns: dict[str, str]
    rule: str


@dataclass
class Backend:
    """Sealed-test-safe access to prices and to the referee."""

    name: str
    synthetic: bool
    splits: Splits
    load_fn: Callable[..., pd.DataFrame]
    evaluate_fn: Callable[..., dict[str, Any]]
    protected_dirs: list[Path] = field(default_factory=list)
    # (ticker, "stocks" or "etfs") -> whether the ticker is one of those.
    in_group_fn: Callable[[str, str], bool] = _every_ticker_is_a_stock
    # Set when the stock list changes over time: one sentence on how the list
    # is made. The prices then have an ``in_universe`` column. Empty for a
    # fixed list.
    changing_list: str = ""
    # Set when the prices have a ``dollar_volume`` column and the referee
    # therefore charges a trading cost per stock: the rule in one sentence.
    # Empty when every trade costs the same.
    cost_note: str = ""
    # The groups of columns the data has besides the prices, by the name of
    # their switch (``agent.column_groups``). A session reads one only when
    # it asks for it.
    groups: dict[str, ColumnGroup] = field(default_factory=dict)
    # For daily predictions only (``agent.predict``): reads a cached table up
    # to its latest day, test period included, as inputs; and says which
    # walk-forward period a day after validation falls in. None when the data
    # layer or the referee has no such function.
    recent_fn: Callable[..., pd.DataFrame] | None = None
    live_period_fn: Callable[[Any], dict[str, Any]] | None = None

    @property
    def has_fundamentals(self) -> bool:
        return "fundamentals" in self.groups

    @property
    def fundamentals_source(self) -> str:
        return self.groups["fundamentals"].source if self.has_fundamentals else ""

    def _how_to_build(self, spec: GroupSpec, *, again: bool) -> str:
        """How a group's table gets into the cache this backend reads, as a sentence.

        ``again`` when the cache has the table, built for other prices. A
        backend for daily predictions reads the cache its own update fills
        (``data/live/cache``), and the commands of the research cache would
        act on the wrong one, so it names the update instead.
        """
        if self.recent_fn is not None:
            return (
                "The --update of agent.predict builds them with the prices it downloads, into "
                "the cache the predictions are made from: run `python -m agent.predict "
                "--workdir <workdir> --update` again. (For a cache you named with --data-dir, "
                f"which --update does not touch: `{spec.rebuild if again else spec.build}` with "
                f"{DATA_DIR_ENV_VAR} set to that folder.)"
            )
        if again:
            return f"Build them again: `{spec.rebuild}`."
        return f"They are built from {spec.built_from}: `{spec.build}`."

    def active_groups(self, keys) -> list[ColumnGroup]:
        """The groups named in ``keys`` that the data has, in the fixed order."""
        wanted = set(keys)
        return [self.groups[key] for key in COLUMN_GROUPS if key in wanted and key in self.groups]

    def universe_note(self, universe: str) -> str:
        """What a session on ``universe`` ranks, for the prompt, the tools and the report."""
        note = UNIVERSE_NOTES[universe]
        return f"{note}. {self.changing_list}" if self.changing_list else note

    def check_date(self, value: str | None, what: str) -> pd.Timestamp | None:
        """Parse a user-supplied date and refuse anything in the test period."""
        if value is None:
            return None
        try:
            stamp = pd.Timestamp(value)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{what} is not a valid date: {value!r}") from exc
        if pd.isna(stamp):
            raise ValueError(f"{what} is not a valid date: {value!r}")
        if stamp >= pd.Timestamp(self.splits.test_start):
            raise SealedTestError(
                f"{what}={value} is in the sealed test period, "
                f"which starts {self.splits.test_start}"
            )
        return stamp

    def load_prices(
        self,
        tickers: list[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        universe: str = DEFAULT_UNIVERSE,
        groups: tuple[str, ...] = (),
    ) -> pd.DataFrame:
        """Prices of one universe up to the end of validation. Never returns test-period rows.

        ``universe`` is ``"stocks"`` or ``"etfs"``. The panel holds tickers of
        that kind only, so everything built on it (features, scores, the
        referee's long-short book) ranks stocks against stocks or ETFs
        against ETFs, never one against the other. ``tickers`` narrows the
        universe further; naming a ticker of the other kind is an error.

        ``groups`` names the groups of columns to add (``"fundamentals"``,
        ``"events"``, ``"announcements"``): the panel then has them as further columns, on the
        same rows, in the fixed order of ``COLUMN_GROUPS``. Without, it is
        exactly the price panel: nothing else is read.
        """
        if universe not in UNIVERSE_CHOICES:
            raise ValueError(f"universe must be one of {UNIVERSE_CHOICES}, got {universe!r}")
        self.check_date(start, "start")
        self.check_date(end, "end")
        last = pd.Timestamp(self.splits.validation_end)
        end_stamp = min(pd.Timestamp(end), last) if end is not None else last
        prices = self.load_fn(tickers=tickers, start=start, end=end_stamp.date().isoformat())
        prices = validate_prices(prices)
        # Belt and braces: cut again here in case the loader returned more.
        dates = prices.index.get_level_values("date")
        prices = prices[dates <= end_stamp]

        names = prices.index.get_level_values("ticker")
        member = {ticker: bool(self.in_group_fn(ticker, universe)) for ticker in names.unique()}
        outside = sorted(ticker for ticker, inside in member.items() if not inside)
        if tickers is not None and outside:
            raise ValueError(
                f"{outside} are not {universe}. A session ranks stocks or ETFs, not a mix "
                "of the two: drop them from --tickers, or choose the other --universe."
            )
        if outside and len(outside) == len(member):
            raise BackendError(f"the price data holds no {universe}")
        prices = prices[names.isin([ticker for ticker, inside in member.items() if inside])]
        unknown = sorted(set(groups) - set(COLUMN_GROUPS))
        if unknown:
            raise ValueError(f"groups must be among {COLUMN_GROUPS}, got {unknown}")
        for key in COLUMN_GROUPS:
            if key in groups:
                prices = self._with_group(key, prices, tickers, start, end_stamp)
        return prices

    def _with_group(
        self,
        key: str,
        prices: pd.DataFrame,
        tickers: list[str] | None,
        start: str | None,
        end: pd.Timestamp,
    ) -> pd.DataFrame:
        """``prices`` with one group's columns of the same rows as further columns."""
        spec = SPECS[key]
        group = self.groups.get(key)
        if group is None:
            raise BackendError(
                f"this session asks for {spec.label} (--{key}, {key} = true in the settings "
                f"file, or the workspace's earlier session had them), and the price cache has "
                f"none. {self._how_to_build(spec, again=False)} Or run without them (--no-{key})."
            )
        table = group.load_fn(tickers=tickers, start=start, end=end.date().isoformat())
        if not isinstance(table, pd.DataFrame) or list(table.index.names) != ["date", "ticker"]:
            raise BackendError(f"{spec.load} must return a frame indexed by (date, ticker)")
        dates = table.index.get_level_values("date")
        table = table[dates <= end]  # belt and braces, as for the prices
        clash = sorted(set(map(str, table.columns)) & set(map(str, prices.columns)))
        if clash:
            raise BackendError(f"the {spec.label} repeat columns already in the panel: {clash}")
        # The table is built for one set of prices, row for row. A price row
        # without one means it belongs to other prices; joining anyway would
        # fill the gap with missing values and hide that.
        if not prices.index.isin(table.index).all():
            raise BackendError(
                f"the {spec.label} in the cache were built for other prices than the ones in "
                f"it now. {self._how_to_build(spec, again=True)}"
            )
        return prices.join(table.reindex(prices.index))

    def load_recent_prices(
        self,
        tickers: list[str] | None = None,
        start: str | None = None,
        universe: str = DEFAULT_UNIVERSE,
        groups: tuple[str, ...] = (),
    ) -> pd.DataFrame:
        """The panel of ``load_prices`` carried on to the latest day in the cache.

        The rows after validation lie in the sealed test period. They are
        returned here as inputs for a prediction and for nothing else: to
        build the features of the latest day, and to fit the model again
        when its turn comes. Nothing that calls this may score a prediction
        on them; this class still has no way to (``evaluate`` and ``window``
        refuse the test split). Only ``agent.predict`` calls it, and every
        read of a sealed file is written to the cache's access log.
        """
        if self.recent_fn is None:
            raise BackendError(
                "this backend was not given the data layer's load_recent, which only daily "
                "predictions (agent.predict) read the latest prices with"
            )
        if universe not in UNIVERSE_CHOICES:
            raise ValueError(f"universe must be one of {UNIVERSE_CHOICES}, got {universe!r}")
        self.check_date(start, "start")
        unknown = sorted(set(groups) - set(COLUMN_GROUPS))
        if unknown:
            raise ValueError(f"groups must be among {COLUMN_GROUPS}, got {unknown}")
        prices = validate_prices(self.recent_fn("prices", tickers=tickers, start=start))
        names = prices.index.get_level_values("ticker")
        member = {ticker: bool(self.in_group_fn(ticker, universe)) for ticker in names.unique()}
        outside = sorted(ticker for ticker, inside in member.items() if not inside)
        if tickers is not None and outside:
            raise ValueError(f"{outside} are not {universe}")
        if outside and len(outside) == len(member):
            raise BackendError(f"the price data holds no {universe}")
        prices = prices[names.isin([ticker for ticker, inside in member.items() if inside])]
        for key in COLUMN_GROUPS:
            if key not in groups:
                continue
            spec = SPECS[key]
            if key not in self.groups:
                raise BackendError(
                    f"the model that is followed reads the {spec.label}, and the price cache "
                    "the predictions are made from has none. "
                    f"{self._how_to_build(spec, again=False)}"
                )
            table = self.recent_fn(key, tickers=tickers, start=start)
            if not isinstance(table, pd.DataFrame) or list(table.index.names) != ["date", "ticker"]:
                raise BackendError(f"the {spec.label} must be a frame indexed by (date, ticker)")
            clash = sorted(set(map(str, table.columns)) & set(map(str, prices.columns)))
            if clash:
                raise BackendError(f"the {spec.label} repeat columns already in the panel: {clash}")
            if not prices.index.isin(table.index).all():
                raise BackendError(
                    f"the {spec.label} in the cache were built for other prices than the ones in "
                    f"it now. {self._how_to_build(spec, again=True)}"
                )
            prices = prices.join(table.reindex(prices.index))
        return prices

    def live_period(self, day: Any) -> Period:
        """The walk-forward period a day after validation falls in, as ``Period``.

        The model that makes the scores of ``day`` is fitted on everything up
        to its ``fit_end``. For daily predictions; nothing is scored there.
        """
        if self.live_period_fn is None:
            raise BackendError(
                "the referee's splits have no live_period, which says what a model that is "
                "followed day by day is fitted on"
            )
        try:
            part = self.live_period_fn(day)
            return Period(_iso(part["fit_end"]), _iso(part["start"]), _iso(part["end"]))
        except (KeyError, TypeError) as exc:
            raise BackendError(f"referee.splits.live_period is not as expected: {exc!r}") from exc

    def window(self, split: str) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Inclusive bounds of the two windows this backend can score."""
        if split == "dev":
            return pd.Timestamp(self.splits.dev_start), pd.Timestamp(self.splits.dev_end)
        if split == "validation":
            return (
                pd.Timestamp(self.splits.validation_start),
                pd.Timestamp(self.splits.validation_end),
            )
        if split == "test":
            raise SealedTestError("the test split is sealed and cannot be scored from here")
        raise ValueError(f"split must be 'dev' or 'validation', got {split!r}")

    def evaluate(
        self,
        predictions: pd.Series,
        split: str,
        returns_path: Path | None = None,
        start: str | None = None,
        rules: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Score predictions on dev or on validation. There is no other split here.

        The agent's own tools only ever ask for dev. Validation is scored by
        the harness, for the shortlist, when a session ends. With
        ``returns_path`` the referee also saves the daily returns there.

        ``start`` is for dev only: the first day of the first dev period the
        session can use, when its prices begin too late for the earlier ones
        (``Session.dev_periods``). Validation is always scored whole.

        ``rules`` are the trade rules that turn the scores into positions
        (``referee/portfolio.py``). Without them the referee builds its own
        long-short book. A backend has no book of its own: the session that
        asks says which rules a run is scored with (``Session.rules_for``).
        """
        first, end = self.window(split)
        later = start is not None and pd.Timestamp(start) != first
        if later and split != "dev":
            raise ValueError("only dev may be scored from a later start")
        if later and pd.Timestamp(start) not in [
            pd.Timestamp(p.start) for p in self.splits.dev_periods
        ]:
            raise ValueError(f"{start} is not the first day of a dev period")
        if later:
            first = pd.Timestamp(start)
        if not isinstance(predictions, pd.Series):
            raise TypeError("predictions must be a Series indexed by (date, ticker)")
        dates = predictions.index.get_level_values("date")
        predictions = predictions[(dates >= first) & (dates <= end)]
        if predictions.empty:
            raise BackendError(f"no predictions fall inside the {split} window")
        extra: dict[str, Any] = {} if returns_path is None else {"returns_path": returns_path}
        if later:
            extra["start"] = first
        if rules is not None:
            extra["rules"] = rules
        raw = self.evaluate_fn(predictions.rename("score"), split=split, **extra)
        if not isinstance(raw, dict):
            raise BackendError(f"evaluate returned {type(raw).__name__}, expected a dict")
        return {str(key).lower(): _clean_metric(value) for key, value in raw.items()}


def _iso(value: Any) -> str:
    return pd.Timestamp(value).date().isoformat()


def _periods(referee_splits: Any, split: str) -> tuple[Period, ...]:
    """The walk-forward periods of ``split`` as the referee states them.

    Empty for a referee that does not walk through its splits, which
    ``Splits`` reads as one period.
    """
    listed = getattr(referee_splits, "get_walk_forward", None)
    if not callable(listed):
        return ()
    return tuple(
        Period(_iso(part["fit_end"]), _iso(part["start"]), _iso(part["end"]))
        for part in listed()[split]
    )


def read_splits(referee_splits: Any = None) -> Splits:
    """The referee's period boundaries, as the agent uses them."""
    try:
        if referee_splits is None:
            import referee.splits as referee_splits
        dates = referee_splits.get_split_dates()
        if dates["fit"][0] != dates["train"][0] or dates["dev"][1] != dates["train"][1]:
            raise ValueError("fit and dev are expected to be the two parts of train")
        return Splits(
            train_start=_iso(dates["train"][0]),
            fit_end=_iso(dates["fit"][1]),
            dev_start=_iso(dates["dev"][0]),
            train_end=_iso(dates["train"][1]),
            validation_start=_iso(dates["validation"][0]),
            validation_end=_iso(dates["validation"][1]),
            test_start=_iso(referee_splits.TEST_START),
            dev_periods=_periods(referee_splits, "dev"),
            validation_periods=_periods(referee_splits, "validation"),
        )
    except (ImportError, AttributeError, KeyError, IndexError, TypeError, ValueError) as exc:
        raise BackendError(f"referee.splits does not look as expected: {exc!r}") from exc


def _rebuild_hint(store: Any) -> str:
    """The command that builds the price cache again, with the stock list it has.

    Without --start, --size and --watchlist the loader builds its default
    list, which for a cache made with other values is another set of stocks.
    The cache records its own in meta.json; when it does not, the reader is
    told to repeat them.
    """
    try:
        import data.sharadar as sharadar

        meta = store.read_meta()
        recorded = [meta.get(name) for name in ("start", "universe_size", "watchlist_size")]
        if all(value is not None for value in recorded):
            return str(sharadar.rebuild_command(meta))
    except (ImportError, AttributeError, OSError, ValueError):
        pass
    return (
        "`python -m data.sharadar --skip-download`, with the --start, --size and --watchlist "
        "the cache was built with (it does not record them; left out, the loader builds its "
        "default list, which may be another set of stocks)"
    )


def load_backend(demo_cache: Path | None = None, *, with_recent: bool = False) -> Backend:
    """Wire up the data layer and the referee.

    With ``demo_cache`` set, simulated prices are written there and the data
    layer is pointed at them for this process. The loader and the referee are
    the real ones either way.

    ``with_recent`` is for ``agent.predict`` alone: it gives the backend the
    function that reads prices up to the latest day, test period included, as
    inputs for a prediction. A research session's backend does not have it.
    """
    try:
        import importlib

        import data.loader as loader
        import data.seal as seal
        import data.store as store
        import data.universe as universe
        import referee.costs as referee_costs
        import referee.evaluate as referee_evaluate
        import referee.splits as referee_splits
    except ImportError as exc:
        raise BackendError(
            f"The data layer and referee are not importable ({exc}). Run from the repository root."
        ) from exc

    # The agent must never run with the test period open. The seal is lifted by
    # an environment variable; refuse to start if it is set.
    unseal_var = getattr(seal, "UNSEAL_ENV_VAR", "QUANT_UNSEAL_TEST")
    if os.environ.get(unseal_var):
        raise BackendError(
            f"{unseal_var} is set, which opens the sealed test period. The research agent "
            "does not run that way. Unset it and start again."
        )

    if demo_cache is not None:
        from .demo_data import write_demo_cache

        os.environ[store.DATA_DIR_ENV_VAR] = str(write_demo_cache(demo_cache))

    splits = read_splits(referee_splits)

    groups = getattr(universe, "ASSET_GROUPS", None)
    if not callable(getattr(universe, "in_group", None)) or set(groups or ()) != set(
        UNIVERSE_CHOICES
    ):
        raise BackendError(
            "data.universe does not look as expected: it should have in_group(ticker, group) "
            f"and ASSET_GROUPS = {UNIVERSE_CHOICES}"
        )

    changing_list = ""
    if demo_cache is None:
        meta = store.read_meta() if callable(getattr(store, "read_meta", None)) else {}
        if meta.get("kind") == "point_in_time":
            changing_list = str(meta.get("universe_note") or "The tradable list changes over time")

    cost_note = ""
    if store.has_dollar_volume():
        if not store.volume_matches_prices():
            raise BackendError(
                "The price cache has a `dollar_volume` column but does not say that its volume "
                "goes with its prices, so it was built by an unfinished version of the loader: "
                "on it, close * volume / dollar_volume shows which stocks paid dividends later. "
                f"Build it again from the files you have: {_rebuild_hint(store)}."
            )
        cost_note = str(referee_costs.describe())

    # The groups of columns the cache has besides the prices. Each is read
    # only by a session that asks for it.
    groups: dict[str, ColumnGroup] = {}
    for key, spec in SPECS.items():
        has = getattr(store, spec.has, None)
        if not callable(has) or not has():
            continue
        if demo_cache is not None:
            source = spec.demo_source
        else:
            recorded = store.read_meta().get(key)
            source = str((recorded if isinstance(recorded, dict) else {}).get("source") or "")
        try:
            described = importlib.import_module(spec.module)
            groups[key] = ColumnGroup(
                spec=spec,
                load_fn=getattr(loader, spec.load),
                source=source or spec.default_source,
                columns=dict(described.COLUMNS),
                rule=str(described.RULE),
            )
        except (ImportError, AttributeError) as exc:
            raise BackendError(
                f"the data layer's side of the {spec.label} does not look as expected: {exc!r}"
            ) from exc

    # Places strategy code must never read: the price cache (which holds the
    # sealed test file) and the referee's own code and logs.
    protected = [Path(store.data_dir()).resolve()]
    for module in (loader, referee_evaluate):
        module_file = getattr(module, "__file__", None)
        if module_file:
            protected.append(Path(module_file).resolve().parent)
    return Backend(
        name="simulated demo prices (not real market data)"
        if demo_cache is not None
        else f"price cache at {store.data_dir()}",
        synthetic=demo_cache is not None,
        splits=splits,
        load_fn=loader.load_prices,
        evaluate_fn=referee_evaluate.evaluate,
        protected_dirs=protected,
        in_group_fn=universe.in_group,
        changing_list=changing_list,
        cost_note=cost_note,
        groups=groups,
        recent_fn=getattr(loader, "load_recent", None) if with_recent else None,
        live_period_fn=getattr(referee_splits, "live_period", None),
    )
