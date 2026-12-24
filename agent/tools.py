"""The research tools the LLM calls, served as an in-process MCP server.

Each handler is a thin layer: it checks the request, calls the harness, and
returns a short text result. The handlers are plain async methods so tests
can call them without Claude.
"""

from __future__ import annotations

import secrets
import threading
import traceback
from collections.abc import Awaitable, Callable
from typing import Any

import anyio
import numpy as np
from claude_agent_sdk import create_sdk_mcp_server, tool

from .blend import (
    asked_for_text,
    check_lines,
    composition_lines,
    is_blend,
    make_blend,
)
from .blendmath import (
    DEFAULT_MAX_CORRELATION,
    MAX_MEMBERS,
    MIN_MEMBERS,
    NORMALISE_CHOICES,
    SELECT_CHOICES,
    WEIGHT_CHOICES,
    parse_recipe,
)
from .book import baseline_label, is_market, rules_text
from .config import MAX_HORIZON, MCP_SERVER, MODEL_CHOICES, TARGET_CHOICES
from .interfaces import BackendError, SealedTestError
from .library import earlier_search
from .modelspec import ALLOWED_PARAMS
from .noise import luck_allowance
from .paired import lead_test, typical_lead_error
from .periods import summary_lines
from .research_log import RunRecord, latest_baseline, on_data, ranked, summarize
from .runner import UNIVERSE_COLUMN, hide_tickers
from .session import Session
from .strategy_check import StrategyError
from .traderules import apply_rules, book_lines, same_scores_lines
from .traderules import schema as trade_rules_schema
from .training import (
    MAX_SMOOTH_HALFLIFE,
    RequestError,
    TrainRequest,
    evaluate_run,
    prediction_similarity,
    train,
)

MAX_NOTE_CHARS = 2000
VERDICTS = ("supported", "refuted", "inconclusive")
MAX_PREVIEW_ROWS = 20
DOLLAR_VOLUME_COLUMN = "dollar_volume"  # as in data/store.py

LOAD_DATA_SCHEMA = {
    "type": "object",
    "properties": {
        "start": {"type": "string", "description": "Optional first date, YYYY-MM-DD."},
        "end": {
            "type": "string",
            "description": "Optional last date, YYYY-MM-DD. Must be before the test period.",
        },
        "preview_rows": {
            "type": "integer",
            "minimum": 0,
            "maximum": MAX_PREVIEW_ROWS,
            "description": "How many of the most recent rows to show. Default 5.",
        },
    },
    "additionalProperties": False,
}

TRAIN_MODEL_SCHEMA = {
    "type": "object",
    "properties": {
        "strategy_file": {
            "type": "string",
            "description": (
                "Path of the strategy file inside the sandbox, e.g. strategies/my_idea.py."
            ),
        },
        "model": {
            "type": "string",
            "enum": list(MODEL_CHOICES),
            "description": (
                "signal = weighted average of z-scored features, no fitting (so target and "
                "horizon do not affect it). "
                "linear/ridge/lasso/elasticnet = linear models on standardised features. "
                "lightgbm = small gradient-boosted trees. mlp = small neural net. "
                "custom = use build_model(params) from the strategy file."
            ),
        },
        "params": {
            "type": "object",
            "description": "Model parameters. Omit for sensible defaults.",
        },
        "target": {
            "type": "string",
            "enum": list(TARGET_CHOICES),
            "description": (
                "What the model is fitted to: the forward return minus the same-day "
                "cross-sectional mean (xs_demean, default), its cross-sectional rank "
                "(xs_rank), or the raw forward return (raw)."
            ),
        },
        "horizon": {
            "type": "integer",
            "minimum": 1,
            "maximum": MAX_HORIZON,
            "description": "Label horizon in trading days.",
        },
        "smooth_halflife": {
            "type": "number",
            "minimum": 0,
            "maximum": MAX_SMOOTH_HALFLIFE,
            "description": (
                "Half-life in days of an exponential average applied to each ticker's "
                "scores over time. 0 (default) means none. Smoothing lowers turnover."
            ),
        },
        "hypothesis": {
            "type": "string",
            "description": "One or two sentences: what you expect and why. Recorded in the log.",
        },
    },
    "required": ["strategy_file", "model", "hypothesis"],
    "additionalProperties": False,
}

EVALUATE_SCHEMA = {
    "type": "object",
    "properties": {
        "run_id": {"type": "string", "description": "A run id returned by train_model, e.g. r003."}
    },
    "required": ["run_id"],
    "additionalProperties": False,
}

BLEND_SCHEMA = {
    "type": "object",
    "properties": {
        "members": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": MIN_MEMBERS,
            "maxItems": MAX_MEMBERS,
            "description": (
                "The pool: run ids of runs you have trained, e.g. ['r003', 'r007', 'r009']. "
                "Not blends."
            ),
        },
        "top_k": {
            "type": "integer",
            "minimum": 1,
            "description": (
                "Keep only the best k of the pool. The harness picks them again before each "
                "period, from the periods before it. Omit to keep every member."
            ),
        },
        "select_by": {
            "type": "string",
            "enum": list(SELECT_CHOICES),
            "description": (
                "With top_k, what ranks the pool: the mean of a member's Sharpe over earlier "
                "periods (mean, default), or that mean less its standard deviation across "
                "them (mean_minus_std), which prefers a member that did evenly."
            ),
        },
        "max_correlation": {
            "type": "number",
            "description": (
                "With top_k: a member whose daily returns correlate above this with one "
                f"already kept is passed over. Default {DEFAULT_MAX_CORRELATION}; 1 turns it off."
            ),
        },
        "weights": {
            "anyOf": [
                {"type": "string", "enum": list(WEIGHT_CHOICES)},
                {"type": "object", "additionalProperties": {"type": "number", "minimum": 0}},
            ],
            "description": (
                "equal (default): every kept member the same. fit: weights fitted before each "
                "period to the kept members' daily returns in earlier periods, none negative, "
                "pulled half-way to equal. Or an object giving your own weight for each "
                "member, e.g. {'r003': 2, 'r007': 1}; each needs at least half of an equal "
                "share, and a run you do not want is left out of members."
            ),
        },
        "normalise": {
            "type": "string",
            "enum": list(NORMALISE_CHOICES),
            "description": (
                "How each member's scores are put on one scale, day by day, before they are "
                "averaged: rank (default) or zscore."
            ),
        },
        "smooth_halflife": {
            "type": "number",
            "minimum": 0,
            "maximum": MAX_SMOOTH_HALFLIFE,
            "description": (
                "Half-life in days of an exponential average applied to the blended scores "
                "of each ticker. 0 (default) means none. The members keep their own smoothing."
            ),
        },
        "hypothesis": {
            "type": "string",
            "description": "One or two sentences: why these members, and what you expect.",
        },
    },
    "required": ["members", "hypothesis"],
    "additionalProperties": False,
}

READ_LOG_SCHEMA = {
    "type": "object",
    "properties": {
        "limit": {
            "type": "integer",
            "minimum": 1,
            "maximum": 100,
            "description": "How many ranked runs to show. Default 30.",
        }
    },
    "additionalProperties": False,
}

WRITE_LOG_SCHEMA = {
    "type": "object",
    "properties": {
        "note": {
            "type": "string",
            "description": "What you learned, concluded or plan next. Plain text.",
        },
        "run_id": {"type": "string", "description": "Optional run this note is about."},
        "verdict": {
            "type": "string",
            "enum": list(VERDICTS),
            "description": (
                "Optional, with run_id: did the result support the hypothesis you gave "
                "when training that run?"
            ),
        },
    },
    "required": ["note"],
    "additionalProperties": False,
}


def _result(text: str, is_error: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {"content": [{"type": "text", "text": text}]}
    if is_error:
        out["is_error"] = True
    return out


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _num(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def format_metrics(record: RunRecord) -> str:
    return (
        f"sharpe {_num(record.metric('sharpe'))}, "
        f"ic {_num(record.metric('ic'), 4)} (t {_num(record.metric('ic_tstat'), 1)}), "
        f"cagr {_pct(record.metric('cagr'))}, "
        f"max drawdown {_pct(record.metric('max_drawdown'))}, "
        f"turnover {_num(record.metric('turnover'), 1)}x per year, "
        f"sharpe before costs {_num(record.metric('sharpe_gross'))}"
    )


def _early_stopping_line(stopping: dict[str, Any]) -> str:
    """What the neural net's early stopping did, from the runner's summary of it."""
    if not stopping.get("used"):
        return f"Early stopping: not used ({stopping.get('why', 'no reason given')})."
    return (
        f"Early stopping: trained on the first {stopping.get('fit_days')} days of the fit "
        f"window and watched on its last {stopping.get('holdout_days')}, "
        f"{stopping.get('gap_days')} days apart so that no label overlaps; best epoch "
        f"{stopping.get('best_epoch')} of {stopping.get('epochs')} run. The watched days are "
        "not trained on."
    )


def dev_periods_line(session: Session) -> str:
    """The dev periods a session scores, with the window each period's model is fitted on."""
    first = session.fit_start()
    parts = [
        f"{period.start} to {period.end} (model fitted on {first} to {period.fit_end})"
        for period in session.dev_periods()
    ]
    note = session.periods_note()
    return "; ".join(parts) + (f". {note}." if note else ".")


def _fits_line(info: dict[str, Any]) -> str | None:
    """How often the model was fitted for dev, and on how much, from the runner's summary."""
    fits = [fit for fit in info.get("periods") or [] if isinstance(fit, dict)]
    if len(fits) < 2:
        return None
    sizes = ", ".join(f"up to {fit.get('fit_end')}: {fit.get('n_train_rows')} rows" for fit in fits)
    return (
        f"The model was fitted {len(fits)} times, once before each dev period, each time on "
        f"everything up to a gap before the period ({sizes}). The in-sample figures above are "
        "of the last fit."
    )


class ResearchTools:
    def __init__(self, session: Session) -> None:
        self.session = session
        # One training or evaluation at a time, even if the LLM calls in parallel.
        self._lock = threading.Lock()
        # Ticker names are never shown to the LLM. Previews use throwaway
        # labels, shuffled differently in every session.
        self._preview_seed = secrets.randbelow(2**32)

    def _budget(self) -> str:
        return "\n" + self.session.budget.status_line()

    def busy(self) -> bool:
        """Whether a training run or a scoring is in flight right now."""
        return self._lock.locked()

    async def _guarded(self, work: Callable[[], Awaitable[dict[str, Any]]]) -> dict[str, Any]:
        """Turn expected failures into error results the LLM can read."""
        try:
            return await work()
        except SealedTestError as exc:
            self.session.log.append("blocked", tool="(tool layer)", reason=str(exc), input="")
            return _result(f"Blocked: {exc}", is_error=True)
        except (RequestError, StrategyError, BackendError, ValueError, FileNotFoundError) as exc:
            return _result(f"Error: {exc}" + self._budget(), is_error=True)
        except Exception as exc:
            # A bug or a full disk must not kill the session: report it and let
            # the researcher carry on, with a trace in the log for the human.
            self.session.log.append(
                "tool_error",
                error=f"{type(exc).__name__}: {exc}",
                trace=traceback.format_exc()[-2000:],
            )
            return _result(
                f"Internal error in the harness ({type(exc).__name__}: {exc}). "
                "This is not your code's fault. Try a different step." + self._budget(),
                is_error=True,
            )

    # ------------------------------------------------------------------
    async def load_data(self, args: dict[str, Any]) -> dict[str, Any]:
        async def work() -> dict[str, Any]:
            return await anyio.to_thread.run_sync(self._describe_data, args)

        return await self._guarded(work)

    def _describe_data(self, args: dict[str, Any]) -> dict[str, Any]:
        session = self.session
        backend, splits = session.backend, session.splits
        start = backend.check_date(args.get("start"), "start")
        end = backend.check_date(args.get("end"), "end")
        prices = session.prices()
        dates = prices.index.get_level_values("date")
        mask = np.ones(len(prices), dtype=bool)
        if start is not None:
            mask &= dates >= start
        if end is not None:
            mask &= dates <= end
        view = prices[mask]
        if view.empty:
            raise ValueError("no rows match that selection")

        view_dates = view.index.get_level_values("date")
        n_tickers = view.index.get_level_values("ticker").nunique()
        daily = view["close"].groupby(level="ticker").pct_change()
        # The groups of columns the session has besides the prices (company
        # financials, company events) are described in blocks of their own below.
        groups = [
            (group, [col for col in view.columns if col in group.columns])
            for group in session.column_groups()
        ]
        added = {col for _, columns in groups for col in columns}
        price_columns = [col for col in view.columns if col not in added]
        missing = {col: int(view[col].isna().sum()) for col in price_columns}
        lines = [
            f"Source: {backend.name}",
            f"Splits: {splits.describe()}",
            f"Dev periods in this session: {dev_periods_line(session)}",
            f"This selection: {view_dates.min().date()} to {view_dates.max().date()}, "
            f"{view_dates.nunique()} trading days, {n_tickers} tickers, {len(view)} rows",
            f"Universe: {backend.universe_note(session.config.universe)}.",
            "Tickers: names are hidden. Strategy code sees opaque ids (id000, id001, ...) "
            "that are reshuffled for every strategy file, so nothing can be keyed on which "
            "company a row belongs to.",
            f"Columns: {', '.join(map(str, price_columns))} (index: date, ticker)",
            f"Missing values per column: {missing}",
            "Daily close-to-close returns: "
            f"mean {daily.mean():.5f}, std {daily.std():.4f}, "
            f"1st pct {daily.quantile(0.01):.4f}, 99th pct {daily.quantile(0.99):.4f}",
        ]
        rows = args.get("preview_rows", 5)
        rows = 5 if not isinstance(rows, int) or isinstance(rows, bool) else rows
        rows = max(0, min(MAX_PREVIEW_ROWS, rows))
        if rows:
            last_day = view[view_dates == view_dates.max()]
            hidden, _ = hide_tickers(last_day, self._preview_seed)
            lines.append(f"First {min(rows, len(hidden))} rows of the last day (ids are examples):")
            lines.append(hidden[price_columns].head(rows).round(4).to_string())
        lines.append(
            "Strategy code receives this panel (all tickers, from the first date to the end "
            "of validation) as the `prices` argument of build_features."
        )
        if UNIVERSE_COLUMN in view.columns:
            listed = view[UNIVERSE_COLUMN].astype(bool)
            per_day = listed.groupby(level="date").sum()
            lines.append(
                f"in_universe: True on the days a ticker is tradable ({listed.mean():.0%} of "
                f"these rows; {per_day.median():.0f} tickers on a typical day). A ticker's "
                "other rows are there for its history only: the harness fits models on, and "
                "scores, tradable rows only, and a ticker has no rows before it first came "
                "into view or after it stopped trading."
            )
        if DOLLAR_VOLUME_COLUMN in view.columns:
            traded = view[DOLLAR_VOLUME_COLUMN]
            if UNIVERSE_COLUMN in view.columns:
                traded = traded[view[UNIVERSE_COLUMN].astype(bool)]
            low, middle = traded.quantile(0.05), traded.median()
            costs = backend.cost_note or "the referee charges more for thinly traded stocks"
            lines.append(
                "dollar_volume: the median dollars of the stock traded per day over the year "
                "before the last month end; the same all month, known before each day. Among "
                f"tradable rows the middle one is ${middle:,.0f} and one in twenty is below "
                f"${low:,.0f}. Trading costs depend on it: {costs}."
            )
        tradable = view
        if groups and UNIVERSE_COLUMN in view.columns:
            tradable = view[view[UNIVERSE_COLUMN].astype(bool)]
        for group, columns in groups:
            filled = tradable[columns].notna().mean() if len(tradable) else {}
            label = group.spec.label
            note = f"{group.spec.note} " if group.spec.note else ""
            if group.spec.caution:
                note += f"{group.spec.caution} "
            lines.append(
                f"{label[0].upper()}{label[1:]}: {len(columns)} more columns on the same rows. "
                f"{group.rule}. Source: {group.source.rstrip('.')}. "
                f"{note}Each column, with the share of tradable rows in this "
                "selection that have a value:"
            )
            lines += [
                f"  {col}: {group.columns[col]} ({filled.get(col, 0.0):.0%})" for col in columns
            ]
        return _result("\n".join(lines))

    # ------------------------------------------------------------------
    async def train_model(self, args: dict[str, Any]) -> dict[str, Any]:
        async def work() -> dict[str, Any]:
            return await anyio.to_thread.run_sync(self._train, args)

        return await self._guarded(work)

    def _train(self, args: dict[str, Any]) -> dict[str, Any]:
        session = self.session
        request = TrainRequest(
            strategy_file=args.get("strategy_file", ""),
            model=args.get("model", ""),
            params=args.get("params") or {},
            target=args.get("target", "xs_demean"),
            horizon=args.get("horizon", session.config.horizon),
            smooth_halflife=args.get("smooth_halflife", 0.0),
            hypothesis=str(args.get("hypothesis", "")),
        )
        with self._lock:
            outcome = train(session, request)
        record = outcome.record
        if not outcome.ok or record is None:
            hint = ""
            if request.model in ALLOWED_PARAMS and "does not accept" in outcome.message:
                hint = f"\nAllowed parameters: {sorted(ALLOWED_PARAMS[request.model])}"
            return _result(outcome.message + hint + self._budget(), is_error=True)

        info = record.train
        lines = [outcome.message]
        if outcome.reused:
            if record.evaluated:
                lines.append(f"Its dev result: {format_metrics(record)}")
            else:
                lines.append(
                    f'It has not been evaluated yet: call evaluate with run_id="{record.run_id}".'
                )
            return _result("\n".join(lines) + self._budget())
        labels = (
            "nothing is fitted, so target and horizon are not used"
            if record.model == "signal"
            else f"target {record.target}, horizon {record.horizon} days"
        )
        lines += [
            f"Model: {record.model} on {record.strategy_file}; {labels}, "
            f"smoothing half-life {record.smooth_halflife:g}",
            f"Features ({info.get('n_features')}): {', '.join(info.get('features', [])[:30])}",
            f"Share missing in training, per feature: {info.get('feature_nan_frac_train')}",
            f"Training rows: {info.get('n_train_rows')} over {info.get('n_train_days')} days",
            f"In-sample rank IC against the {record.horizon}-day forward return: "
            f"{info.get('train_ic')} over {info.get('train_ic_days')} days "
            "(in-sample, on the last fit window, so it flatters the model)",
        ]
        if info.get("importance"):
            lines.append(f"Importance or coefficients: {info['importance']}")
        stopping = info.get("early_stopping")
        if isinstance(stopping, dict):
            lines.append(_early_stopping_line(stopping))
        fits = _fits_line(info)
        if fits:
            lines.append(fits)
        lines += [
            f"Dev predictions: {info.get('n_pred_rows')} scores on {info.get('pred_days')} of "
            f"{info.get('dev_days')} dev days, coverage {info.get('pred_coverage')}",
            f"Look-ahead check: {info.get('lookahead_check')}. Price-level check: "
            f"{info.get('level_check', 'not run')}",
            f'Next: call evaluate with run_id="{record.run_id}" to score it on dev.',
        ]
        return _result("\n".join(lines) + self._budget())

    # ------------------------------------------------------------------
    async def evaluate(self, args: dict[str, Any]) -> dict[str, Any]:
        async def work() -> dict[str, Any]:
            return await anyio.to_thread.run_sync(self._evaluate, args)

        return await self._guarded(work)

    def _evaluate(self, args: dict[str, Any]) -> dict[str, Any]:
        run_id = str(args.get("run_id", "")).strip()
        with self._lock:
            record, cached = evaluate_run(self.session, run_id)
        lines = self._dev_lines(record, cached)
        if is_blend(record):
            lines += check_lines(record)
        return _result("\n".join(lines) + self._budget())

    def _dev_lines(self, record: RunRecord, cached: bool) -> list[str]:
        """A run's dev result as the researcher reads it. Dev only, every line of it."""
        session = self.session
        metrics = record.metrics or {}
        splits = session.splits
        n_periods = len(session.dev_periods())
        walked = f", {n_periods} periods" if n_periods > 1 else ""
        lines = [
            f"{record.run_id} on dev ({session.dev_start()} to "
            f"{splits.dev_end}{walked}){' (already evaluated)' if cached else ''}: "
            f"{format_metrics(record)}"
        ]
        if not record.valid:
            lines.append(
                "THE REFEREE FLAGGED THIS RUN AS INVALID "
                f"(flags: {metrics.get('flags') or 'none given'}). It is excluded from the "
                "ranking. Find and fix the cause, usually look-ahead, before building on it."
            )
        for key in ("flags", "warnings"):
            if metrics.get(key) and (key == "warnings" or record.valid):
                lines.append(f"Referee {key}: {metrics[key]}")

        runs = on_data(session.log.runs(), session.data_tag())
        metric = session.config.rank_by
        order = ranked(runs, metric)
        baseline = latest_baseline(runs)
        test = None
        if record.valid:
            # Dev only, like everything else shown here.
            lines += summary_lines(
                session, record, None if record.baseline else baseline, metric, "dev"
            )
            # How the scores were traded and, buy-only, how that did against the market.
            lines += book_lines(session, record, baseline, "dev")
            lines += same_scores_lines(session, record)
        if baseline is not None and baseline.run_id != record.run_id:
            lines.append(
                f"Baseline {baseline.run_id} ({baseline_label(baseline)}): "
                f"{format_metrics(baseline)}"
            )
            # Dev only, like everything else shown here.
            test = lead_test(session, record, baseline, "dev")
            if test is not None:
                lines.append(
                    "Paired test against the baseline on the daily dev returns: Sharpe lead "
                    f"{test['lead']:+.2f}, standard error {test['se']:.2f}, t "
                    f"{test['tstat']:.2f}. Below a t of about 1.6 a lead cannot be told from "
                    "luck, and the bar rises with every configuration you try."
                )
        # The market gives every stock the same score: there is no ranking to
        # be alike. In a buy-only session the comparison is with the best run
        # the researcher trained, also while the market is still ahead of all.
        ranking = baseline is not None and not is_market(baseline)
        trained = [r for r in order if not is_market(r)][:1]
        others = {r.run_id: r for r in ([baseline] if ranking else []) + trained}
        others.pop(record.run_id, None)
        for other in others.values():
            similarity = prediction_similarity(session, record.run_id, other.run_id)
            if similarity is not None:
                label = (
                    "the baseline"
                    if other.baseline
                    else "the best run so far"
                    if ranking
                    else "the best run you have trained so far"
                )
                lines.append(
                    f"Daily rank correlation of these scores with {label} ({other.run_id}): "
                    f"{similarity:.2f}" + (" (nearly the same bet)" if similarity > 0.9 else "")
                )
        if order:
            best = order[0]
            position = next((i for i, r in enumerate(order, 1) if r.run_id == record.run_id), None)
            where = f"This run ranks {position} of {len(order)} by {metric}. " if position else ""
            lines.append(
                f"{where}Best so far: {best.run_id} ({metric} {_num(best.metric(metric))})."
            )
        # A researcher that was shown earlier research builds on its tries, so
        # they are its own. One that starts from scratch is told nothing of them.
        search = earlier_search(session, metrics.get("n_days"))
        before = search.earlier if search is not None and search.shown else 0
        # Buy-only books all move with the market, so their leads over it are
        # measured far more sharply than a Sharpe ratio on its own. One figure
        # for the search, the same in the auditor's brief and the report.
        lead_error = typical_lead_error(session, order, baseline)
        tries = sum(1 for r in order if not r.baseline)  # as the auditor counts them
        allowance = luck_allowance(tries + before, metrics.get("n_days"), lead_error)
        over = (
            "over the market"
            if lead_error is not None
            else "over the baseline or over your other runs"
        )
        luck = (
            f" With this many tries on this much data, a Sharpe lead of about {allowance:.2f} "
            f"{over} is what luck alone produces."
            if allowance
            else ""
        )
        earlier = (
            f", and {before} more in the earlier research this work builds on, over the same years"
            if before
            else ""
        )
        lines.append(
            f"{len(order)} configurations have now been scored on the same dev data{earlier}; "
            f"the more you try, the more the best one is flattered by luck.{luck}"
        )
        if session.config.shortlist:
            when = (
                "When the person ends the search (not at the end of this round)"
                if session.config.keep_going
                else "When the session ends"
            )
            lines.append(
                f"{when}, the harness takes the best {session.config.shortlist} "
                "distinct configurations that beat the baseline on dev and scores them on "
                "validation. You will not see those results."
            )
        return lines

    # ------------------------------------------------------------------
    async def blend(self, args: dict[str, Any]) -> dict[str, Any]:
        async def work() -> dict[str, Any]:
            return await anyio.to_thread.run_sync(self._blend, args)

        return await self._guarded(work)

    def _blend(self, args: dict[str, Any]) -> dict[str, Any]:
        session = self.session
        recipe = parse_recipe(args, MAX_SMOOTH_HALFLIFE)
        with self._lock:
            outcome = make_blend(session, recipe, str(args.get("hypothesis", "")))
        record = outcome.record
        if not outcome.ok or record is None:
            return _result(outcome.message + self._budget(), is_error=True)
        lines = [
            outcome.message,
            f"Asked for: {asked_for_text(record)}.",
            "Who is in it. Members and weights are settled before each period, from the "
            "periods before it, and for validation from all of dev:",
            *composition_lines(record),
            *self._dev_lines(record, cached=outcome.reused),
            *check_lines(record),
        ]
        if not outcome.reused:
            lines.append(
                "A blend is a configuration like any other: it used a training run and it "
                "counts as a try."
            )
        return _result("\n".join(lines) + self._budget())

    # ------------------------------------------------------------------
    async def trade_rules(self, args: dict[str, Any]) -> dict[str, Any]:
        async def work() -> dict[str, Any]:
            return await anyio.to_thread.run_sync(self._trade_rules, args)

        return await self._guarded(work)

    def _trade_rules(self, args: dict[str, Any]) -> dict[str, Any]:
        session = self.session
        run_id = str(args.get("run_id", "")).strip()
        with self._lock:
            outcome = apply_rules(session, run_id, args, str(args.get("hypothesis", "")))
        record = outcome.record
        if not outcome.ok or record is None:
            return _result(outcome.message + self._budget(), is_error=True)
        lines = [
            outcome.message,
            f"Its rules: {rules_text(session.config.book, record.trade_rules)}.",
            *self._dev_lines(record, cached=outcome.reused),
        ]
        if record.blend is not None:
            # Made from a blend: how it stands against the members under these rules.
            lines += check_lines(record)
        if not outcome.reused:
            lines.append(
                "Other trade rules are a configuration like any other: this used a training "
                "run and it counts as a try."
            )
        return _result("\n".join(lines) + self._budget())

    # ------------------------------------------------------------------
    async def read_research_log(self, args: dict[str, Any]) -> dict[str, Any]:
        async def work() -> dict[str, Any]:
            limit = args.get("limit", 30)
            limit = (
                30
                if not isinstance(limit, int) or isinstance(limit, bool)
                else max(1, min(100, limit))
            )
            session = self.session
            text = summarize(session.log, session.config.rank_by, limit, session.data_tag())
            return _result(text + self._budget())

        return await self._guarded(work)

    async def write_research_log(self, args: dict[str, Any]) -> dict[str, Any]:
        async def work() -> dict[str, Any]:
            note = str(args.get("note", "")).strip()
            if not note:
                raise ValueError("note must not be empty")
            fields: dict[str, Any] = {"text": note[:MAX_NOTE_CHARS]}
            run_id = args.get("run_id")
            if run_id:
                fields["run_id"] = str(run_id)[:20]
            verdict = args.get("verdict")
            if verdict is not None:
                if verdict not in VERDICTS:
                    raise ValueError(f"verdict must be one of {', '.join(VERDICTS)}")
                if not run_id:
                    raise ValueError("a verdict needs the run_id it is about")
                fields["verdict"] = verdict
            self.session.log.append("note", **fields)
            cut = " (truncated to 2000 characters)" if len(note) > MAX_NOTE_CHARS else ""
            return _result(f"Noted{cut}.")

        return await self._guarded(work)


def build_server(session: Session):
    """Create the in-process MCP server and return (server config, tools object)."""
    tools = ResearchTools(session)
    splits = session.splits

    definitions = [
        tool(
            "load_data",
            "Describe the price data you can use: date range, tickers, columns, missing "
            "values, return statistics and a few rows. It does not return the full panel; "
            "your strategy code receives that as an argument. Ticker names are hidden. "
            f"Data stops at the end of validation ({splits.validation_end}); the test "
            "period is sealed.",
            LOAD_DATA_SCHEMA,
        )(tools.load_data),
        tool(
            "train_model",
            "Train one configuration: run build_features from a strategy file in the "
            "sandbox, check it for look-ahead and for use of price levels, then walk through "
            f"dev ({session.dev_start()} to {splits.dev_end}) period by period: before each "
            "period the chosen model is fitted on everything from "
            f"{session.fit_start()} up to a gap before the period, and that model makes the "
            "scores of that period. Uses one training run from the budget. Returns a run_id "
            "plus in-sample diagnostics; call evaluate for the dev result.",
            TRAIN_MODEL_SCHEMA,
        )(tools.train_model),
        tool(
            "evaluate",
            "Score a trained run on the dev window with the referee's backtest and return "
            "IC, Sharpe, CAGR, max drawdown and turnover after costs, for the whole of dev "
            "and for each of its periods. Dev only: validation "
            "is scored by the harness for a shortlist when the session ends, and the test "
            "split cannot be scored from here at all.",
            EVALUATE_SCHEMA,
        )(tools.evaluate),
        tool(
            "blend",
            "Combine trained runs into one: their stored dev scores are put on one scale day "
            "by day and averaged, and the result is scored on dev like any run. You name the "
            "pool and how to combine it (all or the best top_k, equal, fitted or your own "
            "weights, the smoothing). Whatever depends on results is settled by the harness "
            "before each period from earlier periods only. Two checks on the last dev period "
            "follow: a recipe that is not ahead of the plain mean of its pool there is "
            "replaced by the plain mean, and a blend that is not ahead of its best member "
            "there takes no place on the shortlist. Uses one training run from the budget "
            f"and counts as a try. Needs {MIN_MEMBERS} to {MAX_MEMBERS} members.",
            BLEND_SCHEMA,
        )(tools.blend),
        tool(
            "trade_rules",
            "Trade the stored scores of a trained run by other rules, and score the result on "
            "dev: which share of the ranking is held, how the money is spread over it, and "
            "how readily the book is changed. Nothing is trained; the result is a new run "
            f"with a run_id of its own. A run starts with the standard rules "
            f"({rules_text(session.config.book, None)}). Settings you leave out keep their "
            "standard value. Uses one training run from the budget and counts as a try."
            + (
                # Said where the tool is described, so that no call is spent finding out.
                " NOT AVAILABLE IN THIS SESSION: it ranks by ic, which is a property of the "
                "scores and the same under any trade rules, so the tool refuses every call."
                if session.config.rank_by == "ic"
                else ""
            ),
            trade_rules_schema(session.config.book),
        )(tools.trade_rules),
        tool(
            "read_research_log",
            "Read the research log: every configuration tried so far (including in earlier "
            "sessions) ranked by dev result, failures, and your notes. Read it "
            "before deciding what to try.",
            READ_LOG_SCHEMA,
        )(tools.read_research_log),
        tool(
            "write_research_log",
            "Add a note to the research log: what a result taught you, a conclusion, or "
            "the plan. Runs and scores are recorded automatically; notes are for reasoning.",
            WRITE_LOG_SCHEMA,
        )(tools.write_research_log),
    ]
    server = create_sdk_mcp_server(name=MCP_SERVER, version="0.1.0", tools=definitions)
    return server, tools
