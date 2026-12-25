"""A page of charts for the human: what every workspace tried, and how it held up.

    python -m agent.dashboard                       # every workspace under runs/
    python -m agent.dashboard runs/real1 runs/fresh1
    python -m agent.dashboard --out somewhere/else.html --no-open

Writes one HTML file, ``dashboard.html`` in the current directory unless
``--out`` says otherwise, and opens it in the browser. The file stands on its
own: no server, no internet, nothing to install. It shows, for each workspace,
how $1 would have grown in every scored strategy next to the baseline (the
market in a buy-only study, 12-1 momentum in a long-short one), the falls on
the way, the dev result next to the validation result,
and all workspaces side by side.

Nothing here scores anything. No price is loaded and the referee is never
called, so making the page is not a look at any split. Every number comes
from a workspace's research log and from the daily returns the referee saved
when it scored a run (``state/returns/``). That also means the page can show
a workspace whose data has since been replaced in the price cache.

The page is for the human and holds validation results. The researcher must
never read them, so the file is refused inside a workspace's sandbox (the
only place the researcher's file tools reach) and inside the library (which
``--recall`` copies from). Nothing is written into any workspace, and nothing
is filed in the library. The daily returns in the page are derived from the
price data, which may be licensed for personal use only: keep the file on
your own machine. It is in .gitignore.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import webbrowser
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config as config_module
from .audit import CHECKS, check_result, noise_check, overall_verdict
from .book import baseline_label
from .budget import BudgetTracker
from .config import RANK_METRICS, AgentConfig
from .keepgoing import spend_of
from .noise import sharpe_standard_error
from .paired import best_of, lead_test, stored_returns
from .rerun import reruns_by_run
from .research_log import (
    ResearchLog,
    RunRecord,
    latest_baseline,
    on_data,
    own_rules_note,
    ranked,
)
from .session import Session
from .settings import SettingsError, find_settings, load_settings
from .training import _private_dirs

DEFAULT_OUT = Path("dashboard.html")
# Where workspaces are looked for when none is named: the folder the README's
# commands put them in, and the default workspace of ``python -m agent.run``.
DEFAULT_ROOTS = (Path("runs"), Path("agent_workspace"))
TEMPLATE = Path(__file__).with_name("dashboard_page.html")
# Where the data goes in the template, and the line that marks a file as one
# of these pages, so that ``--out`` never replaces a file of another kind.
DATA_MARK = "/*DASHBOARD_DATA*/null"
PAGE_MARK = '<meta name="generator" content="quant-agent dashboard">'

# The periods a run can have results on, in time order. The researcher sees
# the first; only the human's report, and this page, show the second.
SPLITS = ("dev", "validation")
# The metrics the page shows, as the referee names them.
METRICS = ("sharpe", "cagr", "max_drawdown", "annual_vol", "turnover", "ic", "n_days")
WORST_DROPS = 3
GROWTH_DIGITS = 5
MAX_NOTES = 20
MAX_FEATURES = 40
MAX_TEXT = 1200
_SPLITS_TEXT = re.compile(
    r"fit (\S+) to (\S+), dev (\S+) to (\S+), validation (\S+) to (\S+), test from (\S+)"
)
# The same since dev and validation are walked through in periods, with the
# model fitted again at the start of each (``Splits.describe``).
_WALKED_TEXT = re.compile(
    r"fit from (\S+); dev (\S+) to (\S+), model fitted again on ([^;]+); "
    r"validation (\S+) to (\S+), model fitted again on ([^;]+); test from (\S+)"
)


class DashboardError(ValueError):
    """The page cannot be made as asked. The message says what to do."""


# --- finding and reading workspaces ---------------------------------------------------
def is_workspace(path: Path) -> bool:
    return (path / "state" / "research_log.jsonl").is_file()


def find_workspaces(paths: list[Path]) -> list[Path]:
    """The workspaces named, and those directly inside a folder that is not one itself."""
    found: list[Path] = []
    for path in paths:
        if is_workspace(path):
            found.append(path.resolve())
        elif path.is_dir():
            found += sorted(
                child.resolve()
                for child in path.iterdir()
                if child.is_dir() and is_workspace(child)
            )
    return list(dict.fromkeys(found))


def reading_session(workdir: Path) -> Session:
    """A session that can only read a workspace's files.

    It has no backend, so it can load no prices and reach no referee. The
    functions that read the log and the stored daily returns ask for a
    session, and use nothing of it but the paths of the workspace.
    """
    config = AgentConfig(goal="(dashboard)", workdir=workdir)
    return Session(
        config=config,
        backend=None,  # type: ignore[arg-type]
        log=ResearchLog(config.log_path),
        budget=BudgetTracker(1, 1.0),
        session_id="",
    )


def label_of(workdir: Path) -> str:
    """How a workspace is called on the page: its path as typed from here, if it is below here."""
    try:
        return workdir.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return workdir.name


# --- small helpers ----------------------------------------------------------------------
def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def _text(value: Any, limit: int = MAX_TEXT) -> str:
    flat = " ".join(str(value or "").split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _day(stamp: Any) -> str:
    return pd.Timestamp(stamp).date().isoformat()


def growth_curve(returns: pd.Series) -> np.ndarray:
    """What 1 has become after each day, compounding the daily returns.

    A day that loses everything leaves nothing to compound, as in the
    referee's own figures.
    """
    return np.cumprod(np.maximum(1.0 + returns.to_numpy(dtype="float64"), 0.0))


def worst_drops(returns: pd.Series, limit: int = WORST_DROPS) -> list[dict[str, Any]]:
    """The deepest falls from a high to a later low, deepest first.

    One entry per spell below an earlier high: how deep it went, the day of
    the high it fell from, the day of the low, the day the old high was
    reached again (None if it never was within the period), and the trading
    days from high to low and from high to recovery. The curve starts at 1
    before the first day, so the deepest entry is the referee's max drawdown.
    """
    if returns.empty:
        return []
    curve = np.concatenate([[1.0], growth_curve(returns)])
    # Position 0 is the start, before any return; it is given the first day's date.
    days = [returns.index[0], *returns.index]
    high = np.maximum.accumulate(curve)
    below = curve < high
    drops: list[dict[str, Any]] = []
    position, n = 1, len(curve)
    while position < n:
        if not below[position]:
            position += 1
            continue
        start = position - 1  # the high this spell fell from
        end = position
        while end < n and below[end]:
            end += 1
        low = position + int(np.argmin(curve[position:end]))
        recovered = end < n
        drops.append(
            {
                "depth": float(curve[low] / curve[start] - 1.0),
                "from": _day(days[start]),
                "low": _day(days[low]),
                "back": _day(days[end]) if recovered else None,
                "days_down": low - start,
                "days": end - start if recovered else None,
            }
        )
        position = end
    drops.sort(key=lambda drop: drop["depth"])
    return drops[:limit]


def _metrics(record: RunRecord, split: str) -> dict[str, Any] | None:
    """The numbers of one result that the page shows, or None when there is no result."""
    raw = record.metrics if split == "dev" else record.validation
    if not raw:
        return None
    shown: dict[str, Any] = {name: record.metric(name, split) for name in METRICS}
    shown["valid"] = raw.get("valid") is not False
    shown["flags"] = [_text(flag, 300) for flag in raw.get("flags") or []]
    shown["start"], shown["end"] = raw.get("start"), raw.get("end")
    return shown


def _lead(test: dict[str, Any] | None) -> dict[str, Any] | None:
    """What the page shows of a paired test against the baseline."""
    if test is None:
        return None
    return {
        "lead": _finite(test.get("lead")),
        "t": _finite(test.get("tstat")),
        "p": _finite(test.get("p_value")),
        "low": _finite(test.get("ci_low")),
        "high": _finite(test.get("ci_high")),
    }


def _settings(record: RunRecord) -> str:
    used = record.train.get("params_used") or record.params or {}
    bits = [f"{key}={value}" for key, value in sorted(used.items())]
    if record.smooth_halflife:
        bits.append(f"smooth_halflife={record.smooth_halflife:g}")
    return _text((", ".join(bits) or "defaults") + own_rules_note(record), 300)


# --- one run ------------------------------------------------------------------------------
def _label(record: RunRecord) -> str:
    if record.blend is not None:
        return "its members' labels"  # a blend fits nothing itself
    return f"{record.target}, {record.horizon}-day horizon" if record.target else ""


def _run_entry(
    session: Session,
    record: RunRecord,
    baseline: RunRecord | None,
    rank: int | None,
    rerun: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, pd.Series]]:
    """What the page shows of one run, and its daily returns per period where they are stored."""
    if record.status == "failed":
        status = "failed"
    elif record.evaluated and not record.valid:
        status = "flagged"
    elif record.evaluated:
        status = "scored"
    else:
        status = "not scored"
    returns = {
        split: series
        for split in SPLITS
        if (series := stored_returns(session, record, split)) is not None
    }
    tests = {split: lead_test(session, record, baseline, split) for split in SPLITS}
    entry: dict[str, Any] = {
        "id": record.run_id,
        "baseline": record.baseline,
        "status": status,
        "rank": rank,
        "model": record.model,
        "strategy": Path(record.strategy_file or "").name,
        "settings": _settings(record),
        "label": _label(record),
        "hypothesis": _text(record.hypothesis),
        "features": [_text(f, 60) for f in (record.train.get("features") or [])[:MAX_FEATURES]],
        "error": _text((record.error or "").strip().splitlines()[0], 300) if record.error else "",
        "results": {split: _metrics(record, split) for split in SPLITS},
        # Without a baseline the test is of the run against zero: not a lead, so not shown as one.
        "lead": {split: _lead(tests[split]) if baseline is not None else None for split in SPLITS},
        "drops": {split: worst_drops(series) for split, series in returns.items()},
        "pick": False,
        "rerun": None,
        "noise": None,
        "verdict": None,
        "audit": None,
    }
    if rerun is not None:
        entry["rerun"] = {
            "run": _text(rerun.get("source_run"), 40),
            "workdir": _text(rerun.get("source_workdir"), 200),
        }
    if record.validated and not record.baseline:
        noise = noise_check(record, baseline, tests["validation"])
        entry["noise"] = {"state": noise.state, "label": noise.label, "text": noise.text}
        entry["verdict"] = overall_verdict(record, noise)
        if record.audited:
            checks = record.audit.get("checks") or {}
            entry["audit"] = {
                "model": _text(record.audit.get("model"), 60),
                "checks": {
                    name: {
                        "result": check_result(record, name),
                        "why": _text((checks.get(name) or {}).get("why")),
                    }
                    for name in CHECKS
                },
                "summary": _text(record.audit.get("summary")),
            }
    return entry, returns


# --- one study: a workspace's runs on one dataset -----------------------------------------
def _sessions(events: list[dict[str, Any]], ids: set[str]) -> list[dict[str, Any]]:
    """The sessions that made a study's runs, oldest first, each with how it ended."""
    sessions: dict[str, dict[str, Any]] = {}
    for event in events:
        if event["kind"] != "session" or event.get("session") not in ids:
            continue
        entry = sessions.setdefault(str(event["session"]), {})
        if event.get("event") == "start":
            entry.update(
                started=event.get("ts"),
                model=_text(event.get("model"), 60),
                goal=_text(event.get("goal"), 300),
                data=event.get("data") if isinstance(event.get("data"), dict) else {},
                dataset=event.get("dataset") if isinstance(event.get("dataset"), dict) else {},
            )
        elif event.get("event") == "end":
            # The larger of the estimate and Claude Code's own total, as the
            # budget, the caps and the report count it. None when the session
            # recorded neither.
            known = any(
                _finite(event.get(key)) is not None for key in ("estimated_usd", "reported_usd")
            )
            entry.update(
                ended=event.get("ts"),
                stop_reason=_text(event.get("stop_reason"), 200),
                spent_usd=spend_of(event) if known else None,
            )
    return list(sessions.values())


def _dataset(sessions: list[dict[str, Any]], tag: str) -> dict[str, Any]:
    """What is known of the data a study ran on, from what its sessions recorded."""
    for session in reversed(sessions):
        described = session.get("dataset") or {}
        if described.get("tag") == tag:
            return {
                "universe": described.get("universe"),
                "demo": bool(described.get("demo")),
                "tickers": described.get("tickers"),
                "first": described.get("first"),
                "last": described.get("last"),
                "list": _text(described.get("list"), 300),
                "fundamentals": bool(described.get("fundamentals")),
                "events": bool(described.get("events")),
                "announcements": bool(described.get("announcements")),
                "splits": described.get("splits"),
            }
    # A log from before sessions described their data: only the settings are known.
    for session in reversed(sessions):
        data = session.get("data") or {}
        if data:
            tickers = data.get("tickers")
            return {
                "universe": data.get("universe"),
                "demo": bool(data.get("demo")),
                "tickers": len(tickers) if isinstance(tickers, list) else None,
                "first": data.get("start"),
                "fundamentals": bool(data.get("fundamentals")),
                "events": bool(data.get("events")),
                "announcements": bool(data.get("announcements")),
            }
    return {}


def _periods(dataset: dict[str, Any], entries: list[dict[str, Any]]) -> dict[str, Any]:
    """First and last day of each period: as the session recorded them, else as the results say."""
    periods: dict[str, Any] = {}
    recorded = str(dataset.get("splits") or "")
    match, walked = _SPLITS_TEXT.search(recorded), _WALKED_TEXT.search(recorded)
    if match:
        fit_start, fit_end, dev_start, dev_end, val_start, val_end, test_start = match.groups()
        periods = {
            "fit": [fit_start, fit_end],
            "dev": [dev_start, dev_end],
            "validation": [val_start, val_end],
            "test_start": test_start.rstrip(",."),
        }
    elif walked:
        fit_start, dev_start, dev_end, dev_fits, val_start, val_end, val_fits, test_start = (
            walked.groups()
        )
        # Prices that begin late lose the first dev periods: the results say
        # where dev began for this dataset.
        scored = _scored_window(entries, "dev")
        if scored and dev_start <= scored[0] <= dev_end:
            dev_start = max(day for day in [*_days(dev_fits), dev_start] if day <= scored[0])
        periods = {
            # What the first model learns from. Later ones learn from more.
            "fit": [fit_start, _day_before(dev_start)],
            "dev": [dev_start, dev_end],
            "validation": [val_start, val_end],
            "test_start": test_start.rstrip(",."),
            # The days on which the model was fitted again, on everything before.
            "refits": {
                "dev": [day for day in _days(dev_fits) if day > dev_start],
                "validation": _days(val_fits),
            },
        }
    for split in SPLITS:
        if split in periods:
            continue
        scored = _scored_window(entries, split)
        if scored:
            periods[split] = scored
    return periods


def _scored_window(entries: list[dict[str, Any]], split: str) -> list[str] | None:
    """First and last day of the first result there is on ``split``."""
    for entry in entries:
        result = entry["results"][split]
        if result and result.get("start") and result.get("end"):
            return [str(result["start"])[:10], str(result["end"])[:10]]
    return None


def _days(listed: str) -> list[str]:
    """ISO dates out of "2011-01-01, 2013-01-01"."""
    return re.findall(r"\d{4}-\d{2}-\d{2}", listed)


def _day_before(day: str) -> str:
    try:
        return (date.fromisoformat(day) - timedelta(days=1)).isoformat()
    except ValueError:
        return day


def _in_words(pick: dict[str, Any] | None, base: dict[str, Any] | None, tries: int) -> str:
    """One plain sentence on where a study stands."""
    if tries == 0:
        return "No idea has been scored here yet."
    if pick is None:
        return (
            "Nothing here has been tested on held-out data (validation). That happens when a "
            "session ends, for the ideas that beat the baseline on dev."
        )
    result = pick["results"]["validation"] or {}
    if not result.get("valid"):
        return (
            f"{pick['id']} was tested on held-out data, but the referee flagged the result. "
            "Do not use it."
        )
    sharpe = result.get("sharpe")
    scored = f"a Sharpe ratio of {sharpe:.2f}" if sharpe is not None else "no usable Sharpe ratio"
    state = (pick["noise"] or {}).get("state")
    if base is None:
        # No baseline was trained here, so the result is held against earning nothing.
        against = ". There is no baseline here to compare it with"
        verdict = {
            "clear": "That is statistically significant.",
            "within": "That is within noise.",
            "behind": "It earned nothing there.",
        }.get(state, "Whether that is above noise cannot be measured from what is stored.")
    else:
        base_sharpe = (base["results"]["validation"] or {}).get("sharpe")
        against = f", against {base_sharpe:.2f} for the baseline" if base_sharpe is not None else ""
        p = (pick["lead"]["validation"] or {}).get("p")
        chance = f" (p {p:.2f})" if p is not None else ""
        verdict = {
            "clear": f"That lead is statistically significant{chance}.",
            "within": f"That lead is within noise{chance}: not evidence of a real edge.",
            "behind": "It did not beat the baseline there.",
        }.get(state, "Whether that is above noise cannot be measured from what is stored.")
    text = f"The pick, {pick['id']}, got {scored} on held-out data (validation){against}. {verdict}"
    if pick["verdict"] == "reject":
        text += " The audit rejected it."
    return text


def _aligned(series: dict[str, pd.Series]) -> tuple[list[str], dict[str, list[float | None]]]:
    """Growth curves of several runs on one shared list of days. None where a run has no day."""
    if not series:
        return [], {}
    days = sorted(set().union(*(s.index for s in series.values())))
    index = pd.DatetimeIndex(days)
    curves: dict[str, list[float | None]] = {}
    for run_id, returns in series.items():
        curve = pd.Series(growth_curve(returns), index=returns.index).reindex(index)
        curves[run_id] = [
            None if pd.isna(value) else round(float(value), GROWTH_DIGITS) for value in curve
        ]
    return [_day(day) for day in index], curves


def _rank_metric(events: list[dict[str, Any]], runs: dict[str, RunRecord], tag: str) -> str:
    """The metric a study's runs are ranked by: its sessions' --rank-by.

    The metric the shortlist of these runs was last chosen by. A shortlist is
    usually scored by a session that trained nothing itself (the end of a
    search that keeps going, ``--finish``, ``--score-shortlist``), so it is
    told by the runs it lists, not by who wrote it down. Where no shortlist
    was scored yet, what the last session on this data recorded when it
    started (one that made a run here, or said that this was its data); in a
    log from before sessions recorded it, sharpe.
    """
    made_by = {record.session for record in runs.values()}
    chosen = recorded = None
    for event in events:
        if event["kind"] == "shortlist" and event.get("metric") in RANK_METRICS:
            listed = event.get("shortlist")
            listed = [*listed, event.get("baseline")] if isinstance(listed, list) else []
            if any(isinstance(run_id, str) and run_id in runs for run_id in listed):
                chosen = event["metric"]
        elif event["kind"] == "session" and event.get("event") == "start":
            data, dataset = event.get("data"), event.get("dataset")
            here = event.get("session") in made_by or (
                isinstance(dataset, dict) and dataset.get("tag") == tag
            )
            if here and isinstance(data, dict) and data.get("rank_by") in RANK_METRICS:
                recorded = data["rank_by"]
    return chosen or recorded or "sharpe"


def build_study(
    session: Session,
    events: list[dict[str, Any]],
    all_runs: dict[str, RunRecord],
    tag: str,
    label: str,
) -> dict[str, Any]:
    """Everything the page shows of one workspace's runs on one dataset."""
    runs = on_data(all_runs, tag)
    made_by = {record.session for record in runs.values()}
    sessions = _sessions(events, made_by)
    metric = _rank_metric(events, runs, tag)
    order = ranked(runs, metric)
    baseline = latest_baseline(runs)
    rank = {record.run_id: position for position, record in enumerate(order, 1)}
    reruns = reruns_by_run(session.log)

    entries: dict[str, dict[str, Any]] = {}
    returns: dict[str, dict[str, pd.Series]] = {split: {} for split in SPLITS}
    shown = order + [record for record in runs.values() if record.run_id not in rank]
    for record in shown:
        entry, series = _run_entry(
            session, record, baseline, rank.get(record.run_id), reruns.get(record.run_id)
        )
        entries[record.run_id] = entry
        for split, values in series.items():
            returns[split][record.run_id] = values

    picks = [r for r in order if r.validated and not r.baseline]
    tries = [r for r in order if not r.baseline]
    pick = entries[picks[0].run_id] if picks else None
    base = entries[baseline.run_id] if baseline is not None else None
    if pick is not None:
        pick["pick"] = True

    # How strong the best try looks once the number of tries is allowed for.
    # The test needs every try's daily returns; without them it is left out.
    search = None
    best = best_of(session, tries, baseline, "dev") if tries else None
    if best is not None:
        search = {
            "tries": best["n_candidates"],
            "best": best["best"],
            "p": _finite(best["p_value"]),
        }

    dataset = _dataset(sessions, tag)
    # A demo session keeps its simulated prices in the workspace, which says
    # so even when no session recorded what its data was.
    demo = bool(dataset.get("demo")) or (session.config.state_dir / "demo_cache").is_dir()
    axis, growth = {}, {}
    for split in SPLITS:
        axis[split], growth[split] = _aligned(returns[split])
    days = {
        split: next(
            (
                int(e["results"][split]["n_days"])
                for e in entries.values()
                if e["results"][split] and e["results"][split]["n_days"]
            ),
            None,
        )
        for split in SPLITS
    }
    stamps = [r.ts for r in runs.values() if r.ts]
    spent = [s["spent_usd"] for s in sessions if s.get("spent_usd") is not None]
    audit_spent = [
        cost
        for event in events
        if event["kind"] == "audit" and event.get("run_id") in runs
        if (cost := _finite(event.get("cost_usd"))) is not None
    ]
    notes = [e for e in events if e["kind"] == "note" and e.get("session") in made_by]
    verdicts = [entries[record.run_id]["noise"] or {} for record in picks]
    return {
        "label": label,
        "tag": tag,
        "demo": demo,
        "dataset": dataset,
        "periods": _periods(dataset, list(entries.values())),
        # A rerun records "(none: rerun)" as its model: no researcher ran.
        "models": list(
            dict.fromkeys(
                s["model"] for s in sessions if s.get("model") and not s["model"].startswith("(")
            )
        ),
        "goal": next((s["goal"] for s in reversed(sessions) if s.get("goal")), ""),
        "sessions": len(sessions),
        "spent_usd": round(sum(spent), 4) if spent else None,
        "audit_usd": round(sum(audit_spent), 4) if audit_spent else None,
        "first": min(stamps, default=None),
        "last": max(stamps, default=None),
        "metric": metric,
        "tries": len(tries),
        "failed": sum(1 for r in runs.values() if r.status == "failed"),
        "validated": len(picks),
        "clear": sum(1 for noise in verdicts if noise.get("state") == "clear"),
        "baseline": baseline.run_id if baseline is not None else None,
        # What the baseline is: 12-1 momentum, or the market in a buy-only study.
        "baseline_name": baseline_label(baseline) if baseline is not None else None,
        "pick": pick["id"] if pick is not None else None,
        "shortlist": [r.run_id for r in picks],
        "in_words": _in_words(pick, base, len(tries)),
        "search": search,
        # How uncertain one Sharpe ratio is on a period this long, whatever the strategy.
        "sharpe_error": {split: sharpe_standard_error(days[split] or 0) for split in SPLITS},
        "runs": list(entries.values()),
        "axis": axis,
        "growth": growth,
        "notes": [
            {"ts": str(n.get("ts", ""))[:16], "run": n.get("run_id"), "text": _text(n.get("text"))}
            for n in notes[-MAX_NOTES:]
        ],
    }


def read_workspace(workdir: Path) -> list[dict[str, Any]]:
    """The studies of one workspace: its runs on each dataset it has used, oldest first.

    A workspace usually holds one. It holds more when its data changed under
    it (a new download, another universe): results on different data are not
    comparable, so each dataset gets a study of its own.
    """
    session = reading_session(workdir)
    events = session.log.events()
    all_runs = session.log.runs()
    tags = list(dict.fromkeys(record.data_tag for record in all_runs.values()))
    label = label_of(workdir)
    studies = []
    for number, tag in enumerate(tags, 1):
        name = label if len(tags) == 1 else f"{label} (data {number} of {len(tags)})"
        studies.append(build_study(session, events, all_runs, tag, name))
    return studies


def build_data(workdirs: list[Path]) -> tuple[dict[str, Any], list[str]]:
    """The page's data for these workspaces, and a line for each one that could not be read."""
    studies: list[dict[str, Any]] = []
    problems: list[str] = []
    for workdir in workdirs:
        try:
            studies += read_workspace(workdir)
        except Exception as exc:  # one broken workspace must not cost the page
            problems.append(f"{label_of(workdir)}: {type(exc).__name__}: {exc}")
    studies = [study for study in studies if study["runs"]]
    studies.sort(key=lambda study: study["first"] or "")
    for number, study in enumerate(studies):
        study["id"] = f"s{number}"
    return {
        "written": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M"),
        "studies": studies,
        "problems": problems,
    }, problems


# --- writing the page -------------------------------------------------------------------
def render(data: dict[str, Any]) -> str:
    """The page as one HTML document with the data inside it."""
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count(DATA_MARK) != 1 or PAGE_MARK not in template:
        raise DashboardError(f"{TEMPLATE} is not the page template it should be")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
    # The data holds text an LLM wrote (ideas, notes, file names). Inside a
    # script element nothing in it may read as markup, so the characters that
    # could end the element or start a comment are written as escapes.
    for character in "<>&":
        payload = payload.replace(character, f"\\u{ord(character):04x}")
    return template.replace(DATA_MARK, payload)


def library_dir() -> Path:
    """The library's folder, as a session started here would find it."""
    try:
        file = find_settings(None)
        found = load_settings(file).get("memory_dir") if file else None
    except (SettingsError, OSError):
        found = None
    return Path(found or config_module.DEFAULT_MEMORY_DIR).resolve()


def check_out_path(out: Path) -> Path:
    """Where the page will be written, or a refusal if the researcher could read it there."""
    out = out.resolve()
    for parent in out.parents:
        if parent.name == "sandbox" and (parent.parent / "state").is_dir():
            raise DashboardError(
                f"{out} is inside a workspace's sandbox, where the researcher can read files. "
                "The page shows validation results, which it must never see. Choose another "
                "place for --out."
            )
    library = library_dir()
    if library == out or library in out.parents:
        raise DashboardError(
            f"{out} is inside the library ({library}), which --recall shows to the researcher. "
            "The page shows validation results, which it must never see. Choose another place "
            "for --out."
        )
    if out.is_dir():
        raise DashboardError(f"{out} is a folder. --out names the HTML file to write.")
    if out.exists():
        try:
            with out.open(encoding="utf-8", errors="replace") as handle:
                ours = PAGE_MARK in handle.read(4096)
        except OSError:
            ours = False
        if not ours:
            raise DashboardError(
                f"{out} exists and is not a dashboard this command wrote, so it was left as it "
                "is. Choose another name for --out."
            )
    return out


def walled_off(out: Path) -> bool:
    """Whether strategy code is kept from reading a file there by the training sandbox.

    The sandbox refuses the repository and the home folder as a whole. A page
    anywhere else is still out of reach of the researcher's file tools, and
    strategy code that opens files is rejected before it runs, but that one
    wall is missing.
    """
    out = out.resolve()
    return any(root.resolve() in out.parents for root in _private_dirs())


def write_dashboard(data: dict[str, Any], out: Path) -> Path:
    """Write the page, replacing an earlier one in a single step."""
    out = check_out_path(out)
    text = render(data)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, out)
    return out


# --- command line -------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m agent.dashboard",
        description="Write a page of charts of the research in one or more workspaces and open "
        "it in the browser. Reads the workspaces only: nothing is trained or scored, and no "
        "workspace is changed. The page shows validation results and is for you, not for the "
        "researcher.",
    )
    parser.add_argument(
        "workdirs",
        nargs="*",
        type=Path,
        metavar="WORKDIR",
        help="Workspaces to show, or folders that hold workspaces (default: every workspace in "
        f"{' and '.join(str(root) for root in DEFAULT_ROOTS)}).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"The HTML file to write (default {DEFAULT_OUT}, in the current directory).",
    )
    parser.add_argument(
        "--no-open", action="store_true", help="Write the page without opening the browser."
    )
    args = parser.parse_args(argv)
    # A console that cannot show a character (a Windows code page, when the
    # output is piped or written to a file) must print "?" and carry on.
    from data.edgar import plain_output

    plain_output()

    try:
        for path in args.workdirs:
            if not path.is_dir():
                raise DashboardError(f"{path} is not a folder")
        workdirs = find_workspaces(args.workdirs or list(DEFAULT_ROOTS))
        for path in args.workdirs:
            if not find_workspaces([path]):
                print(f"no workspace in {path}: nothing shown for it", file=sys.stderr)
        if not workdirs:
            where = ", ".join(str(p) for p in args.workdirs) or "runs/ or agent_workspace/ here"
            raise DashboardError(
                f"no workspace found in {where}. A workspace is a folder that a session made "
                "(it has state/research_log.jsonl in it). Run this from the folder you start "
                "sessions from, or name the workspaces: python -m agent.dashboard runs/real1"
            )
        check_out_path(args.out)  # refuse before reading anything
        data, problems = build_data(workdirs)
        for problem in problems:
            print(f"left out, could not be read: {problem}", file=sys.stderr)
        if not data["studies"]:
            raise DashboardError("none of the workspaces holds a run yet: nothing to show")
        out = write_dashboard(data, args.out)
    except DashboardError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"dashboard: {out} ({len(data['studies'])} workspace(s))")
    print("It shows validation results and is made from your price data: keep it on this machine.")
    if not walled_off(out):
        print(
            "note: this place is outside the repository and your home folder, the two places "
            "the training sandbox keeps strategy code from reading. The default place, "
            f"{DEFAULT_OUT} in the folder you start sessions from, is the safer one."
        )
    if not args.no_open:
        try:
            webbrowser.open(out.as_uri())
        except Exception:  # no browser to open is not a failure of this command
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
