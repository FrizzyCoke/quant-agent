"""Runs one scripted search with every feature switched on, and prints a JSON summary.

Started by test_agent_together.py in a clean environment, like the other
drivers. The features were built apart; this is the session that uses them
at once: a buy-only book, a search that keeps going over two rounds, the
company financials, events and announcement scores in one strategy file, a
model the researcher wrote itself, a blend, other trade rules, then the one
look at validation and the audit. Afterwards the person asks which of the
inputs the chosen model leans on (``python -m agent.ablation``).

    together_driver.py WORKDIR [real]

With ``real`` the session runs on the price cache ``QUANT_DATA_DIR`` points
at instead of the demo prices (every ticker, all history).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent)]

from agent import ablation, predict  # noqa: E402
from agent.keepgoing import render_tried, so_far  # noqa: E402
from agent.library import attach  # noqa: E402
from agent.report import build_report  # noqa: E402
from agent.run import run_research  # noqa: E402
from agent.session import Session  # noqa: E402
from agent_tests.helpers import LOOKBACKS, make_config  # noqa: E402
from agent_tests.mock_anthropic import AUDIT_TOOL, MockAnthropic, last_tool_results  # noqa: E402
from referee.evaluate import read_log  # noqa: E402

Q = "mcp__quant__"

# One feature from each kind of data a session can have, and the stock's own sector.
ALL_DATA = '''"""Prices, financials, events, insider trades and announcement scores in one file."""
import pandas as pd


def build_features(prices):
    close = prices["close"].groupby(level="ticker")
    out = pd.DataFrame(index=prices.index)
    out["mom_12_1"] = close.shift(21) / close.shift(252) - 1
    out["earnings_yield"] = prices["netinc"] / prices["marketcap"]
    out["sales_growth"] = prices["revenue_q"] / prices["revenue_q_yago"] - 1
    out["earnings_reaction"] = prices["earnings_reaction"]
    out["insiders"] = prices["insider_buyers_90d"] - prices["insider_sellers_90d"]
    out["tone"] = prices["earn_text_tone"]
    out["tone_change"] = prices["earn_text_tone_change"]
    days = prices.index.get_level_values("date")
    in_sector = out["mom_12_1"].groupby([days, prices["sector"]]).transform("mean")
    out["mom_in_sector"] = out["mom_12_1"] - in_sector
    return out
'''

OWN_MODEL = '''"""A model of the researcher's own: a ridge that holds out its last days."""
import pandas as pd
from sklearn.linear_model import Ridge


def build_features(prices):
    close = prices["close"].groupby(level="ticker")
    features = pd.DataFrame(
        {
            "m12": close.shift(21) / close.shift(252) - 1,
            "m3": close.shift(21) / close.shift(63) - 1,
            "tone": prices["earn_text_tone"],
            "earnings_yield": prices["netinc"] / prices["marketcap"],
            "since_results": prices["days_since_earnings"],
        },
        index=prices.index,
    )
    return features.groupby(level="date").rank(pct=True) - 0.5


class Held:
    def __init__(self, params):
        self.alpha = float(params.get("alpha", 10.0))
        self.model = None

    def fit(self, X, y, days):
        keep = days <= days.max() - 21
        self.model = Ridge(alpha=self.alpha).fit(X[keep], y[keep])
        return self

    def predict(self, X):
        return self.model.predict(X)


def build_model(params):
    return Held(params)
'''

HANDOVER = "Handover: three kinds of model tried and one blend. Next: how the best is traded."


def tool_use(name: str, **tool_input):
    return {"type": "tool_use", "name": name, "input": tool_input}


class Researcher:
    """Works through a plan, scoring whatever a step trained before the next step."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.kickoffs: list[str] = []
        self.results: list[str] = []  # every tool result, in order
        self.trained: list[str] = []  # run ids of single models, in order
        self.plan: list = []
        self.handed_over = False
        self.round = 0

    def _write(self, name: str, source: str):
        return tool_use("Write", file_path=str(self.cfg.sandbox_dir / name), content=source)

    def _round_one(self) -> list:
        train = Q + "train_model"
        return [
            lambda: tool_use(Q + "load_data"),
            lambda: self._write("strategies/all_data.py", ALL_DATA),
            lambda: tool_use(
                train,
                strategy_file="strategies/all_data.py",
                model="lightgbm",
                params={"n_estimators": 40, "num_leaves": 7},
                hypothesis="trees on prices, financials, events and announcement scores",
            ),
            lambda: self._write("strategies/own_model.py", OWN_MODEL),
            lambda: tool_use(
                train,
                strategy_file="strategies/own_model.py",
                model="custom",
                params={"alpha": 5.0},
                hypothesis="a ridge of my own that holds out the last days",
            ),
            lambda: self._write("strategies/lookbacks.py", LOOKBACKS),
            lambda: tool_use(
                train,
                strategy_file="strategies/lookbacks.py",
                model="signal",
                params={"weights": {"m24": 1.0, "m18": 0.5}},
                hypothesis="long momentum, no fitting",
            ),
            lambda: tool_use(
                Q + "blend",
                members=self.trained[:3],
                hypothesis="three different models may share less noise than signal",
            ),
        ]

    def _round_two(self) -> list:
        return [
            lambda: tool_use("Read", file_path=str(self.cfg.sandbox_dir / "history" / "tried.md")),
            lambda: tool_use(
                Q + "trade_rules",
                run_id=self.trained[0],
                hold=0.3,
                keep=0.5,
                weighting="rank",
                risk="inverse_vol",
                rebalance_every=5,
                band=0.25,
                hypothesis="the trees' ranking moves slowly: hold more names, trade weekly",
            ),
            lambda: tool_use(
                Q + "train_model",
                strategy_file="strategies/lookbacks.py",
                model="signal",
                params={"weights": {"m24": 1.0}},
                hypothesis="two-year momentum alone",
            ),
            lambda: tool_use(
                Q + "train_model",
                strategy_file="strategies/all_data.py",
                model="ridge",
                hypothesis="the same features in a ridge",
            ),
            lambda: tool_use(Q + "read_research_log"),
        ]

    def __call__(self, body: dict) -> list[dict]:
        messages = body.get("messages", [])
        results = last_tool_results(body)
        if not any(message.get("role") == "assistant" for message in messages):
            self.kickoffs.append(json.dumps(messages[0].get("content"), default=str))
            self.round += 1
            self.handed_over = False
            self.plan = self._round_one() if self.round == 1 else self._round_two()
            if self.round > 2:
                return [{"type": "text", "text": "Nothing is left worth a run."}]
            return [self.plan.pop(0)()]
        if not results:
            return [{"type": "text", "text": "Round done."}]
        text = results[0]["text"]
        self.results.append(text)
        if self.handed_over:
            return [{"type": "text", "text": "Round done."}]
        trained = re.search(r"Trained (r\d+)", text)
        if trained:
            self.trained.append(trained.group(1))
            return [tool_use(Q + "evaluate", run_id=trained.group(1))]
        if "No more training is possible" in text or not self.plan:
            self.handed_over = True
            return [tool_use(Q + "write_research_log", note=HANDOVER)]
        return [self.plan.pop(0)()]


def audit_script():
    fine = {"result": "ok", "why": "looked, found nothing"}
    doubt = {"result": "concern", "why": AUDIT_WORDS[1]}
    verdict = dict(leakage=doubt, snooping=fine, bugs=fine, summary=AUDIT_WORDS[0] + ".")
    return [lambda body: [tool_use(AUDIT_TOOL, **verdict)]] * 6 + [
        lambda body: [{"type": "text", "text": "done"}]
    ] * 6


def which_inputs_help(cfg, n_events: int) -> dict:
    """What a person does once the search is done: ask which inputs the chosen model uses.

    The command as they would type it, on the run it picks by itself, for two
    of the groups. Returns what it did to the workspace as well as what it found.
    """
    looks_before = len(read_log())
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
        code = ablation.main(
            [
                "--workdir", str(cfg.workdir),
                "--only", "fundamentals,announcements",
                "--memory-dir", str(cfg.memory_dir),
            ]
        )  # fmt: skip
    results = sorted((cfg.state_dir / ablation.FOLDER).glob(f"*/{ablation.RESULT_FILE}"))
    reports = sorted(cfg.workdir.glob("ablation_*.md"))
    after = Session.create(cfg)
    attach(after)
    return {
        "exit": code,
        "printed": printed.getvalue(),
        "result": json.loads(results[0].read_text(encoding="utf-8")) if results else None,
        "report": reports[0].read_text(encoding="utf-8") if reports else "",
        "looks": [str(split) for split in read_log().iloc[looks_before:]["split"]],
        "new_events": [event["kind"] for event in after.log.events()[n_events:]],
        "runs_after": {
            run_id: [record.status, record.evaluated, record.validated]
            for run_id, record in after.log.runs().items()
        },
        "files": sorted(
            str(path.relative_to(cfg.state_dir / ablation.FOLDER))
            for path in (cfg.state_dir / ablation.FOLDER).rglob("*")
            if path.is_file()
        ),
        "research_report": build_report(after),
    }


def daily_predictions(cfg, runs) -> dict:
    """Follow two runs of the finished search day by day (agent/predict.py).

    First the run that trades the trees by other rules, which reads every
    group of columns and weighs by volatility; then, with a switch, the blend.
    """

    other_rules = next(run_id for run_id, record in runs.items() if record.based_on)
    blend = next(run_id for run_id, record in runs.items() if record.blend is not None)
    steps = [
        ["--run", other_rules, "--as-of", "2025-06-02"],
        ["--as-of", "2025-06-03"],
        ["--run", blend, "--switch", "--as-of", "2025-06-04"],
        ["--verify"],
    ]
    codes, printed = [], io.StringIO()
    with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
        for argv in steps:
            codes.append(predict.main(["--workdir", str(cfg.workdir), *argv]))
    folder = cfg.predictions_dir
    picks = {
        path.stem: predict.read_picks(path).to_dict("records")
        for path in sorted((folder / predict.PICKS_DIR).glob("*.csv"))
    }
    return {
        "codes": codes,
        "printed": printed.getvalue(),
        "other_rules": other_rules,
        "blend": blend,
        "following": predict.read_following(folder),
        "earlier": sorted(path.name for path in (folder / predict.EARLIER_DIR).iterdir()),
        "record": predict.read_record(folder),
        "picks": picks,
        "work_left": (cfg.state_dir / predict.WORK_DIR).exists(),
    }


AUDIT_WORDS = ("Scorer hindsight possible", "the result rests on announcement scores")
HELD_BACK = ("sharpe", "sharpe_gross", "cagr", "max_drawdown", "ic")


def what_comes_next(session, cfg, overrides: dict) -> dict:
    """Everything a researcher would be given after this search has looked at validation.

    The search is over: the shortlist has validation results and an audit in
    the log. This is what the next round in this workspace would be handed
    (system prompt, kickoff, the history files, the research log, evaluate on
    every run), and what a session elsewhere with --recall would be shown of
    it. With it, the validation figures of this search in the forms they are
    printed in (three and four decimals), without those that are also a dev
    figure of some run, which would be found for another reason.
    """
    import asyncio

    from agent.keepgoing import write_history
    from agent.library import attach
    from agent.prompts import kickoff_prompt, system_prompt
    from agent.recall import digest, prepare_sandbox
    from agent.recall import render_tried as recalled
    from agent.session import Session
    from agent.tools import ResearchTools

    def said(result) -> str:
        return "\n".join(part.get("text", "") for part in result["content"])

    texts = [system_prompt(session), kickoff_prompt(session)]
    folder = write_history(session)
    texts += [path.read_text(encoding="utf-8") for path in sorted(folder.glob("*"))]
    tools = ResearchTools(session)
    texts.append(said(asyncio.run(tools.read_research_log({}))))
    runs = session.log.runs()
    for run_id, record in runs.items():
        if record.status == "trained":
            texts.append(said(asyncio.run(tools.evaluate({"run_id": run_id}))))

    elsewhere = make_config(
        cfg.workdir.parent / "next", **{**overrides, "memory_dir": cfg.memory_dir, "recall": True}
    )
    other = Session.create(elsewhere)
    memory = attach(other)
    texts += [recalled(memory), digest(other), kickoff_prompt(other)]
    prepare_sandbox(other)
    texts += [
        path.read_text(encoding="utf-8")
        for path in sorted(elsewhere.sandbox_dir.rglob("*.md"))
        if path.is_file()
    ]

    def forms(value) -> set[str]:
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value != value:
            return set()
        return {f"{abs(value):.3f}", f"{abs(value):.4f}"}

    held_back, seen_on_dev = set(), set()
    for record in runs.values():
        for value in (record.metrics or {}).values():
            seen_on_dev |= forms(value)
        for period in (record.metrics or {}).get("periods") or []:
            for value in period.values():
                seen_on_dev |= forms(value)
        if record.validated:
            for name in HELD_BACK:
                held_back |= forms((record.validation or {}).get(name))
    return {"view": "\n\n".join(texts), "needles": sorted(held_back - seen_on_dev)}


def main() -> None:
    workdir = Path(sys.argv[1])
    real = len(sys.argv) > 2 and sys.argv[2] == "real"
    overrides: dict = dict(
        goal="beat holding the market after costs",
        book="long_only",
        keep_going=True,
        max_runs=4,
        total_runs=7,
        audit=True,
        fundamentals=True,
        events=True,
        announcements=True,
        start="2010-01-01",  # three dev periods: a blend needs more than one
        train_timeout_s=600,
    )
    if real:
        overrides.update(demo=False, tickers=None, start=None)
    cfg = make_config(workdir, **overrides)
    # Tickers are relabelled for strategy code by a secret drawn at random,
    # which decides the order of the rows a model is fitted on and so, a
    # little, every result. Fixed here, so that the same runs come out ahead
    # of the market every time and there is a shortlist to score and audit.
    cfg.ticker_salt_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.ticker_salt_path.write_text("every feature together", encoding="utf-8")

    researcher = Researcher(cfg)
    mock = MockAnthropic([researcher] * 500, audit_steps=audit_script())
    os.environ["ANTHROPIC_BASE_URL"] = mock.start()
    try:
        session, outcome = run_research(cfg)
    finally:
        mock.stop()

    if not mock.requests:
        raise SystemExit(f"the session never reached the model: {outcome}")

    # What the search logged is read before the daily predictions are made,
    # which must add nothing to it.
    log_before = cfg.log_path.read_bytes()
    predictions = None if real else daily_predictions(cfg, session.log.runs())
    log_untouched = cfg.log_path.read_bytes() == log_before
    events = session.log.events()
    # Before the look at what a researcher is shown next, so that it covers this too.
    asked = which_inputs_help(cfg, n_events=len(events))
    after = what_comes_next(session, cfg, overrides)
    state = so_far(session.log)
    runs = session.log.runs()
    history = cfg.sandbox_dir / "history"
    first = mock.requests[0] if mock.requests else {}
    audit_first = mock.audit_requests[0] if mock.audit_requests else {}
    summary = {
        "outcome": outcome,
        "rounds": state.rounds,
        "state": state.state,
        "reason": state.reason,
        "total_runs": state.runs,
        "data_tag": session.data_tag(),
        "panel_columns": sorted(map(str, session.prices().columns)),
        "cost_note": session.backend.cost_note,
        "changing_list": session.backend.changing_list,
        "runs": {
            run_id: {
                "status": record.status,
                "model": record.model,
                "file": record.strategy_file,
                "baseline": record.baseline,
                "trade_rules": record.trade_rules,
                "based_on": record.based_on,
                "blend": record.blend is not None,
                "dev": record.metrics if record.evaluated else None,
                "validated": record.validated,
                "validation_rules": (record.validation or {}).get("rules"),
                "error": record.error,
                "audit": record.audit,
                # The guards against look-ahead, as the training processes recorded them.
                "lookahead_check": record.train.get("lookahead_check"),
                "isolation": record.train.get("isolation"),
                "validation_fit": {
                    key: (record.train.get("validation_fit") or {}).get(key)
                    for key in ("ok", "lookahead_check", "isolation")
                },
            }
            for run_id, record in runs.items()
        },
        "evals": [(e["run_id"], e.get("split")) for e in events if e["kind"] == "eval"],
        "search_events": [e.get("event") for e in events if e["kind"] == "search"],
        "kickoffs": researcher.kickoffs,
        "tool_results": researcher.results,
        "tools_offered": [t.get("name") for t in first.get("tools", [])],
        "first_system": json.dumps(first.get("system"), default=str),
        # Everything the researcher was ever sent: system prompt and messages.
        "seen": json.dumps(
            [[r.get("system"), r.get("messages")] for r in mock.requests], default=str
        ),
        "audit_system": json.dumps(audit_first.get("system"), default=str),
        "audit_seen": json.dumps(
            [[r.get("system"), r.get("messages")] for r in mock.audit_requests], default=str
        ),
        "report": cfg.report_path.read_text(encoding="utf-8"),
        "tried": (history / "tried.md").read_text(encoding="utf-8")
        if (history / "tried.md").is_file()
        else "",
        # The same page as the next round would be given it: every run of the search.
        "tried_now": render_tried(session),
        "every_run": (history / "every_run.md").read_text(encoding="utf-8")
        if (history / "every_run.md").is_file()
        else "",
        "next_view": after["view"],
        "validation_figures": after["needles"],
        "audit_words": list(AUDIT_WORDS),
        "library": [
            json.loads(path.read_text(encoding="utf-8"))
            for path in cfg.memory_dir.glob("workspaces/*.json")
        ],
        "ablation": asked,
        "predictions": predictions,
        "log_untouched": log_untouched,
    }
    print("E2E_SUMMARY " + json.dumps(summary, default=str))


if __name__ == "__main__":
    main()
