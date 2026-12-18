# Research agent

An LLM that does quant research on its own. It proposes a feature set and a
small model, the harness trains and scores it on the validation period, the LLM
reads the result and decides what to try next. It keeps going until a budget
runs out, then the harness writes a ranked report of everything that was tried.

The LLM is the outer loop only. Python does all the maths, and every number in
the report is recorded by the harness, never typed by the LLM.

It is read-only research: no trading, no orders, no brokerage access.

## Run it

From the repository root:

```bash
pip install -e ".[dev,agent]"
python -m data.download                    # once: fills the price cache
export ANTHROPIC_API_KEY=sk-ant-...        # from console.anthropic.com

python -m agent.run --goal "beat 12-1 momentum on validation" --budget 2
```

To try it without downloading anything, add `--demo`. It writes simulated
prices into a price cache of its own inside the workspace and points the data
layer at that. The loader and the referee are the real ones, only the prices
are made up, and the report says so at the top.

```bash
python -m agent.run --goal "beat 12-1 momentum on validation" --budget 0.5 --max-runs 8 --demo
```

The exit code is 0 when the session ran, including when it stopped at a budget
or turn limit, 1 when it could not run (bad key, API failure), and 2 for a
setup problem such as a missing price cache. The report is written in every
case.

The agent does not start if `QUANT_UNSEAL_TEST` is set. It has no business
running with the test period open.

While it runs it prints each tool call and the budget left. At the end you get:

| Path | What it is |
|---|---|
| `agent_workspace/report.md` | The ranked report. Start here. |
| `agent_workspace/sandbox/strategies/` | Strategy files the agent wrote. |
| `agent_workspace/state/research_log.jsonl` | Every run, score, note and blocked call. Kept across sessions. |
| `agent_workspace/state/runs/r007/` | Per run: the exact code as run, the job, predictions, result. |

Run it again with the same `--workdir` and the agent reads the log first, so it
builds on earlier sessions instead of repeating them.

### Options

| Flag | Default | Meaning |
|---|---|---|
| `--goal` | required | What to aim for, in plain words. |
| `--budget` | `2` | Hard cap on model spend, in US dollars. |
| `--max-runs` | `20` | Hard cap on training runs. |
| `--model` | `claude-haiku-5-5` | The researcher. Haiku is cheap enough to iterate on; try `claude-sonnet-5-5` or `claude-opus-5-5` to compare. |
| `--rank-by` | `sharpe` | Metric the report ranks by: `sharpe`, `ic` or `cagr`. |
| `--horizon` | `21` | Default label horizon in trading days (1 to 21). The agent can choose per run. |
| `--workdir` | `agent_workspace` | Where the sandbox, log and report live. |
| `--tickers`, `--start` | all | Restrict the universe or the history. |
| `--max-turns` | `200` | Safety cap on agent turns. |
| `--train-timeout` | `300` | Seconds allowed per training run. |
| `--no-baseline` | off | Skip the 12-1 momentum baseline. |
| `--report-only` | off | Rebuild the report from the log without running the agent. |
| `--demo` | off | Simulated prices instead of the downloaded cache. Real loader, real referee. |

## How it works

```
python -m agent.run
  |
  |-- trains the 12-1 momentum baseline (free, not in the budget)
  |
  |-- starts Claude through the Claude Agent SDK with
  |     - 5 research tools (in-process MCP server)
  |     - 5 file tools, limited to the sandbox
  |     - a guard hook on every tool call
  |     - a hard cap on runs and dollars
  |
  |   the agent loops:  hypothesis -> write strategy file -> train_model
  |                     -> evaluate -> note what it learned -> next idea
  |
  `-- writes report.md from the research log
```

### The agent's tools

| Tool | What it does |
|---|---|
| `load_data` | Describes the price panel: dates, tickers, columns, a few rows. |
| `train_model` | Runs a strategy file's `build_features`, fits the chosen model on the training window, stores scores for validation, and checks both the features and the finished scores for look-ahead. Costs one run. |
| `evaluate` | Scores a trained run with the referee (`referee.evaluate`), validation only. |
| `read_research_log` | Everything tried so far, ranked, plus failures and notes. |
| `write_research_log` | Adds a note, optionally a verdict on a run's hypothesis. |
| `Read`, `Write`, `Edit`, `Glob`, `Grep` | Files inside the sandbox directory only. |

There is no shell, no web access and no sub-agents.

### What the agent writes

A strategy file is plain Python with one required function:

```python
import pandas as pd


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    # prices: indexed by (date, ticker); columns open, high, low, close, volume
    close = prices["close"].groupby(level="ticker")
    momentum = close.shift(21) / close.shift(252) - 1
    return momentum.rename("mom_12_1").to_frame()
```

The agent picks the model in the `train_model` call: `signal` (a weighted
average of z-scored features, no fitting), `linear`, `ridge`, `lasso`,
`elasticnet`, `lightgbm`, `mlp` (a small scikit-learn neural net), or `custom`
(the strategy file also defines `build_model(params)`, and its `fit` and
`predict` are given plain arrays, with no dates or tickers). Model sizes are
capped, and the prompt tells the agent to prefer the simplest thing that works.

The harness, not the agent, builds the label: the return from the close of t+1
to the close of t+1+horizon. The one-day skip matches the referee, where a
score dated t trades at the close of t+1.

## What stops it cheating or running away

| Risk | Guard |
|---|---|
| Looking at the test period | The training process is handed a price file that ends at the end of validation. `load_data` and the adapter refuse test dates. `evaluate` has no split parameter and always passes `split="validation"`. The guard hook blocks any call naming another split or a test date. The data layer and referee refuse too. |
| Look-ahead | Two replay checks on every run, before it can be scored. First the features are re-computed on history cut at five dates and compared: if a past value changes when the future is removed, the run is rejected. Then the referee's own `check_no_lookahead` replays the whole pipeline (features, model, smoothing) on prices cut at two dates inside validation and compares the finished scores. Each replay executes the strategy file from scratch, so nothing remembered from an earlier pass can be handed back. |
| A leaky label | The agent cannot define the label. Labels are built from training-window prices only, so nothing from validation enters a fit. |
| Reading or writing outside the sandbox | The guard hook resolves every path (including symlinks and `..`) and refuses anything outside the sandbox. The research log lives outside it and is only reachable through the log tools. |
| Strategy code touching files or the network | Three layers: a static check of the code (limited imports, no `open`, `eval`, `query`, `read_*`, dunder access), restricted builtins when it runs, and a Python audit hook in the training process. The hook blocks sockets and process creation, allows writes only inside that run's own directory (its temp folder is in there too), and refuses reads of the price cache, the referee, the harness state, the repository, the home folder and other processes under `/proc`. The process gets no API keys in its environment. |
| Misreporting results | Runs and scores are written to the log by the harness. The report is generated from the log. The agent's notes appear in a separate, labelled section. |
| Spending too much | `--max-runs` and `--budget` are enforced three ways: the guard hook refuses new training once either is used up, the harness interrupts the session when its running cost count reaches the cap, and the same dollar cap is passed to Claude Code as `max_budget_usd`. |
| Stopping early or asking questions | A `Stop` hook sends the agent back to work (at most twice) while budget remains. |
| Repeating itself | An exact repeat of code and settings is answered from the log at no cost. `evaluate` reports how correlated a run's scores are with the baseline and the best run. |

Two honest limits:

- **The code sandbox is a guardrail, not a jail.** It stops an LLM that is
  careless or lazy. It is not built to hold code written by someone actively
  trying to break out. If you want that, run the whole thing in a container
  with no network.
- **The look-ahead checks are tests, not proofs.** They compare at a handful
  of cut dates and catch the usual mistakes (negative shifts, whole-history
  statistics, back-fills, centred windows, a model that scores a day using
  other days). The tripwires inside the referee's `evaluate` are a further,
  independent check, and runs it marks `valid: False` are kept out of the
  ranking.

Outside `--demo`, every `evaluate` call the agent makes lands in the referee's
`evaluation_log.jsonl` like anyone else's, so the count of looks at the
validation data stays honest.

Cost tracking: spend is counted from the token usage on each API response as it
streams, using the price table in `agent/budget.py`, and at the end the figure
Claude Code reports is shown next to it. The cap is checked between responses,
so spend can pass it by at most one response. If you use a model that is not in
the price table, only Claude Code's own cap applies.

## Reading the report

The table ranks every valid, evaluated configuration by the chosen metric, with
the baseline marked. Read the section under it before believing the top row:
every configuration was scored on the same validation data, so the best of
twenty is flattered by luck. The test period is the only clean check left. Pick
one configuration, and open the test set once.

## Tests

```bash
python -m pytest tests/agent_tests     # or plain `python -m pytest` for everything
```

About 190 tests, around a minute. They run on simulated prices through the
real loader and referee, and need neither a download nor an API key. Two of
them (`test_agent_e2e.py`) drive the real Claude Code binary that ships with
the SDK through whole sessions against a local mock of the Anthropic API,
which is how the hooks and budget caps are checked in the real agent loop.
`AGENT_SKIP_E2E=1` skips those two.

## Layout

| File | Role |
|---|---|
| `run.py` | CLI, agent options, the session loop. |
| `tools.py` | The five research tools (in-process MCP server). |
| `hooks.py` | Guard policy: the `PreToolUse` and `Stop` hooks. |
| `training.py` | Validates a request, snapshots the code, launches the runner, records the run. |
| `runner.py` | The training subprocess: sandbox, look-ahead checks, labels, fit, predict. |
| `strategy_check.py` | Static check of strategy code. |
| `modelspec.py` | Models offered and the parameters each accepts. |
| `budget.py` | Run and dollar caps, cost from token usage. |
| `research_log.py` | Append-only log, ranking, the summary the agent reads. |
| `report.py` | The markdown report. |
| `interfaces.py` | The only file that knows the shape of `data.loader`, `referee.evaluate` and `referee.splits`. |
| `prompts.py` | System prompt and kickoff message. |
| `demo_data.py` | Simulated prices for `--demo` and the tests. |

## Design notes

The loop follows the pattern used by published LLM research agents such as
RD-Agent(Q) and AlphaAgent: state a hypothesis, implement it, validate it, feed
the result back. Three things are borrowed directly: each run carries its
hypothesis and gets a verdict afterwards; the best configuration so far is
tracked and shown; and new signals are compared with existing ones so
near-duplicates are caught. What is deliberately left out for now: multiple
agents (an auditor comes in a later milestone), walk-forward retraining, and
any use of the test period.
