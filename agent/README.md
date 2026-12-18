# Research agent

An LLM that does quant research on its own. It proposes a feature set and a
small model, the harness trains it and scores it on the dev period, the LLM
reads the result and decides what to try next. It keeps going until a budget
runs out. Then the harness scores the best few configurations on validation,
which the LLM never sees, and writes a report of everything that was tried.

The LLM is the outer loop only. Python does all the maths, and every number in
the report is recorded by the harness, never typed by the LLM.

It is read-only research: no trading, no orders, no brokerage access.

## Run it

From the repository root:

```bash
pip install -e ".[dev,agent]"
python -m data.download                    # once: fills the price cache
export ANTHROPIC_API_KEY=sk-ant-...        # from console.anthropic.com

python -m agent.run --goal "beat 12-1 momentum after costs" --budget 2
```

To try it without downloading anything, add `--demo`. It writes simulated
prices into a price cache of its own inside the workspace and points the data
layer at that. The loader and the referee are the real ones, only the prices
are made up, and the report says so at the top.

```bash
python -m agent.run --goal "beat 12-1 momentum after costs" --budget 0.5 --max-runs 8 --demo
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
| `agent_workspace/state/runs/r007/` | Per run: the exact code as run, the job, the dev and validation scores, result. |

Run it again with the same `--workdir` and the agent reads the log first, so it
builds on earlier sessions instead of repeating them.

Runs are only compared with runs on the same data and the same splits. A
workspace from before the dev period existed holds runs that were scored on
validation directly; they stay in the log but are left out of the ranking and
the shortlist, so start a fresh `--workdir` or expect the agent to begin again.

### Options

| Flag | Default | Meaning |
|---|---|---|
| `--goal` | required | What to aim for, in plain words. |
| `--budget` | `2` | Hard cap on model spend, in US dollars. |
| `--max-runs` | `20` | Hard cap on training runs. |
| `--model` | `claude-haiku-5-5` | The researcher. Haiku is cheap enough to iterate on; try `claude-sonnet-5-5` or `claude-opus-5-5` to compare. |
| `--rank-by` | `sharpe` | Metric that ranks configurations on dev and chooses the shortlist: `sharpe`, `ic` or `cagr`. |
| `--shortlist` | `3` | How many configurations, the best on dev, are scored on validation when the session ends. `0` scores none. |
| `--horizon` | `21` | Default label horizon in trading days (1 to 21). The agent can choose per run. |
| `--workdir` | `agent_workspace` | Where the sandbox, log and report live. |
| `--tickers`, `--start` | all | Restrict the universe or the history. |
| `--max-turns` | `200` | Safety cap on agent turns. |
| `--train-timeout` | `300` | Seconds allowed per training run. |
| `--no-baseline` | off | Skip the 12-1 momentum baseline. |
| `--report-only` | off | Rebuild the report from the log without running the agent. Does not score anything. |
| `--score-shortlist` | off | Score the current shortlist on validation, rebuild the report and exit, without running the agent. For after a session that was cut short. |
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
  |                     -> evaluate on dev -> note what it learned -> next idea
  |
  |-- scores the shortlist (best on dev, default 3) and the baseline on
  |   validation, once each; the agent is no longer running and never sees it
  |
  `-- writes report.md from the research log
```

### Fit, dev, validation

```
train        2010-01-01 .. 2019-11-26
  fit        2010-01-01 .. 2016-11-26      the agent's models are fitted here
  dev        2017-01-01 .. 2019-11-26      the agent's scores come from here
validation   2020-01-01 .. 2023-11-26      the harness scores the shortlist here
test         2024-01-01 .. latest          sealed
```

Every training run fits the configuration twice, in two separate processes.
The first is handed prices up to the end of dev, fits on the fit window and
writes scores for dev: that is what `evaluate` shows the agent, and its errors
are the errors the agent reads. The second is handed prices up to the end of
validation, refits on all of train (fit and dev together) and writes scores
for validation. Those sit on disk until the session is over. If the second
process fails, the agent is not told, the run simply cannot be shortlisted,
and the report gives the reason. `--train-timeout` applies to each of the two.

The reason for the detour: the agent looks at a score after every run and
adjusts. Twenty adjustments against the same four years of validation are
enough to make noise look like a finding, and then there is nothing clean left
to check it against. So the agent tunes against dev, and validation is looked
at a handful of times per workspace instead of twenty times per session.

When a session ends, the harness takes the configurations with the best dev
result (`--shortlist`, default 3), and scores each on validation once. To get
a place, a configuration has to beat the baseline on dev, and it must not be a
near-copy of one already picked (rank correlation of dev scores above 0.95).
A configuration that already has a validation result is not scored again. If
nothing beat the baseline on dev, or the baseline itself has no valid dev
result, nothing is scored and validation stays unused. (With `--no-baseline`
there is no bar, and the best on dev are taken.) A session that failed (bad
key, API error) or was interrupted with Ctrl-C scores nothing either;
`--score-shortlist` does it afterwards if you want it.

### The agent's tools

| Tool | What it does |
|---|---|
| `load_data` | Describes the price panel: dates, number of tickers, columns, a few rows with the ticker names hidden. |
| `train_model` | Runs a strategy file's `build_features`, fits the chosen model on the fit window, stores scores for dev, and checks both the features and the finished scores for look-ahead. Costs one run. |
| `evaluate` | Scores a trained run with the referee (`referee.evaluate`), dev only, and says how large a lead luck alone would give after this many tries. |
| `read_research_log` | Everything tried so far, ranked on dev, plus failures and notes. No validation results. |
| `write_research_log` | Adds a note, optionally a verdict on a run's hypothesis. |
| `Read`, `Write`, `Edit`, `Glob`, `Grep` | Files inside the sandbox directory only. |

There is no shell, no web access and no sub-agents.

### What the agent writes

A strategy file is plain Python with one required function:

```python
import pandas as pd


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    # prices: indexed by (date, ticker); columns open, high, low, close, volume
    # the tickers are hidden ids such as "id017", not names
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
| Looking at the test period | The training process is handed a price file that ends at the end of validation. `load_data` and the adapter refuse test dates. `evaluate` has no split parameter and always scores dev. The guard hook blocks any call naming another split or a test date. The data layer and referee refuse too. |
| Tuning to validation | The agent never sees a validation result: not from `evaluate`, not from the log tools, not in a later session. Validation is scored by the harness after the agent has stopped, for a shortlist chosen on dev. The refit that produces validation scores runs in a process of its own whose output, errors included, is never passed to the agent, so strategy code cannot report what it saw in validation-period prices through an error message. The process whose output the agent does see is given no prices from after dev. See "Fit, dev, validation" above. |
| Using what the LLM remembers (hindsight) | Strategy code sees tickers as shuffled ids, so a table of "stocks that did well" has nothing to attach to. The shuffle depends on a secret kept outside the sandbox and on the strategy file's text, so an id learned in one run does not carry to an edited file. The static check rejects date-like text (`"2020-02-20"`, `"2020"`), any number from 1900 up or text with digits passed to a date function (`pd.Timestamp`, `to_datetime`, ...), and attributes that read the year or the absolute date (`.year`, `.strftime`, `.to_period`, `.asi8`, ...). Month, quarter and weekday stay available. |
| Look-ahead | Two replay checks on every fit, before its scores are kept. First the features are re-computed on history cut at four dates (two early ones, the end of the window the model is fitted on, the middle of the window that is scored) and compared: if a past value changes when the future is removed, the run is rejected. Then the referee's own `check_no_lookahead` replays the whole pipeline (features, model, smoothing) on prices cut at two dates inside the scored window and compares the finished scores. Both are done for the dev fit and again for the refit that is scored on validation. Each replay executes the strategy file from scratch, so nothing remembered from an earlier pass can be handed back. |
| A leaky label | The agent cannot define the label. Labels are built from prices inside the window being fitted (fit for the dev scores, train for the validation scores), so nothing from the scored window enters a fit. |
| Reading or writing outside the sandbox | The guard hook resolves every path (including symlinks and `..`) and refuses anything outside the sandbox. The research log lives outside it and is only reachable through the log tools. |
| Strategy code touching files or the network | Three layers: a static check of the code (limited imports, no `open`, `eval`, `query`, `read_*`, dunder access), restricted builtins when it runs, and a Python audit hook in the training process. The hook blocks sockets and process creation, allows writes only inside that run's own directory (its temp folder is in there too), and refuses reads of the price cache, the referee, the harness state, the repository, the home folder and other processes under `/proc`. The process gets no API keys in its environment. |
| Misreporting results | Runs and scores are written to the log by the harness. The report is generated from the log. The agent's notes appear in a separate, labelled section. |
| Spending too much | `--max-runs` and `--budget` are enforced three ways: the guard hook refuses new training once either is used up, the harness interrupts the session when its running cost count reaches the cap, and the same dollar cap is passed to Claude Code as `max_budget_usd`. |
| Stopping early or asking questions | A `Stop` hook sends the agent back to work (at most twice) while budget remains. |
| Repeating itself | An exact repeat of code and settings is answered from the log at no cost. `evaluate` reports how correlated a run's scores are with the baseline and the best run. |

Three honest limits:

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
- **The hindsight guards stop the obvious routes, not all of them.** With
  names hidden and dates refused, the LLM cannot simply write down what it
  remembers about a company or a day. It can still favour ideas it has read
  worked in these years, and code written to get around the check could
  recognise a stock from its price history, or find a date by counting days
  from the start of the data. This applies to validation and to the
  sealed test period alike, since both lie before the model's training
  cutoff. The clean check is data from after that cutoff: keep scoring the
  chosen configuration as new prices arrive.

One side effect of hiding the tickers: the rows reach the model in the order
of the hidden ids, and the ids differ between workspaces. A model that samples
rows (LightGBM with `subsample`, for one) can therefore give slightly
different scores for the same file in two workspaces. Within a workspace the
same file always gets the same ids, so a rerun reproduces.

Outside `--demo`, every score the agent or the harness asks for lands in the
referee's `evaluation_log.jsonl` like anyone else's, with its split, so the
count of looks at the validation data stays honest.

Cost tracking: spend is counted from the token usage on each API response as it
streams, using the price table in `agent/budget.py`, and at the end the figure
Claude Code reports is shown next to it. The cap is checked between responses,
so spend can pass it by at most one response. If you use a model that is not in
the price table, only Claude Code's own cap applies.

## Reading the report

The report has three parts worth reading in order.

**Shortlist on validation.** The few configurations chosen on dev, each with
its one validation result, next to the baseline's. The pick is the one that
was best on dev, not the one that turned out best on validation: choosing on
validation would use it up.

**How much to trust this.** Two yardsticks for luck. A Sharpe ratio measured
over N trading days has a standard error of about sqrt(252 / N): roughly 0.5
on the four years of validation and 0.6 on the three of dev (Lo, 2002). And
when K configurations with no edge are compared, the best one sits above the
typical one by a known multiple of that error (0.56 for 2, 1.16 for 5, 1.54
for 10, 1.87 for 20). The report works both out for the number of looks
validation has had and the number of tries on dev. A lead over the baseline
smaller than that figure is what luck alone produces. The second number
assumes the tries are unrelated, and variations of one idea are not, so read
it as an upper yardstick, not as a test. A proper paired test against the
baseline needs daily returns from the referee and is not built yet.

**All configurations, ranked on dev.** Every valid, evaluated configuration
with the baseline marked, then the detail of each run, failures and the
agent's notes.

The test period is still sealed. Pick one configuration and open the test set
once. Keep in mind that the LLM has read about the test years too (see the
limits above), so the cleanest evidence is how the pick does on prices that
did not exist when the model was trained.

## Tests

```bash
python -m pytest tests/agent_tests     # or plain `python -m pytest` for everything
```

About 290 tests, around five minutes (every training run in them is two
processes). They run on simulated prices through the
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
| `training.py` | Validates a request, snapshots the code, launches the runner for each phase, records the run. |
| `runner.py` | The training subprocess, run once per phase (dev, then validation): sandbox, hidden tickers, look-ahead checks, labels, fit, predict. |
| `strategy_check.py` | Static check of strategy code: imports, file and network access, fixed dates. |
| `shortlist.py` | Picks the best configurations on dev and scores them on validation when a session ends. |
| `noise.py` | Sharpe standard error and the best-of-N luck figure used in the report. |
| `modelspec.py` | Models offered and the parameters each accepts. |
| `budget.py` | Run and dollar caps, cost from token usage. |
| `research_log.py` | Append-only log, ranking on dev, the summary the agent reads (dev results only). |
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

Scoring on a dev period and keeping validation for a shortlist is the usual
answer to backtest overfitting (Bailey and López de Prado, "The Deflated
Sharpe Ratio", 2014). Hiding identifiers and dates from the LLM follows the
look-ahead concern raised for LLMs in finance: a model asked about a period it
was trained on can answer from memory.
