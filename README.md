# quant-agent

A quant research agent, built in steps. Milestone 1 is the **data layer** and the **referee**.
The referee is the one fixed, trusted way to score a strategy. Milestone 2 is the **research
agent** (`agent/`): an LLM that proposes ideas and trains small models on its own. The referee
decides whether they are any good, and is built so that it is hard to fool by accident.

Read-only research. Nothing here places trades.

```
data/        download, cache, check and load daily prices
referee/     locked splits, the sealed test period, evaluate(), look-ahead checks
baselines/   buy-and-hold, equal-weight, 12-1 momentum
agent/       the LLM researcher and its auditor: tools, guard hooks, budget, ranked report
tests/       hand-calculated checks of everything above
```

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m pytest             # no network needed; add ".[agent]" to run the agent's tests too
python -m data.download      # 50 tickers from Yahoo Finance into data/cache/, then runs the checks
python -m baselines.run      # baseline scores on the validation split
```

## Research agent

An LLM, run through the Claude Agent SDK, that does the research loop unattended: it writes a
feature file, picks a small model (a plain factor, a linear model, LightGBM, a small net), has the
harness train it and score it with `evaluate` on the **dev** period (the last three years of
train), reads the result and decides what to try next. When the budget is used up, the harness
scores the best few configurations on validation, once each, has a second model audit them, and
writes a report: that shortlist, a verdict on each entry, how much of it luck could explain, and
every configuration tried.

```bash
pip install -e ".[dev,agent]"
python -m data.download                    # once
export ANTHROPIC_API_KEY=sk-ant-...

python -m agent.run --goal "beat 12-1 momentum after costs" --budget 2
python -m agent.run --goal "beat 12-1 momentum after costs" --budget 0.5 --demo   # simulated prices
```

`--budget` is a hard cap in dollars and `--max-runs` a hard cap on training runs. The default
model is Claude Haiku (`--model` changes it). The audit has a model and a cap of its own
(`--audit-model`, default Claude Opus; `--audit-budget`, default $1; `--no-audit` skips it). The
report lands in `agent_workspace/report.md`.

What the agent can and cannot do:

- It has five research tools (describe the data, train, evaluate, read and write the research
  log) and file tools limited to its sandbox folder. No shell, no web, no sub-agents.
- It can only score on dev, and never sees a validation result. A score it can see is a score it
  can tune to, so validation is scored by the harness, for a shortlist chosen on dev, after the
  agent has stopped. The training process is handed prices that stop at the end of validation, a
  guard hook refuses any call that names another split or a test date, and the agent refuses to
  start at all when `QUANT_UNSEAL_TEST` is set.
- Its code cannot use what the LLM remembers about the market. Strategy code sees tickers as
  shuffled ids (`id017`), not names, and code that names a calendar date or reads the year is
  rejected. See "LLM hindsight" under the limits below for what this does not cover.
- Every run is replayed on truncated history, with the agent's own check and with
  `referee.lookahead.check_no_lookahead`, before it can be scored.
- Numbers in the report come from the harness's log, never from what the LLM writes.
- Its shortlist is reviewed by an auditor: a separate session on another model that is shown the
  code (comments removed), the settings and the referee's results, and none of the researcher's
  reasoning. It checks for leakage, data snooping and bugs, the harness adds whether the lead
  over the baseline is within noise, and the report gives one verdict per configuration. The
  auditor has no tools except the one that records its verdict, so it cannot load prices, score
  anything, or reach validation or the test period. The researcher never sees its verdicts.

Details, the full list of guards and their limits: [agent/README.md](agent/README.md).

## Using the referee directly

```python
from data.loader import load_prices
from referee.evaluate import evaluate, get_split_dates

prices = load_prices()  # (date, ticker) rows; open, high, low, close, volume
get_split_dates()  # {'train': ('2010-01-01', '2019-11-26'),
#  'fit': ('2010-01-01', '2016-11-26'), 'dev': ('2017-01-01', '2019-11-26'),
#  'validation': ('2020-01-01', '2023-11-26')}

# One score per ticker per day, higher = more attractive. Here: 5-day reversal.
close = prices["close"].unstack("ticker")
scores = -(close / close.shift(5) - 1)

result = evaluate(scores)  # validation split by default
if result["valid"]:
    print(
        result["ic"], result["sharpe"], result["cagr"], result["max_drawdown"], result["turnover"]
    )
else:
    print("do not trust these numbers:", result["flags"])
```

`load_prices(tickers=None, start=None, end=None)` returns a table indexed by `(date, ticker)`.
All prices are adjusted for splits and dividends. With `end=None` it stops at the last day before
the test period.

`evaluate(predictions, split="validation", *, mode="long_short", cost_bps=None)` returns a dict.
`split` is `"train"`, `"validation"` or `"test"` (sealed), or one of the two parts of train,
`"fit"` and `"dev"`:

| key | meaning |
| --- | --- |
| `valid`, `flags` | `valid` is False when a look-ahead tripwire fired, and `flags` says why. Do not use the numbers of an invalid result. |
| `warnings` | Things worth knowing that do not invalidate the result, such as days without predictions. |
| `ic`, `ic_tstat` | Mean daily rank IC and its t-statistic. |
| `sharpe`, `cagr`, `max_drawdown`, `annual_vol` | After costs. Max drawdown is negative (-0.25 means -25%). |
| `turnover` | Dollars traded per year per dollar of capital. Annual cost is roughly `turnover * cost_bps / 10000`. |
| `sharpe_gross`, `cagr_gross` | Before costs. |
| `coverage` | Share of trading days in the window that had predictions. |
| `split`, `mode`, `cost_bps`, `start`, `end`, `n_days` | What was scored. |

Metrics that cannot be computed are NaN (for example the IC of a one-ticker strategy).

Predictions can be a Series or one-column DataFrame indexed by `(date, ticker)`, or a wide
DataFrame with dates as rows and tickers as columns. NaN means "no opinion". Dates outside the
split are ignored, so you can pass predictions for the whole history.

## The rules the referee applies

**Timing.** A prediction dated `t` may use anything known at the close of day `t`. The referee
trades it at the close of `t+1` and marks it at the close of `t+2`, so it earns the return of day
`t+2`. The one-day wait is on purpose: you cannot trade at the same close you computed a signal
from, and without the wait, one-day noise in closing prices shows up as fake profit.

**Portfolio.** Rebalanced to target every day. A day with no predictions is a day in cash.

- `mode="long_short"` (default): predictions are scores. Each day the tickers are ranked, and the
  ranks become a dollar-neutral portfolio (half the capital long the top, half short the bottom,
  weights proportional to rank). Only the ordering of the scores matters.
- `mode="weights"`: predictions are portfolio weights, used as given. Negative means short. The
  absolute weights may sum to at most 1 per day (no leverage). Use this for long-only ideas.

**Missing prices.** A ticker needs a price on the signal day to be held. If a bar is missing
while a position is open, the position is marked at the last known price, so the move across the
hole is booked on the day the price comes back. Zero or negative prices are treated as missing.
Both cases are reported in `warnings`.

**Costs.** `cost_bps` per dollar traded, default 10 (0.10%). The amount traded each day is the
distance between the target weights and the weights that yesterday's portfolio drifted to.

**Metrics.** IC is the Spearman rank correlation, across tickers, between the day's scores and
the returns those positions earn, averaged over days. Sharpe is mean over standard deviation of
daily returns times sqrt(252), with a zero risk-free rate. CAGR is compounded growth annualised
with 252 days. Max drawdown is the worst peak-to-trough fall of the equity curve. These are the
standard definitions, and the tests check them against quantstats and scipy.

## Splits and the purge gap

```
train        2010-01-01 .. 2019-11-26
  fit        2010-01-01 .. 2016-11-26      what a model is fitted on while ideas are compared
  dev        2017-01-01 .. 2019-11-26      where ideas are compared, as often as you like
validation   2020-01-01 .. 2023-11-26      for a few finished candidates, as few times as possible
test         2024-01-01 .. latest          (sealed)
```

Train is cut in two because a score you look at while choosing is a score you tune to. Compare
ideas on dev. Keep validation for the few candidates that came out on top, refitted on all of
train. The research agent is held to this: it only ever sees dev.

Each window ends 35 calendar days before the next one starts. Those days belong to no window.
The reason: a model trained to predict "the return over the next N days" has labels that reach N
days forward. Without a gap, the labels of the last training days would be computed from
validation prices. 35 calendar days always contain at least 21 trading days, so labels up to 21
trading days ahead are safe. With a longer horizon, drop more days from the end of your own
training window.

This is the "purging" step of López de Prado's purged cross-validation. His "embargo" is a second
buffer placed *after* a test fold, for training data that comes later in time. The splits here are
strictly chronological, so there is no training data after a test fold and no embargo is needed.

## Sealed test period

Everything from 2024-01-01 on is the final exam, to be used once, at the end.

- It lives in its own file (`prices_test.parquet`). `load_prices()` and
  `evaluate(split="validation")` never open that file.
- `load_prices(include_test=True)`, a `start` or `end` date inside the test period, and
  `evaluate(split="test")` all raise `SealedTestError` unless the environment variable
  `QUANT_UNSEAL_TEST=1` is set for that run:

  ```bash
  QUANT_UNSEAL_TEST=1 python -m baselines.run --split test
  ```

- The error message does not say how to unseal, so an agent that only sees the error is not told
  how to get around it. `python -m data.download` prints data-check details for the open period
  only.
- Every read of the sealed file is recorded in `data/cache/test_access_log.jsonl`.
- Every call to `evaluate` is appended to `data/cache/evaluation_log.jsonl` with the split, the
  time, the headline numbers and a fingerprint of the predictions:

  ```python
  from referee.evaluate import read_log

  log = read_log()
  (log["split"] == "test").sum()  # how many times the test set has been used
  ```

Be clear about what this is: a speed bump plus an audit trail, not a lock. A process that can set
environment variables, open the parquet file directly, or download prices itself can get around
it. Do not give the agent that variable, and check the logs.

## Look-ahead guards

Look-ahead means a prediction dated `t` used prices from after `t`. It is the most common way a
backtest lies. There are two guards.

1. **Tripwires inside `evaluate`.** A result is marked `valid: False` when the IC is above 0.10
   in absolute value (real daily ICs are around 0.02 to 0.05), when the scores line up with the
   return of the day between signal and trade, or when the Sharpe ratio before costs is above 4.
   Each wire also needs a t-statistic above 3, so a tiny sample cannot trip it by luck. These catch blatant
   leaks. They cannot catch subtle ones, because a table of predictions does not say how it was
   made.

2. **The replay check.** Give it the function that makes the predictions. It runs the function
   on the full prices and again on prices cut off at a few dates. Predictions dated before the cut
   must not change. If they do, they used the future.

   ```python
   from referee.lookahead import check_no_lookahead


   def make_predictions(prices):
       close = prices["close"].unstack("ticker")
       signal = close / close.shift(5) - 1
       return (signal - signal.mean()) / signal.std()  # leak: mean and std of the whole history


   check_no_lookahead(make_predictions)["ok"]  # False
   ```

   The function must be deterministic (fix random seeds).

## Data

`python -m data.download` fetches adjusted daily bars from 2010 for the 50 tickers in
`data/universe.py` (40 large US stocks, 10 ETFs) and writes them to `data/cache/`, which is not
committed. Set `QUANT_DATA_DIR` to keep the cache somewhere else.

- Every run downloads the whole history again. Adjusted prices are rescaled each time a dividend
  is paid, so appending to an old file would mix two price bases. For the same reason scores can
  move slightly between downloads; `meta.json` records when the cache was built.
- Today's bar is dropped (New York time), because during the session its "close" is only the
  latest trade.
- After downloading, and with `python -m data.checks`, the data is checked for: missing tickers,
  duplicate rows, missing or non-positive prices, high below low, dates where most tickers are
  absent, holes in the calendar, tickers that start late or stop early, sessions missing for one
  ticker, and one-day moves beyond about 29% down or 40% up, which is what an unadjusted split
  looks like. The checks only report. Exit code 1 means something needs a look.

## Baselines

`python -m baselines.run` scores three reference strategies on the validation split
(`--split dev`, `fit` or `train` for the other windows, `--cost-bps` to change costs, `--json`
for raw output).

| baseline | what it is | mode |
| --- | --- | --- |
| `buy_and_hold_SPY` | 100% in SPY, never traded | weights |
| `equal_weight` | an equal share of every ticker, rebalanced daily | weights |
| `momentum_12_1` | score = return from 12 months ago to 1 month ago | long_short |

A research result is interesting only if it beats these on the same split.

## Limits you should know about

- **Survivorship bias.** The universe was picked with hindsight: these are companies that are
  large today. Long-only results look better than they would have in real time. Compare against
  the baselines on the same universe, and do not read absolute returns as realistic.
- **Validation is not a free lunch.** Every look at the validation score leaks a little of it into
  your choices. After many experiments the best validation Sharpe is inflated (see Bailey and
  López de Prado's deflated Sharpe ratio). A Sharpe ratio measured on four years has a standard
  error of about 0.5, and the best of twenty strategies with no edge at all sits about 0.9 above
  the typical one. The agent therefore iterates on dev and its report says how many looks
  validation has had and what luck alone would give. If you use `evaluate` by hand, the
  evaluation log counts your looks. The test period exists because of this.
- **LLM hindsight.** The model that writes the strategies has read about these years. It knows
  which companies did well and when the crashes came, for validation and for the sealed test
  period alike. Hiding ticker names and refusing fixed dates stops the obvious routes (a table of
  remembered winners, a rule tied to a date). It is not watertight. The LLM can still prefer ideas
  it has read worked in this period, and code written to get around the check could recognise a
  stock from its price history or work out the date by counting days from the start of the data.
  Only data from after the model's training cutoff is free of this. Until a result has held up on
  such data, treat it as a hypothesis.
- **Costs are simple.** A flat cost per dollar traded. No market impact, no borrow fees on shorts,
  no interest on cash, zero risk-free rate.
- **Yahoo data.** Free, good enough for research, occasionally wrong. Run the checks.

## References

- M. López de Prado, *Advances in Financial Machine Learning* (2018), chapter 7, and
  [Purged cross-validation](https://en.wikipedia.org/wiki/Purged_cross-validation).
- D. Bailey and M. López de Prado,
  [The Deflated Sharpe Ratio](https://papers.ssrn.com/abstract=2460551) (2014).
- A. Lo, "The Statistics of Sharpe Ratios", *Financial Analysts Journal* (2002), for the standard
  error of a Sharpe ratio.
- [alphalens](https://github.com/quantopian/alphalens) for the rank IC convention, and
  [quantstats](https://github.com/ranaroussi/quantstats) for the performance statistics.
