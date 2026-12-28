# quant-agent

A quant research agent, built in steps. Milestone 1 is the **data layer** and the **referee**.
The referee is the one fixed, trusted way to score a strategy. Milestone 2 is the **research
agent** (`agent/`): an LLM that proposes ideas and trains small models on its own. The referee
decides whether they are any good, and is built so that it is hard to fool by accident.

Read-only research. Nothing here places trades. The furthest it goes is writing down, each
day, what a model you chose would hold next (`python -m agent.predict`).

```
data/          download, cache, check and load daily prices (Yahoo, or Sharadar for a larger list),
               and company financials, company events and insider trades as they were known
               on each day (Sharadar), and company announcements from the SEC
referee/       locked splits, the sealed test period, evaluate(), the rules that turn scores into
               positions, look-ahead checks, paired tests
baselines/     buy-and-hold, equal-weight, 12-1 momentum
agent/         the LLM researcher and its auditor: tools, guard hooks, budget, ranked report
               and the daily predictions of a run you follow (agent/predict.py)
tests/         hand-calculated checks of everything above
settings.toml  the agent's run settings: model, budgets, shortlist size. Edit this one.
.env.example   copy to .env and put the API key there (.env is not in git)
```

## Setup

Python 3.10 or newer. Every command in this file is typed in a terminal that is open in the
repository folder. A line that begins with `python -m` or `pip` is the same in Windows
PowerShell and in bash (Linux, macOS). Where the two differ, both forms are given.

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

If PowerShell answers that running scripts is disabled on this system, allow it once with
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` and run the second line again.

Linux and macOS (bash):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

The first line makes a folder `.venv` that holds this project's own copies of the packages,
and the second switches the terminal to it (the prompt then begins with `(.venv)`). Run the
second line again in every new terminal window, before anything else.

Then, in either:

```bash
python -m pytest             # no network needed; add ".[agent]" to run the agent's tests too
python -m data.download      # 50 tickers from Yahoo Finance into data/cache/, then runs the checks
python -m baselines.run      # baseline scores on the validation split
```

`python -m data.download` is the free way to get prices. With a Sharadar subscription leave it
out and follow [Everything together](#everything-together-on-sharadar-data-in-order) instead:
the two build the same cache folder, and each moves the other's cache aside when it runs.

PyTorch is optional and installed by itself, with the same line on every system:
`pip install torch`. It is needed only for neural nets the research agent writes itself (the
model `custom`). Everything else works without it, the built-in small neural net (`mlp`)
included.

## Research agent

An LLM, run through the Claude Agent SDK, that does the research loop unattended: it writes a
feature file, picks a model (a plain factor, a linear model, LightGBM, a small net, or one it
writes itself, with PyTorch if that is installed), has the
harness train it and score it with `evaluate` on the **dev** window (2011 to 2019, walked through
in four periods with the model fitted again before each), reads the result and decides what to try
next. It can also blend several of its runs into one: the harness chooses members and weights
before each period from the periods before it. A recipe that does not beat the plain average of
its pool on the last dev period is replaced by that plain average, and a blend that does not beat
its best member there is kept out of the shortlist. When the budget is used up, the harness
scores the best few configurations on validation, once each, has a second model audit them, and
writes a report: that shortlist, a verdict on each entry, a paired test of each entry against the
baseline that says whether its lead is more than luck, and every configuration tried.

Once a search is done, `python -m agent.ablation --workdir <workspace>` shows which of the input
groups (financials, events, insider trades, industries, announcement scores) the chosen model
really leans on: it trains the run again with one group scrambled at a time and reports how far
the dev result falls, with a paired test that says whether the fall is more than the noise of the
days in dev. The run was picked on those same dev periods, so a small fall can still be chance,
and the report says how large that chance is. Dev only, and every scored variant is counted as a
try. See
[Which inputs help](agent/README.md#which-inputs-help-the-ablation-report).

A session is **buy-only** unless told otherwise: a strategy buys the best fifth of its ranking,
keeps a stock until it has left the best two fifths, puts the same amount in each, and never
sells short. The bar it has to beat is the market itself: every stock on the list held in equal
amounts, paying the same trading costs. Once a model is trained, the agent can also try other
**trade rules** on its stored scores (hold more or fewer names, weight them differently, trade
weekly, leave small differences alone). Each set of rules is a configuration of its own and
counts as a try, exactly like another model. `--book long_short` gives the earlier kind of
session, in which every stock is held long or short and the bar is 12-1 momentum. See
[agent/README.md](agent/README.md#buy-only-and-long-short-the-book).

```bash
pip install -e ".[dev,agent]"
python -m data.download                    # once

python -m agent.run --goal "beat the market after costs" --budget 2
python -m agent.run --goal "beat the market after costs" --budget 0.5 --demo   # simulated prices
```

The model is paid for in one of two ways, and the commands are the same for both.

- **With a Claude subscription (Pro or Max)** there is no key and no key step. Log in once
  with Claude Code, Anthropic's command-line program (<https://claude.com/claude-code>): type
  `claude` in a terminal, then `/login`, and follow the browser. The agent runs through that
  same program and uses its login. Every run then prints a line that begins
  `[harness] API key: none found.`, which is what it should print. The dollar figures of
  `--budget` and of the report are then an estimate: what the same tokens would cost at the
  API's list prices. Nothing is charged per token (unless you have switched on paid extra
  usage in your Claude account). The figures still end a session at its cap, and the run
  counts against the usage limits of your plan. See
  [agent/README.md](agent/README.md#keep-going-until-you-stop-it) for what a search does
  when it meets such a limit.
- **With an API key** from console.anthropic.com every token is paid for, and the dollar
  figures are what is spent. Put the key in `.env` (see
  [Settings and the API key](#settings-and-the-api-key)), or set it for the terminal window:

  ```powershell
  $env:ANTHROPIC_API_KEY = "sk-ant-..."      # Windows PowerShell
  ```

  ```bash
  export ANTHROPIC_API_KEY=sk-ant-...        # Linux, macOS
  ```

PyTorch, which lets the agent write neural nets of its own, is optional: see [Setup](#setup).

`--budget` is a hard cap in dollars and `--max-runs` a hard cap on training runs. The default
model is Claude Haiku (`--model` changes it). The audit has a model and a cap of its own
(`--audit-model`, default Claude Opus; `--audit-budget`, default $1; `--no-audit` skips it). The
report lands in `agent_workspace/report.md`.

Every session is also filed in a library (`research_memory/`), shared by all workspaces, so that
the number of configurations tried carries over when the data or the workspace changes and the
report can say how much of a result luck alone would explain. The researcher itself starts from
scratch unless asked otherwise: `--recall` shows it what earlier sessions tried (dev results
only, never validation) and `--references` gives it a short reading list of published ideas.
`python -m agent.library show` lists what is on file. See
[agent/README.md](agent/README.md#the-library-one-count-of-tries-across-workspaces).

To let it research for as long as you like, add `--keep-going`: the harness starts round after
round, each a session with a fresh context and the usual limits, until you stop it with Ctrl+C
(or `python -m agent.run --stop` from another window). While it runs it sees dev only; the
shortlist is scored on validation once, when you finish the search. A pause scores nothing and
the same command carries on later, also after a usage limit, a crash or a restart. Caps on the
whole search (`--total-budget`, `--total-runs`, `--max-hours`) are there when you want them. See
[agent/README.md](agent/README.md#keep-going-until-you-stop-it).

To see the research instead of reading reports, `python -m agent.dashboard` writes
`dashboard.html` and opens it in the browser: for every workspace under `runs/`, how $1 would
have grown in each strategy next to the baseline, the falls on the way, the dev result next to
the validation result, and all workspaces side by side, with the terms explained in plain words.
It reads the workspaces and changes nothing. See
[agent/README.md](agent/README.md#the-dashboard-the-research-in-charts).

### Settings and the API key

Everything a flag can set has a line in [`settings.toml`](settings.toml), with a comment on what
it does: the model, the two budgets, the cap on runs, the size of the shortlist, the universe,
buy-only or long-short.
Change it there and it holds for every run started from this folder. A flag on the command line
still wins for that one run, and `--settings other.toml` uses another file. A name the file does
not know is an error, so a typo cannot leave a budget at its default without you noticing.

The API key is kept out of that file, because the file is in git. The agent takes the key from
the `ANTHROPIC_API_KEY` environment variable, as above, or from a file named `.env` in the folder
you run from:

```powershell
Copy-Item .env.example .env        # Windows PowerShell; then put your key in .env (notepad .env)
```

```bash
cp .env.example .env               # Linux, macOS; then put your key in .env
```

The same file holds the Sharadar key and the name and email the SEC asks for, each on a line
of its own. With a Claude subscription leave the `ANTHROPIC_API_KEY` line of the copy as it
is: the stand-in `sk-ant-...` is never taken for a key. Change the file in an editor. A file
made in PowerShell with `echo ... > .env` is read as well, whichever way Windows encoded it.

`.env` is listed in `.gitignore`. A key in the environment wins over the file, the key is never
printed or written to the log or the report, and the code the LLM writes is not allowed to read
the file. A key written into `settings.toml` by mistake stops the run with a message.

### A first run, step by step

1. **Install and download**, as above: `pip install -e ".[dev,agent]"`, then
   `python -m data.download`. The download needs to be done once. Doing it again later gives a
   new dataset, and runs made on the old one are no longer ranked (see
   [agent/README.md](agent/README.md)).
2. **Give it the key, or the login.** With a Claude subscription there is nothing to do here
   once Claude Code is logged in (`claude`, then `/login`). With an API key: copy
   `.env.example` to `.env` and put the key there, or set `ANTHROPIC_API_KEY` in the terminal.
   Both are shown above, for PowerShell and for bash.
3. **Rehearse on simulated prices**, in a workspace of its own. This checks the install and the
   key or the login for a few cents (of usage, with a subscription), and the numbers mean
   nothing:

   ```bash
   python -m agent.run --goal "beat the market after costs" --budget 0.5 --max-runs 8 --demo --workdir runs/demo
   ```

   The first lines it prints say which settings file and which key it found. With a
   subscription one of them begins `[harness] API key: none found.`, and the session carries
   on with the login. The report is `runs/demo/report.md`. To see the workspace in charts, run
   `python -m agent.dashboard`: it looks in `runs/` and in `agent_workspace/` when no folder
   is named.
4. **Run it on real prices** with the settings as they come: Claude Haiku, $2 for the
   researcher, up to $1 more for the auditor, 20 training runs, a shortlist of 3, buy-only.

   ```bash
   python -m agent.run --goal "beat the market after costs"
   ```

5. **Read `agent_workspace/report.md`** from the top: the shortlist on validation, the auditor's
   verdict on each entry, then "How much to trust this". The line that matters most is the
   paired test of the pick against the baseline. Expect `caution` far more often than `pass`: on
   four years of validation a lead has to be large (about half a Sharpe point or more over a
   close relative of the baseline) before it is distinguishable from luck. In a buy-only session
   also read "How the scores are traded": a book that only swings more than the market (a beta
   above 1) earns more in rising years without any skill in picking.
6. **Then change one thing at a time** in `settings.toml`. Keep in mind that every extra run and
   every extra shortlist entry is one more try at the same data, so `max_runs` and `shortlist`
   are not free to raise: the report's luck allowance grows with them. Use a new `--workdir` for
   a clean count, and when you change `book`: buy-only and long-short results are never ranked
   together.

If a session is cut short, `python -m agent.run --score-shortlist --audit-shortlist` finishes
the job from the log without running the researcher again. It works on the data the workspace's
last session used, so there is nothing to retype.

### Everything together on Sharadar data, in order

The parts described in this file were built one after another, and each has a section of its
own. This is the one list that uses all of them, in the order to run them, with a Sharadar
subscription that has prices, fundamentals, events and insiders (the Bundle). Follow it from
the top after every `git pull`. Each step says when it can be left out.

The lines are written for Windows PowerShell, each on one line. In bash they are the same
with `/` in place of `\` in the paths (`runs/real1`), except where a step gives another line
for bash.

**1. Packages.** In every new terminal window, switch to the project's packages first (bash:
`source .venv/bin/activate`; [Setup](#setup) makes the folder if it is not there yet). After a
`git pull`, install again, because a new version may need a package the old one did not. The
quotes are needed.

```powershell
.venv\Scripts\Activate.ps1
pip install -e ".[dev,agent]"
```

**2. Keys.** They are in a file named `.env` in this folder. If you have none yet, copy the
template (bash: `cp .env.example .env`). Leave this line out when `.env` is there already: the
copy would replace it, and your keys with it.

```powershell
Copy-Item .env.example .env
```

Then open the file (`notepad .env`; bash: any editor) and fill in two lines:
`SHARADAR_API_KEY=` with the key from your Sharadar account page, which step 3 needs, and
`SEC_USER_AGENT=Your Name your@email` with your own name and email address, which step 5
needs. With a Claude subscription leave the `ANTHROPIC_API_KEY` line as it is and log in once
with Claude Code (`claude`, then `/login`); see [Research agent](#research-agent).

**3. Prices: the 1,500 most traded US stocks as of each day, with a trading cost per stock.**
One of the two lines below, not both. The first time, download Sharadar's tables (one to two
GB) and build the cache:

```powershell
python -m data.sharadar
```

When the downloaded files are already in `data\raw\sharadar`, for instance after a `git pull`
that changed how the cache is built, build from them without downloading anything. Measured
here on 4 cores, the build of the prices took under two minutes and 3 GB of memory. This
line also builds the financials and the events again when their files are there, so step 4
is then only the check at its end.

```powershell
python -m data.sharadar --skip-download
```

**4. Company financials, then events and insider trades.** Each line downloads its tables
and adds them to the cache of step 3 without changing the prices. Needed once; the last line
checks the cache and is worth running after every build.

```powershell
python -m data.sharadar --add-fundamentals
python -m data.sharadar --add-events
python -m data.checks
```

**5. Optional: announcement texts and their scores.** This is the one data step that costs
usage, so try 20 texts first: download them, look at three exactly as the model is sent
them, check that names and years are hidden, and score the 20 (the scoring asks before it
starts).

```powershell
python -m data.edgar --limit 20
python -m agent.text_scoring --show 3
python -m agent.text_scoring --check-hiding 20
python -m agent.text_scoring --limit 20
```

Then all of them. The download takes hours and can be stopped and started again, the second
line prints how many texts, tokens and dollars the scoring is before anything is sent, and
the scoring asks before it starts.

```powershell
python -m data.edgar
python -m agent.text_scoring --estimate
python -m agent.text_scoring
python -m data.edgar --build
```

**6. Is the pipeline sound?** First on simulated prices. This needs no downloaded data and
calls no language model, and took about a minute on Linux and a minute and a half on a Windows
machine. A check that prints nothing for five minutes is stuck: stop it with Ctrl+C. It is the
first time the worker processes that compute a strategy's features are started on your
machine, so on Windows it is the first thing to try:

```powershell
python -m agent.sanity --demo --models ridge
```

Then on your prices. Each of the two has to print `Sanity check PASSED` before any result
counts. The second one is made of training runs on the real list, so it needs their time and
memory (below).

```powershell
python -m agent.sanity --models ridge,lightgbm
```

**7. Research.** Use a new `--workdir` for a new search, and for every kind of data: with
other columns, or after a rebuild of the prices, it is another dataset. This line starts
round after round until 60 training runs are done or you stop it:

```powershell
python -m agent.run --goal "beat holding the market after costs" --workdir runs\real1 --fundamentals --events --keep-going --total-runs 60
```

To stop it before that, press Ctrl+C in its window and answer its question, or type one of
the next two lines in a second window. This one finishes the search: the shortlist is scored
on validation, once, and audited, and the report is final.

```powershell
python -m agent.run --workdir runs\real1 --stop
```

This one only stops it, and nothing is scored:

```powershell
python -m agent.run --workdir runs\real1 --pause
```

After a pause, also after a usage limit, a crash or a restart of the computer, the line that
started the search carries it on where it stands. To finish a paused search without
researching further:

```powershell
python -m agent.run --workdir runs\real1 --finish
```

Then read `runs\real1\report.md` from the top.

**8. Which inputs does the chosen run lean on?** For after the search is finished. It uses
dev only and calls no language model. It trains the run again several times (six for a search
with financials and events, each the dev phase of a training run only) and prints an estimate
of the time first.

```powershell
python -m agent.ablation --workdir runs\real1
```

**9. Daily predictions**, once you have chosen a run to follow. Put its id from the report in
place of `r012`. The first line is typed once, the second on every trading day after it.

```powershell
python -m agent.predict --workdir runs\real1 --run r012 --update
python -m agent.predict --workdir runs\real1 --update
```

**10. Charts** of every workspace under `runs\`, at any time, also while a search runs:

```powershell
python -m agent.dashboard
```

What to know before starting:

- **Memory.** On 1,500 stocks one training run needs 9 to 12 GB at its peak, and the sanity
  check is made of training runs. On a machine with 16 GB or less, build with `--size 1000`
  or `--size 500` (step 3 again with that flag; the financials and events of step 4 are then
  built again by themselves when the downloaded files are there; see
  [the larger stock list](#a-larger-stock-list-without-survivorship-bias)).
- **Step 3 again undoes steps 4 and 5 in part.** A rebuild of the prices builds the
  financials and the events again from the downloaded files, and removes the table of
  announcement scores, because each belongs to one set of prices. The downloaded texts and
  their scores are kept: `python -m data.edgar` and `python -m data.edgar --build` bring the
  table back without scoring anything twice.
- **A cache built by an earlier version** (500 stocks, no `dollar_volume` column) has no cost
  per stock, and with financials added its volume carries a weak tell of later dividends.
  Step 3 with `--skip-download` builds it again from the files already downloaded; do that
  before adding anything to it.
- **Announcement scores come with a standing doubt** (the scoring model may know how things
  went on, see [below](#company-announcements-scored-by-a-language-model)), so start without
  `--announcements`, and add it in a workspace of its own to see what it changes.
- **`--keep-going`** runs round after round until `--total-runs` is reached or you stop it.
  Only then is validation looked at, once. Without it the command is one session of
  `max_runs` runs.
- **Buy-only is the default.** The bar is the market: every stock on the list in equal
  amounts. A result is its lead over that bar, not its own Sharpe ratio.

What the agent can and cannot do:

- It has seven research tools (describe the data, train, evaluate, blend, try other trade rules,
  read and write the research log) and file tools limited to its sandbox folder. No shell, no
  web, no sub-agents.
- It never sells short unless the session is started with `--book long_short`, and it is always
  invested: there is no rule that moves money to cash when the market looks bad. (Trade rules
  can leave a little cash as a by-product, for instance a cap on single positions too tight for
  the number of names held. The result says how much was invested.)
- It ranks individual stocks only. The ten ETFs in a Yahoo cache are left out of its data,
  because a bond or gold fund ranked among stocks turns the book into a bet between asset
  classes. `--universe etfs` runs a session on those ETFs instead; the two are never ranked
  together. A Sharadar cache holds stocks only, so there the flag has nothing to rank and the
  command stops with `error: the price data holds no etfs`.
- It can only score on dev, and never sees a validation result. A score it can see is a score it
  can tune to, so validation is scored by the harness, for a shortlist chosen on dev, after the
  agent has stopped. The training process is handed prices that stop at the end of validation, a
  guard hook refuses any call that names another split or a test date, and the agent refuses to
  start at all when `QUANT_UNSEAL_TEST` is set.
- Its code cannot use what the LLM remembers about the market. Strategy code sees tickers as
  shuffled ids (`id017`), not names, and code that names a calendar date or reads the year is
  rejected. See "LLM hindsight" under the limits below for what this does not cover.
- Every run is replayed on truncated history, with the agent's own check and with
  `referee.lookahead.check_no_lookahead`, before it can be scored. The days at which history is
  cut are drawn from a secret, and every computation of a strategy's features runs in a process
  of its own, so code can neither know where to behave nor remember what it answered before.
- Numbers in the report come from the harness's log, never from what the LLM writes.
- Its shortlist is reviewed by an auditor: a separate session on another model that is shown the
  code (comments removed), the settings and the referee's results, and none of the researcher's
  reasoning. It checks for leakage, data snooping and bugs, the harness adds whether the lead
  over the baseline is within noise (a paired test on the two strategies' daily returns, see
  "Is a lead real?" below), and the report gives one verdict per configuration. The
  auditor has no tools except the one that records its verdict, so it cannot load prices, score
  anything, or reach validation or the test period. The researcher never sees its verdicts.

Details, the full list of guards and their limits: [agent/README.md](agent/README.md).

## Daily predictions

```bash
python -m agent.predict --workdir runs/real1 --run r012 --update   # once: choose the run
python -m agent.predict --workdir runs/real1 --update              # every trading day after
python -m agent.predict --workdir runs/real1 --status              # or --verify
```

(A workspace started with `--demo` has made-up prices that end in 2025: leave out `--update`
and add `--as-of 2025-06-02` to say which day to pretend it is.)

A backtest scores days that had already happened when the model was chosen. This command
starts the one test that cannot have that flaw: each day it saves what the run you follow
would hold next, before the close at which it would be traded, in a record that is only added
to (`<workdir>/predictions/`). Nothing is bought or sold, and nothing is scored.

It needs prices from the sealed test period, as inputs only. It reads them through a door of
its own that leaves the seal in place and logs every read, never calls the referee, and keeps
the scores of the latest day only, so nothing about 2024 onwards can be backtested through it.
`--update` downloads the day's prices into a folder of its own (`data/live/`), so the research
cache and every result made on it stay as they are. The whole of it, with the choices behind
it and its limits, is in [agent/README.md](agent/README.md#daily-predictions-a-record-made-before-the-fact).

## Using the referee directly

```python
from data.loader import load_prices
from referee.evaluate import evaluate, get_split_dates

prices = load_prices()  # (date, ticker) rows; open, high, low, close, volume
get_split_dates()  # {'train': ('2008-01-01', '2019-11-26'),
#  'fit': ('2008-01-01', '2010-11-26'), 'dev': ('2011-01-01', '2019-11-26'),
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

`evaluate(predictions, split="validation", *, mode="long_short", cost_bps=None, rules=None)`
returns a dict.
`split` is `"train"`, `"validation"` or `"test"` (sealed), or one of the two parts of train,
`"fit"` and `"dev"`. `evaluate(..., split="dev", start="2013-01-01")` scores dev from a later
period on, for data that begins too late to fit a model for the first ones; validation and test
are always scored whole.

| key | meaning |
| --- | --- |
| `valid`, `flags` | `valid` is False when a look-ahead tripwire fired, and `flags` says why. Do not use the numbers of an invalid result. |
| `warnings` | Things worth knowing that do not invalidate the result, such as days without predictions. |
| `ic`, `ic_tstat` | Mean daily rank IC and its t-statistic. |
| `sharpe`, `cagr`, `max_drawdown`, `annual_vol` | After costs. Max drawdown is negative (-0.25 means -25%). |
| `turnover` | Dollars traded per year per dollar of capital. Annual cost is roughly `turnover * cost_bps / 10000`. |
| `cost_bps`, `cost_model` | What a dollar traded cost, in basis points (1 bp = 0.01%). `cost_model` is `"flat"` when every trade paid the same rate, and `"per_stock"` when each stock had its own (see [Costs](#the-rules-the-referee-applies)); `cost_bps` is then the average rate paid. |
| `sharpe_gross`, `cagr_gross` | Before costs. |
| `coverage` | Share of trading days in the window that had predictions. |
| `split`, `mode`, `start`, `end`, `n_days` | What was scored. |
| `rules`, `book` | Only with `rules=...` (see [Trade rules](#trade-rules)): the rules in full, and what the book looked like: `long_names` and `short_names` (names held on an average day), `gross` (share of the capital invested on average), `lowest_gross` (on the day with the least), `net` (long less short), `largest_tilt` (long-short only: the largest gap between the two sides) and `largest_position` (the largest single weight on any day). |
| `periods` | The same backtest period by period (see [Splits](#splits-and-the-purge-gap)): a list of dicts with `start`, `end`, `n_days`, `sharpe`, `sharpe_gross`, `ic`, `cagr`, `max_drawdown`, `turnover`. One entry for a split that has no periods. |

Metrics that cannot be computed are NaN (for example the IC of a one-ticker strategy).

Predictions can be a Series or one-column DataFrame indexed by `(date, ticker)`, or a wide
DataFrame with dates as rows and tickers as columns. NaN means "no opinion". Dates outside the
split are ignored, so you can pass predictions for the whole history.

`evaluate(..., returns_path="somewhere.parquet")` also saves the daily returns behind the metrics
(`read_daily_returns` reads them back; columns `gross`, `net`, `traded`), and
`evaluate_with_returns` hands them back directly.

## Is a lead real?

Two Sharpe ratios do not say whether one strategy is better than the other or was luckier. A
Sharpe ratio measured on four years has a standard error of about 0.5, and the difference between
two of them can be known much better than that, or much worse. Both strategies trade the same
stocks through the same market, so a variation on the benchmark shares most of its luck with it,
while an unrelated strategy has luck of its own on top. The comparison has to be made day by day,
on the two series of daily returns:

```python
from baselines.strategies import momentum_12_1
from referee.evaluate import compare

test = compare(scores, momentum_12_1(prices), split="dev")
test["lead"], test["se"], test["p_value"]  # e.g. 0.42, 0.31, 0.09
```

`compare(predictions, benchmark, split="validation", *, mode="long_short", benchmark_mode=None,
cost_bps=None)` scores both by the rules of `evaluate` (so it is two looks at the split, and
logged as two; a call that fails returns nothing and logs nothing) and returns:

| key | meaning |
| --- | --- |
| `lead` | Sharpe ratio minus the benchmark's, after costs. |
| `se`, `tstat` | Standard error of the lead, and `lead / se`. |
| `p_value` | How often a lead at least this large would turn up if the two were in truth equally good (one-sided). 0.05 is the usual line. |
| `ci_low`, `ci_high` | 95% confidence interval of the true lead. |
| `sharpe`, `benchmark_sharpe`, `correlation` | The two Sharpe ratios, and the correlation of the two series of daily returns. The closer to 1, the smaller `se`. |
| `valid`, `flags` | As in `evaluate`, covering both sides. |
| `split`, `n_days`, `lags` | What was compared. |

This is the test of Ledoit and Wolf (2008), in its closed-form version. Each day's effect on an
estimated Sharpe ratio can be written down, the lead is the average of the day-by-day difference
between the two strategies, and its standard error is the standard error of that average. It
allows for returns on neighbouring days being alike (Newey-West, 6 lags on a few years of daily
data), because volatility clusters and positions are held for weeks. `referee/significance.py`
explains the steps, and the tests check it against statsmodels, against the textbook formula for a
single Sharpe ratio, and by simulation: equally good strategies with fat-tailed, clustered returns
are called apart about one time in twenty, as a p-value of 0.05 promises.

When you tried many things and report the best, that test is too kind: the best of twenty looks
good with no edge anywhere. `referee.significance.best_lead_test(candidates, benchmark)` takes
the daily returns of *every* candidate and asks how often the best of them would look as far
ahead as the best one does if none were truly ahead. It redraws the history in blocks of days,
the same days for all candidates, so near-copies of one idea count as one (White's reality
check). "Best" means the lead that is largest in its own standard errors, which is not always the
largest lead. The research agent's report uses it for the best dev result among everything tried.

Neither test knows about look-ahead, hindsight or how many earlier attempts you did not keep.
They answer one question: could luck alone, on these days, produce this lead?

## The rules the referee applies

**Timing.** A prediction dated `t` may use anything known at the close of day `t`. The referee
trades it at the close of `t+1` and marks it at the close of `t+2`, so it earns the return of day
`t+2`. The one-day wait is on purpose: you cannot trade at the same close you computed a signal
from, and without the wait, one-day noise in closing prices shows up as fake profit.

**Portfolio.** Rebalanced to target every day. A day with no predictions is a day in cash.

- `mode="long_short"` (default): predictions are scores. Each day the tickers are ranked, and the
  ranks become a dollar-neutral portfolio (half the capital long the top, half short the bottom,
  weights proportional to rank). Only the ordering of the scores matters. Rank one kind of asset
  at a time: the referee ranks whatever it is given, and adds a warning to the result when the
  scores put ETFs and stocks in one cross-section (`data/universe.py` says which is which).
- `mode="weights"`: predictions are portfolio weights, used as given. Negative means short. The
  absolute weights may sum to at most 1 per day (no leverage). Use this for long-only ideas.

**Trade rules.** With `rules={...}` the scores are turned into positions by the rules you give
instead: which part of the ranking is held, how the money is spread over it, and when a change
is worth trading. See [Trade rules](#trade-rules) below. `mode="long_short"` without rules is
unchanged.

**A stock list that changes over time.** A cache built by `python -m data.sharadar` says, for
every ticker and day, whether the ticker is on the tradable list (the `in_universe` column, see
[Data](#a-larger-stock-list-without-survivorship-bias)). The referee holds a ticker only on a
prediction made on such a day. A prediction for a ticker that is off the list is ignored and
counted in `warnings`, and a position is closed when its ticker drops off. A stock that stops
trading while it is held is marked at its last price, and one that failed gets one more bar that
books the loss.

**Missing prices.** A ticker needs a price on the signal day to be held. On a day without a bar
inside a stock's life (a trading halt) nothing can be bought or sold, so an order for that day is
filled at the next real close, and the position is marked there too. Whoever holds the stock
going into the hole therefore earns the whole move across it, booked on the first day without a
bar. A position asked for during the hole is opened at the price the stock comes back at and
earns nothing of that move. Where there is no later price (the stock has stopped trading) the
last known price is used. So it is for a gap of more than 63 trading days, which is a stock that
left the exchange and not a halt. The same goes for a hole that is still open on the day the last
position of the scored window is marked: no price after that day is used, so a result never
depends on what happened after its window. Zero or negative prices are treated as missing. Both
cases are reported in `warnings`.

**Costs.** A cost per dollar traded. The amount traded each day is the distance between the
target weights and the weights that yesterday's portfolio drifted to. What a dollar costs
depends on the cache:

- A cache with a fixed list (Yahoo, the demo data): 10 bps (0.10%) on every trade.
- A cache built by `python -m data.sharadar` (this version or later; one built earlier has no
  `dollar_volume` column and keeps the flat rate until it is rebuilt): a cost for each stock,
  because a list that reaches down to smaller companies holds stocks that cost more to trade. Whoever trades at once pays
  half the gap between the best buying and the best selling price (the bid-ask spread), and that
  gap is wider the less a stock is traded. The rule, in `referee/costs.py`:

      cost in bps = 10 + min(50, 10 * sqrt($1 million / dollar_volume))

  `dollar_volume` is a column of the cache: the median dollars of the stock traded per day over
  the year before the last month end, so the cost of a trade is known before the trade. The 10
  bps are the flat rate as before. The second term is half the spread; its shape and size are
  fitted to the spreads the SEC measured for US stocks by company size
  ([small-cap liquidity study](https://www.sec.gov/marketstructure/research/small_cap_liquidity.pdf),
  data of 2013), and `tests/test_costs.py` holds the rule to those numbers.

  | dollars traded a day | cost of a trade |
  | --- | --- |
  | $1 billion | 10.3 bps |
  | $100 million | 11 bps |
  | $10 million | 13 bps |
  | $1 million | 20 bps |
  | $40,000 or less, or unknown | 60 bps |

  In the SEC's data, companies worth $1 to 2 billion traded $5 to 10 million a day, which is
  about where a list of 1,500 ends. So on this list the cost runs from about 10 to about 15 bps:
  smaller companies cost more, but not much more, as long as orders are small. The build prints
  what the least traded stock on your list really trades. The spread only becomes the main cost
  far below the list, among companies that trade less than $1 million a day.

`evaluate(..., cost_bps=10)` charges one rate on every trade, whatever the cache. The result says
which was used (`cost_model`) and the average rate paid (`cost_bps`).

**Metrics.** IC is the Spearman rank correlation, across tickers, between the day's scores and
the returns those positions earn, averaged over days. Sharpe is mean over standard deviation of
daily returns times sqrt(252), with a zero risk-free rate. CAGR is compounded growth annualised
with 252 days. Max drawdown is the worst peak-to-trough fall of the equity curve. These are the
standard definitions, and the tests check them against quantstats and scipy.

## Trade rules

A model gives every stock a score. What the money does with the scores is a second decision,
and it decides how much of an edge is left after costs. `referee/portfolio.py` makes it from a
small set of rules, passed as `evaluate(scores, rules={...})`:

```python
from referee import evaluate

result = evaluate(
    scores,
    split="dev",
    rules={"side": "long_only", "hold": 0.2, "keep": 0.4, "weighting": "equal"},
)
result["book"]  # {'long_names': 100.0, 'short_names': 0.0, 'gross': 1.0, 'net': 1.0, ...}
```

| Rule | Values | What it decides |
| --- | --- | --- |
| `side` | `long_only`, `long_short` | Buy only, with all of the capital. Or half of the capital bought and half sold short. |
| `hold` | share of the ranking, up to 1 (0.5 per side when long-short) | Which stocks: the top `hold` of the day's ranking is bought (and the bottom `hold` sold short). `0.2` of 500 stocks is 100 names. The number of names is `hold` times the stocks scored that day, to the nearer whole number and never less than one. Stocks with exactly the same score are held together, so a score with few distinct values holds more names than that. |
| `keep` | share, at least `hold` | A stock that is already held stays until it has left the top `keep`. With `hold=0.2, keep=0.4` a stock is bought in the top fifth and sold only when it has fallen out of the top two fifths, so a stock that slips a few places is not sold and bought back a week later. |
| `weighting` | `equal`, `rank`, `score` | How much in each: the same amount, more in the higher ranked, or more where the score stands out further. `rank` and `score` weigh a name by how far it stands above the edge of `keep`: by its place in the ranking, or by its score (a score counts up to three standard deviations from the day's mean, so one wild value cannot take the whole book). Every name held gets something: where names stand at that edge or below it (equal scores, or `hold` of 1), the distance is taken from just below the lowest of them. |
| `risk` | `none`, `inverse_vol` | `inverse_vol` gives calmer stocks more: the weight is divided by the stock's volatility over the last 63 days, held between half and twice the typical one. |
| `max_weight` | share of the capital, or none | The most one name may take when the book is traded. What is cut off is spread over the others; if every name is at the cap, the rest stays in cash. Between two looks at the ranking a position that rises can stand above the cap until the next look. |
| `rebalance_every` | 1 to 63 trading days | How often the ranking is looked at. In between nothing is bought and the positions drift with prices. Two things are still done on the days between: a stock that loses its score (it left the stock list) is sold, with the money waiting in cash until the next look, and a book that has come to nothing is built again at once. |
| `band` | 0 to 1, in average positions | When a change is worth its cost: a position is left alone while it is within `band` average positions of its target. `0.5` with 100 names (1% each) leaves a holding alone until it is half a percent of the capital away from where it should be. A new name is always bought, a name that leaves is always sold, and a position above `max_weight` is always cut. The names that are traded take up what the others leave, and a side that would still be more than one `band` of an average position short is put on its targets in full, so the book stays invested. |

A rule left out takes the plainest value (long-short, half the ranking on each side, `keep`
equal to `hold`, rank weights, a trade every day, no band), and with all of them left out the
book is the one `mode="long_short"` builds, scores that tie included (a test compares the two
on scores with two, three and ten distinct values).

`result["book"]` says what the book looked like: `long_names` and `short_names` (names held on
an average day), `gross` (the share of the capital invested on average) and `lowest_gross` (on
the day with the least), `net` (long less short), `largest_tilt` (the furthest a long-short
book stood from having as much short as long) and `largest_position`.

What the rules can never do, whatever is asked: hold a stock that has no score that day, hold a
stock that is off the tradable list, or invest more than the capital (a book that has drifted
above it is cut back in proportion). A long-short book has both sides or nothing, and is given
as much short as long at every look at the ranking (with a `band`, to within one band of an
average position on each side); between two looks the sides drift apart with prices, and
`largest_tilt` says how far the book ever stood from balance.

The timing is the referee's as always: scores dated `t` trade at the close of `t+1`. Which
names are held and how much of each is decided from the scores, from prices up to day `t` (for
`inverse_vol`), and from the book as it stands when it is traded, which has moved with prices
up to the close of `t+1` like any real holding. Nothing later is used: a test replays every
kind of rule on cut-off history, and another checks the volatilities handed over day by day.

What they are not: a way to make money from scores that say nothing. Rules decide how
concentrated the bet is and how much of an edge trading costs eat. And the backtest charges a
cost per dollar traded with no minimum fee per order, so in a real account, where every order
has a smallest cost, `band` and `rebalance_every` matter more than they do here.

## Splits and the purge gap

```
train        2008-01-01 .. 2019-11-26
  fit        2008-01-01 .. 2010-11-26      what the first model is fitted on
  dev        2011-01-01 .. 2019-11-26      where ideas are compared, as often as you like
validation   2020-01-01 .. 2023-11-26      for a few finished candidates, as few times as possible
test         2024-01-01 .. latest          (sealed)
```

Train is cut in two because a score you look at while choosing is a score you tune to. Compare
ideas on dev. Keep validation for the few candidates that came out on top. The research agent is
held to this: it only ever sees dev.

**Walk-forward periods.** A model fitted once and then used for years is not how a strategy would
be run, and one stretch of years is a narrow exam: an idea can suit 2017 to 2019 and nothing
else. So dev and validation are each cut into periods. At the start of a period the model is
fitted again, on everything from 2008 up to 35 days before the period, and that model makes the
scores of that period only:

```
dev          2011-2012   model fitted on 2008-01-01 .. 2010-11-26
             2013-2014   model fitted on 2008-01-01 .. 2012-11-26
             2015-2016   model fitted on 2008-01-01 .. 2014-11-26
             2017-2019   model fitted on 2008-01-01 .. 2016-11-26
validation   2020-2021   model fitted on 2008-01-01 .. 2019-11-26
             2022-2023   model fitted on 2008-01-01 .. 2021-11-26
```

No score ever comes from a model that saw its own period. The scores of a window are one
backtest, and `evaluate` reports the result of the whole and of each period (`periods` in the
result), so a result that one period carries shows. `referee.splits.walk_forward("dev")` lists
the periods. The referee only scores what it is given: whoever makes the predictions does the
refitting, as the research agent's harness does. Data that begins after 2008 loses the first dev
periods (a period is used when there is about a year of history to fit on before it): the Yahoo
cache and the demo begin in 2010, so their dev is 2013 to 2019, three periods.

Refitting inside validation means the model of 2022-2023 is fitted on prices from 2020 and 2021.
That is not a leak, since every score still comes from a model that saw only earlier days, and
it is what makes validation test the same thing dev selected: a recipe (features, model,
settings) that is refitted as time moves on. The sealed test period would be scored the same
way.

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
  QUANT_UNSEAL_TEST=1 python -m baselines.run --split test       # bash: set for this one command
  ```

  ```powershell
  $env:QUANT_UNSEAL_TEST = "1"; python -m baselines.run --split test; Remove-Item Env:QUANT_UNSEAL_TEST
  ```

  The last part of the PowerShell line matters. In bash the variable is set for the one
  command. In PowerShell it stays set for as long as the window is open, and while it is set
  `python -m agent.run`, `python -m agent.sanity`, `python -m agent.ablation` and
  `python -m agent.predict` refuse to start (`error: QUANT_UNSEAL_TEST is set ...`).

- The error message does not say how to unseal, so an agent that only sees the error is not told
  how to get around it. `python -m data.download` prints data-check details for the open period
  only.
- Every read of the sealed file is recorded in `data/cache/test_access_log.jsonl`.
- One command reads the sealed files without unsealing: `python -m agent.predict`, which needs
  the latest prices as inputs for tomorrow's prediction (`store.read_sealed_inputs`,
  `loader.load_recent`). It scores nothing, and each of its reads is recorded in the access log
  of the cache it read (`data/live/cache/test_access_log.jsonl` after `--update`) with the
  purpose "inputs for daily predictions; nothing is scored". Everything that scores still goes
  through the seal, and a research session is not handed this door.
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

   By default the cuts are spread evenly over the window, which whoever wrote the function can
   work out. Pass `seed=...` to have them drawn at random, or `cuts=[...]` to name the dates. The
   research agent's harness names them, from a secret, with one inside every period it scores.

Company financials have a guard of their own, because their look-ahead does not come from a
shifted column: it comes from *when a number became public*. See
[Company financials](#company-financials).

To test all of it together, `python -m agent.sanity` runs the whole pipeline on a copy of the
prices with each day's returns shuffled among the tickers, where every score has to be zero
and a buy-only book has to earn what the market earns, and on a copy with planted signals,
which have to be found. It uses dev only and writes nothing to the real research. See
[The sanity check](agent/README.md#the-sanity-check-is-the-pipeline-itself-sound).

## Data

`python -m data.download` fetches adjusted daily bars from 2010 for the 50 tickers in
`data/universe.py` (40 large US stocks, 10 ETFs) and writes them to `data/cache/`, which is not
committed. Set `QUANT_DATA_DIR` to keep the cache somewhere else (PowerShell:
`$env:QUANT_DATA_DIR = "D:\quant-cache"`, bash: `export QUANT_DATA_DIR=/path/to/cache`; either
holds for that terminal window only, so set it again in each new one).

- Every run downloads the whole history again. Adjusted prices are rescaled each time a dividend
  is paid, so appending to an old file would mix two price bases. For the same reason scores can
  move slightly between downloads; `meta.json` records when the cache was built. The research
  agent treats a new download as a new dataset: runs it made on the earlier prices stay in its
  log but are not ranked with, or reused in place of, runs on the new ones.
- Today's bar is dropped (New York time), because during the session its "close" is only the
  latest trade.
- After downloading, and with `python -m data.checks`, the data is checked for: missing tickers,
  duplicate rows, missing or non-positive prices, high below low, dates where most tickers are
  absent, holes in the calendar, tickers that start late or stop early, sessions missing for one
  ticker, and one-day moves beyond about 29% down or 40% up, which is what an unadjusted split
  looks like. The checks only report. Exit code 1 means something needs a look.

### A larger stock list without survivorship bias

The 40 Yahoo stocks were picked because they are large today, so every one of them is known to
have done well. `python -m data.sharadar` builds the cache from [Sharadar](https://sharadar.com)
instead, whose price table keeps the companies that shrank, were taken over or went bankrupt. It
needs a paid subscription to **Prices, full history** (the 5 and 10 year plans do not reach back
far enough).

```bash
# 1. Put the key from your Sharadar account page in .env:   SHARADAR_API_KEY=...
# 2. Download the three tables (one to two GB) and build the cache:
python -m data.sharadar
# 3. Check it, and score the baselines on it:
python -m data.checks
python -m baselines.run --split dev
# 4. See whether an earlier result holds up on it, for example run r014 of the
#    session in runs/real1, trained again unchanged next to the baseline:
python -m agent.run --rerun runs/real1 r014 --workdir runs/sharadar1
```

The command reads the ticker list through Sharadar's query interface and fetches the price and
corporate action tables as whole files, which needs the key of a paid plan. If a download fails,
the tables can also be fetched by hand from Sharadar's
[bulk download page](https://sharadar.com/docs/bulk) as `stocks.csv.zip`, `tickers.csv.zip` and
`actions.csv.zip`, put into `data/raw/sharadar/`, and built with
`python -m data.sharadar --skip-download`.

What it builds, and why:

- **The 1,500 most traded US stocks, as of each day.** On the last trading day of each month,
  every US common stock is ranked by its median daily dollar volume over the year before. The top
  1,500 (`--size`) are tradable for the next month. The list for a month uses nothing from that
  month or later, and it includes companies that no longer exist. The first 500 or so are the
  large companies everyone follows. The next thousand are smaller: fewer people study them, there
  is three times the data to learn from, and they cost somewhat more to trade (see
  [Costs](#the-rules-the-referee-applies)). `--size 500` builds the list of earlier versions.
- **A watchlist for history.** A stock that joins the list needs earlier prices for its features.
  Showing all of them would leak: the row would be in the table because of what the stock did
  later. So a ticker's rows begin the day after it first ranks in the top 2,000 (`--watchlist`,
  by default 500 more than the size), and it is tradable only while it is in the top 1,500. The
  `in_universe` column says which days those are. Everything in the table on a given day is there
  because of data from before that day.
- **How much each stock is traded.** The `dollar_volume` column holds the number each ranking
  used: the median dollars traded per day over the year before the last month end. It is the same
  all month and known before the month begins, and unlike `close` and `volume` it is in real
  dollars of the time, so strategies may use its level. Trading costs are worked out from it.
- **Volume that matches the prices.** Prices are adjusted backwards for dividends, so an old
  `close` is lower than the price people paid that day. `volume` is adjusted the opposite way by
  the same factor, so `close * volume` is the dollars really traded on the day. Earlier versions
  adjusted volume for splits only. That left `close * volume` short by every dividend the stock
  went on to pay, and next to a column in true dollars it would have told a strategy how much a
  stock was going to pay out: a leak from the future. An independent review of this change found
  it, and a test now holds `close * volume` to the dollars in Sharadar's file. A cache built
  earlier keeps its old volume until it is rebuilt; with financials added, its
  `close * volume / marketcap` has a weaker form of the same tell, which only a rebuild
  (`python -m data.sharadar --skip-download`) removes.
- **Prices from 2007** (`--start`), a year before the first split, so that lookbacks of up to a
  year have history when 2008 begins. They are adjusted for splits, dividends and spinoffs.
- **A final loss for companies that failed.** A stock that stops trading is marked at its last
  price, which is about right for a takeover. After a bankruptcy the last exchange price
  overstates what holders got, so one more bar is added on the next trading day: -100% after a
  bankruptcy or liquidation, and -30% after a delisting forced by the exchange. The -30% is the
  average Shumway (1997) found for such delistings. It is a convention, not an observed price.

The build replaces `data/cache/`. A cache from the other source is not overwritten: it is moved,
with its logs, into `data/cache/replaced_<time>/`, and the command says so. The same holds when
`python -m data.download` finds a Sharadar cache. `python -m data.checks` knows the two kinds
apart: with a changing list, tickers that start late or stop early and stocks that halve in a day
are expected, and are counted without being reported as problems.

Things to know:

- **Licence.** Sharadar's data is licensed for personal use. Do not commit or share it;
  `data/raw/` and `data/cache/` are in `.gitignore`. Under its terms, a subscriber who has paid
  for less than twelve months deletes both folders within 30 days of cancelling. Prices stay on
  your machine: the research agent sends the LLM scores and summaries, never the price table.
- **Runs take longer, and need memory.** The panel has many times the rows of the Yahoo one.
  Measured on 4 cores with Sharadar's real ticker list and made-up prices of the real size (47
  million rows in): the build took under two minutes and 3 GB of memory and left about 10
  million rows in the cache. One training run of the research agent on that cache (it fits the
  model six times) took about 6 minutes with a ridge or a tree model and about 32 minutes with
  the small neural net, and needed 9 to 12 GB of memory at its peak, depending on how the
  strategy builds its features. With `--size 500` the same runs took 3 and 10 minutes and 5 to
  7 GB. On a machine with 16 GB or less, build with `--size 1000` or `--size 500`. If training
  runs time out, raise `train_timeout_s` in `settings.toml`. The table is in
  [agent/README.md](agent/README.md#run-time).
- **It is a new dataset.** Results on it are not comparable with results on the 40 Yahoo stocks,
  and the research agent does not rank the two together.
- **What is still hindsight.** Which securities count as US common stock is Sharadar's
  classification as of today. The -30% is a convention. And a list of the most traded stocks is
  not an index anyone published.

### Company financials

Prices tell how a stock moved. Financials tell how the company is doing: what it sold, what it
earned, what it owns and owes. `python -m data.sharadar --add-fundamentals` adds them to a
Sharadar cache, as a second table with one row per row of the prices. They come from Sharadar's
[fundamentals table](https://sharadar.com/docs/fundamentals), which is in the **Fundamentals**
and **Bundle** plans (full history) and not in Prices.

```bash
# The cache was built from prices alone. Add the financials without touching the prices:
python -m data.sharadar --add-fundamentals
# Or, starting from nothing: download and build prices and financials together.
python -m data.sharadar --fundamentals
# Then let the research agent use them (or set fundamentals = true in settings.toml):
python -m agent.run --goal "..." --fundamentals --workdir runs/financials1
```

**The rule that matters: a number may be used only from the moment the public could read it.**
A company's third quarter ends in September, the report is filed weeks later, and sometimes the
company corrects it a year after that. A backtest that uses the September numbers in October, or
the corrected numbers at any time, has seen the future. So:

- **A report counts from the day after it was filed.** A row dated `t` holds the latest report
  filed *before* `t`. Filings can arrive after the market has closed, so the filing day itself is
  not used.
- **As first reported.** Sharadar keeps each report twice: as filed at the time (dimensions ARQ
  and ART, dated by the day of the SEC filing), and as later restated (MRQ, MRT, dated by the end
  of the quarter). Only the first kind is ever read.
- **Never older news over newer.** A late report for a quarter that an earlier filing has already
  moved past does not replace the newer numbers, and a second filing for the same quarter is
  ignored: the first one stands.
- **Old reports expire.** 550 days after a company's last filing its columns go blank, so a
  company that has stopped reporting does not look cheap forever on its last good year.
- **Checked on the finished table.** The build hides every report filed on or after a date,
  builds the table again, and compares, for a sample of 200 tickers at three dates
  (`data.fundamentals.check_point_in_time`). A table that fails is not written.
- **Sealed like the prices.** Rows from 2024 on go into a file of their own behind the same seal,
  and the build prints counts for the open period only.

The columns (`data.fundamentals.COLUMNS`), all in US dollars:

| Column | What it is |
| --- | --- |
| `revenue`, `gp`, `opinc`, `netinc`, `ncfo`, `capex` | Sales, gross profit, operating income, net income to common shareholders, cash flow from operations and capital expenditure (negative when the company spends), each summed over the last four reported quarters |
| `revenue_q`, `netinc_q` | Sales and net income of the latest reported quarter alone |
| `revenue_q_yago`, `netinc_q_yago` | The same two for the same quarter one year earlier, as first reported |
| `assets`, `equity`, `debt`, `cash` | Balance sheet at the end of the latest reported quarter |
| `share_change` | Shares outstanding on the latest report over those of the same quarter one year earlier, minus 1. Positive when the company issued shares, negative when it bought back |
| `marketcap` | Market value: shares outstanding times that day's traded price. The only money column that changes every day |
| `days_since_report` | Calendar days since the latest report was filed |

```python
from data.loader import load_fundamentals, load_prices, with_fundamentals

panel = with_fundamentals(load_prices(), load_fundamentals())
earnings_yield = panel["netinc"] / panel["marketcap"]  # how cheap a stock is for what it earns
```

Things to know:

- **The prices do not change.** `--add-fundamentals` builds the prices again in memory from the
  files in `data/raw/sharadar/`, checks that they are the prices in the cache, and writes only
  the two financials files. Results made on the cache stay comparable. This needs the price
  files the cache was built from. If they were downloaded again since, the prices differ, the
  command says so and writes nothing; `python -m data.sharadar --skip-download --fundamentals`
  then builds both from the files you have, as a new dataset.
- **Nothing reads them unless asked.** A research session without `--fundamentals` works on
  exactly the price panel it had before, and counts as the same dataset. A session with them
  counts as another dataset, so the two are ranked apart. Their tries are still counted
  together in the report's "Earlier research" line.
- **Market value needs the traded price.** The cache's closes are scaled down in the past for
  dividends paid since, so shares times the cache's close would understate what a company was
  worth. The build takes the close adjusted for splits only from the raw price file. It also
  compares its own market value on each filing day with Sharadar's, and warns if many differ,
  which happens when the two files were downloaded on different days with a split in between.
- **There is no share count column, on purpose.** Sharadar states share counts on today's split
  basis: a company that split four for one in 2022 shows four times its real count in 2015. So
  the size of the number says which companies split later, and those are the ones whose price
  rose. `marketcap` and `share_change` do not depend on the basis. The same is true of the
  cache's own `close` and `volume`: they are adjusted backwards for later splits and dividends,
  so only their changes over time are safe to use, never how high they stand. The look-ahead
  check that cuts the data off at a date cannot see this, because the adjustment is already in
  the numbers. The researcher is told, and its auditor looks for it.
- **A filing is later than the news.** Companies usually announce results in a press release
  days or weeks before the formal filing, and the price moves then. The financials here become
  visible at the filing, so the first reaction is over by the time a strategy sees the numbers.
  That is the safe side: it cannot see the future, and it misses the first move.
- **What Sharadar does to the numbers.** "As reported" is Sharadar's reading of the original
  filing. Where it later fixes an error of its own, the history changes without a trace here.
  Some lines do not exist for some businesses (a bank has no gross profit in the usual sense),
  and Sharadar writes 0 for some lines a company did not report.
- **Hindsight is worse here than with prices.** How cheap, profitable and fast-growing companies
  fared in the last ten years is widely known, to an LLM too. A researcher that "discovers"
  that expensive growth stocks beat cheap ones between 2017 and 2020 has remembered, not
  found. The agent is told to argue from mechanisms and its auditor to look for this, but only
  data from after the model's training is free of it.
- **Size.** For a cache of about 5 million rows the financials build took 5 seconds and the
  two files about 130 MB here, on made-up reports of the real size. The time goes to building
  the prices again (about two minutes) and to the download.

### Company events and insider trades

Financials change four times a year. In between, things happen at a company: it announces its
results, a senior officer leaves, it writes down an acquisition, its own directors buy its
shares. `python -m data.sharadar --add-events` adds what is on record of that to a Sharadar
cache, as a third table with one row per row of the prices. It reads two Sharadar tables, the
**events** table (in the Fundamentals and Bundle plans) and the **insiders** table (in the
Investors and Bundle plans), so it needs the **Bundle** or both of those plans, and the ticker
list and actions table that every plan has.

```bash
# Add the events to the cache that is there, without touching its prices:
python -m data.sharadar --add-events
# Or, starting from nothing: download and build prices and events together
# (add --fundamentals for the financials too).
python -m data.sharadar --events
# Then let the research agent use them (or set events = true in settings.toml):
python -m agent.run --goal "..." --events --workdir runs/events1
python -m agent.run --goal "..." --events --fundamentals --workdir runs/everything1
```

What the tables hold, and what they do not:

- **Events are a date and a code, without text.** A company must report a material event to the
  SEC on form 8-K within four business days. Sharadar's table has one row per company and
  filing day with the numbers of the items in the report, such as 2.02 "results of operations"
  or 5.02 "departure or appointment of directors or officers". It does not say who left, what
  was agreed or whether the news was good.
- **Insider trades are a filing with a person, a side and an amount.** Directors and officers
  report their trades in their company's shares on form 4, within two business days. Only
  purchases and sales on the open market are read. Share grants, option exercises, shares
  withheld for tax and gifts are not decisions to buy or sell, and holders of more than 10% who
  are neither director nor officer are mostly funds.
- **Industries come from the ticker list**: Sharadar's sector (11 of them) and the 48
  industries of Fama and French.

The same rule as for the financials: **a record may be used only from the moment the public
could read it.**

- **A filing counts from the day after it was filed.** A row dated `t` counts filings made
  *before* `t`. The day of the event or of the trade, which is earlier, is never used for
  timing.
- **A trade is counted once, from its first filing.** When a form is filed again with
  corrections, the table keeps both filings. What a person did on one day is counted from the
  first filing that reports it, with the numbers of that filing, since those were what the
  public knew.
- **Events fade.** After 365 days an event no longer shows.
- **Checked on the finished table.** The build hides every filing made on or after a date and
  every price after it, builds the table again, and compares, for a sample of 200 tickers at
  three dates (`data.events.check_point_in_time`). The dates are chosen among days on which
  those companies filed something, because only such a day can show a filing used a day too
  early. A table that fails is not written. The same rules are also written a second time as
  slow, plain loops, and the tests compare the two on random tables
  (`tests/test_events_reference.py`).
- **Sealed like the prices.** Rows from 2024 on go into a file of their own behind the same seal,
  and the build prints counts for the open period only.

The columns (`data.events.COLUMNS`):

| Column | What it is |
| --- | --- |
| `days_since_earnings` | Calendar days since the company last announced its results (item 2.02) |
| `earnings_reaction` | The stock's return over the three trading days around that announcement (the day before the filing, the day of it, the day after), minus the median stock's return over the same days. Both columns change on the trading day after the filing, when that return is complete |
| `days_since_officer_change` | ... since a director or senior officer left, joined or got a new pay arrangement (item 5.02; the record does not say which) |
| `days_since_agreement`, `days_since_acquisition`, `days_since_new_debt` | ... since the company signed a material agreement of any kind (1.01), completed buying or selling a business or large assets (2.01), took on a material debt (2.03) |
| `days_since_writeoff`, `days_since_equity_sale` | ... since it announced restructuring costs or wrote down assets (2.05, 2.06), sold new shares privately (3.02) |
| `days_since_trouble` | ... since one of: bankruptcy (1.03), a debt called in early (2.04), a delisting warning (3.01), a notice that a report will be late (form NT), earlier statements that can no longer be relied on (4.02), a change of auditor (4.01) |
| `days_since_activist`, `days_since_takeover` | ... since an investor disclosed more than 5% with possible plans for the company (Schedule 13D); since a tender offer or a change of control (5.01) |
| `filings_90d` | Days in the last 90 on which the company filed an 8-K, whatever it was about |
| `insider_buyers_90d`, `insider_sellers_90d`, `insider_buyers_365d`, `insider_sellers_365d` | How many different directors and officers bought, or sold, on the open market, in filings of the last 90 or 365 days |
| `insider_buy_usd_90d`, `insider_sell_usd_90d` | What those purchases and sales came to in dollars, last 90 days |
| `sector`, `industry` | The company's sector and industry as code numbers, for comparing a company with its peers |

The `days_since_` columns are blank when there was no such event in the last year. The counts
are zeros when nothing was filed. They are blank where the table cannot say: before it begins,
for a company it has no row of at all, and on days after its last record.

```python
from data.loader import load_events, load_prices

panel = load_prices().join(load_events())
cluster_buying = panel["insider_buyers_90d"] >= 3  # three or more insiders bought in 90 days
```

Things to know:

- **The prices do not change**, and **nothing reads the events unless asked**, exactly as for
  the financials: `--add-events` builds the prices again in memory, compares them with the
  cache and writes only the two events files, and a session without `--events` works on the
  panel it had before.
- **The reaction to results is the one column made from prices.** The 8-K with the results is
  usually filed on the day of the press release, before the open or after the close, so the
  three days around the filing day hold the market's first reaction whichever it was. The
  column shows from the day after the filing, when the first reaction is over. What a strategy
  can still use is whether the price keeps drifting the same way afterwards.
- **Sector codes are hidden from the researcher.** A strategy sees `sector` and `industry` as
  numbers that are reshuffled for every strategy file, like the ticker ids, so it can compare a
  bank with other banks and cannot pick "technology" by its number. An LLM knows which sectors
  did well. Code could still tell sectors apart by their data (the largest one, the one that
  moves with oil); the researcher is told not to and the auditor to look for it. The names
  behind the stored codes are in `meta.json`, for you.
- **Blank is not zero.** Sharadar's insiders table has no row of any kind for some companies,
  mostly ones that stopped trading before about 2010 (found on its ticker list: under a tenth
  of the companies whose prices end before 2008, nearly all of those still trading in 2010).
  For such a company "no insider bought" is not known, so its insider columns are blank. The
  build prints how many companies that is. Research that starts before about 2010 should keep
  in mind that a blank there goes with a company that did not survive.
- **Download the events with the prices.** If the events or insiders file ends before the
  prices do, because the prices were downloaded again later, the rows after its last record
  are blank and the build prints a warning. `python -m data.sharadar --add-events` downloads
  both tables again.
- **A fund on the board counts as an insider.** A trade that several owners report, such as a
  fund and its manager, counts once for each of them.
- **Industries are mostly today's.** The labels are those of the ticker list as it stands now.
  Where Sharadar's actions table records that a company's SIC code changed, the days before the
  change get the label that most companies with the old code have. A company whose business
  changed without such a record carries today's label throughout, and the check above does not
  cover these two columns.
- **What the build could not be tested on.** The free sample of both tables covers one company
  (Apple), which is what the layouts and the code lists were checked against. The whole tables,
  and with them rare things such as records of a changed SIC code, have only been met as
  made-up files in the tests. The build prints what it read and what it set aside: have a look
  at those numbers on the first real run.
- **Expect little from each column.** These are public filings that many people read, with no
  text and no detail. The research on them finds small effects, strongest for purchases by
  several insiders at once and for the drift after results, and weaker in large, heavily
  traded companies than in small ones.

### Company announcements, scored by a language model

Events are a date and a code. The text behind them is public too: when a company announces
its quarterly results it files the press release with the SEC, on form 8-K, and the SEC's
EDGAR site gives it away. Three commands turn those texts into numbers per stock and day.
The texts are free; the scoring uses a Claude model, so it costs usage or money once.

```bash
# 0. Once: the SEC asks who is downloading. Put your name and email in .env:
#      SEC_USER_AGENT=Your Name you@example.com
# 1. Download the results announcements of the stocks in the Sharadar cache (hours; it can
#    be stopped and started again, and goes on where it was):
python -m data.edgar
python -m data.edgar --status                     # what is downloaded and scored so far
# 2. Look before you spend anything:
python -m agent.text_scoring --show 3             # three texts exactly as the model is sent them
python -m agent.text_scoring --check-hiding 200   # are names and years really hidden?
python -m agent.text_scoring --estimate           # how many texts, tokens and dollars
# 3. Score them (asks before it starts; can be stopped and started again):
python -m agent.text_scoring
# 4. Build the daily table next to the prices, and use it:
python -m data.edgar --build
python -m agent.run --goal "..." --announcements --workdir runs/texts1
```

Try the whole chain on a small piece first: `python -m data.edgar --limit 20`, then
`--show 3`, `--check-hiding 20` and `python -m agent.text_scoring --limit 20`.

**What is scored, and how.** Every text gets the same fixed instruction
(`data.announcements.PROMPT`) and the model answers with five whole numbers:

| Score | Range | What it is |
|---|---|---|
| tone | -2 to 2 | how good or bad the news is for the company, as the text tells it |
| surprise | -2 to 2 | results against what the company or the market expected, as far as the text says |
| outlook | -2 to 2 | what the company says about the time ahead |
| hype | 0 to 2 | promotional language beyond what the figures in the text support |
| risk | 0 to 2 | problems named: write-offs, lawsuits, restatements, doubts about funding |

This is a fixed step, not an agent: the model has no tools, does not see the other texts, and
its answer is checked and saved as it is, never repaired. An answer that is not five numbers
in range is asked for once more and otherwise left out. The scores are stored under the model,
the version of the instruction and the length of text shown, so another model or a changed
instruction starts a new set and never mixes with the old one.

**The warning that comes with these numbers.** The model that reads a press release of 2015
was trained on text written years later. If it recognises the company and the quarter, it may
score the text knowing how things went on, and a backtest would then look better than the
signal is ([Glasserman and Lin, 2023](https://arxiv.org/abs/2309.17322) measured this). So
before a text is sent, the company's names (present and former, from the SEC and from
Sharadar), its stock symbols, links, phone numbers and calendar years are replaced:
"Acme Holdings (NASDAQ: ACME) reported 2017 revenue" becomes "the Company ([symbol]) reported
year T revenue". Tables of figures are left out. That reduces the problem and does not remove
it. The hiding is done by plain rules that have to tell a name from an ordinary word ("Target
said" from "our target", "Fifth Third" from "third quarter") and a year from a count ("2017
revenue" from "2000 jobs"), and they err on both sides. A well-known company can be
recognised from what it sells, and a name written differently from both sources' records (a
nickname, a product, "BNY" for Bank of New York Mellon) stays visible. `--check-hiding`
counts how often a word of the recorded names or a four-digit year still shows, with
examples. It cannot see a nickname, a year written with two digits, or an ordinary word
that was replaced by mistake, so read a few texts with `--show` as well. **Only announcements published after the scoring
model's training ended are free of this doubt.** With the default split that is the sealed test
period at the earliest, not dev or validation. The researcher is told, the auditor is told to
treat any result that rests on these columns as a standing concern, and the report says so
wherever the columns were available.

**The daily table** (`data.announcements.COLUMNS`; `--build` writes `announcements.parquet`
and, behind the seal, `announcements_test.parquet`):

| Column | Meaning |
|---|---|
| `earn_text_tone`, `earn_text_surprise`, `earn_text_outlook`, `earn_text_hype`, `earn_text_risk` | the five scores of the company's latest results announcement |
| `earn_text_tone_change` | its tone minus the tone of the results announcement before it (blank if that was more than 135 days earlier or has no score) |
| `earn_text_age` | calendar days since it was filed |
| `news_text_tone`, `news_text_outlook`, `news_text_risk`, `news_text_count` | only with `--kinds earnings,other`: means over the other press releases of the last 30 days, and how many there were (0 when none) |

- **A row dated t uses only announcements with an SEC filing date before t**, the same rule
  as for the financials. Most results come out after the close or before the open, so the
  market's first reaction is over by the time a score appears; what is left to find is slow.
  The build checks the finished table by hiding later announcements and building it again.
- **Results scores are used for 120 days**, then blank. If the latest results announcement
  had no press release that could be scored, the scores are blank (they do not fall back to
  the quarter before) and `earn_text_age` is still counted. A second filing without a
  scoreable text within 45 days of a scored one (slides, a correction) belongs to the same
  quarter and changes nothing.
- **Blank is not zero.** Every column is blank for a stock whose company the SEC's records
  could not be matched to, so "nothing was looked at" is never shown as "no news".
- **Only while a stock is on the tradable list**, and from 265 days before it joins, so
  that the first rows already know the last results and the one before.
- **Results announcements only by default** (item 2.02 of form 8-K, about four a year per
  company). `--kinds earnings,other` on the download and on the scoring adds every other 8-K
  with a press release, several times as many texts. `--build` takes every kind that has
  scores; `--build --kinds earnings` keeps the table to the results announcements, for
  instance after a trial of the others.

**Size and cost.** For about 1,500 stocks since 2007 expect on the order of 120,000 results
announcements. `--estimate` prints the number for your cache before anything is sent, and
the job prints what the first 50 texts really took and what the rest will at that rate. With
the default model (`claude-haiku-5-5`) expect tens of dollars at list prices; the larger
models cost twenty to forty times as much (`--model`). With an API key in `.env` it is billed
per token; without one it runs on the Claude login of this machine and counts against that
plan's usage limits. When a limit is reached the job stops and says so; run it again later.
`--max-usd` and `--limit` cap one run.

**Stopping and going on.** Everything collected is in one file,
`data/raw/edgar/announcements.sqlite`, apart from the price cache: lists of filings, texts
and scores, each saved the moment it arrives. Ctrl-C loses at most the piece in hand, and
nothing is downloaded or paid for twice. One command at a time writes to the file. A rebuild
of the price cache (`python -m data.sharadar`) removes the daily table, because it belongs to
one set of prices, and keeps the archive: `python -m data.edgar` then fetches what the new
prices need and `--build` makes the table again without scoring anything twice.
`python -m data.edgar --refresh` looks for announcements filed since the last download.

What this does not do:

- **Press releases only.** Not the call with analysts, not the annual report, not news
  written by others. An 8-K that only attaches slides, or whose press release is a PDF or a
  picture, has no text here and its scores are blank.
- **One SEC number per ticker.** Sharadar's ticker list gives one. A company that was
  reorganised under a new legal entity has its earlier filings under the old number, and
  they are not found.
- **The filing day, not the hour.** A release filed before the open is used a day later
  than it could be. That is the safe side.
- **Not checked against real filings at scale.** The reader of the SEC's formats is tested on
  made-up filings in the real layout and on the live list of filings of five companies. The
  SEC refuses downloads of the texts themselves without a real name and email, so run the
  20-announcement trial above and look at `--show` before the long download.

## Baselines

`python -m baselines.run` scores three reference strategies on the validation split
(`--split dev`, `fit` or `train` for the other windows, `--cost-bps` to change costs, `--json`
for raw output).

| baseline | what it is | mode |
| --- | --- | --- |
| `buy_and_hold_SPY` | 100% in SPY, never traded. Left out when the cache has no SPY (a Sharadar cache holds stocks only) | weights |
| `equal_weight` | an equal share of every tradable ticker, rebalanced daily. (The research agent's buy-only bar is the same idea rebalanced once a month, built with trade rules.) | weights |
| `momentum_12_1` | score = return from 12 months ago to 1 month ago, ranked across the stocks only | long_short |

A research result is interesting only if it beats these on the same split.

## Limits you should know about

- **Survivorship bias.** The Yahoo universe was picked with hindsight: these are companies that
  are large today. Long-only results look better than they would have in real time, and a
  long-short strategy can be flattered too, because every loser on the list is known to have
  recovered. Compare against the baselines on the same universe, and do not read absolute
  returns as realistic. The Sharadar cache (see [Data](#a-larger-stock-list-without-survivorship-bias))
  is built to remove this.
- **Validation is not a free lunch.** Every look at the validation score leaks a little of it into
  your choices. After many experiments the best validation Sharpe is inflated (see Bailey and
  López de Prado's deflated Sharpe ratio). A Sharpe ratio measured on four years has a standard
  error of about 0.5, and the best of twenty strategies with no edge at all sits about 0.9 above
  the typical one. The agent therefore iterates on dev and its report says how many looks
  validation has had and what luck alone would give. If you use `evaluate` by hand, the
  evaluation log counts your looks. The test period exists because of this.
- **Four years is not much.** The paired test is honest about what the data can show, and on a
  validation window of four years that is little: a lead over the baseline has to be around 0.5
  Sharpe for a close variation of it, and more than 1 for an unrelated strategy, before it stands
  out from luck. Most real improvements are smaller than that. "Within noise" means "not shown",
  not "shown to be useless".
- **LLM hindsight.** The model that writes the strategies has read about these years. It knows
  which companies did well and when the crashes came, for validation and for the sealed test
  period alike. Hiding ticker names and refusing fixed dates stops the obvious routes (a table of
  remembered winners, a rule tied to a date). It is not watertight. The LLM can still prefer ideas
  it has read worked in this period, and code written to get around the check could recognise a
  stock from its price history or work out the date by counting days from the start of the data.
  Only data from after the model's training cutoff is free of this. Until a result has held up on
  such data, treat it as a hypothesis.
- **Financials arrive late and are known to everyone.** See
  [Company financials](#company-financials): reports are used from the day after the formal
  filing, which is after the market's first reaction, and value, quality and growth are the
  best-known signals there are, so any edge left in them is small.
- **The buy-only bar is not the S&P 500.** A buy-only session is judged against every stock on
  the list in equal amounts. The S&P 500 puts most of its money in the largest companies, and
  in years when those lead (2023 and 2024 were such years) it does better than an equal-amounts
  portfolio, so "beat the bar" here does not mean "beat an index fund". The cache of stocks has
  no index fund in it to compare with. An equal-amounts bar is the fair one for a strategy that
  itself holds equal amounts, and it is the harder one in years when smaller companies lead.
- **Buy-only books stay invested.** No rule moves money to cash on a view of the market, so a buy-only
  strategy falls with the market in a crash, about as far as the market does. What is measured
  is whether it picks better stocks, not whether it avoids bad years.
- **Events are coarse and public.** See
  [Company events and insider trades](#company-events-and-insider-trades): a date and a code
  without text, used from the day after the filing, and industries that are mostly today's.
- **Announcement scores come from a model that may know the future.** See
  [Company announcements, scored by a language model](#company-announcements-scored-by-a-language-model):
  names and years are hidden from it, which reduces the problem and does not remove it. A
  result that rests on those columns is a hypothesis until it holds on announcements from
  after the scoring model's training.
- **Costs are simple.** A cost per dollar traded: flat, or by stock from a rule fitted to
  published spreads (see [Costs](#the-rules-the-referee-applies)). The rule is not a measurement
  of each stock's spread. Spreads widen in a panic (2008, March 2020) and for stocks priced
  under about $5, and neither is modelled. There is no market impact (orders are assumed small
  next to a day's trading, as in a personal account), no minimum fee per order (which on very
  small orders can be the largest cost of all), no borrow fees on shorts, no interest on cash,
  and a zero risk-free rate.
- **Yahoo data.** Free, good enough for research, occasionally wrong. Run the checks.

## References

- T. Shumway, "The Delisting Bias in CRSP Data", *Journal of Finance* 52 (1997). Source of the
  -30% booked for a stock delisted by its exchange.

- M. López de Prado, *Advances in Financial Machine Learning* (2018), chapter 7, and
  [Purged cross-validation](https://en.wikipedia.org/wiki/Purged_cross-validation).
- D. Bailey and M. López de Prado,
  [The Deflated Sharpe Ratio](https://papers.ssrn.com/abstract=2460551) (2014).
- A. Lo, "The Statistics of Sharpe Ratios", *Financial Analysts Journal* (2002), for the standard
  error of a Sharpe ratio.
- O. Ledoit and M. Wolf,
  [Robust performance hypothesis testing with the Sharpe ratio](https://doi.org/10.1016/j.jempfin.2008.03.002),
  *Journal of Empirical Finance* (2008), for the paired test of two Sharpe ratios.
- H. White, "A Reality Check for Data Snooping", *Econometrica* (2000), and P. Hansen, "A Test for
  Superior Predictive Ability", *Journal of Business & Economic Statistics* (2005), for testing
  the best of several strategies.
- W. Newey and K. West, "A Simple, Positive Semi-definite, Heteroskedasticity and Autocorrelation
  Consistent Covariance Matrix", *Econometrica* (1987), for the standard error under dependence.
- [alphalens](https://github.com/quantopian/alphalens) for the rank IC convention, and
  [quantstats](https://github.com/ranaroussi/quantstats) for the performance statistics.
