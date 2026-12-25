# Research agent

An LLM that does quant research on its own. It proposes a feature set and a
small model, the harness trains it and scores it on the dev period, the LLM
reads the result and decides what to try next. It keeps going until a budget
runs out. Then the harness scores the best few configurations on validation,
which the LLM never sees, has a second, independent model audit them, and
writes a report of everything that was tried.

The LLM is the outer loop only. Python does all the maths, and every number in
the report is recorded by the harness, never typed by the LLM.

It is read-only research: no trading, no orders, no brokerage access.

## Run it

From the repository root, in a terminal that has the project's packages
switched on (see [Setup](../README.md#setup) in the main README). These lines
are the same in Windows PowerShell and in bash:

```bash
pip install -e ".[dev,agent]"
python -m data.download                    # once: fills the price cache (Yahoo)

python -m agent.run --goal "beat the market after costs" --budget 2
```

With a Sharadar subscription the price cache is built another way: the main
README has the whole order of commands under
[Everything together](../README.md#everything-together-on-sharadar-data-in-order).

**With a Claude subscription (Pro or Max) there is no key step.** Log in once
with Claude Code (type `claude` in a terminal, then `/login`), and run the
lines above as they are. The run prints a line that begins
`[harness] API key: none found.`, which is expected: the session uses that
login. The dollar figures it prints are then an estimate at the API's list
prices and not a charge (see "On a Claude subscription instead of an API key"
under [Keep going until you stop it](#keep-going-until-you-stop-it)).

**With an API key** from console.anthropic.com, set it in the terminal window
before the run:

```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-..."      # Windows PowerShell
```

```bash
export ANTHROPIC_API_KEY=sk-ant-...        # Linux, macOS
```

The key can also sit in a file named `.env` in the folder you run from, which
is not in git: copy `.env.example` to `.env` (`Copy-Item .env.example .env` in
PowerShell, `cp .env.example .env` in bash) and put the key there. See
[Settings file and API key](#settings-file-and-api-key) below.

PyTorch is optional: it lets the agent write neural nets of its own, and the
line that installs it is in the main README's [Setup](../README.md#setup).
Without it the agent is told so and builds from scikit-learn and LightGBM. See
"Models of the agent's own" below.

To try it without downloading anything, add `--demo`. It writes simulated
prices into a price cache of its own inside the workspace and points the data
layer at that. The loader and the referee are the real ones, only the prices
are made up, and the report says so at the top.

```bash
python -m agent.run --goal "beat the market after costs" --budget 0.5 --max-runs 8 --demo
```

The exit code is 0 when the session ran, including when it stopped at a budget
or turn limit, 1 when it could not run (bad key, API failure), and 2 for a
setup problem such as a missing price cache. The report is written in every
case. An audit that fails after a good session does not change the exit code;
the report says which configurations were not reviewed.

The agent does not start if `QUANT_UNSEAL_TEST` is set. It has no business
running with the test period open.

While it runs it prints each tool call and the budget left. At the end you get:

| Path | What it is |
|---|---|
| `agent_workspace/report.md` | The ranked report. Start here. |
| `agent_workspace/sandbox/strategies/` | Strategy files the agent wrote. |
| `agent_workspace/state/research_log.jsonl` | Every run, score, note and blocked call. Kept across sessions. |
| `agent_workspace/state/runs/r007/` | Per run: the exact code as run, the job, the dev and validation scores, result. A blend has no code: its folder holds the scores and `blend.json`, who was in it in each period and how its checks came out. |
| `agent_workspace/state/audits/r007/` | Per audited run: `case.md`, exactly what the auditor was shown, and `code.py`, the code in it. |
| `agent_workspace/state/returns/` | Per scored run and period (`r007_dev.parquet`, `r007_validation.parquet`): its daily returns, saved by the referee. The paired tests against the baseline are worked out from these. |

Run it again with the same `--workdir` and the agent reads the log first, so it
builds on earlier sessions instead of repeating them.

Runs are only compared with runs on the same data: the same prices, the same
universe and the same splits. "The same prices" is meant literally. Each
`python -m data.download` rebuilds the adjusted history, and a dividend paid
since the last one rescales a stock's whole past without changing a date or a
row count, so the harness identifies a dataset by the prices themselves. After
a new download the earlier runs stay in the log, with the agent's notes, but
they are not ranked, shortlisted or handed back as "already trained", and the
baseline is trained again. The same goes for a workspace made by an older
version of the code. Start a fresh `--workdir` when you want a clean slate.

The report of such a workspace is not lost. The next session there moves it to
`report_earlier_data.md` before writing its own, and `--report-only`,
`--score-shortlist` and `--audit-shortlist` refuse to run while none of the
runs in the log match the current data, instead of writing an empty report
over it.

### Keep going until you stop it

A normal session ends when its budget is used. With `--keep-going` the harness
then starts the next one, and the next, until you stop it:

```bash
python -m agent.run --goal "beat holding the market after costs" --workdir runs/long1 --keep-going
```

Each of these sessions is a **round**: an ordinary researcher session with the
ordinary limits (`--max-runs`, `--budget`, `--max-turns` now mean "per round")
and a fresh context. One conversation of hundreds of runs would fill the
model's context many times over and get worse as it went, so nothing is
carried in the model's memory. What carries over is on disk: the research log,
the strategy files, and a folder `history/` in the sandbox that the harness
rewrites before every round. `history/tried.md` is one page that stays one
page (what was done with each strategy file, the best thirty configurations,
the latest thirty), `history/every_run.md` lists every configuration with its
dev result, and `history/notes.md` has every note. Each round is told its
number, is asked to read the summary and to search the rest before it chooses
an idea, and is asked to leave a handover note for the next one.

**What the search may see.** While it runs, dev and nothing else, as in any
session. No configuration is scored on validation between rounds. The shortlist
is scored on validation, and audited, once: when the search is finished.
(In the terms of a deep learning course: the search tunes on the validation
set, which this project calls dev, for as long as it likes. The test set,
which this project calls validation, is looked at once, at the end.)

**Stopping it.**

| What you do | What happens |
|---|---|
| Ctrl+C once, in its window | No new training starts. The training run in progress is left to finish (up to the `--train-timeout`, twice), the round ends, and the harness asks: finish or pause? |
| Ctrl+C a second time | The training run in progress is ended too. It is logged as failed with "cut short", which is not held against the configuration: it can be trained again. |
| Ctrl+C a third time | Leaves at once, as a pause. So does ending the program from outside. |
| `python -m agent.run --workdir runs/long1 --stop`, from another window | The same as one Ctrl+C followed by "finish": the run in progress finishes, the shortlist is scored on validation, the final report is written. |
| `python -m agent.run --workdir runs/long1 --pause`, from another window | The same, followed by "pause". |
| Changing your mind while the run in progress finishes | The careful request wins. `--pause` after `--stop` pauses. `--stop` after `--pause` stays a pause (finish it afterwards with `--finish`). Ctrl+C after `--stop` asks you. |
| Closing the window, a crash, a power cut | Nothing is lost that was logged. The round that was cut off is closed the next time the search starts. A training run that was in progress has to be trained again. |

**Finishing later.** `--finish` (like `--score-shortlist` and
`--report-only`) judges the runs the way the search did: it takes the ranking
metric, the length of the shortlist, the baseline, the audit switches and the
library from the log. A flag you type still wins, and the command says where
it differs from the search.

**Finish** means: the shortlist (the best `--shortlist` distinct
configurations on dev, over all rounds) and the baseline are scored on
validation, the auditor reviews them, and the report is final. **Pause** means:
nothing is scored and nothing is audited; the report is rebuilt from dev
results only. A pause costs nothing. After it, either

```bash
python -m agent.run --goal "..." --workdir runs/long1 --keep-going    # carry on where it stands
python -m agent.run --workdir runs/long1 --finish                     # or finish: score, audit, report
```

When nobody can be asked (the window is not a terminal, or `--quiet`), Ctrl+C
pauses. Both `--stop` and `--pause` work by writing a small file named `STOP`
into the workspace, which the search looks for once a second, so they
need nothing but the same `--workdir`. The search removes the file when it has
acted on it. With no search running there they say so and exit with code 1.

While a search runs, the workspace is its own: a second `--keep-going`, a
normal session, `--rerun`, `--score-shortlist`, `--audit-shortlist` and
`--finish` in the same `--workdir` are refused with a message (exit code 2),
because they would take run numbers from the same log or look at validation in
mid-search. `--report-only` and the dashboard only read, and work.

A search that is paused, or was cut off, is protected too: a normal session or
a `--rerun` in its `--workdir` is refused, because it would score validation
when it ends, and that is the look the search takes when it is finished. The
message names the ways on: the same command with `--keep-going`, `--finish`, or
another `--workdir`.

**When it ends by itself.** It finishes (scores validation, writes the final
report) when a cap on the whole search is reached, or when the researcher has
ended two rounds in a row of its own accord without training anything, which
is its way of saying that nothing is left worth a run. It pauses, without
scoring anything, when something is wrong that waiting does not cure: a login
or key that is refused, eight failed rounds in a row, three rounds in a row
that used up their budget or their turns before a first training run (the
limits of a round are too small for the model: raise `--budget`), or a disk
that is nearly full.

| Flag | Setting in `[keep_going]` | Default | Meaning |
|---|---|---|---|
| `--keep-going` | `enabled` | off | Start round after round until stopped. `--no-keep-going` turns it off over a settings file that has it on. |
| `--total-budget` | `total_budget_usd` | `0` (none) | Cap on the spend of the whole search, in US dollars, over all rounds and restarts. The search finishes when it is reached. |
| `--total-runs` | `total_runs` | `0` (none) | Cap on the training runs of the whole search. |
| `--max-hours` | `max_hours` | `0` (none) | Finish this many hours after the command was started. Counted from each start, not over restarts. |
| | `min_free_gb` | `5` | Pause when the disk the workspace is on has less free space than this. `0` turns the check off. |

The caps count the rounds of searches in this workspace, whichever day they ran
on. Sessions run there without `--keep-going` are not counted. The last round
before a cap is given only what is left under it.

**Usage limits and failures.** A search that runs for days will meet the
usage limit of a Claude subscription, an overloaded API or a dropped
connection. A round that fails this way keeps whatever it trained, and the
harness waits and starts the next round. After a usage limit it waits until
the time the limit says it resets (plus a minute) when the limit names one,
otherwise 5, 15, 30, then 60 minutes at a time, for as long as it takes: only
a limit that has refused every round for eight days pauses the search. After
another failure (an overloaded API, a dropped connection, an agent process
that did not answer) it waits 1 to 30 minutes, and eight such rounds in a row
with nothing trained pause the search. A round in which the model never
answered at all (no run, no tokens) is treated as a usage limit and waited
out, whatever the agent's process called it: it is never taken for a
researcher with nothing left to try, which would end the search and spend its
look at validation. It prints when it will try again and
says every half hour that it is still waiting. Ctrl+C, `--stop` and `--pause`
work during a wait. Waits are measured by the clock on the wall, so a computer
that slept through the reset carries on when it wakes.

**On a Claude subscription instead of an API key.** The dollar figures are
then what the same tokens would have cost through the API. The harness uses
them only to size a round and to hold the caps; nothing is charged per token.
`--budget` per round still matters: it is what ends a round and gives the next
one a fresh context. With a larger model, a few dollars per round and 10 to 20
runs is a reasonable size.

**The count of tries.** Every configuration scored on dev counts, over all
rounds, exactly as it does over several sessions. A long search is where
overfitting to dev happens, so the two corrections matter more here than
anywhere: the lead that chance alone produces among N tries (it grows roughly
with the square root of the logarithm of N: 1.9 standard errors at 20 tries,
2.7 at 200, 3.2 at 1,000), and the test of the best lead among all tries
([Is the lead real?](#is-the-lead-real)), which redraws the history for all of
them at once, so that the hundred variations of one idea count as little more
than one. Expect the report of a long search to say that the best dev result
is within what the search alone explains. The validation result at the end is
the number to read, and it is one look: finish a search, search on in the same
workspace and finish again, and the report counts two.

Whether that test keeps its word with hundreds of tries was checked by
simulation: searches in which no configuration has an edge over the baseline
(variations in groups of ten that move together, nine years of daily returns,
calm and stormy markets). It should then call the best lead real in 5% of
searches. It did in 5% with one try, 3% with 30 and about 6% with 300 (71 of
1,110 searches), so at this size a "p 0.05" still means roughly what it says.

**How long it stays useful.** Measured here on made-up data the size of 500
stocks over the dev years: rebuilding the report after a round takes about 11
seconds at 500 configurations (the test over all of them); the comparison of
each shortlisted configuration with every other one, at the finish, takes
about 0.2 seconds per pair, so one to two minutes per shortlisted configuration
at 500. Each run stores 10 to 15 MB of scores, so 500 runs are 5 to 8 GB under
`state/runs/`. On the default list of 1,500 stocks expect about three times
those times and sizes (by the number of rows; not measured).

**On Windows.** Run it in PowerShell or Windows Terminal as above (paths with
`\` work). Turn off sleep for the time it runs (`powercfg /change
standby-timeout-ac 0`, and back to the old value afterwards), because nothing
trains while the computer sleeps. The stop handling was built and tested on
Linux; on Windows, Ctrl+C is delivered to every program in the window at once,
which the harness expects, but that path has not been run on a Windows machine
yet. If Ctrl+C ever does not behave as the table says, `--stop` and `--pause`
from a second window do not depend on it.

### Stocks and ETFs

This section is about the Yahoo price cache, the one `python -m data.download`
builds: it holds 40 stocks and 10 ETFs, and a session ranks one kind only:
individual stocks by default, the ETFs with `--universe etfs`. The other
kind is left out of the panel altogether, so strategy code never sees it and
the referee's book never holds it.

The Sharadar cache, the one `python -m data.sharadar` builds, holds about
1,500 tradable stocks on each day and no ETFs at all. There every session is a
stock session, and `--universe etfs` stops before anything is trained or any
model is called, with `error: the price data holds no etfs` and exit code 2.

They are kept apart because a cross-sectional ranking only means something
among assets of one kind. Ranked with stocks, a Treasury or gold fund lands at
one end of almost any ranking for reasons that have nothing to do with picking
stocks: it is far less volatile, and it moves with interest rates. The
book then becomes a bet on stocks against bonds, and its Sharpe
ratio measures that bet. With ticker names hidden, the agent could not have
left the funds out itself.

`--universe etfs` is there for completeness. Ten funds across equities, bonds
and gold make a small and very mixed cross-section, so read its results as an
asset-allocation experiment, with more noise than the stock one. Hindsight is
also a larger risk there: the LLM is told the panel holds index, bond and gold
funds, it knows what those asset classes did in these years, and a fund is
easier to recognise from its volatility than one stock among forty.

### Buy-only and long-short: the book

A model gives every stock a score. The **book** is what the money does with
the scores, and a session has one of two kinds (`--book`, or `book` under
`[trading]` in `settings.toml`):

| | `long_only` (the default) | `long_short` |
|---|---|---|
| What is held | The best fifth of the ranking, bought. Nothing is sold short. | Every scored stock: the upper half bought, the lower half sold short. |
| When a holding is sold | When it has left the best two fifths. | Every day the book is rebuilt in full. |
| How much in each | The same amount. | More in the stocks ranked further from the middle. |
| Capital in the market | All of it: nothing is held back on a view of the market. (A run's own trade rules can leave some cash as a by-product: a `max_weight` too tight for the names held, a stock that left the list between two looks at the ranking, the slack of a `band`. The result says how much was invested.) | As much short as long, so the book hardly moves with the market. |
| The bar to beat (the baseline) | **The market**: every stock on the list in equal amounts, put back to equal once a month, paying the same costs. | 12-1 momentum, traded the same long-short way. |

Buy-only is the default because it is what an ordinary account can do: selling
short needs a margin account, costs a borrowing fee the backtest does not
charge, and can lose more than was put in.

**Reading a buy-only result.** A buy-only book rises and falls with the
market whatever it holds, so its own Sharpe ratio is mostly the market's.
What counts is the lead over the baseline, and the paired test of that lead
(see "Is the lead real?"). `evaluate` and the report add three figures from
the daily returns of the run and of the market:

- **return a year** next to the market's, after costs;
- **beta**: how much the book moved when the market moved by one. Above 1 it
  swings more than the market, and in rising years that alone earns more,
  with no skill in picking;
- **alpha**: the return a year that is left once the market's moves are taken
  out (mean daily return less beta times the market's, times 252).

The luck figure (what the best of N tries gets with no edge) is worked out
from the error of a lead over the market, which the paired test measures, and
not from the error of a Sharpe ratio on its own: buy-only books all carry the
market, so their Sharpe ratios differ from each other by far less than those
of unrelated strategies. One error stands for the whole search (the middle
one of the tries' paired tests), so the researcher, the auditor and the count
of earlier research work from the same error, each with the number of tries
it counts. Where the report can redraw the tries' daily returns together it
uses that instead, as in a long-short session.

**What the bar is not.** It is not the S&P 500. That index puts most of its
money in the largest companies; in years when those lead, it does better than
an equal-amounts portfolio, and the reverse. The stock cache holds no index
fund to compare with. And only the top of the ranking is bought: a signal
that is good at saying which stocks to avoid earns nothing in a buy-only book.

**The two are never ranked together.** The book is part of what identifies a
session's data, like the universe: buy-only runs are ranked and shortlisted
with buy-only runs only. A workspace made before there was a choice is
long-short, and the commands that read a workspace (`--report-only`,
`--score-shortlist`, `--audit-shortlist`, `--finish`) take its book from its log.
`--rerun` takes the book of the session that made the run it repeats. Start a
buy-only session in a new `--workdir`.

What does cross from one book to the other is the count. In the library,
runs made with the other kind of book are tries on the same years and are
counted as such (the same code and settings tried under both books is one
idea and counts once, like the same code on two stock lists), and they are
marked wherever they are shown, because a
Sharpe ratio with the market in it and one without are on different scales.
A look at validation on the same prices counts as a look whichever book it
was made with.

A buy-only session cannot be started with `--no-baseline`: everything a
buy-only run is told and judged by is measured against the market.

The rules of the standard book are in `agent/book.py`. The researcher can try
others on a run it has trained: see [Trade rules](#trade-rules).

### Settings file and API key

Every option in the table below can be given as a flag, and all but the ones
that name a command (`--report-only` and the like), `--demo` and `--quiet` can
also be set in [`settings.toml`](../settings.toml) at the repository root. The
order is: a flag, then the settings file, then the built-in default. The file
in the repository states the built-in defaults, with a comment per line, so
editing it is the only way it changes anything.

```toml
[researcher]
model = "claude-haiku-5-5"
budget_usd = 2.0
max_runs = 20

[search]
shortlist = 3

[trading]
book = "long_only"

[audit]
enabled = true
model = "claude-opus-5-5"
budget_usd = 1.0
```

The file is looked for as `settings.toml` in the folder the command is run
from; `--settings path/to/file.toml` names another, which is how to keep a
few sets side by side. The run prints which file it used. A section or a name
the harness does not know stops the run with a message that says what the
valid names are, and so does a value of the wrong kind: a misspelt
`buget_usd` must not quietly leave the cap at its default.

The API key is not a setting. `settings.toml` is in git and a key in it would
be published with the next push, so the loader refuses a file with anything
named like a key in it. The key is read from:

1. the `ANTHROPIC_API_KEY` environment variable, if it is set;
2. otherwise the line `ANTHROPIC_API_KEY=...` in `.env`, in the folder the
   command is run from. `.env` is in `.gitignore`; `.env.example` is the
   template to copy. Nothing else in that file is read.

The run prints where the key came from, never the key. With neither, it
prints `[harness] API key: none found.` with a sentence on what that means,
and carries on, because the Claude Code binary the SDK drives uses the login
Claude Code has on your machine. That is the normal way with a Claude
subscription: log in once with `claude`, then `/login`. If there is no login
either, the session fails at its first call and the exit code is 1. A `.env`
that still has the stand-in from `.env.example` (`sk-ant-...`) counts as no
key. The file is read whichever way Windows wrote it (UTF-8 with or without a
byte order mark, or the UTF-16 that `echo ... > .env` gives in Windows
PowerShell). The key goes no further than the harness
and that binary: strategy code runs in a process with no key in its
environment and is refused the `.env` file, the home folder and the
repository by the sandbox.

### Company financials

By default a strategy sees prices and volume. With `--fundamentals` (or
`fundamentals = true` under `[data]` in `settings.toml`) the same panel has 17
more columns with what each company reported: sales, profit, cash flow, assets,
debt, shares issued or bought back, and market value. That lets the researcher test ideas that
are not versions of a price trend: is a stock cheap for what the company earns,
is the company really profitable, are sales speeding up.

```bash
python -m data.sharadar --add-fundamentals          # once: add them to the price cache
python -m agent.run --goal "..." --fundamentals --workdir runs/financials1
python -m agent.run --demo --fundamentals --goal "..."   # try it on simulated companies first
```

The main README ([Company financials](../README.md#company-financials)) lists
the columns and how the table is built. What matters for the agent:

- **Each row holds only what was public before that day**: the latest report
  filed before it, as first reported. The harness places the reports, not the
  strategy, so the usual look-ahead checks cover these columns exactly as they
  cover prices: when history is cut at a date, every report filed after it is
  gone too, and a feature that changes is rejected.
- **The researcher is told** what each column means, that these numbers change
  about four times a year (so a one-month change of them is meaningless), to
  build ratios instead of levels, and that choosing a signal because it is
  known to have worked in these years is hindsight. The auditor is told the
  same and looks for it.
- **A session with financials is another dataset** than one without, although
  the prices are the same. Its runs are ranked among themselves, the baseline
  is trained again there, and `--report-only` and the other offline commands
  pick the setting up from the workspace's log. The count of tries in the
  report ("Earlier research") still covers both kinds, because every one of
  them was a look at the same years.
- **Without the flag nothing changes.** The panel, its identity and every
  earlier result are exactly as they were before financials existed.
- **With `--demo`** the reports are simulated like the prices, and go through
  the real code that decides which report is known on which day.
- **Price levels are not to be used.** The panel's `close` and `volume` are
  adjusted backwards for every later split and dividend, so how high a close
  stands says something about the stock's future. For a company's size the
  researcher is told to use `marketcap`, which is built from the traded price.
  The check that cuts history at a date cannot see this. The price-level check
  can (see "What stops it cheating" below): a feature that changes when a
  ticker's prices are restated for a later split, such as `close` itself or
  `marketcap / close`, fails the run. A financial figure divided by `close`
  that the check does not catch (one that a dividend would move but a split
  would not) is still the auditor's to look for.
- **Memory and time.** The panel has 17 more columns. Measured here on a made-up
  panel of the real size (5.2 million rows), validation phase: a ridge on
  momentum features took 22 s and 1.8 GB on prices alone and 27 s and 2.8 GB
  with the financials loaded; a ridge on financial ratios 81 s and 3.6 GB; a
  LightGBM on them 166 s and 3.6 GB. (Measured when a run fitted its model
  once per phase; see [Run time](#run-time) for what the periods add.) A
  slower machine may need a higher `--train-timeout`.

### Company events and insider trades

With `--events` (or `events = true` under `[data]` in `settings.toml`) the panel
has 20 more columns about what happened at each company: how long ago it
announced its results and how the stock reacted, how long ago an officer
changed, a write-off, a new debt or a takeover bid was reported, how many of
its directors and officers bought or sold its shares lately and for how much,
and which sector and industry it belongs to. It combines with `--fundamentals`;
either works without the other.

```bash
python -m data.sharadar --add-events                # once: add them to the price cache
python -m agent.run --goal "..." --events --workdir runs/events1
python -m agent.run --goal "..." --events --fundamentals --workdir runs/everything1
python -m agent.run --demo --events --goal "..."    # try it on simulated companies first
```

The main README
([Company events and insider trades](../README.md#company-events-and-insider-trades))
lists the columns and how the table is built. What matters for the agent:

- **Each row holds only what was filed before that day.** A filing counts from
  the day after it was made, and the day of the event or the trade is never
  used. The harness places the filings, so the look-ahead checks cover these
  columns as they cover prices: with history cut at a date, later filings are
  gone and a feature that changes is rejected. Sector and industry are the
  exception: they are the labels companies carry today, set back only where a
  change is on record. The researcher and the auditor are told.
- **Sector and industry are code numbers that change with every strategy
  file**, like the ticker ids. The same companies share a code within one run,
  so a strategy can subtract an industry's average or rank inside an industry.
  It cannot favour "technology" or "energy", because it cannot tell which code
  that is, and a number that worked in one file means another sector in the
  next. This matters because the LLM knows which sectors did well in these
  years. Nothing in the code check forbids a line such as `sector == 3`: it is
  legal Python and picks an arbitrary sector, which the researcher's rules and
  the auditor's checks both say. As with ticker ids, a strategy could still
  recognise a sector from its data (the one whose stocks move with the oil
  price, say); the auditor is asked to look for that.
- **The researcher is told** what each column means and what it does not (a
  code without text: "an officer changed", not who or why), that a blank
  `days_since_` column means "nothing in the last year" and what each kind of
  model does with a blank left in a feature (the day's median for the linear
  models and the MLP, the blank itself for LightGBM, no score from a `signal`
  for a ticker whose features are all blank), that insider sales are far more
  common than purchases and mostly routine, and that choosing an event because
  it is known to have worked in these years is hindsight. The auditor is told
  the same and has checks for it.
- **A session with events is another dataset** than one without, as with the
  financials: its runs are ranked among themselves, the baseline is trained
  again there, and `--report-only` and the other offline commands pick the
  setting up from the workspace's log. The count of earlier tries covers all
  kinds.
- **Without the flag nothing changes.** The panel, its identity and every
  earlier result are as they were.
- **With `--demo`** filings, trades and industries are simulated and go through
  the real code that decides what is known on which day.

### Announcement scores

With `--announcements` (or `announcements = true` under `[data]` in
`settings.toml`) the panel has the scores a language model gave each company's
results press release: tone, surprise, outlook, hype and risk of the latest
one, how the tone changed against the quarter before, and how many days ago it
was filed. It combines with `--fundamentals` and `--events`.

```bash
python -m data.edgar                                  # once: download the announcements
python -m agent.text_scoring                          # once: score them (shows the size first)
python -m data.edgar --build                          # once: the daily table, next to the prices
python -m agent.run --goal "..." --announcements --workdir runs/texts1
python -m agent.run --demo --announcements --goal "..."   # try it on simulated scores first
```

The main README
([Company announcements, scored by a language model](../README.md#company-announcements-scored-by-a-language-model))
has the three commands, the columns, the cost and the limits. What matters for
the agent:

- **The scoring is not part of a research session.** `agent/text_scoring.py`
  is a fixed step that runs once, before any research: the same instruction
  for every text, no tools, five numbers back. The researcher never sees a
  text and cannot ask for another score. It gets finished columns.
- **Each row holds only announcements filed before that day**, placed by the
  harness, so the look-ahead checks cover these columns as they cover prices.
- **The model that gave the scores may have known what happened next.** That
  is a different kind of leak from a wrong date, and no check of the harness
  can see it. Names, symbols and years were hidden from the scorer; that
  reduces it. So: the researcher is told to say when a strategy uses these
  columns, to keep them next to features without this problem, and to train a
  good run once more without them; the auditor is told to give leakage at
  least "concern" for any result that rests on them and to say how much does;
  and the report carries a caution wherever the columns were available. Treat
  such a result as a hypothesis until it holds on announcements from after
  the scoring model's training.
- **Which columns exist depends on what was scored.** A cache built from
  results announcements only has the seven `earn_text_` columns; the four
  `news_text_` columns appear when other announcements were scored too. The
  session describes the columns its panel has.
- **A session with the scores is another dataset** than one without, as with
  the other groups, and **without the flag nothing changes**.
- **With `--demo`** the scores are simulated. No text exists and no model is
  asked; they go through the real code that decides what is known on which day.

### Options

The defaults are the built-in ones. `settings.toml` can change each of them.

| Flag | Default | Meaning |
|---|---|---|
| `--goal` | required | What to aim for, in plain words. Can also be `goal` in the settings file. |
| `--settings` | `settings.toml` if present | The settings file to use. |
| `--budget` | `2` | Hard cap on model spend, in US dollars. |
| `--max-runs` | `20` | Hard cap on training runs. |
| `--model` | `claude-haiku-5-5` | The researcher. Haiku is cheap enough to iterate on; try `claude-sonnet-5-6` or `claude-opus-5-6` to compare. |
| `--rank-by` | `sharpe` | Metric that ranks configurations on dev and chooses the shortlist: `sharpe`, `ic` or `cagr`. `ic` only with `--book long_short`: the market a buy-only session is measured against has no IC, and a buy-only session refuses to start with it. |
| `--shortlist` | `3` | How many configurations, the best on dev, are scored on validation when the session ends. `0` scores none. |
| `--horizon` | `21` | Default label horizon in trading days (1 to 21). The agent can choose per run. |
| `--workdir` | `agent_workspace` | Where the sandbox, log and report live. |
| `--book` | `long_only` | What scores are turned into: `long_only` buys the best of the ranking and is judged against the market; `long_short` holds every stock long or short and is judged against 12-1 momentum. See [Buy-only and long-short](#buy-only-and-long-short-the-book). |
| `--universe` | `stocks` | What is ranked: `stocks` or `etfs`. One session ranks one kind; see "Stocks and ETFs" above. |
| `--tickers`, `--start` | all | Restrict the tickers (all from the chosen universe; one of the other kind is refused) or the history. |
| `--fundamentals` | off | Give strategies the company financials next to the prices. The cache must have them (`python -m data.sharadar --add-fundamentals`); with `--demo` they are simulated. `--no-fundamentals` turns it off over a settings file that has it on. See [Company financials](#company-financials). |
| `--events` | off | Give strategies the company events, insider trades and industry codes next to the prices. The cache must have them (`python -m data.sharadar --add-events`); with `--demo` they are simulated. `--no-events` turns it off over a settings file that has it on. See [Company events and insider trades](#company-events-and-insider-trades). |
| `--announcements` | off | Give strategies the scores a language model gave each company's results press release, next to the prices. The cache must have them (`python -m data.edgar --build`, after the download and the scoring); with `--demo` they are simulated. `--no-announcements` turns it off over a settings file that has it on. See [Announcement scores](#announcement-scores). |
| `--max-turns` | `200` | Safety cap on agent turns. |
| `--train-timeout` | `1800` | Seconds allowed for each of the two phases of a training run (dev, then validation). See [Run time](#run-time). |
| `--no-baseline` | off | Skip the baseline. For a long-short session only (its baseline is 12-1 momentum): a buy-only session is read against the market and refuses to start without it. `--baseline` turns it back on over a settings file that has it off. |
| `--report-only` | off | Rebuild the report from the log without running the agent. Does not score anything. Like the next two commands, it works on the data the workspace's last session used (universe, tickers, start, financials, events, announcement scores, demo), unless a flag says otherwise. |
| `--score-shortlist` | off | Score the current shortlist on validation, rebuild the report and exit, without running the agent. For after a session that was cut short. |
| `--no-audit` | off | Skip the audit of the shortlist when the session ends. `--audit` turns it back on over a settings file that has it off. |
| `--audit-model` | `claude-opus-5-5` | The auditor. A stronger model than the researcher's, and a different one, on purpose: it reads a few short case files, so it costs little, and it is less likely to share the researcher's blind spots. |
| `--audit-budget` | `1` | Hard cap on the auditor's spend, in US dollars. Separate from `--budget`. |
| `--audit-shortlist` | off | Have the auditor review the configurations already scored on validation, rebuild the report and exit, without running the agent. Combine with `--score-shortlist` to do both after a session that was cut short. Exits 1 if a review could not be completed. |
| `--rerun WORKDIR RUN` | off | Train one earlier configuration again, unchanged, on the data now in the price cache, with the baseline, score both on dev and validation, write the report and exit. The researcher is not run. See [Rerunning an earlier result](#rerunning-an-earlier-result-on-new-data). |
| `--memory-dir` | `research_memory` | The library: the folder every workspace is filed in, so that the count of tries carries over between workspaces and datasets. See [The library](#the-library-one-count-of-tries-across-workspaces). |
| `--recall` | off | Show the researcher what earlier research in the library tried: ideas, code, dev results and notes, never validation. Off, it starts from scratch. |
| `--references` | off | Give the researcher the reading list of published ideas (`agent/references/ideas.md`). |
| `--demo` | off | Simulated prices instead of the downloaded cache. Real loader, real referee. |
| `--keep-going` | off | Start round after round until stopped; validation is scored once, at the end. With `--total-budget`, `--total-runs`, `--max-hours`. See [Keep going until you stop it](#keep-going-until-you-stop-it). |
| `--stop`, `--pause` | | Ask the search running in `--workdir` to stop: `--stop` finishes it (scores the shortlist on validation), `--pause` only stops it. Run from another window. |
| `--finish` | off | Finish a paused search without the agent: `--score-shortlist` and, unless `--no-audit`, `--audit-shortlist` together. |

## How it works

```
python -m agent.run
  |
  |-- trains the baseline (free, not in the budget): the market in a
  |   buy-only session, 12-1 momentum in a long-short one
  |
  |-- starts Claude through the Claude Agent SDK with
  |     - 7 research tools (in-process MCP server)
  |     - 5 file tools, limited to the sandbox
  |     - a guard hook on every tool call
  |     - a hard cap on runs and dollars
  |
  |   the agent loops:  hypothesis -> write strategy file -> train_model
  |                     -> evaluate on dev -> note what it learned -> next idea
  |   and may blend a few of its runs into one more, or trade a run's
  |   scores by other rules; each is one more configuration
  |
  |-- scores the shortlist (best on dev, default 3) and the baseline on
  |   validation, once each; the agent is no longer running and never sees it
  |
  |-- tests each shortlisted configuration against the baseline on their
  |   daily returns: is the lead more than luck?
  |
  |-- starts the auditor, a fresh session on another model, once per
  |   shortlisted configuration
  |     - given: the code as run without comments, settings, results
  |     - not given: the researcher's hypotheses, notes or summary
  |     - one tool: the one that records its verdict
  |
  `-- writes report.md from the research log
```

### Dev and validation, period by period

```
train        2008-01-01 .. 2019-11-26
  dev        2011-01-01 .. 2019-11-26      the agent's scores come from here
    period 1   2011-01-01 .. 2012-12-31    model fitted on 2008-01-01 .. 2010-11-26
    period 2   2013-01-01 .. 2014-12-31    model fitted on 2008-01-01 .. 2012-11-26
    period 3   2015-01-01 .. 2016-12-31    model fitted on 2008-01-01 .. 2014-11-26
    period 4   2017-01-01 .. 2019-11-26    model fitted on 2008-01-01 .. 2016-11-26
validation   2020-01-01 .. 2023-11-26      the harness scores the shortlist here
    period 1   2020-01-01 .. 2021-12-31    model fitted on 2008-01-01 .. 2019-11-26
    period 2   2022-01-01 .. 2023-11-26    model fitted on 2008-01-01 .. 2021-11-26
test         2024-01-01 .. latest          sealed
```

This is called walk-forward testing. A strategy in use would not be fitted
once and then left alone for years: it would be fitted again as new data came
in. So a configuration is judged the same way. At the start of each period the
same recipe (the same features, model and settings) is fitted again on
everything from 2008 up to about five weeks before the period, and that model
makes the scores of that period only. No score ever comes from a model that
saw its own day or a later one. The five weeks are the purge gap: a label
looks 21 trading days ahead, so the last labels of a fit window must not reach
into the days that are scored.

The scores of all periods together are one backtest. The referee reports its
result as a whole, which is what ranks configurations, and the same backtest
cut into its periods. The second is the point of the exercise. A dev result of
2011 to 2019 that is one good stretch and nothing in the other three periods
is a different thing from one that holds in most of them, and before this the
two looked the same. The agent, the report and the auditor are shown, for
every run: the result in each period next to the baseline's, in how many
periods it was ahead of the baseline, and what is left of the result without
its best period.

A period is two or three years, and a Sharpe ratio measured on two years has
a standard error of about 0.7. So a single period proves little, a run with a
real edge loses a period now and then, and no rule here throws a run out for
losing one. The table is for seeing what a single number hides.

**Which model makes the validation scores.** The same recipe, fitted on all
the data there was at the time: once on everything up to the end of dev for
2020 and 2021, and again two years later, with 2020 and 2021 now in its fit
window, for 2022 and 2023. The models fitted for the dev periods are not used
after dev and are not averaged: they exist to judge the recipe, and each is a
smaller version (less data) of the one fitted last. Fitting again inside
validation is not a peek at it. Every validation score still comes from a
model fitted on earlier days only, and what is tested is the thing dev
selected: a recipe that is fitted again every two years.

**Prices that begin late.** A period is used only if the prices hold at least
a year (252 trading days) of its fit window. The Sharadar cache begins in 2007
and has all four dev periods. Yahoo prices and the demo data begin in 2010, so
there the first period is left out and dev begins in 2013; `--start` can cut
more. `load_data` and the report say which periods a session uses. Validation
is never shortened.

**Smoothing across a change of model.** With `smooth_halflife`, a score is an
average over the ticker's earlier scores. When a new model takes over, it also
scores the days just before its period (six half-lives of them), so that the
average is already running on the period's first day. Those earlier scores are
not stored.

Every training run is two separate processes. The first is handed prices up to
the end of dev and walks through the dev periods: that is what `evaluate` shows
the agent, and its errors are the errors the agent reads. The second is handed
prices up to the end of validation and walks through the validation periods.
Its scores sit on disk until the session is over. If the second process fails,
the agent is not told, the run simply cannot be shortlisted, and the report
gives the reason. `--train-timeout` applies to each of the two.

#### Run time

A run now fits the model six times instead of twice (four for dev, two for
validation). The features are built once per process, as before, and for a
ridge or a tree model building and checking them is the larger part of the
time, so those runs take a little longer. A neural net spends its time
fitting, and takes about two and a half times as long.

Measured here (4 cores) on a made-up panel of the real size: 5.2 million rows
from 2007, about 600 tradable stocks a day, 11 price and volume features, 10
days of smoothing, default model settings. Seconds for the dev phase plus the
validation phase:

| Model | One fit per phase (before) | Fitted again each period (now) | Peak memory |
|---|---|---|---|
| ridge | 44 + 56 = 100 s | 54 + 63 = 117 s | 4.0 GB |
| lightgbm | 49 + 65 = 114 s | 65 + 78 = 143 s | 4.0 GB |
| mlp | 125 + 150 = 274 s | 244 + 443 = 687 s | 4.0 GB |

The same on the caches `python -m data.sharadar` builds now, with real ticker
lifetimes from 2007 and made-up prices, the features built on wide tables (one
column per ticker), which is the quick and memory-hungry way. Seconds for both
phases together:

| Tradable list (rows in the cache) | ridge | lightgbm | mlp | Peak memory |
|---|---|---|---|---|
| 500 (6.1 million, `--size 500`) | 157 s | 159 s | 602 s | 6.7 GB |
| 1,500 (10.8 million, the default) | 332 s | 366 s | 1,930 s | 12.1 GB |

Three times the tradable rows cost about twice the time for a ridge or a tree
model and three times for the neural net, and not quite twice the memory. Most
of the memory is the strategy's own feature tables, not the model: the same
features built per ticker (`groupby(level="ticker")`) took 212 s and 4.9 GB
for the ridge at 500 and 472 s and 8.6 GB at 1,500, slower and lighter. A
machine with 16 GB that is also running other things is at its limit with the
default list; build the cache with `--size 1000` or `--size 500` there.

Since the guards against look-ahead were strengthened, a run computes its
features more often (at seven cut days instead of four on a history with four
dev periods, and on restated prices twice instead of once) and each time in a
worker process of its own (see "A process for every computation"). Measured
here on made-up caches, a ridge on the same 11 features built per ticker,
both phases together, memory as the peak of the whole family of processes:

| Rows in the cache | Before | Workers forked (Linux) | Workers started afresh (the way Windows and macOS do it) |
|---|---|---|---|
| 5.1 million | 91 s, 4.4 GB | 110 s, 4.9 GB | 116 s, 4.2 GB |
| 11.0 million | 245 s, 9.8 GB | 268 s, 9.5 GB | 274 s, 8.5 GB |

So a tenth to a quarter more time and no more memory: the training process no
longer builds the features itself, and only one worker computes at a time.
The figures are from before the validation phase made the price-level check
too. That adds two more computations of the features to each run, so expect a
little more time than the table says, and no more memory.
The second and third columns were measured on Linux; on Windows starting a
Python process and loading the libraries is slower than there, and no run has
been timed on it. A strategy file that imports PyTorch makes every freshly
started worker load PyTorch, about four seconds each, most of it while the
worker before it is still computing; on the small demo panel, where a
computation takes less than that, such a run took 20 seconds against 8.

`--train-timeout` is a limit for each phase, and its default is 1,800 seconds
(it was 900) so that a neural net on the default list fits inside it: its dev
phase took 902 seconds and its validation phase about 1,000 here. On a slower
machine give it more (`--train-timeout 3600`). One call of the training tool
may last as long as both phases together. The validation phase is
the longer one because its fit windows are the longest, and it runs for every
training run although only the shortlist's scores are ever looked at; fitting
it only for the shortlist would save about half the time and is not done yet.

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
there is no bar, and the best on dev are taken. In a buy-only session ranked
by IC the bar is 0: the market gives every stock the same score, so it has no
ranking to measure.) A session that failed (bad
key, API error) or was interrupted with Ctrl-C scores nothing either;
`--score-shortlist` does it afterwards if you want it.

### The auditor

The researcher grades its own ideas as it goes, and a model that has argued
itself into an idea is a poor judge of it. So each shortlisted configuration
is reviewed once more by a model that starts from nothing.

What it is given, per configuration (the case file, kept in
`state/audits/<run>/case.md`):

- the strategy code as the run executed it, minus the text in it that does
  nothing: comments, docstrings, bare strings and f-strings are removed and
  the words inside type annotations are blanked. Lines are numbered;
- the model and its settings, and the harness's own training figures (rows,
  missing values, in-sample IC, importances, the look-ahead replays);
- the referee's results on dev and on validation, for the run and for the
  baseline;
- the paired tests against the baseline, worked out by the harness: the
  run's lead on validation, its lead on dev, and what a dev lead that
  strong is worth once every try is allowed for;
- a record of the search: how many configurations were tried, which other
  runs are the same bet (dev scores ranking the tickers almost identically)
  or the same code under other settings (comments aside), and a table of
  every run with the settings the researcher chose and its dev Sharpe.

What it is not given: the hypothesis the researcher attached to the run, its
notes, its closing summary, the name it gave the strategy file, error text
from its failed runs, and the comments in its code. Comments are where a
model explains itself, and the easiest place to put words aimed at a reviewer,
so they are stripped before the code is shown.

It answers three questions, each with `ok`, `concern` or `fail` and a reason
that points at lines and figures:

| Check | The question |
|---|---|
| Leakage | Does any score depend on information from after the day it is dated, or on knowledge of what happened in the periods it is scored on? This covers look-ahead the replay checks cannot see and hindsight: anchoring on a position in history by counting rows, recognising a stock from its data. |
| Snooping | Is the result better explained by the search than by an edge? Many near-identical runs, constants with no natural value, a dev lead smaller than what luck gives that many tries, a result that fades from dev to validation. |
| Bugs | Does the code do what it appears to, or does the result rest on a mistake? An operation that mixes tickers, a feature that is not what its name says, a column that is constant or empty. |

A fourth check is not the auditor's: whether the lead over the baseline on
validation is more than luck. That is arithmetic, so the harness does it,
with the paired test described under "Is the lead real?" below. The lead is
clear of noise when the test's p-value is 0.05 or less. If the baseline has
no valid validation result the lead is reported as not measurable, which
counts against the run. Only a workspace with no baseline at all
(`--no-baseline`) holds the result against zero.

The report then gives one verdict per configuration, by a fixed rule:

- **reject** if one of the auditor's checks failed, or the referee flagged
  the validation result;
- **caution** if a check raised a concern, or the lead over the baseline is
  not clear of noise;
- **pass** otherwise.

Expect `caution` most of the time. On four years of validation a lead has to
be large to be told from luck (around 0.5 Sharpe for a configuration that
moves with the baseline, more than 1 for one that does not), and the verdict
says so.

The auditor is a separate session started by the harness, not a sub-agent the
researcher can call. A sub-agent's answer returns into the caller's context,
and this verdict is written with the validation results in view, which the
researcher must never see. The researcher would also be the one writing its
brief. Reviews go to the research log as `audit` events and into the report;
the researcher's view of the log (`read_research_log`, and the summary a new
session starts with) leaves them out.

It is advisory. A verdict does not change which configurations are
shortlisted or scored, and the pick is still the best on dev; if the pick is
rejected, the report says so in bold. A configuration is reviewed once: the
review is kept in the log and not repeated in later sessions, and the report
notes when later sessions have added tries the review did not see. A review
that failed (API error, no verdict) is tried again the next time.

Its limits are the limits of a model reading code. It does not run anything,
so it cannot test a suspicion, and a `pass` means it found nothing, not that
nothing is there. It has also read about these years, like the researcher.

### Is the lead real?

"Run r007 has a validation Sharpe of 0.9 and the baseline 0.5" does not say
whether r007 is better or was lucky. A Sharpe ratio measured on four years
has a standard error of about 0.5, but holding the two numbers against that
is the wrong comparison, in both directions. The two strategies trade the
same stocks through the same market, so much of their luck is shared. A
configuration that is a variation on the baseline rises and falls with it,
and a lead of 0.4 can be solid. One that has nothing to do with the baseline
has luck of its own on top of the baseline's, and a lead of 0.6 can be
nothing.

So the referee saves the daily returns of everything it scores
(`state/returns/`), and the harness compares a run with the baseline day by
day. This is a paired test (`referee/significance.py`, after Ledoit and Wolf,
2008). It gives the lead in Sharpe, its standard error, a t-statistic, and a
p-value: how often a lead at least this large would turn up if the two were
in truth equally good. The standard error allows for returns on neighbouring
days being alike (a Newey-West correction). 0.05 or less is read as clear of
noise. That is a convention, and it is still wrong one time in twenty.

Where it shows up:

- **The report**, under "How much to trust this": a table with one row per
  shortlisted configuration (lead, standard error, t, p, a 95% interval and
  how correlated its daily returns are with the baseline's). The audit
  table's noise column and each verdict use the same test. The ranked table
  of all configurations has a "Paired t" column for dev.
- **The best of several.** The pick is chosen on dev before validation is
  looked at, so its test stands as it is. Choosing the best of many does
  not: the best of twenty tries looks good with no edge anywhere. For those
  cases a second test redraws the history in blocks of days, for all the
  tries at once, and asks how often the best of them would look this good by
  luck (White's reality check). Because the tries are redrawn together,
  variations of one idea count as alike. The report gives this for the best
  dev lead among everything tried, and for the best validation lead among
  the shortlist.
- **The researcher's dev feedback.** `evaluate` shows the paired test of the
  run against the baseline on dev, so the researcher can see that a lead is
  noise before building on it. It is never shown anything from validation.
- **The auditor's case file**: the same numbers, for its snooping check.

What it does not do. It answers "could luck alone produce this lead on these
days?" and nothing else. It knows nothing of hindsight, of a leak, or of how
many sessions were run before this one. A run scored before daily returns
were kept (an older workspace) has no test; the report says so and falls back
to the old rule of thumb, the lead held against the standard error of one
Sharpe ratio. Dev returns of such a run are restored the next time it is
looked up (dev can be scored as often as you like). Validation returns are
not, because validation is never scored twice.

### The agent's tools

| Tool | What it does |
|---|---|
| `load_data` | Describes the price panel: dates, the universe, number of tickers, columns, a few rows with the ticker names hidden, and the dev periods this session uses. |
| `train_model` | Runs a strategy file's `build_features`, fits the chosen model before each dev period on the days before it, stores scores for dev, and checks the features and the finished scores for look-ahead and the features for use of a price level. Costs one run. |
| `evaluate` | Scores a trained run with the referee (`referee.evaluate`), dev only: the whole of dev, then period by period next to the baseline, in how many periods the run was ahead, and what is left without its best period. Says how the scores were traded (names held, trading cost a year) and, in a buy-only session, the run's return, beta and alpha next to the market's. Gives a paired test of the run against the baseline on dev, and says how large a lead luck alone would give after this many tries. |
| `trade_rules` | Makes a new run from the stored scores of a trained one, traded by other rules: how much of the ranking is held, how long a holding is kept, the weights, how often and how readily the book is changed. Nothing is trained. Scores it on dev and shows it next to the same scores under the standard rules. Costs one run. See "Trade rules" below. |
| `blend` | Averages the stored scores of 2 to 12 trained runs into a new run and scores it on dev. Where the recipe leaves a choice to results (the best few, fitted weights), the harness makes it before each dev period from the periods before it. Costs one run. See "Blends" below. |
| `read_research_log` | Everything tried so far, ranked on dev, each with its result by period, plus failures and notes. No validation results. |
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
`predict` are given plain arrays, with no dates or tickers). The sizes of the
built-in models are capped. They are starting points: the kind of model, its
size, its loss and its settings are part of what the agent is there to find,
and `custom` is how it goes beyond the list (next section). The prompt keeps
one yardstick in front of it, a ridge on the same features, which a larger
model has to beat on dev.

The neural net stops early by default, and not the way scikit-learn does it.
scikit-learn holds out a random tenth of the rows. Here a row is one ticker on
one day with a label that looks up to a month ahead, so a row drawn at random
leaves near-copies of itself in the training set: the other tickers of the
same day, and the same ticker a day either side, whose label covers almost the
same days. The held-out score then keeps improving while the net memorises.
The harness splits the days in time instead: the net trains on the early days
of its window and is watched on the last tenth of them, with a gap as long as
the label horizon in between. `train_model` reports the split and the epoch it
kept. A `custom` model is the agent's own code and can still use a random
holdout; the prompt says not to, the example files show the right way, and it
is a thing for the auditor to catch.

The `signal` model fits nothing, so the label settings (`target`, `horizon`)
do not change its scores. The same signal asked for with other label settings
is answered from the log as a repeat and costs no run.

The harness, not the agent, builds the label: the return from the close of t+1
to the close of t+1+horizon. The one-day skip matches the referee, where a
score dated t trades at the close of t+1.

### Models of the agent's own

With `model="custom"` the strategy file defines `build_model(params)`, which
returns any object with `fit` and `predict`. `params` is whatever the agent
passes in the `train_model` call, so the hyperparameters are its own to name
and to search. What it can write is limited by the allowed imports, not by a
list of models: a scikit-learn or LightGBM model set up its own way, several
models averaged inside one, a neural net with its own layers and loss.

```python
class Model:
    def fit(self, X, y, days):  # or fit(self, X, y)
        ...
    def predict(self, X):  # called once per day
        ...


def build_model(params):
    return Model()
```

- `X` is a plain array, a row per ticker and day and a column per feature,
  rows in date order; `y` is the label the harness built. There are no dates
  and no tickers in either.
- `days`, given to a `fit` that has a parameter of that name, is the number of
  each row's day counted from 0 at the start of the fit window. It says which
  rows belong to one day and which days come later, which is what a loss
  across the stocks of a day and a holdout of the last days need. Its largest
  value is the length of the fit window, which the number of rows gave away
  already, and which grows from one period's fit to the next. A model that
  switches its behaviour on that is placing itself in history; code cannot
  stop it, and the auditor's brief names it.
- `predict` is never handed more than one day. The harness calls it once for
  each day, in date order, with the rows of that day only. So whatever a
  model does with the rows it is given, a day's scores cannot depend on a
  later day: that holds by construction, not by a test. Only stocks with at
  least one feature that day are in the rows; the others get no score.
- `predict` must give the same answer for the same rows whenever it is called,
  and keep nothing from one call to the next (no running mean, no counter, no
  random draw). The look-ahead check calls it a second time on the fitted
  model and refuses the run if a score comes out different. The price of the
  daily calls is a few thousand calls per training run, a few seconds for the
  example files.
- The harness seeds Python's, numpy's and PyTorch's random generators before
  it builds each model, so the same file and settings give the same scores.
- The model is fitted once per dev period and again for validation, each time
  on a longer window, inside the same time limit as any run (`train_timeout_s`,
  1,800 seconds per phase by default). There is no cap on its size: a model that
  is too slow times out and the run fails.

**PyTorch** is an optional install (the line is in the main README's
[Setup](../README.md#setup); the CPU build is enough and is what this was
tried on). When it is installed the agent may
`import torch`; when it is not, the prompt says so, the PyTorch example is
left out, and a strategy that imports it is turned away before it costs a
run. Training runs on the processor, on up to four threads. Nothing stops PyTorch
from using a graphics card if the machine has one and the installed build
supports it, but that has not been tried. Saving and loading files,
`torch.jit`, `torch.compile`, ONNX export and data loaders with worker
processes are refused: the first four by the static check, by name, and
worker processes by the sandbox, which lets no second process start. See the
limits under "What stops it cheating or running away" for how much weight
the check by name can bear.

Every session finds two working examples in its sandbox, under `examples/`
(the files are in `agent/examples/`): `two_models.py`, a ridge and small trees
averaged, with the number of trees chosen on the last days of the window, and
`torch_net.py`, a small net trained on a correlation loss within each day,
stopped early on the last days and averaged over seeds. The folder is the
harness's and is written afresh for every session.

### Blends

Different models make different mistakes, and an average of several is often
better than each. The `blend` tool makes that average: the agent names a pool
of 2 to 12 runs it has trained, and the harness combines their stored scores,
day by day, into a new run that is scored on dev like any other. Each member's
scores are first put on one scale within the day (ranks by default, or
z-scores), then averaged, then smoothed if asked. A member that has no score
for a ticker on a day counts as having no view on it (the middle of the
scale), so a ticker that only one member scores is not carried to the ends of
the ranking by that one view.

The recipe is the agent's:

| Setting | What it decides |
|---|---|
| `members` | The pool: run ids of trained runs. A blend cannot be a member. |
| `top_k`, `select_by`, `max_correlation` | Keep only the best `top_k` of the pool, by their mean Sharpe ratio over earlier periods (`mean`) or by that mean less its spread across periods (`mean_minus_std`), passing over a member whose daily returns move with those of one already kept. |
| `weights` | `equal` (default), `fit` (weights fitted to the members' past daily returns, none negative, pulled halfway back to equal), or a number per member. A stated weight has a floor of half an equal share: a run with less is left out of the pool, since the pool is what the blend is measured against. |
| `normalise` | `rank` (default) or `zscore`. |
| `smooth_halflife` | Smoothing of the blended scores, in days. |

What is fixed by code:

- **Choices that depend on results are made from the past only.** Which
  members are kept and what the fitted weights are is decided again before
  each dev period, from the members' daily returns in the periods before it
  (less the last two days, whose returns were not known yet). The first period
  has nothing before it and uses the whole pool at equal weights. For
  validation the choice is made on all of dev. So a blend is tested the way a
  model is, as it would have been run, and nothing is refitted on the period
  it is scored on.
- **The plain mean is the bar.** The plain mean of the pool (every member, the
  same weight) is scored next to every recipe that is anything else. If the
  recipe is not ahead of it on the last dev period, the run that is recorded
  is the plain mean, and the log and the report say so. Fitted weights and
  selections are easy to overfit, and a simple average is hard to beat.
- **A blend has to beat its best member.** The member that did best on the
  earlier periods is the one a careful researcher would have kept on its own.
  If the blend is not ahead of that member on the last dev period, it stays in
  the log, marked not confirmed, and takes no place on the shortlist. With
  fewer than two dev periods there is nothing to check on and the tool refuses.
- **Every blend counts.** It uses a training run from the budget and is one
  more configuration in every count of tries. The same blend asked for again
  is answered from the log.
- **Validation is untouched.** The blend's validation scores are made from its
  members' validation scores with the composition chosen on dev, and are
  scored only if the blend is shortlisted, once, like any run.

The limits of this, plainly:

- The agent chooses the pool, any weights it states itself, the scale and the
  smoothing after seeing how every member did in every dev period, the last
  one included. The two checks are a fair test of the harness's choices and
  no test of those.
- A pool can be built to pass. A member that did well in the early periods
  and badly in the last becomes the yardstick and pulls the plain mean down,
  and the rest of the pool then clears both bars. Such a member has to carry
  real weight (that is what the floor on stated weights is for), so it costs
  the blend performance on dev, where the blend still has to outrank its own
  members to reach the shortlist, and the auditor is shown every member's
  record period by period. It is a check, not a proof.
- A recipe that falls back to the plain mean has had two results on the last
  period and kept the better one, which flatters it slightly there. It is
  counted as one try.
- `top_k` always ranks the pool by Sharpe ratio, whatever `rank_by` is.
- A blend's smoothing starts afresh at the first day of validation, and a
  blend cannot be repeated on other data with `--rerun` (rerun its members
  and blend them in a session).

All of it is covered the way every other choice of the agent's is: each blend
is a try, the paired test allows for the number of tries, and validation is
scored once, after the agent has stopped.

The auditor reviews a shortlisted blend through its members: its case file
holds the recipe, who was in the blend in each period, both checks, and each
member's settings, dev result and code.

In a buy-only session every member carries the market, so their daily returns
move together whatever they hold. The harness therefore makes its choices
(the best few, the correlation between members, fitted weights) from each
member's return over the market baseline's. A blend is traded by the
session's standard rules. A run made by `trade_rules` cannot be a member (its
scores are another run's: name that one), and neither can the market baseline.

A blend's scores can be traded by other rules like any run's. Whether a blend
may be shortlisted rests on a comparison of two books, the blend's and its
best member's, so for the new run that comparison is made again with every
member's scores traded by the new rules. The comparison with the plain mean
belongs to the scores and is kept as recorded. If a member's scores cannot be
read, the new run is not confirmed. And a blend that was not confirmed when
it was made stays off the shortlist under any rules: otherwise the check
could be taken once per set of rules until it passed. Its best member can be
traded by those rules itself.

### Trade rules

Which stocks are bought, how much of each, and when a change in the ranking
is worth its trading cost is a second decision, apart from the model. Every
run starts with the standard book of its session. The `trade_rules` tool
tries other rules on a run that is already trained: it copies that run's
stored scores, for dev and for validation, into a new run and scores the new
run on dev by the rules asked for. Nothing is trained and no strategy code
runs, so the difference between the two results is the rules alone.

| Setting | Standard (buy-only) | What it decides |
|---|---|---|
| `hold` | 0.2 | The share of the ranking that is bought, from the top. Smaller is a more concentrated book. |
| `keep` | 0.4 | A stock that is held stays until it is outside this share. It stops the book selling a stock that slipped a few places and buying it back a week later. |
| `weighting` | `equal` | `equal` amounts, more in the higher ranked (`rank`), or more where the score stands out further (`score`). |
| `risk` | `none` | `inverse_vol` gives calmer stocks more. |
| `max_weight` | none | The most of the capital one name may take. |
| `rebalance_every` | 1 | Trading days between two looks at the ranking. |
| `band` | 0 | A position is left alone while it is within this many average positions of its target. |

A setting left out of a call keeps its standard value (not the value of the
run the scores come from), so every call says in full what is not standard.
`keep` left out is the standard one, or `hold` when more than that is held.
In a long-short session the standard book is the referee's own (half of the
ranking on each side, rank weights, no buffer), and `keep` left out follows
`hold`. Rules that come to the standard book, however they are spelled, are
not a new configuration: the call is refused or answered with the run that
already has them.
What each rule does exactly is in the main README under
[Trade rules](../README.md#trade-rules) and in `referee/portfolio.py`.

What is fixed by code:

- **Other rules are a try.** The new run uses a training run of the budget,
  has a run id of its own, is ranked with every other run and is counted
  wherever tries are counted: the luck figure, the paired test of the best of
  all tries, the library. Sweeping `hold` over ten values on one model is ten
  looks at dev. The same rules on the same scores asked for again are
  answered from the log.
- **The kind of book is the session's.** `side` is not a setting of the tool:
  a buy-only session stays buy-only.
- **Validation stays out of sight.** The copied validation scores are scored
  only if the new run makes the shortlist, once, by the rules it had on dev.
- **One set of rules per set of scores on a shortlist.** Runs that share
  their scores are the same bet, so only the best of them on dev takes a
  place, as for any two runs that rank the stocks alike. That holds for each
  shortlist: if a later session finds rules that do better on dev for the
  same scores, that run is shortlisted then, and it is one more look at
  validation, counted like any other.
- **The reader is told.** The log, the report ("How the scores are traded"),
  the auditor's case file and the library all say which runs have rules of
  their own, whose scores they trade, and how many sets of rules were tried
  on those scores.

The limit, plainly: rules cannot make money from scores that say nothing.
They decide how concentrated the bet is and how much of an edge trading costs
eat. And they are chosen after seeing dev, so the best of several sets is
flattered like the best of several models: that is what the count of tries
and the single look at validation are for.

Not built, on purpose: a rule that moves money to cash when the market looks
bad (market timing is a different bet, and a few crashes in the data are too
few to test it on), buying a fixed number of names instead of a share of the
ranking, and a comparison with a size-weighted index.

## What stops it cheating or running away

| Risk | Guard |
|---|---|
| Looking at the test period | The training process is handed a price file that ends at the end of validation. `load_data` and the adapter refuse test dates. `evaluate` has no split parameter and always scores dev. The guard hook blocks any call naming another split or a test date. The data layer and referee refuse too. |
| Tuning to validation | The agent never sees a validation result: not from `evaluate`, not from the log tools, not in a later session. The daily validation returns the referee saves are kept in the harness's state folder, which the agent's file tools cannot reach and strategy code may neither read nor write. Validation is scored by the harness after the agent has stopped, for a shortlist chosen on dev. The refit that produces validation scores runs in a process of its own whose output, errors included, is never passed to the agent, so strategy code cannot report what it saw in validation-period prices through an error message. The process whose output the agent does see is given no prices from after dev. See "Dev and validation, period by period" above. |
| Using what the LLM remembers (hindsight) | Strategy code sees tickers as shuffled ids, so a table of "stocks that did well" has nothing to attach to. The shuffle depends on a secret kept outside the sandbox and on the strategy file's text, so an id learned in one run does not carry to an edited file. The static check rejects date-like text (`"2020-02-20"`, `"2020"`), any number from 1900 up or text with digits passed to a date function (`pd.Timestamp`, `to_datetime`, ...), and attributes that read the year or the absolute date (`.year`, `.strftime`, `.to_period`, `.asi8`, ...). Month, quarter and weekday stay available. |
| Look-ahead | Two replay checks in every training process, before its scores are kept. The features are re-computed on history cut short and compared: if a past value changes when the future is removed, the run is rejected. History is cut at two early days, at the end of the first window a model is fitted on, and at a day inside every period that is scored (two days when there is only one period). Those last days are drawn from a secret: the same one that shuffles the ticker ids, kept outside the sandbox and mixed with the strategy file's text. A look ahead of a few days shows only in the days just before a cut, so code that knew where the cuts fall could behave on those days alone; now it cannot know, and no period goes without a cut. At each secret day the referee's own `check_no_lookahead` also replays the whole pipeline (features, the model of each period, smoothing) and compares the finished scores. Both are done in the process that scores dev and again in the one that scores validation. |
| Code that remembers its first answer | Every computation of the features, the first one and each replay, is done in a process of its own that ends when it has answered. Executing the strategy file afresh for each replay, as was done before, clears the file's own names, but code can leave a table on an object of a library (`pd.DataFrame.kept = ...`), where the next call in the same process finds it. Such code handed every replay the very answer it was compared with, and passed the look-ahead check and the price-level check with a feature that looked weeks ahead. No list of forbidden names closes that; a process that ends does. The process that fits and scores never runs `build_features` at all. See "A process for every computation" below. |
| Company numbers used before they were public | With `--fundamentals`, the harness builds the financials columns, not the strategy: a row holds the latest report filed before that day, as first reported, never a later correction. The build tests this on the finished table by hiding all later filings and comparing. In a training run the replay checks above then cover these columns like prices: cutting history at a date removes every report filed after it. |
| Events and insider trades used before they were public, or a sector picked by name | With `--events`, the harness builds the columns: a row counts only filings made before that day, never by the day of the event or the trade, and the build tests this on the finished table by hiding later filings and comparing. The replay checks above cover the columns in a training run. Sector and industry reach strategy code as numbers reshuffled for every strategy file, so a sector cannot be picked by its number. Telling sectors apart by their data is not prevented by code: the researcher's rules forbid it and the auditor looks for it. |
| Announcement scores given with hindsight | With `--announcements`, the dates are guarded like any other column: a row counts only announcements filed before that day, and the build tests the finished table by hiding later ones. What the scoring model knew is not something code can check. The company's names, symbols, links and calendar years are replaced before a text is sent, as far as plain rules can find them (`python -m agent.text_scoring --check-hiding` counts what still shows of the names and four-digit years it knows), the scorer gets no tools and no date, and each text is a request of its own. What remains is said out loud: the researcher's rules, the auditor's checks (leakage is at least a concern for a result that rests on these columns) and a caution in the report. |
| A leaky label | The agent cannot define the label. For every period, labels are built from prices inside the window that period's model is fitted on, which ends a purge gap before the period, so nothing from the days a model scores enters its fit. |
| The level of an adjusted price | The cached prices are adjusted backwards: after a split or a dividend every earlier price of the stock is scaled down. So how high a close stands on a day, or how many shares trade, depends on what happened to the stock afterwards, and the price file was already adjusted when the harness got it, so cutting history short shows nothing. The harness therefore builds the features a second time on prices restated as if every ticker had split its shares at some later date (each ticker's prices multiplied by its own power of two, its volume divided by it) and rejects the run if any value of any feature changes by more than rounding. A power of two changes no digit of a number, so honest features come out the same to the last bit. This is done in the process that scores dev and again in the one that scores validation, because code can count days and use a level only on days that dev does not have. Returns, ratios of a ticker's own prices or volumes, `close * volume` (the dollars traded) and `marketcap` pass. `close` or `volume` as a level, ranked across tickers or not, fails, and so does `marketcap / close`. In a Sharadar cache built with `dollar_volume` a dividend scales volume too, the opposite way to prices, so `close * volume` is exactly the dollars traded. In any other cache (Yahoo, or Sharadar built before that column) a dividend scales earlier prices and not volume, so `close * volume` understates the dollars traded a little for stocks that paid dividends later; the check lets that through knowingly, because it is small next to the spread of trading volume across stocks and refusing it would leave no measure of liquidity. A restatement by powers of two cannot see one thing: the digits of an adjusted price or volume. A price that was never adjusted sits on whole cents and its volume is a whole number of shares; one that has been multiplied by the factor of a later dividend is neither. So "is this a whole number of cents" says whether a dividend or a split is still to come, and a power of two leaves that property standing. The harness therefore builds the features a third time, on prices multiplied by a constant per ticker that is not a power of two (between a tenth and double away from 1), which scrambles every digit. Here honest features are no longer equal to the last bit: a close that sat exactly half way between the high and the low may land a hair to one side, two stocks with exactly the same return stop being tied in a ranking, and a feature worked out in single precision (PyTorch's default) carries the rounding in its seventh digit. So in this pass a value counts as moved only when it moves by more than a thousandth, and a feature is refused only when more than 5% of its values move. On simulated prices that sit on whole cents, honest comparisons of that kind move 0.2% to 1.3% of their values and features that read digits 36% to 100%. Both comparisons allow for rounding, so a level can hide in a sliver of a feature that is otherwise the same for every stock. When a feature differs in any digit under the powers of two, the finished model therefore scores the restated features too, and the run is refused if more than 0.1% of its scores move. The two passes together: what the future put into an adjusted price is one constant per ticker, and a feature that is the same whatever that constant is cannot carry it. What gets by: digits used on fewer than 5% of a feature's rows, and a digit signal added to an honest feature at under a thousandth of its size, both of which the auditor is told to look for. |
| A result that one good stretch carries | Dev is scored in four periods with the model fitted again before each, and every result is shown period by period next to the baseline, with the number of periods it was ahead and the Sharpe ratio without its best period. The agent, the report and the auditor all get it; the auditor is told to weigh it under snooping. It is information, not a gate: see "Dev and validation, period by period". |
| Reading or writing outside the sandbox | The guard hook resolves every path (including symlinks and `..`) and refuses anything outside the sandbox. The research log lives outside it and is only reachable through the log tools. |
| Strategy code touching files or the network | Three layers: a static check of the code (limited imports, no `open`, `eval`, `query`, `read_*`, dunder access), restricted builtins when it runs, and a Python audit hook in the training process. The hook blocks sockets and process creation, allows writes only inside that run's own directory (its temp folder is in there too), and refuses reads of the price cache, the referee, the harness state, the repository, the home folder and other processes under `/proc`. The process gets no API keys in its environment. One layer is thinner for PyTorch: its own routines for saving and loading files are compiled code that the audit hook does not see, so they are closed by the static check alone, which refuses them by name (`save`, `load`, `torch.jit`, `torch.compile`, `from_file` and the like), refuses the known ways to fetch something by its name as text (`getattr`, `operator`, `inspect`, and `"...".format(...)`, whose templates can spell any attribute: an f-string does the same job as code the check can read), refuses the functions that evaluate text as code (`typing.get_type_hints`, `functools.singledispatch`), refuses the attributes that lead from a generator or a caught exception up the call stack to the harness's own variables (`gi_frame`, `f_back`, `f_locals` and the like), and allows a name that begins with an underscore on `self` only, which keeps strategy code out of the insides of the libraries it imports. Before the stack attributes were refused, a strategy file could read the real ticker names, the secret behind the relabelling and the sandbox object itself out of the frames of the harness: a test now holds that route shut. A check by name stops what it knows of; see the first limit below. |
| Misreporting results | Runs and scores are written to the log by the harness. The report is generated from the log. The agent's notes appear in a separate, labelled section. |
| The researcher talking the auditor round | The auditor is given no hypothesis, note or summary, and comments, docstrings, bare strings and the words in type annotations are stripped from the code it reads. Its system prompt tells it that everything in the case file is material to examine, and that text addressed to a reviewer is a finding. Strings the code uses (feature names, keys, values) and the settings are still the researcher's words. |
| The auditor leaking validation to the researcher | The researcher has stopped before the auditor starts. Reviews are `audit` events in the log, which the researcher's log tools do not show, in this session or a later one. |
| The auditor touching data it should not | It has one tool, the one that records its verdict: no file tools, no shell, no web, none of the research tools, and a guard hook that refuses anything else. It is given no prices and cannot call the referee, so an audit adds no look at validation and cannot reach the test period. Its spend has its own hard cap (`--audit-budget`), enforced the same three ways as the researcher's. |
| A verdict the auditor did not earn | The verdict word is not the auditor's to choose. It submits three checks through a tool with a strict schema, once; a second submission is refused. The harness adds the noise check (the paired test) and applies one rule to every run. |
| A lucky lead passing for a finding | Every shortlisted configuration is tested against the baseline on their daily returns, and a lead that is not clear of noise caps the verdict at `caution`. The test is made from returns the referee saved itself; a file that does not reproduce the logged Sharpe ratio is not used. |
| The API key getting out | The key is read from the environment or from `.env`, which git ignores, and never from the settings file, which refuses one. It is not printed, logged or put in the report. The agent's file tools cannot leave the sandbox, and strategy code gets no key in its environment and is refused `.env`. |
| Spending too much | `--max-runs` and `--budget` are enforced three ways: the guard hook refuses new training once either is used up, the harness interrupts the session when its running cost count reaches the cap, and the same dollar cap is passed to Claude Code as `max_budget_usd`. |
| Stopping early or asking questions | A `Stop` hook sends the agent back to work (at most twice) while budget remains. |
| Repeating itself | An exact repeat of code and settings is answered from the log at no cost, and so is a signal model asked for again with another target or horizon, which cannot change its scores. `evaluate` reports how correlated a run's scores are with the baseline and the best run. |
| Ranking funds against stocks | A session's panel holds stocks or ETFs, never both (`--universe`), so no score, rank or z-score is computed across the two and the referee's book holds one kind. The referee itself warns when it is handed scores that mix them. |
| Results from an older download | A dataset is identified by its prices, not only by its dates and size. Runs made before a new download are left out of every ranking and are not reused. |
| Trade rules tuned until something works | Every set of rules tried on a run's scores is a run of its own: it costs a training run, is ranked like any run and counts as a try in the luck figure, the paired test of the best of all tries and the library. Runs that share their scores take one place on a shortlist between them (a later session that finds better rules for the same scores adds a look at validation, which is counted). The auditor is told which runs trade another run's scores and how many sets of rules were tried on them. |
| A buy-only result that is only the market | The bar of a buy-only session is the market itself at the same costs, the luck figure is measured on leads over it, and the report gives each shortlisted run's beta and the return left without the market's moves, so a book that just swings more than the market is seen for what it is. |
| An ensemble fitted to the period it is scored on | A blend's members and weights are chosen by the harness before each dev period, from earlier periods only, and for validation from dev only. A recipe that is not ahead of the plain mean of its pool on the last dev period is replaced by the plain mean; a blend that is not ahead of its best member there cannot be shortlisted. Every blend counts as a try. |
| A model of the agent's own that looks ahead | A custom model's `predict` is called one day at a time, with that day's rows, so no score can depend on a later day whatever the code does. Its `fit` sees only its fit window, with labels the harness built from inside it. A period is scored as soon as its model is fitted, before the next model is given its window: fitted all first, a model of an early period could be handed, through an object of a library, the returns that a later fit was shown. The process they run in has never executed `build_features`, so no price that strategy code has touched is in its memory. It is handed arrays, never dates or tickers. What stays open: the length of the fit window tells a model which period it is being fitted for, and behaviour that switches on it is left to the auditor, whose brief names it. |
| A holdout inside the model that leaks | The built-in neural net's early stopping watches the last days of its window after a gap, not a random sample of rows. Labels are built by the harness and features are checked for look-ahead, so this was the one place a fit could grade itself on rows it had in effect seen. |
| Daily predictions opening the test period | `python -m agent.predict` reads prices after 2023 as inputs only, through a door that leaves the seal in place and logs every read. It never calls the referee and computes no return of any pick; the training process it starts reports no figure of how a fit did. Only the scores of the latest day are kept, and its working copy of the prices is deleted when it ends, so no ranking of a past test-period day exists to be scored. No research session can start it or read what it writes: the researcher has no tool for it, and strategy code is refused the `predictions/` folder. See "Daily predictions". |

Three honest limits:

- **The code sandbox is a guardrail, not a jail.** It stops an LLM that is
  careless or lazy. It is not built to hold code written by someone actively
  trying to break out. Much of it is a check of the code by name, and Python
  and its libraries have more ways to reach a thing than a list of names can
  hold: a review of this code found several (PyTorch's file routines reached
  through its own lists of functions, the modules a library imported for
  itself, a worker process started by spawning) and they are closed, and
  there will be others. What is behind the sandbox matters: the research log
  and the stored daily returns are files, and after a shortlist is scored
  they hold validation results. Strategy code that got out could read them
  and hand them to the researcher in an error message. If you want that held
  and not only discouraged, run the training process under the operating
  system's own isolation: a container or a separate user with no network and
  no read access to the workspace's `state/` folder.
- **The look-ahead checks are tests, not proofs.** They compare at a handful
  of cut dates and catch the usual mistakes (negative shifts, whole-history
  statistics, back-fills, centred windows, a model that scores a day using
  other days) wherever they are. Against code written to slip between the
  cuts they are a matter of odds, not certainty. A look ahead of k days is
  seen only if a cut falls within k days after a day it is used on, so code
  that looks ahead on a few days only can be lucky, and the days after the
  last cut of the last period are compared with nothing. An edited file gets
  new cut days, so a refused cheat can be tried again; every try is a run in
  the log, and the auditor is told to read closely what passed after
  near-copies were refused. The comparisons also allow for rounding: two
  computations of a value count as the same when they agree to about six
  digits (three in the second price-level pass), measured against the size
  of the values and also against how far they lie apart, so a signal cannot
  hide under a constant added to it. What is smaller than that is looked for
  on the finished scores, which are worked out again on the cut history and
  on the restated prices and compared far more closely: whatever a model made
  large again changes them, and the run is refused. What the scores keep too
  small for that comparison cannot rank stocks: before scores are stored,
  scores of one day that lie closer together than it can tell apart are made
  equal. On the restated prices up to a thousandth of the scores may move,
  because honest rounding moves one now and then. Code that hides something
  in far digits has no honest use, and the auditor is told what it looks
  like. The tripwires inside the referee's `evaluate` are
  a further, independent check, and runs it marks `valid: False` are kept out
  of the ranking.
- **The hindsight guards stop the obvious routes, not all of them.** With
  names hidden and dates refused, the LLM cannot simply write down what it
  remembers about a company or a day. It can still favour ideas it has read
  worked in these years, and code written to get around the check could
  recognise a stock from its price history, or find a date by counting days
  from the start of the data. This applies to validation and to the
  sealed test period alike, since both lie before the model's training
  cutoff. The clean check is data from after that cutoff: keep scoring the
  chosen configuration as new prices arrive.

### A process for every computation

A training run computes a strategy's features about ten times: once for real,
then on history cut at each cut day, then twice on restated prices. Each of
those is done by a worker process that was started before any strategy code
ran, computes once, sends its numbers back as plain bytes and ends
(`agent/isolated.py`). Each worker may write in one folder only, its own,
which is empty when it starts and removed when it has answered. So one
computation can leave the next nothing in memory and nothing on disk, and
the process that fits and scores never runs `build_features` at all. Nothing
has to be set up for it.

How the workers are started depends on the system:

- **Linux:** the training process forks. A worker has the prices and the
  libraries in memory already and costs next to nothing.
- **Windows and macOS:** each worker is a new `python -m agent.isolated`,
  which loads the prices from a file the training process writes into the
  run's temp folder (closed to strategy code, removed afterwards). A new
  Python has to load its libraries, which takes a few seconds, so the worker
  that will be asked next is told to load them while the one before it
  computes. See "Run time" above for what is left of the cost. While it
  computes, a worker looks five times a second whether the training process
  is still there. On Windows it must not simply wait on the pipe for that: a
  waiting read made the loading of scipy's math library hang for good.

If the workers cannot be started at all (no interpreter to start, a pipe that
does not carry bytes unchanged, no answer within two minutes), the run is not
lost: the features are computed in the training process, as they were before
workers existed. That is a guard less, and it is said in three places: a
`WARNING` on the terminal the first time it happens, a line in the report
under "How much to trust this" naming the runs, and a line in the auditor's
case file, which tells it to read the code for anything kept between calls.
A worker that starts and then fails (out of memory, say) is an error of that
run, like any other, and the error carries the last thing the worker said.

To find out whether the workers work on your machine, run
`python -m agent.sanity`: its last cheat is exactly the code this guard is
for, and it is refused only when they do. A training result also says how its
features were computed (`isolation` in the run's `result.json`).

`QUANT_AGENT_ISOLATION` chooses for you when set in the environment: `fork`,
`spawn`, or `off`. It is there to find out whether the workers are behind a
problem; `off` gives the guard up, and the report and the auditor will say
so. Any other value is refused before a run is spent. In bash it is written
in front of the one command it is meant for:
`QUANT_AGENT_ISOLATION=spawn python -m agent.sanity --demo`. In PowerShell it
is set on a line of its own, `$env:QUANT_AGENT_ISOLATION = "spawn"`, and then
holds for every command in that window until
`Remove-Item Env:QUANT_AGENT_ISOLATION` takes it away.

When a run is stopped or reaches its time limit, the training process is
killed and its workers go with it: on Linux the kernel kills them, elsewhere
each ends itself as soon as it notices that the training process is gone. It
notices between two steps of Python, so on Windows a worker that is inside
one long call of compiled code lives on, using a processor, until that call
returns. The harness does not wait for it.

What this is not:

- Protection of files by the operating system. The workers and the training
  process run as you, and what keeps strategy code away from the workspace's
  `state/` folder, and a worker inside its own folder, is still the check by
  name and the audit hook described in the table. Locking that down properly
  needs the operating system (on Windows a restricted token or an
  AppContainer, on Linux Landlock or a container). The Windows versions
  could not be built and tested from the Linux machine this was written on,
  and a Linux-only one would not have protected a run on Windows, so none
  was added. Running the whole agent inside WSL2 or a container remains the
  way to get that today.
- A process of its own for a model the researcher wrote. `build_model`, `fit`
  and `predict` run in the training process, which holds the price panel,
  the real ticker names and the secret behind the relabelling. Between that
  code and those variables stand the check by name and the restricted
  builtins. Having the harness, not the training process, turn the hidden
  ids back into names would take the names out of its reach; that is not
  done yet.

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
the price table, only Claude Code's own cap applies. Claude Haiku 5.5 has two
sets of prices: a request whose prompt is over 100,000 tokens, cached tokens
included, costs five times as much per token as a shorter one. A session sends
its whole conversation again with every call, so a long one crosses that line
and stays past it, and the count prices each response by the length of its own
prompt. The auditor's spend is
counted the same way against `--audit-budget` and reported on its own line. A
review is one short conversation, a few cents on the default model.

## Reading the report

The report has five parts worth reading in order.

**Shortlist on validation.** The few configurations chosen on dev, each with
its one validation result, next to the baseline's. The pick is the one that
was best on dev, not the one that turned out best on validation: choosing on
validation would use it up. Below the table, the same validation results in
their two periods (2020 to 2021 and 2022 to 2023, each scored by a model
fitted on the days before it).

**How the scores are traded.** What kind of book the session had and what
its bar is. For each shortlisted run, on dev and on validation: how many
names it held on an average day, how much of the capital was invested, its
turnover and what trading cost a year. In a buy-only session also its return
a year next to the market's, its beta, the return left once the market's
swings are taken out, and the worst fall next to the market's. A lead that
comes with a beta well above 1 is more market, not better picking. Runs with
trade rules of their own are listed with their rules, the run whose scores
they trade, and how many sets of rules were tried on those scores.

**Independent audit.** One verdict per shortlisted configuration (`pass`,
`caution`, `reject`, or `not audited` with the reason), a table of the three
checks and the noise check behind it, then the auditor's reasons. What the
auditor wrote is an LLM's reading of the code, labelled as such. The verdict
word and the noise column come from the harness. See "The auditor" above.

**How much to trust this.** Starts with the paired test of each shortlisted
configuration against the baseline (see "Is the lead real?" above): the lead
in Sharpe, its standard error, t, p, a 95% interval, and whether that is
clear of noise. Read the pick's row first. A p of 0.30 means that a lead this
large would turn up three times in ten with no real difference, which is no
evidence; 0.05 or less is the usual line. Then, for dev, what the best lead
among everything tried is worth once the number of tries is allowed for.
An "Earlier research" line follows when the library holds runs scored on dev
over these same years in other workspaces or on other data: how many, whether
the results in this report were chosen with them in view, and what luck alone
gives the best of all of them (see
[The library](#the-library-one-count-of-tries-across-workspaces)). Runs in
this workspace that the library could not place, because their session did not
record which data it used, are counted on an "Earlier data" line instead.

Two older yardsticks stay as a sense of scale, and stand in when a run has no
daily returns stored. A Sharpe ratio measured over N trading days has a
standard error of about sqrt(252 / N): roughly 0.5 on the four years of
validation, 0.33 on the nine of dev and 0.7 on a single period of two years
(Lo, 2002). And when K configurations
with no edge are compared, the best one sits above the typical one by a known
multiple of that error (0.56 for 2, 1.16 for 5, 1.54 for 10, 1.87 for 20).
That second figure assumes the tries are unrelated, which variations of one
idea are not; the paired tests do not need the assumption.

**All configurations, ranked on dev.** Every valid, evaluated configuration
with the baseline marked and its paired t against the baseline on dev. Then
the same runs period by period: the result in each dev period, in how many
periods the run was ahead of the baseline, and its Sharpe ratio without its
best period (with the baseline's on the same days in brackets). Read that
table for one thing: a dev result that a single period carries. A
configuration that leads in three of four periods and keeps most of its
Sharpe without the best one has shown more than one whose lead is all from
2017 to 2019. Do not read a single cell as a result; two years are too short
for that. Then the detail of each run, failures and the agent's notes.

A dev result here is not the same thing as one in a report made before dev
was walked through in periods. Then it was 2017 to 2019 only, from one model
fitted on 2010 to 2016. Now it is 2011 to 2019 (2013 to 2019 where the prices
begin in 2010), from models fitted again every two years. The two numbers are
not comparable, and the harness never puts them in one ranking: see
[Results from before the periods](#results-from-before-the-periods).

The test period is still sealed. Pick one configuration and open the test set
once. Keep in mind that the LLM has read about the test years too (see the
limits above), so the cleanest evidence is how the pick does on prices that
did not exist when the model was trained.

## The dashboard: the research in charts

```bash
python -m agent.dashboard                        # every workspace under runs/ (and agent_workspace/)
python -m agent.dashboard runs/real1 runs/fresh1  # only these
python -m agent.dashboard --out elsewhere.html --no-open
```

Writes one file, `dashboard.html` in the current directory, and opens it in
the browser. The file stands on its own: no server, no internet, nothing more
to install. Run the command again after a session to bring it up to date.

What is on the page:

- **The four periods**, drawn to scale, with what each is usually called: fit
  is the training set, dev is what most courses call the validation set (the
  researcher sees it and tunes on it), validation is what they call the test
  set (scored once for a shortlist, never shown to the researcher), and test
  is a second test set that stays sealed.
- **All workspaces side by side.** For each configuration that was scored on
  validation, its dev Sharpe and its validation Sharpe on one line, with the
  baseline's below it, and a table with the pick, the paired test's p and the
  audit verdict of every workspace.
- **One workspace in detail.** Growth of $1 after costs for the baseline and
  the runs you tick, dev on the left and validation on the right, each period
  starting again at $1, with every other try drawn faintly behind. Below it
  the fall from the highest point so far, whose deepest point is the max
  drawdown. Then every run in a table, and for the run you click its idea,
  settings, numbers, three deepest falls with their dates, the paired test in
  words and what the auditor wrote.
- **The words used**, in plain language.

Where the numbers come from: the research log of each workspace and the daily
returns the referee saved when it scored a run (`state/returns/`). The command
loads no prices and never calls the referee, so making the page is not a look
at any split and nothing in a workspace or in the library changes. It needs no
price cache, which means a workspace whose data has since been replaced can
still be shown. A workspace that has used more than one dataset is shown once
per dataset, because results on different data are not comparable. A run
scored before daily returns were kept is in the tables without a curve.

There is no line for a stock index such as SPY: the Sharadar price cache
holds no ETFs. In a buy-only study the baseline is the market as this project
measures it, every stock on the list in equal amounts, so the baseline's line
is the "what if I had just held everything" line, and a strategy's line
should be read by its distance from it. In a long-short study the strategies
hold as much short as long and carry almost no market risk, and the
yardsticks are the 12-1 momentum baseline and $1 itself. The baseline's name
on the page says which kind a study is.

The page shows validation results, so it is for you and not for the
researcher:

- `--out` is refused inside a workspace's sandbox, the only place the
  researcher's file tools reach, and inside the library, which `--recall`
  copies from.
- The default place is the folder you start sessions from. The training
  sandbox keeps strategy code from reading anything in the repository or the
  home folder; the command prints a note when `--out` points outside both.
- It never replaces a file that is not a dashboard it wrote.
- The curves are made from the price data, which may be licensed for personal
  use only (Sharadar's is). `dashboard.html` is in `.gitignore`: keep it on
  your machine.

Text the LLM wrote (ideas, notes, the auditor's reasons) is shown as text and
labelled as its words. It is put into the page as data, never as markup.

## The sanity check: is the pipeline itself sound?

```bash
python -m agent.sanity            # on your price cache; 15 to 20 minutes on 500 stocks
python -m agent.sanity --demo     # on simulated prices, a few minutes
python -m agent.sanity --models ridge,lightgbm   # leave out the slow neural net: start with this
python -m agent.sanity --seed 1   # another shuffle; the same seed gives the same result
```

A good backtest proves little until the pipeline that scored it has been
shown to score nothing when there is nothing to find. This command runs the
real loader, the real training runs and the real referee on two made-up
copies of your prices, where the right answer is known beforehand. It prints
PASSED or FAILED, writes `sanity_check/report.md`, and exits with 0, 1 (a
check failed) or 2 (a check could not be run).

**1. Shuffled returns: every score must be about zero.** On every day, the
day's returns are dealt out again among the tickers at random and the prices
are rebuilt from them. Dates, tickers, the days each one is listed and the
spread of returns on each day stay as they are, but which ticker gets which
return no longer depends on anything that came before. This is training on
shuffled labels: a model may still memorise its training rows (the report
shows its in-sample IC next to its dev IC, like training accuracy next to
validation accuracy), and on dev it must score nothing. The 12-1 momentum
strategy, ridge, LightGBM with smoothed scores, the neural net and a decision
tree that memorises (through the `custom` model path) are each run; momentum
and the tree run even when `--models` leaves the others out, because
the tree is the one that shows a model scored on rows it was fitted on.
"About zero" means the IC and the mean daily return before costs are both
within 3.5 standard errors of zero, and so is the lead over the market of the
same scores traded buy-only (see "Both kinds of book" below). One number
crosses that by chance about once in 2,000 tries and a run looks at about
twenty, some of which move together, so about one sound run in 100 fails a
check here.

**2. Known cheats: each must be refused.** Five strategies that use the
future in ways the guards are built for: the return of the days after,
statistics over the whole history, the level of an adjusted price, the digits
of an adjusted price, and the return of the days after once more, by code
that keeps its first answer on an object of the library and hands it back
when the harness replays it. That last one is refused only where every
computation of the features gets a process of its own; if the report shows it
as "trained and scored", those processes are not working on your machine
(see "A process for every computation").

**3. Planted signals: found when they can be traded, and only then.** The
shuffled copy again, with three columns of random numbers that the returns
are made to follow. They reach strategy code the way company financials do,
as further columns of the panel.

| Column | What it moves | What must happen |
|---|---|---|
| `sanity_modest` | the return two days later, a little: the size of a good real edge (a Sharpe of about 1.5 before costs) | the referee reports exactly the planted IC, and accepts it |
| `sanity_early` | the return of the very next day, which is over before the referee's trade | about zero. If it earns, something is a day ahead of itself |
| `sanity_loud` | the return two days later, far more than a real signal could (IC 0.20): what a column that knows the future looks like | the referee reports exactly the planted IC and its alarm rings; traded buy-only it leads the market by more than 6 standard errors; ridge, LightGBM and the neural net each learn it (50% to 110% of the planted IC) |

"Exactly the planted IC" is a comparison of two calculations, not a
measurement. The IC each column has with the return it is paid is worked out
a second time from the prices alone, by code that shares nothing with the
referee, and the two numbers must agree within 0.1% (they agree to six digits
on a sound pipeline). Chance plays no part in it, so it is the sharpest check
here: a referee that counts other tickers, other days or other returns than
its rules say moves the number. A fitted model, in turn, cannot honestly
learn more than all of what was planted; one that does was scored on
something it had seen.

Two days later is the first return a score can earn: a score dated `t` trades
at the close of `t+1` and is paid the return of day `t+2`. The loud and the
early column are new every day, so a pipeline that is one day off in either
direction finds nothing where it should find everything, or earns where it
should earn nothing. The models that learn the loud column use a label of one
day, which is exactly the return that column moves; labels that begin a day
early would teach them the early column instead. On a handful of tickers
over a few years (12 tickers from 2015, say) the neural net can fall short of
50% for want of rows to learn from. That is not a leak; the default `--demo`
panel and a real cache have plenty.

**Both kinds of book.** A research session is buy-only unless told otherwise
(see [the book](#buy-only-and-long-short-the-book)), and the buy-only book is
made by other code than the long-short one: the trade rules in
`referee/portfolio.py`. The checks above train and score every run as the
referee's long-short book, where zero means zero and the planted IC is known
exactly. Each run that was scored is then traded a second time from the same
stored scores, as the standard buy-only book (the best fifth, kept to two
fifths, equal amounts), and compared day by day with the market: every stock
on the list in equal amounts, which is the baseline of a buy-only session. On
the shuffled copy the lead has to be within 3.5 standard errors of zero. The
loud column has to lead by more than 6 (it comes out in the dozens). One more
check trades the momentum scores by rules that use the rest of the rule code
(weights by rank and by volatility, a look at the ranking once a week, a band)
and must not lead the market either. The leads are taken before costs: a book
that trades more than the market pays more, which is no sign of a fault.

Those books are made by the check itself, which hands the referee the rules
by name. A research session hands them over from its own setting, and a
session that lost them on the way would score its runs as the referee's
default long-short book without anything being a day early. So one more check
opens a buy-only session on the shuffled copy the way research opens one,
lets it train its baseline and one run, and compares the daily returns it
stored with the market and the standard book made here from the same scores.
They are one calculation done twice and must agree on every day. That is 18
checks with all three models, 16 with `--models ridge,lightgbm` and 14 with
`--models ridge`.

The rule code deserves the extra look because it is handed the return each
position goes on to earn, so that a book can drift with prices between two
trades. Rules that used that return to choose what to hold would beat the
market on shuffled prices, and only this part of the check would see it.

**What it leaves alone.** The prices are cut at the end of dev before
anything is computed, so no price of the validation years or of the sealed
test is in either copy: they cannot be scored, fitted on or shown. (Each
training run still starts its validation step, as in research; it finds no
validation days in the copy and stops at once.) Each copy has a price cache
and a workspace of its own under `sanity_check/`, and that is where the
referee's evaluation log and the research log of the check go. Your price
cache, its evaluation log, your workspaces and the library are not written
to, and no run of the check counts as a try. The copies of the prices are
deleted when it ends (`--keep-data` keeps them); the strategy code, the
scores and the report stay. If a copy cannot be deleted because a file in it
is open in another program, the command and the report name the folder.
`--workdir` has to be a new or empty folder, or the folder of an earlier
check; anything else is left alone and the command stops.

**What it cannot see.**

- A column of real data that is dated wrongly, such as a company report
  stamped with a day before it was public. Both copies are made from prices,
  and shuffling the returns takes such a column's advantage away. That is for
  the loader of each kind of data to prove (see
  [Company financials](#company-financials)).
- The future hidden in which rows exist: a stock list built with hindsight,
  or companies that failed missing from the data (survivorship bias). The
  list, the last bar of each company and the open, high, low and volume are
  copied as they are, and the shuffled returns do not depend on them, so such
  a data set scores zero here like any other. Only the referee's own use of
  the list is checked, by the comparison with the planted IC. Whether the
  list itself is free of hindsight is for the loader's tests to prove.
- The validation step itself. No validation day is in the copies, on purpose,
  so that no look at validation is used; the step runs the same code as dev
  on later dates.
- A strategy written on purpose to get round the guards. The five cheats are
  the cases the guards are built for.
- What the researcher model remembers about the years it is tested on.
- A leak smaller than the noise. The report says how small a leak the run
  could have seen: on 500 stocks over nine years, a dev IC of about 0.003.
- Trade rules other than the two sets it trades, and the trading costs. The
  buy-only leads are before costs, and the cost per stock (see the top-level
  README) is only applied, not checked against anything planted. The tests of
  `referee/portfolio.py` and `referee/costs.py` are what covers those.
- The columns of real data a session can add (company financials, events,
  announcement scores). The copies have prices and the planted columns only.

**If a check fails.** Run it once more with another `--seed`. A leak fails
again; a fluke does not. A failure that repeats means research results are
not to be trusted until it is understood: the report names the check, and the
table above says what kind of fault each one is there for. The tests in
`tests/agent_tests/test_agent_sanity.py` break the pipeline on purpose in
fourteen ways (the referee pays the signal day's return, trades a day early,
uses the stock list of two days later, or drops companies that are about to
stop trading; a model is fitted on the days it is scored on, seen from the
shuffled and from the planted side; a dev period is scored by the model of
the period after it; scores are made from the next day's features; labels
begin a day early; the guards are switched off; the trade rules choose what
to hold by the return it will earn; the buy-only book holds the wrong end of
the ranking; a buy-only session scores its runs by the long-short book; its
baseline is not the market it is said to be) and check that the sanity check
fails each time.

Run it again whenever the loader, the runner, the training code or the
referee changes. It takes the universe, tickers, start, label horizon and
training timeout from `settings.toml`, like a research session, and
`--universe`, `--tickers` and `--start` override them. The book is not taken
from the settings: the runs are scored long-short, traded again buy-only, and
one buy-only session is opened, every time.

**Time and memory.** The times above are for 500 stocks. On the default list
of 1,500 expect about three times as long, and the memory of a training run on
that list (9 to 12 GB, see the top-level README), because each check is a
training run. `--models ridge,lightgbm` leaves out the neural net, which is
more than half of the time.

## Which inputs help: the ablation report

A session can be given company financials, events and insider trades, and
announcement scores. Whether the model you ended up with leans on any of them
is a question the research report cannot answer. This command answers it for
one run:

```bash
python -m agent.ablation --workdir runs/financials1            # the first contender for the shortlist
python -m agent.ablation --workdir runs/financials1 --run r014
python -m agent.ablation --workdir runs/financials1 --only fundamentals,announcements
python -m agent.ablation --workdir runs/financials1 --repeats 3   # three scrambles per group, averaged
```

(In PowerShell the same lines, with `runs\financials1`. Without `--run` it
takes the first contender for the shortlist, or the best run on dev when none
beat the baseline.) It calls no language
model and costs no usage. It writes `ablation_<run>.md` in the workspace and
prints one line per group.

**What it does.** In deep-learning terms it is an ablation with retraining,
by permuting the inputs. The run is trained again from scratch on dev, once
as it was (the control) and once per group with that group *scrambled*: on
every day, each company is handed the values another company had on that day
(all columns of the group together, from the same other company, and the same
one for as long as both are listed). The columns keep their names, types,
blanks and spread, so the code runs exactly as before, but they no longer say
anything about the company they sit on. Each variant is then scored by the
referee on **dev**, period by period, like any run. The groups are the three
switches, with the events switch told apart into its three kinds of data:

| Group | Columns |
|---|---|
| `fundamentals` | the company financials |
| `events` | filings and the reaction to earnings |
| `insiders` | the `insider_*` columns |
| `industries` | `sector`, `industry` |
| `announcements` | the announcement scores |
| `all` | all of the above at once: what the extra data is worth together. Always trained in full, never worked out from the other lines. |

Prices are never scrambled: they are also what the result is measured on.

**Two measures per group.** *What you would trade*: the Sharpe ratio after
costs of the book the run is traded as (buy-only, or its own trade rules).
*How well the scores rank all stocks*: the same scores as a plain long-short
book over every stock, before costs, with the rank IC. The second uses the
whole ranking and not only the fifth that is bought, so it sees a change more
sharply; the first is the one that pays.

**Is a fall more than noise?** The control and a variant trade nearly the
same book on the same days, so their daily returns are compared day by day
(the paired test of `referee.significance`, here as `average_lead_test`).
That gives a standard error for the fall that is far smaller than the
uncertainty of either Sharpe ratio alone. Each fall gets a p-value, and the
p-values of all rows and both measures of one report are corrected together
(Holm), so asking about six groups in one command does not produce a finding
by itself. A group is said to **help** or **hurt** only when a corrected
p-value is 0.05 or below. With the twelve tests of a full report that takes a
fall of up to about 2.9 times its noise (the bar is highest for the first
finding and comes down a little for each test already found clear). Otherwise
the line reads **no clear effect** and says how large a fall would have had
to be. A report asked for
with `--only` corrects for fewer tests; read a finding from a narrower report
with that in mind.

**Not used** means that scrambling the group changed no score (to nine
decimals); such a group is not scored. What the group says about single
companies then makes no difference to the model. Usually the code does not
read those columns. It is also what you see when the code reads them only as
whole-market figures of a day (an average over all companies, which the
scramble keeps), and when a model that picks its inputs (trees, or a model of
the researcher's own) passed the group over because a better one was there.
That is why the `all` line is trained in full: with the better group gone
too, a group held in reserve shows.

**How far the noise figure can be trusted.** These figures are one-off
measurements made while the command was built and reviewed, on made-up data
where the truth is known. The scripts are not part of the repository or its
tests; the tests check one such market.

For a run that was *not* picked for its result, the test holds. In 16
simulated markets with one group carrying a real signal and three groups of
pure noise (a ridge model reading all four, long-short book), the real group
was found in 16 of 16, 1 of the 48 noise groups was called a finding, and 7
of 96 single tests passed the 5% line before the correction, where about 5
are expected. The independent review repeated it through the same pipeline
with buy-only books, ridge and LightGBM: 10 of 320 single tests over 60
markets.

For the run you actually ask about it is weaker, and the report says so in
its first lines. That run was **selected on dev**, and the falls are measured
on the same dev folds. In deep-learning terms: feature importance measured on
the set the model was selected on is optimistic. Part of what a selected
model gains from any input is chance that happened to pay on those folds, and
scrambling the input takes that away too. The review simulated this outside
the pipeline (the best of 20 candidate models, a pure-noise group): the noise
group was called "helps" in 13 to 15% of cases where 2.5% is the nominal
rate. The report therefore states how many configurations the run was chosen
among (this workspace's tries on this data, and earlier research only when
the search built on it), what the best of that many gets from luck alone, and
marks a "helps" whose fall is smaller than that. Only a fall that holds on
validation, in a search that never had the group, settles it.

`--repeats 3` scrambles each group three times and averages. That takes out
the luck of one scramble, and the report shows each draw. It does not help
with the point above: every draw, and every other `--seed`, is compared with
the same one control on the same folds, so draws that agree are not
independent confirmations.

**Dev only, and counted.** The command never fits or scores anything on
validation or on the sealed test period: it runs the dev phase of the training
process and asks the referee for dev. A scrambled variant is not a run. It is
not in the log's list of runs, cannot be evaluated again, blended, shortlisted
or audited, and nothing about it is ever shown to a researcher, `--recall`
included. But a table made to decide which inputs the next search gets is a
choice made on dev, the same kind of tuning as trying another model. So every
variant that was scored is recorded as a count (never its result) in the
research log, carried into the [library](#the-library-one-count-of-tries-across-workspaces),
and reported: the research report gets an *Input comparisons* line with the
number of tries and the best-of-N luck figure with them counted in, and the
auditor's brief gets the same. A variant counts once, although in a buy-only
session it is scored as two books (the one traded and the plain ranking
book). A look is put on record before the referee is asked, so that an
interrupted command cannot leave one uncounted. The same
variant asked for again (same run, group and seed) is read from file: nothing
is trained, scored or counted twice.

**What kinds of run.** Any trained run with a dev result: a model, a model of
the researcher's own, a run that trades another run's scores by other rules
(those rules are used), and a blend. For a blend every member that carries
weight is trained again and the members are combined with the weights the
harness chose for each dev period when the blend was made; the weights are
not chosen again. The control must give back the logged scores exactly, and
the report says whether it did. If it did not (a model that is not repeatable
on your machine), every fall is still measured against the control, the
report says how far the control is from the log, and the control is counted
as one more look at dev.

**Cost.** One training run on dev per group, plus the control and `all`:
seven for a run on a session with every group, times the number of members
for a blend, times `--repeats`. Each is the dev phase only, so a little under
the time the run took in the session, and the same memory as a training run
there. The command prints an estimate first. One scrambled copy of the price
table is on disk at a time (in `state/ablation/<run>/data`, deleted after its
training run). Ctrl+C keeps what is finished, and the same command carries
on. Every command for a run writes `ablation_<run>.md` anew; the full command
brings the full report back without training anything. It refuses to start
while a search that keeps going holds the workspace.
`--train-timeout`, `--settings` and `--memory-dir` are as for a session; the
data settings (universe, start, switches, book) are read from the log of the
session that made the run, not from `settings.toml`.

**What it cannot tell.**

- "No clear effect" is not "useless". On three dev periods a fall of a few
  tenths of a Sharpe ratio can hide in the noise.
- Groups can stand in for each other: if two carry the same information,
  each can go without loss. The `all` line is the guard against reading that
  as "neither is needed".
- The run was selected on dev and is judged on dev (see above): falls lean
  towards "helps".
- It is about one model. The researcher wrote this model with all the inputs
  in front of it; a search that never had a group might have found another.
- The scrambled columns are still there as noise to be ignored, so a fall is
  if anything a little overstated compared with a model that never had them.
- A fall without the announcement scores can be the scoring model's
  hindsight, not skill (see [Announcement scores](#announcement-scores)).
- It is a dev result. Dropping a group because of it is tuning on dev, and
  only validation says whether the leaner search is better.

## Daily predictions: a record made before the fact

```bash
# Once: choose the run to follow. --update downloads today's prices first.
python -m agent.predict --workdir runs/real1 --run r012 --update
# Every trading day after that:
python -m agent.predict --workdir runs/real1 --update
# What is followed and how far the record goes; and whether it is as it was written.
python -m agent.predict --workdir runs/real1 --status
python -m agent.predict --workdir runs/real1 --verify
# On made-up prices (a workspace started with --demo), pretending it is some day:
python -m agent.predict --workdir runs/demo1 --run r002 --as-of 2025-06-02
```

In PowerShell the same commands work with `runs\real1`.

Every figure in a report is a backtest: a score on days that had already
happened when the model was chosen. However carefully dev, validation and
the count of tries are kept, the model, the researcher and you were all
picked or built by people who know roughly how those years went. The one
test nobody can have seen is the days that have not happened yet. This
command starts that test. Each day it writes down what the run you chose
would hold next, **before** the close at which it would be traded, in a
record that is only ever added to. After some months the record is a set of
predictions with no way for hindsight to have got in, and scoring it is a
test in the strict sense: the held-out set is the future.

It only writes predictions down. It buys and sells nothing, connects to no
broker, and does not score the record. Scoring it is the next step (trading
with pretend money) and is not built yet.

### What it writes

In `<workdir>/predictions/`:

| File | What it is |
|---|---|
| `latest.md` | Today's page for you: the day the scores are from, the close they are for, whether they were saved in time, what to buy and sell against the book of the day before, and the book. |
| `picks/2026-12-22.csv` | One file per day, named by the last close the scores use. A row per stock: `ticker, score, rank, weight, previous_weight, action`. All scored stocks are there, not only the ones held. |
| `record.jsonl` | One line per day, and one each time a run is chosen. Each line names the picks file and carries its fingerprint (SHA-256) and the fingerprint of the line before. |
| `following.json`, `model/` | The run that is followed: its code, settings, trade rules and the data settings of its session, copied when you chose it. The daily command reads these, not the workspace, so later research cannot change what is followed. |

The command prints the same summary. Its exit code is for a scheduled task
to look at:

| Code | Meaning |
|---|---|
| 0 | Saved in time. Also when the day was already saved and its close is still ahead. |
| 1 | Something to look at: saved, but late; or nothing new to save because the prices hold no day after the last one saved, although that day's close has passed (the download is behind and a day is going missing); or `--verify` found a problem. |
| 2 | Nothing saved, with the reason. |

`--status` ends with 0; `--verify` with 0 or 1; `--repair` with 0 when the
record is whole afterwards and 1 when a problem is left that it cannot
repair. Two of these commands at once in one workspace are not possible: the
second says so and ends with 2 (`--status` and `--verify` only read, and are
not held up).

### Timing

Scores dated day *t* use prices up to the close of *t*. The referee trades
them at the close of *t+1*, and this command keeps to that: it works out the
next day the exchanges are open and the hour they close (16:00 New York
time, 13:00 on the three short days), and marks the entry `on_time` only if
it was on disk before that close. So there are two good moments to run it:
in the evening once Sharadar has the day's prices, or the next morning. Run
after the close it was meant for, the entry is still saved, marked late, and
left out of later books. Prices whose last day has not closed yet (a
download during trading hours that already holds a row for today) are
refused: a score from half a day is not what was tested. So is a price
cache that was put together before the close of its last day, whenever it
is used.

A day has one entry, the first. A day you miss is a day on which the book of
the day before is kept. Whoever scores the record later has to read it the
same way: a late or missing day means "no new instructions", not "sold
everything".

The clock is your computer's, and the calendar is the exchanges' regular
one (`agent/market_days.py`); a day they close out of turn is not known to
it, which can only make an entry look due earlier than it was.

### Which model makes the scores

The run's recipe, fitted the way it was tested. In dev and validation a
model is fitted again every two years on everything before its period, less
a gap of 35 days, and scores that period only. The same rule is carried on:
periods start on 1 January 2024, 2026, 2028 and so on
(`referee.splits.live_period`). In December 2026 the scores come from the
recipe fitted on 2008 up to 26 November 2025.

Two other choices were possible, and both would follow something else than
what was tested. Keeping the last validation model (fitted up to November
2021) would leave it five years stale. Fitting up to yesterday every day
would be a refit schedule no backtest of this project has measured. So the
window a model is fitted on changes every second January and on no other
day.

The fit is repeated every day from the code and the prices (no fitted model
is stored), so each run costs one training run's fit: minutes for a ridge
or trees on 1,500 stocks, more for a neural net. Fitted again on the same
rows it gives the same model: the seeds are fixed, and the order of the
rows does not depend on which other stocks the download holds. What does
move the fitted model a little between two days is the data itself: each
download restates the adjusted history (dividends), and a stock can be
added to or dropped from the list. The check below measures how much.

(The order of the rows is the order of the hidden ticker ids. Since this
command exists, the ids are dealt out so that the order of two stocks does
not depend on which others are in the data, and each run records which way
its ids were dealt. A run trained before that is fitted here the way it was
trained, so it passes the check just the same; the command tells you that
its scores can shift a little more on a day the stock list changes. Runs
trained from now on do not have this.)

- A **blend** fits each member and combines them with the members and
  weights the harness chose for the time after dev. Its smoothing is an
  average over earlier days' scores. In the first weeks after a change of
  model those days belong to the model before, so that one is fitted too and
  scores them, as happens in a test. The walk starts cold on 1 January 2024,
  as validation starts cold in 2020.
- A run made by the **`trade_rules`** tool uses the scores of the run it is
  based on and its own rules.
- The **book** is built by the referee's own rule code from the scores
  written down so far, because a held stock is kept until it leaves the keep
  zone and so yesterday's book matters. No prices go into it: weights are
  not let drift with what the stocks did. For rules that look at the ranking
  every day (the standard ones) that is exactly the referee's book; with
  `rebalance_every` above 1 or a `band` it is the book as last set.

When you choose a run, the command first checks itself: it makes the scores
of the last day of validation by the same path and compares them with the
scores the run stored when it was trained (rank correlation of at least
0.98, and at least 90% of the stocks of each side found on the other).
Scores against scores, so it is no look at validation results. On the prices
the run was trained on they are identical, to rounding. On a later download, dividends
paid since have rescaled the adjusted history a little, so a small
difference is normal; a miss means the predictions would come from other
data or another stock list than the test did, and nothing is followed.
`--no-check` skips it. A run is followed only once the check has passed and
its first scores exist; until then nothing is written.

The data settings (stock list, which column groups) are those of the session
that made the run, read from the research log. If the log no longer names
that session, the settings of the workspace's last session are used and
`following.json` says so (`settings_from`).

### The sealed test period

Prices from 2024 on are the test period, which research code cannot read.
Tomorrow's prediction needs them as **inputs**: last week's prices for
today's features, and from 2026 on also as training data for the scheduled
fit. It never needs them as **outcomes**. The command is built on that
difference:

- It reads them through a door of its own
  (`data.store.read_sealed_inputs`), which leaves the seal in place and
  writes every read to the `test_access_log.jsonl` of the cache it read
  (`data/live/cache` after `--update`), with the purpose "inputs for daily
  predictions; nothing is scored". `load_prices` and the referee refuse test
  dates exactly as before, and the command will not start with
  `QUANT_UNSEAL_TEST` set. Only this command is handed the door: a research
  session's backend does not have it.
- It never scores anything. The referee is not called. No return of a pick
  is computed, for today or for an earlier day. The training process
  reports how many rows it fitted on and nothing about how well.
- It keeps the scores of the latest day only. Scores of earlier days that a
  fit makes in passing (a smoothing needs them) are deleted with the rest of
  the working files when the command ends, and so is its copy of the prices.
  There is never a stored ranking of a day that has already happened, so
  there is nothing to backtest on 2024 to today by accident.

In deep-learning terms: the test set's inputs are used for inference and,
on the fixed schedule, for training; its labels are never compared with a
prediction. What you give up is small and worth knowing. Once a model has
been fitted on 2024 and 2025 (from 2026 on), a later one-off exam of *that
fitted model* on 2024 and 2025 would be in-sample. The exam of the *recipe*
on the test period, walked forward the same way, stays as clean as it was.
And the record you are building is a better exam than either.

### Where the prices come from

A new download changes the adjusted history (every dividend rescales the
past), which gives the price cache a new identity and sets every run of a
workspace apart from runs made on the old one. So the daily prices are kept
away from the research cache:

- `--update` downloads the Sharadar tables into `data/live/raw` and builds
  `data/live/cache` with the stock list settings of the research cache (and
  the financials and events, if the run reads them). `data/cache` is not
  touched. It fetches the whole price table again each time, as the first
  download did.
- `--live-dir` names another folder; `--data-dir` names a price cache you
  built yourself.
- A workspace started with `--demo` uses the made-up prices and needs none
  of this. They end in 2025, so `--as-of` has to say which day to pretend it
  is; without it the command refuses, since every entry would be years late.

`--update` stops with an error, and nothing is predicted, when the download
or the build fails. When the build went through and the loader's own checks
found something odd in the prices, the command says so and goes on.

### The record, and what it proves

`--verify` reads the record from the first line: each line must carry the
fingerprint of the one before, each picks file must have the content its
line names, and `following.json` and the model's code must be the ones the
record noted when the run was chosen. A changed score, a day taken out of
the middle, a line put in, a file replaced or a trade rule edited afterwards
all show. The daily command runs the same check and adds nothing to a record
that fails it.

What the chain cannot show is its **end**. A record that stops a week
earlier is a whole record; and the last line, with its picks file, can be
written again until the next line is added after it, because nothing points
at it yet. `--status` prints the fingerprint of the last line; mailing that
to yourself now and then pins the record up to that day, and is the only
thing that does.

So this guards against accidents and against fooling yourself. It is not
proof for anyone else: whoever can write the folder can write all of it
again.

If the computer went down while a day was being written, `--verify` fails on
the last line and names `--repair`. That takes off an unfinished last line,
or the last day's entry if its picks file was not written whole. It deletes
nothing: the lines go to `record.removed-<time>.txt` and a picks file that
did not match to `record.removed-<time>.<day>.csv`, and the repair is noted
in the record. It takes off one day at most, the last, since a crash cannot
leave more; a missing or changed file of an earlier day stays a problem that
`--verify` reports. The day can then be saved again, and is in time if its
close is still ahead. So "a day has one entry, the first" has this one
exception, and it shows: whoever scores the record can see the repair line
in front of that day.

To follow another run, name it with `--run` and add `--switch`. The record
keeps everything saved so far, notes the change, and the new model starts
from an empty book. If the day in the prices was already saved by the model
followed so far, that entry stands (a day has one entry): the new model is
checked and fitted all the same, and its first entry is the next day's. A
change of model that the computer went down in the middle of is finished, or
dropped if it had not reached the record, the next time the command starts.

### Limits

- One run is followed per workspace.
- A run that reads the announcement scores cannot be followed yet: new
  announcements would have to be downloaded and scored every day.
- The command warns and saves nothing when the last day in the prices has
  fewer than 95% of the tradable stocks of the day before and more than two
  are gone (a download that caught the vendor mid-update), and when the
  prices end before the record does.
- `action` compares in-or-out of the book: `hold` means the stock stays,
  and its weight can still change (see `weight` and `previous_weight`). A
  company that changes its ticker shows as a sale and a purchase, since the
  book is kept by ticker.
- A blend's fitted weights are followed as the log shows them, to four
  decimals.
- The working copy of the prices (`state/live/`) is deleted when the command
  ends, however it ends, and at the start of the next run. If the process is
  killed outright it stays until then.
- The folder of the latest prices holds the sealed period, so strategy code
  of a research session must not read it. The default, `data/live`, is
  inside the project folder, which the training sandbox keeps closed. A
  folder elsewhere (`--live-dir`, `--data-dir`) is written down in
  `predictions/price_folders.txt` and closed to research **in this
  workspace**; research in another workspace does not know of it, so keep to
  the default unless you have a reason.
- When a fit fails here, the command names the kind of error and not its
  text. The text comes from strategy code that had the latest prices in
  front of it, and nothing of them is to leave by that way.
- A scorer of this record has to treat late and missing days as "book
  unchanged", and has to allow for the fit moving slightly with each
  download (above).
- Not run so far: a real Sharadar download through `--update`, Windows, and
  real prices. The tests cover the made-up prices, including a workspace on
  a price cache on disk.

## Tests

```bash
python -m pytest tests/agent_tests     # or plain `python -m pytest` for everything
```

About 2,150 tests in all, thirty to forty minutes on four cores with
`pytest-xdist` (`python -m pytest tests -n 4`; every training run in them is two
processes). `pytest-xdist` is what gives pytest the `-n` flag, and it comes
with `pip install -e ".[dev,agent]"`. They run on simulated prices through the
real loader and referee, and need neither a download nor an API key. Five of
them (`test_agent_e2e.py`) drive the real Claude Code binary that ships with
the SDK through whole sessions against a local mock of the Anthropic API,
which is how the hooks and budget caps are checked in the real agent loop.
One of them carries on into the audit: the auditor's session runs through the
same binary against the same mock. `AGENT_SKIP_E2E=1` in the environment skips
those five (bash: `AGENT_SKIP_E2E=1 python -m pytest`; PowerShell:
`$env:AGENT_SKIP_E2E = "1"` on a line of its own before the command, and
`Remove-Item Env:AGENT_SKIP_E2E` to take it away again). Two
tests need PyTorch and are skipped when it is not installed.
Seven more (`test_agent_keepgoing_e2e.py`) drive whole searches that keep
going through the same binary: rounds up to a cap, a stop from another window,
a refused API call that is waited out, a researcher with nothing left to try,
a search carried on by the same command, and Ctrl+C once and twice (those two
on Linux and macOS only). `AGENT_SKIP_E2E=1` skips them too.
One more file (`test_agent_together.py`, twelve tests on one search) runs a
single search with every feature
switched on at once: a buy-only book, rounds that keep going, company
financials, events and announcement scores in one strategy file, a model of
the researcher's own, a blend, other trade rules, the one look at validation
and the audit, and afterwards the ablation report on the run that was chosen.
A new feature belongs in its script (`together_driver.py`).

### A stock list that changes over time

On a cache built by `python -m data.sharadar` (see the main README), the stock
list is not fixed: each month it is the 1,500 most traded US stocks as of that
month, including companies that later failed. The prices then have one more
column, `in_universe`, which is True on the days a ticker is on the list, and
a column `dollar_volume`, which says how much each stock is traded (the median
dollars a day over the year before the last month end). The referee charges a
trading cost per stock that depends on it, and the researcher, the auditor and
the report are told the rule (`referee/costs.py`).

The harness applies the list. It does not rely on the strategy code to do so:

- Strategy code gets every row that is in view, so that a stock has history
  from before it joined the list. A ticker's rows begin when it first came into
  view, which is decided from earlier data.
- A model is fitted on the rows of tradable days only, labels are demeaned or
  ranked across the tradable tickers of the day, and scores are kept for
  tradable rows only. The referee would ignore any other score anyway.
- A label follows a stock to its last bar. If a stock stops trading inside the
  label's horizon, the label is its return up to that bar, including the final
  loss of a bankruptcy. Leaving such rows out would train the model on the
  stocks that survived the month.
- The researcher and the auditor are told how the list works, and the report
  says so on its "Universe" line.

Everything else is the same: hidden tickers, the look-ahead checks, the
fit, dev and validation windows, the shortlist and the audit.

### Rerunning an earlier result on new data

A result found on one dataset is a claim about that dataset. After the data
changes, for example from the 40 Yahoo stocks to a Sharadar cache, the first
question is whether the same configuration still beats the baseline there:

```bash
python -m agent.run --rerun runs/real1 r014 --workdir runs/sharadar1
```

`runs/real1` is the workspace of the session that made the run and `r014` its
id there. The command reads that workspace and changes nothing in it. In the
new workspace it:

1. trains the baseline on the current data (the market for a buy-only run,
   12-1 momentum for a long-short one: the book is taken from the workspace
   the run comes from, unless `--book` says otherwise);
2. trains the earlier configuration again: the strategy file exactly as it was
   run (the copy kept in the run's folder, not the file the researcher may have
   edited afterwards) and the model, parameters, target, horizon, smoothing
   and trade rules exactly as they were logged. A run that was made by
   `trade_rules` is trained here, since the scores it traded were made on the
   other data;
3. scores both on dev and on validation;
4. has the auditor review the result, unless `--no-audit` is given;
5. writes the report, which opens with the earlier numbers next to the new ones.

No model writes or changes any code, and nothing is tuned. Two things differ
from a research session:

- The configuration is scored on validation whatever it does on dev. A session
  shortlists only what beats the baseline on dev, because it is choosing among
  many tries. A rerun is one try, fixed before the new data was looked at, and
  "it no longer beats the baseline on dev" is an answer too.
- It is one look at validation on the new data. Asked again, the same rerun is
  recognised and nothing is trained or scored twice.

The command refuses to run on the data the earlier run was made on, where it
could only repeat the old numbers. A strategy written for a fixed stock list
runs on a changing one without being adapted: it sees the rows of stocks that
are in view but off the list like any other row. Adapting it would be a new
try, not a rerun.

### The library: one count of tries across workspaces

A research log belongs to one workspace, and results are only ever matched
with runs on the same data. So when the data changes or a new workspace is
started, the search so far used to drop out of sight. That flatters results.
Take the best of fourteen configurations found on one stock list and train it
again, with `--rerun`, on another. In its new workspace it is the only run, so
the report would call it "the one try" and say how rarely luck gives one try a
lead that large. It is still the best of fourteen, chosen on the same years
of dev.

The library fixes the count. It is one folder (`research_memory/`, or
`--memory-dir`) that every workspace is filed in: each session and each rerun
files its workspace when it starts and when it ends, and a rerun files the
workspace it repeats a run from. The report and the auditor's case file then
say how many configurations were scored on dev over these years before, in
other workspaces or on other data, and what luck alone gives the best of all
of them. Tries on another stock list count in full, which overstates it
somewhat: luck found on one set of stocks carries over to another only in
part. The same code with the same settings on two datasets is one idea and is
counted once.

**The researcher starts from scratch.** By default it is shown nothing from
the library. It sees its own workspace's log, as before, and its own tries are
what `evaluate` tells it to allow for. The earlier ones matter to you, when
you choose between a result here and a result there, and the report says so.

Two switches change what the researcher reads, each off unless asked for:

- `--recall` writes the earlier research into `memory/` in the sandbox:
  `tried.md` (every configuration with its dev result, its lead over the
  baseline of its own data and whether the researcher judged its hypothesis
  supported), `notes.md` (the notes those sessions left) and `strategies/` (the
  code of each run, which can be passed to `train_model` as it is). The first
  message opens with a short account of it. The researcher is told that those
  tries count as its own, and `evaluate` includes them in its luck figure.
- `--references` copies the reading list, `agent/references/ideas.md`, into
  `references/` in the sandbox: a dozen published price-and-volume ideas with
  the mechanism, how to build each from daily prices, and what the evidence
  says. Ideas published after the last dev period began (2017) are listed
  apart, because the samples behind them overlap every period the researcher
  is scored on. For the ones published from 2011 to 2016 the file says that
  only the dev periods after publication test them fairly. The file is yours
  to edit; any `.md` file put in that folder is copied.

Both folders belong to the harness. They are written afresh for every session
and removed when the switch is off.

**What the library holds, and what it never holds.** Each run's code and
settings, its hypothesis, its dev result, why it failed if it did, and the
researcher's notes. No validation result, no shortlist, no auditor's review,
nothing from a report. The one thing kept about validation is a count per
dataset of how many configurations were scored there, and that goes to your
report only. So a run that was picked, scored on validation and found wanting
looks, in the library, exactly like one that held up. That is on purpose: "it
failed on validation" is a validation result, and a researcher that was told
would be tuning on validation one session at a time.

It also keeps, per dataset, how many variants the
[ablation report](#which-inputs-help-the-ablation-report) scored on dev: a
count only, for your report and the auditor, never shown to a researcher.

What code cannot close: what you do next is informed by validation. Which run
you rerun, whether you start another session, and above all what you write in
`--goal` all reach the researcher. Keep validation outcomes out of the goal.

Research only counts for a session when it is comparable: the same kind of
asset (stocks or ETFs), real prices or simulated ones but never one for the
other, and the same period boundaries. A run made with other boundaries is
kept but never shown or counted, since its dev period could be this session's
validation. There is one exception, next.

Buy-only and long-short research on comparable data both count, for either
kind of session: a model tried with one book was a look at the same years.
Runs made with the other kind of book are marked where the researcher sees
them (`--recall`), listed after the session's own kind, and explained: a
buy-only Sharpe ratio carries the market's rise and a long-short one does
not, so only each run's lead over its own baseline says something about the
idea. Validation scores on the same prices are added to your report's count
of looks whichever book, or cost rule, they were made with.

#### Results from before the periods

Until dev was walked through in periods, a dev result was one model, fitted
on 2010 to 2016 and scored on 2017 to 2019. Everything in a library or a
workspace from then was scored that way. What happens to it:

- **It still counts as a try.** 2017 to 2019 is the last period of today's
  dev, so each of those results was a look at years dev still covers, and the
  ideas were chosen with those years in view. The "Earlier research" count in
  the report, the auditor's case file and (with `--recall`) the researcher's
  luck figure include them. Leaving them out would make the next result look
  like the best of few when it is the best of many.
- **Its number is never compared with a new one.** An old dev Sharpe of 0.9
  and a new one of 0.4 measure different things: three years against nine,
  one fit against four. Wherever such a result is shown (the report's Earlier
  research line, `python -m agent.library show`, `memory/tried.md` and the
  kickoff under `--recall`, the auditor's case file) it is marked "scored the
  earlier way", with the window it was scored on.
- **Inside a workspace** nothing mixes either. The period boundaries are part
  of what identifies a dataset, so a workspace used before and after this
  change holds two sets of runs, and only the new ones are ranked, shortlisted
  or reused. Start new work in a new `--workdir` anyway; it reads better.
- **Validation looks carry over unchanged.** Validation is the same four
  years as before, so every configuration that was scored there on this data
  still counts as a look at it, and the report adds them up as before. One
  detail: the same price cache has a new data tag now, because the tag covers
  the period boundaries. For results from before, "this same data" is
  therefore judged by what the session recorded about its prices (universe,
  number of tickers, first and last day, the rule for the stock list, with or
  without financials and events). A newer download of the same list cannot be told apart
  that way, which errs on the side of counting a look.
- **A rerun.** `--rerun OLD_WORKDIR RUN_ID` trains an earlier configuration
  under today's rules, periods included. That is the way to see what an old
  result is worth when it is scored like the new ones. It scores validation
  again, with models fitted the new way, and that is one more look at
  validation.

The rule in code (`library.how_scored`): a recorded result counts this way
only if it had a single dev window that lies inside today's train period, and
its validation and test periods are exactly today's.

```bash
python -m agent.library add runs/real1 --note "40 of today's large US stocks, from Yahoo"
python -m agent.library show
python -m agent.library remove real1
```

`add` files workspaces made before the library existed (it only reads them),
`show` lists what is on file with dev results, and `remove` takes a workspace
out, for a trial run that should not count. `--note` describes the data for
workspaces whose sessions did not record it. Deleting a workspace folder does
not take it out of the library: the tries were made either way.

## Layout

| File | Role |
|---|---|
| `run.py` | CLI, agent options, the session loop. |
| `config.py` | The settings of one session and their built-in defaults, and where things live in the workspace. |
| `settings.py` | Reads `settings.toml`, and takes the API key from the environment or `.env`. |
| `session.py` | One session's shared state: prices for the chosen universe, the dev periods those prices are long enough for, the data tag that says which runs are comparable, the log, the budget. |
| `tools.py` | The seven research tools (in-process MCP server). |
| `book.py` | The two kinds of book a session can have: the standard rules of each, the market baseline of a buy-only session, and the words for both. |
| `traderules.py` | The `trade_rules` tool: a new run on the stored scores of a trained one, by other rules. Also the text on how a run was traded and how it did against the market. |
| `blend.py` | Makes a blend from trained runs: checks the members, has the composition chosen period by period, scores it on dev, applies the two checks on the last dev period, records it as a run. |
| `blendmath.py` | The arithmetic of a blend, with no session in it: the recipe, scores on one scale, selection and fitted weights from past returns only. |
| `examples/` | Example strategy files with a model of their own (`two_models.py`, `torch_net.py`), copied into every session's sandbox. |
| `hooks.py` | Guard policy: the `PreToolUse` and `Stop` hooks. |
| `training.py` | Validates a request, snapshots the code, launches the runner for each phase, records the run. |
| `runner.py` | The training subprocess, run once per phase (dev, then validation): sandbox, hidden tickers, look-ahead and price-level checks, then for each period labels, fit and predict. A third kind of job, `live`, makes the latest scores for `predict.py` and checks no outcome. |
| `isolated.py` | The worker processes that compute a strategy's features, one per computation, so that no computation can hand its answer to the next. |
| `strategy_check.py` | Static check of strategy code: imports (PyTorch among them, without its routes to files and compilers), file and network access, fixed dates. |
| `shortlist.py` | Picks the best configurations on dev and scores them on validation when a session ends. |
| `rerun.py` | Trains one earlier configuration again, unchanged, on the data now in the cache (`--rerun`). |
| `keepgoing.py` | The search that keeps going (`--keep-going`): starts round after round, reads its state from the log, takes Ctrl+C, `--stop` and `--pause`, waits out usage limits and failures, holds the caps, writes the `history/` folder, and finishes or pauses. |
| `similarity.py` | How alike two runs' scores are (the daily rank correlation), worked out on arrays so that one run can be compared with hundreds. |
| `library.py` | The record of all research, shared by every workspace: files a workspace (dev results only), counts the tries made before, and the `python -m agent.library` command. |
| `recall.py` | The folders the harness writes into the sandbox: the example files, always, and the library and the reading list when asked for (`--recall`, `--references`). |
| `references/ideas.md` | The reading list of published ideas. |
| `audit.py` | What the auditor is shown (the case file), the noise check, and the rule that forms the verdict. No LLM in it. |
| `periods.py` | Reads the per-period breakdown of a result and sets it next to the baseline's: periods ahead, and the Sharpe ratio without the best period. Scores nothing. |
| `paired.py` | Reads the daily returns the referee saved for each scored run and runs the paired tests against the baseline (`referee.significance`) on them. Scores nothing. |
| `auditor.py` | The auditor's session: its prompt, its one tool, its guard and stop hooks, its budget. |
| `noise.py` | Rules of thumb for scale: Sharpe standard error and the best-of-N luck figure. |
| `modelspec.py` | Models offered and the parameters each accepts. |
| `budget.py` | Run and dollar caps, cost from token usage. |
| `research_log.py` | Append-only log, ranking on dev, the summary the agent reads (dev results only). |
| `report.py` | The markdown report. |
| `ablation.py` | `python -m agent.ablation`: trains one run again with a group of inputs scrambled at a time and reports how far its dev result falls and whether that is more than noise. Dev only; adds no run; every scored variant is counted as a try. |
| `predict.py` | `python -m agent.predict`: saves what a run you follow would hold next, before the close it is for, in a record that is only added to. Reads the latest prices as inputs; scores nothing. |
| `market_days.py` | The exchanges' regular calendar: trading days and closing times, for saying whether a prediction was saved in time. |
| `sanity.py` | `python -m agent.sanity`: runs the pipeline on a shuffled and a planted copy of the prices, where the right answer is known, as a long-short and as a buy-only book. Dev only; writes nothing to the real research. |
| `dashboard.py`, `dashboard_page.html` | `python -m agent.dashboard`: reads workspaces and writes one self-contained page of charts for the human. Scores nothing. |
| `interfaces.py` | The file that knows the shape of `data.loader`, `referee.evaluate` and `referee.splits`. Everything that loads prices or scores predictions goes through it. |
| `prompts.py` | System prompt and kickoff message. |
| `column_groups.py` | The groups of columns a session can add to the prices (company financials, events, announcement scores): for each, its setting, where the data layer keeps it, and the words the prompt, the auditor and the report use. A new kind of data is one more entry here. |
| `demo_data.py` | Simulated prices, company reports, events and announcement scores, for `--demo` and the tests. |
| `text_scoring.py` | The fixed scoring step for company announcements: one instruction, one request per text, five numbers back. Not part of a research session; run once before `--announcements` (`python -m agent.text_scoring`). |

## Design notes

The loop follows the pattern used by published LLM research agents such as
RD-Agent(Q) and AlphaAgent: state a hypothesis, implement it, validate it, feed
the result back. Three things are borrowed directly: each run carries its
hypothesis and gets a verdict afterwards; the best configuration so far is
tracked and shown; and new signals are compared with existing ones so
near-duplicates are caught. What is deliberately left out for now: more than
one researcher, and any use of the test period.

Dev and validation are walked forward with an expanding window: every fit
starts in 2008 and ends just before its period. A rolling window (say the
last five years only) is the usual alternative and forgets old regimes
faster; it is not offered, because it would be one more setting to tune
against dev. The model is fitted again every two years, not every month, to
keep a run within a few minutes; the models here are small and their fit
changes little from one month to the next. No result is thrown out for being
uneven across periods, because four periods of two years cannot support a
rule: the figures are shown to the researcher, to you and to the auditor
instead.

The library is plain code, not a third agent. Counting tries is arithmetic,
and what earlier sessions tried is already written down in their logs in the
researcher's own words, so a model that summarised it would add cost and one
more place for a validation result to slip through.

There is one second agent, the auditor, and it is a checker, not another
researcher. More researchers on the same dev period would mean more tries and
a wider luck allowance for the same data. One reviewer that sees the code and
the results without the argument for them is the cheap part of multi-agent
work that pays: it is how human research is checked too.

Scoring on a dev period and keeping validation for a shortlist is the usual
answer to backtest overfitting (Bailey and López de Prado, "The Deflated
Sharpe Ratio", 2014). Hiding identifiers and dates from the LLM follows the
look-ahead concern raised for LLMs in finance: a model asked about a period it
was trained on can answer from memory.
