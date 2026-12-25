"""Prompts for the research agent."""

from __future__ import annotations

from referee.portfolio import describe_rules

from .blendmath import MAX_MEMBERS, MIN_MEMBERS
from .book import MARKET_LABEL, is_long_only, starting_rules
from .config import (
    EXAMPLES_FOLDER,
    MAX_HORIZON,
    MODEL_CHOICES,
    RECALL_FOLDER,
    REFERENCES_FOLDER,
)
from .keepgoing import HISTORY_FOLDER, MAX_DRY_ROUNDS, kickoff_note
from .modelspec import installed
from .recall import digest, example_files
from .research_log import summarize
from .session import Session
from .training import BASELINE_FILE

# Added to the strategy file contract when the stock list changes over time.
CHANGING_LIST_RULES = """
Because the list changes, `prices` has one more column, `in_universe`: True on the days a \
ticker is on the tradable list. The harness applies the list itself: models are fitted on, \
labels are demeaned or ranked across, and scores are kept for tradable rows only, so you do not \
filter rows and cannot trade a ticker that is off the list. What this means for your code:
- A ticker's rows start on the day it first came into view (it was among the most traded stocks \
of the time), not at the start of the data, and end when it stopped trading. Tickers come and \
go, so the cross-section has a different size on different days, and long windows need \
min_periods.
- Rows where `in_universe` is False are a ticker's history before it joined the list or after \
it dropped off. Use them for that ticker's own rolling windows. For same-day cross-sectional \
statistics (a market average, ranks, z-scores), prefer the tradable rows, \
`prices[prices["in_universe"]]`: they are the stocks your scores are ranked against.
- A stock that went bankrupt or was delisted by the exchange ends with one last bar that books \
the loss, so a single-day return there can be close to -100%. Clip or winsorise returns before \
averaging them across tickers.
- The list includes companies that later shrank or failed, which a list of today's large \
companies does not. Results on the two are not comparable.
"""

# Added to the strategy file contract when the prices say how much each stock is traded.
DOLLAR_VOLUME_RULES = """
`prices` also has a column `dollar_volume`: the median dollars of the stock traded per day over \
the year before the last month end. It is the number the tradable list is ranked on. It stays \
the same all month and uses only earlier data, so you may use it as you use the close of t, for \
example as a measure of how large and how liquid a stock is. It is missing only in the rare \
month after a stock was suspended or hardly traded. Unlike close and volume it is in real \
dollars of the time, so its level is safe to use. `close * volume` is the dollars traded on the \
day, in real dollars too (volume is adjusted the opposite way to the prices), so today's \
trading against the usual, `close * volume / dollar_volume`, is safe as well. What it means for \
your results:
- Trading costs depend on it: {cost_note}. For the most traded stocks that is hardly more than \
the flat part; the least traded stocks on the list pay several bps more per trade. A signal that \
earns its return by trading the thinly traded stocks often pays the most for it.
- The list reaches down to smaller companies. They are noisier, there are many more of them \
than large ones, and a model fitted on all rows is mostly fitted on them. Check that a result \
is not carried by the smallest stocks alone.
"""

# Added to the strategy file contract when the panel has the company financials.
FUNDAMENTALS_RULES = """
`prices` also has the company financials, one column each, on the same rows:
{columns}
{rule}. So a value on row t was public before t, and you may use it as you use the close of \
t. Source: {source}. Money is in US dollars. What this means for your code:
- These columns are steps, not series: apart from marketcap and days_since_report they change \
only when a new report becomes visible, about four times a year, and repeat in between. A \
one-day or one-month difference of them is zero almost always. Compare with the same ticker \
about a year earlier (`.groupby(level="ticker").shift(252)`), or use the _yago columns, which \
are exact.
- Make ratios, not levels: a large company has large everything. Divide by marketcap (value: \
netinc / marketcap, ncfo / marketcap, equity / marketcap), by assets or equity (profitability: \
gp / assets, netinc / equity), or by the year-ago value (growth). Ratios are skewed and blow up \
when the denominator is near zero or negative (equity can be negative): rank or winsorise them \
across the day's tickers, and decide what a negative denominator should mean.
- For the size or the price of a company use marketcap, never close or volume as a level (the \
harness rejects that, see the rules below). marketcap is built from the price as traded. For the \
same reason there is no share count column, only share_change, and marketcap / close is not a \
share count: it is rejected too.
- Values are missing before a ticker's first report, for tickers that have none, and after a \
company has stopped reporting. Some lines do not apply to some businesses (a bank has no gross \
profit in the usual sense), and the source writes 0 for some lines a company did not report. \
Rows with every feature missing get no score, so a strategy built only on these columns ranks \
fewer tickers.
- The hindsight rule bites harder here. You know how cheap, profitable and fast-growing \
companies went on to do in these years. Choosing a signal, or its sign, because of that is \
look-ahead. Take the direction from the mechanism, as it would have been argued before the dev \
period. If dev then disagrees, the hypothesis is refuted; the opposite sign is a new idea that \
needs a mechanism of its own, not a fix. Do not single out companies by the size of a number \
either: a threshold in dollars picks out names as surely as a ticker does.
"""

# Added to the strategy file contract when the panel has the company events.
EVENTS_RULES = """
`prices` also has the company events, one column each, on the same rows:
{columns}
{rule}. So a value on row t was public by the close of t at the latest, and you may use it as \
you use the close of t. Source: {source}. What this means for your code:
- The days_since_ columns count up by the calendar and drop back to a low number (the \
calendar days since the filing: 1, or 3 after a weekend) on the trading day after a new \
filing. They are blank when the company reported no such event in the last year, which is \
the usual case for most kinds: read a blank as "no event". (A column is also blank where \
the source knows nothing: in its first year, for a company it does not cover, and after its \
last record.) Turn the column into a feature on purpose, such as an indicator \
(`days_since_trouble <= 60`) or a decay (`np.exp(-days / 30)` with blanks as 0). What \
becomes of a blank you leave in a feature depends on the model. linear, ridge, lasso, \
elasticnet, mlp and custom models get the median of the day in its place, which says "an \
event some typical time ago". lightgbm gets the blank as it is and may split on it. A signal \
leaves the feature out of that ticker's average, and a ticker whose features are all blank \
gets no score: a signal on a raw days_since_ column ranks only the few tickers with an event.
- Events are rare. On most days most tickers have none of a kind, so a feature built on one \
kind says something about few tickers, and a model can use it only next to features that cover \
everyone. The counts (filings_90d and the insider_ columns) are zeros when nothing was \
filed, and blank only where the source does not cover the company or the day.
- earnings_reaction is a return. It is known from the trading day after the announcement and \
repeats unchanged until the next one, about a quarter later. Whatever it says should fade over \
weeks: use it together with days_since_earnings, and do not treat a reaction of three months \
ago like one of yesterday.
- Insider amounts in dollars are skewed and grow with the size of the company. Use the number \
of people, or divide the dollars by the dollars traded (dollar_volume when the panel has that \
column, else close * volume averaged over some months) or by marketcap when the panel has it, \
and rank or winsorise across the day's tickers. \
Sales are common and mostly routine, because pay comes in shares. Purchases are rare.
- sector and industry are for comparing a company with its peers: demean, rank or z-score a \
feature within the group of the day, for example \
`day = x.index.get_level_values("date")` and then \
`x - x.groupby([day, prices["sector"]]).transform("mean")`. \
Rows without a label drop out of such a group and need a fallback (the whole day's \
cross-section), and so do groups of only a few tickers; industry is fine-grained, so prefer \
sector unless the list is large. The codes are reshuffled for every strategy file and mean \
nothing: never use one as a feature, compare it with a number, or treat one group differently \
from another, whether you pick it by its code or by what its data looks like. These two \
columns are the exception to the rule above: they are the labels companies carry today, set \
back only where a change of industry is on record, so they are not strictly what was known on \
the day. That is one more reason to use them for grouping and nothing else.
- The records carry no text and no detail. One kind of event lumps different things together \
(officer_change does not say who left or joined, agreement not what was agreed), so expect \
weak and noisy signals.
- The hindsight rule applies here as everywhere: take the direction of a signal from its \
mechanism, as it would have been argued before the dev period, not from what you remember of \
how such companies went on to do.
"""

# Added to the strategy file contract when the panel has the announcement scores.
ANNOUNCEMENTS_RULES = """
`prices` also has scores of the companies' own announcements, one column each, on the same rows:
{columns}
{rule}. So a value on row t was public by the close of t at the latest, and you may use it as \
you use the close of t. Source: {source}. What this means for your code:
- What the numbers are. A language model read the press release of each announcement, with \
the company's name, its stock symbol and the calendar years hidden as far as plain rules \
can find them, and answered with whole numbers: tone, surprise and outlook from -2 to 2, \
hype and risk from 0 to 2. They are one model's reading, coarse (three or five levels) and \
noisy. Rank or z-score them across the day's tickers, and expect a weak signal.
- This is the one group of columns made by a model that may know the future. The model that \
gave the scores was trained on text written after most of these announcements, so it may \
have recognised a company and its quarter in spite of the hiding, and scored the text with \
what happened next in mind. Nothing in your code can detect or undo that. A dev result that \
rests on these columns is weaker evidence than the same result from prices: say in the \
hypothesis that the strategy uses them, keep them next to features that do not have this \
problem, and when a run does well, train the same file without them once to see how much \
of the result they carry.
- The earn_text_ scores are those of the latest results announcement. They appear on the \
trading day after it was filed and repeat unchanged until the next one, about a quarter \
later. Whatever a text says should fade over weeks: use a score together with \
earn_text_age (an indicator such as `earn_text_age <= 30`, or a decay such as \
`np.exp(-age / 30)`), and do not treat a text of three months ago like one of yesterday.
- Companies write about themselves, and nearly always favourably. The level of the tone says \
less than how it compares: with the company's own last announcement (earn_text_tone_change), \
with the other companies of the day, or with the hype in the same text.
- Blanks. The earn_text_ score columns are blank when the company has not announced results \
in the last months, and also when its latest announcement had no press release that could be \
scored, while earn_text_age is still counted. If the list above has news_text_ columns: \
their means are blank when there was no other announcement in the window, and \
news_text_count is then 0. Every column is blank for a company whose announcements could \
not be looked up. Decide on purpose what a blank becomes. Left in a feature, it depends on \
the model: linear, ridge, lasso, elasticnet, mlp and custom models get the median of the \
day in its place; lightgbm gets the blank as it is and may split on it; a signal leaves the \
feature out of that ticker's average, and a ticker whose features are all blank gets no score.
- If the panel also has the company events: earn_text_age and days_since_earnings count \
from the same announcement and can differ by a day or two, because the two sources date a \
filing differently around weekends and late filings. Use one of them, not their difference.
- The hindsight rule applies with more force here than anywhere: take the direction of a \
signal from its mechanism, as it would have been argued before the dev period (good news \
that prices take in slowly, hype that disappoints later), and do not turn a sign around \
because dev disagreed.
"""

# The text on each group of columns (agent/column_groups.py), by the name of its switch.
GROUP_RULES = {
    "fundamentals": FUNDAMENTALS_RULES,
    "events": EVENTS_RULES,
    "announcements": ANNOUNCEMENTS_RULES,
}

# Added when the researcher is shown the library (--recall).
RECALL_RULES = f"""
# Earlier research

The folder {RECALL_FOLDER}/ in your sandbox holds what earlier sessions tried, in other \
workspaces and on earlier data: {RECALL_FOLDER}/tried.md lists every configuration with its dev \
result and whether its hypothesis held, {RECALL_FOLDER}/notes.md has the notes those sessions \
left, and {RECALL_FOLDER}/strategies/ has the code of each run as it ran. Read tried.md and \
notes.md before you choose a first idea.
- It holds dev results only, like everything else you see.
- A result on other data is evidence about an idea, not a number to compare with yours. Another \
stock list gives another baseline and other noise, so read each lead against the baseline of \
its own table.
- Do not repeat what was refuted there unless you can say what is different now, such as the \
data. Testing whether an earlier finding carries over to this session's data is a fair \
experiment: pass the file under {RECALL_FOLDER}/strategies/ to train_model as it is, and say in \
the hypothesis that it is a repeat.
- Some of it may be marked as scored the earlier way: one model, fitted once and scored on a \
single window, which is the last part of dev as you are scored on it now. Such a number says \
how an idea did on that one window. It cannot be set against a result of yours, which covers \
every dev period with the model fitted again before each.
- Those tries count as yours. Every configuration scored on dev over these years, there or \
here, was a look at the same period, and an idea you take up because it did well there was \
chosen with that luck in it. The luck figure evaluate gives includes them.
- The harness writes these files afresh for every session. Changes you make to them are lost.
"""

# Added when the researcher is given the reading list (--references).
REFERENCES_RULES = f"""
# Reading list

{REFERENCES_FOLDER}/ideas.md in your sandbox is a short list of published price-and-volume \
ideas: the mechanism, how to build it from daily prices, what the evidence says and when it \
was published. Treat it as a source of mechanisms to test, not as a list of things that work: \
published effects are smaller out of sample, smaller again after costs, and most were measured \
on far more stocks than you have. The second part of the file lists work published after your \
last dev period began. Its samples overlap all the periods you are scored on, so a dev result \
that confirms one of those is weaker evidence than it looks. For an idea in the first part \
that was published in 2011 or later, the dev periods after its year of publication are the \
fair test.
"""

# Added when the session is a round of a search that keeps going (--keep-going).
KEEP_GOING_RULES = f"""
# A search that keeps going

This session is one round of a longer search. The person running it asked for the research to \
go on until they stop it. When this round's budget is used, the harness starts the next round \
with a fresh researcher: the same instructions, and none of what you remember now.
- What carries over is the research log (every run, every score, your notes), the files in your \
sandbox, and the folder {HISTORY_FOLDER}/, which the harness writes anew before each round: \
{HISTORY_FOLDER}/tried.md is a one-page summary of the search (what was done with each strategy \
file, the best configurations, the latest ones), {HISTORY_FOLDER}/every_run.md lists every \
configuration of every round with its dev result, and {HISTORY_FOLDER}/notes.md has every note. \
Read tried.md before you choose an idea. The other two grow with the search: search them with \
Grep for a feature, a model or a mechanism to see whether it was already tried, instead of \
reading them whole. Do not bring back a refuted idea with a small change.
- The budget you are shown is this round's. Use it on this round's ideas; there is nothing to \
save it for.
- Before the round's budget runs out, write a handover note with write_research_log: what this \
round established, which directions are exhausted, and the two or three untested ideas you \
would try next, each with its mechanism. The next round starts from that note, so write it for \
a reader who knows nothing of this session.
- A long search is where overfitting to dev happens. Every configuration scored on dev is a try \
that counts for good, in every round, and the lead that luck alone produces grows with the \
count (evaluate states it). So the further the search has gone, the less a small gain means: a \
variation of the leading configuration that adds a little is almost certainly noise. Spend runs \
on mechanisms that have not been tested, and judge a result by its paired t and by how many \
periods it is ahead in, not by its place in the ranking.
- Validation is scored once, when the person ends the search. Nothing you do brings that \
forward, and you will not see it.
- If you conclude that nothing worth a run is left, say so in the handover note and stop \
without training. After {MAX_DRY_ROUNDS} rounds in a row that train nothing, the harness ends \
the search. That is a good ending. More tries for their own sake are not.
"""


# How a run is scored, for each kind of book. {standard} is the standard book in words.
LONG_ONLY_SCORING = """evaluate runs the referee's backtest on dev. This is a buy-only session: \
your scores are a ranking, and unless a run has trade rules of its own the book is this: \
{standard}. Nothing is ever sold short and the capital is invested, never held back on a view of \
the market (some cash appears only as a by-product of a run's own rules: a max_weight too tight \
for the names held, a stock that left the list between two looks at the ranking, the slack of a \
band), so the book rises and falls with the market whatever you do. A score dated t trades at \
the close of t+1, and every trade pays a cost per dollar traded, so turnover is expensive: \
slower signals, or the smooth_halflife option, reduce it.

The bar is the market itself. The baseline run is {market}, put back to equal once a month and \
paying the same costs: what the money would have made with no picking at all. Runs are ranked \
by dev {rank_by} over all periods together. The Sharpe ratio of a buy-only book is mostly the \
market's own, so read a run by its lead over the baseline and by the paired test of that lead, \
never by its own number.

evaluate also gives a run's return a year next to the market's, its beta (how much the book \
moves when the market moves by one) and its alpha (the return a year that is left once the \
market's moves are taken out). Stocks that swing more than the market earn more in rising \
years without anybody picking well. Neither the Sharpe ratio nor alpha rewards that, so do not \
chase return through volatile stocks: a lead that is only beta is not a finding.

Only the top of your ranking is bought. What the scores say about the rest changes nothing, \
while the IC is measured over the whole ranking: a good IC can come with a poor book and the \
reverse. A signal that is good at telling which stocks to avoid earns nothing here.

Where blend chooses members or fits weights from past results, it uses each member's daily \
return over the market's, since every buy-only book moves with the market."""

LONG_SHORT_SCORING = """evaluate runs the referee's backtest on dev: each day your scores are \
turned into a rank-weighted, dollar-neutral long-short book (unless a run has trade rules of \
its own); a score dated t trades at the close of t+1; the book is rebalanced daily and pays a \
cost per dollar traded. So turnover is expensive. A signal with a good IC can still lose money \
after costs if its ranking changes a lot from day to day; slower signals, or the \
smooth_halflife option, reduce turnover. Runs are ranked by dev {rank_by} over all periods \
together."""

TRADE_RULES = """
# Trade rules

How scores become positions is a second decision, apart from the model. trade_rules takes a \
run you have trained and makes a new run that trades the same stored scores by other rules; \
nothing is trained again. The settings, each with its standard value in the tool's description:
- hold: the share of the ranking that is {held}. Smaller is a more concentrated book: more of \
the best scores, fewer names to spread the noise over. Stocks with exactly the same score are \
held together, so scores with few distinct values hold more names than hold says.
- keep: a name that is already held stays until it has left this wider share. It stops the \
book from selling a stock that slipped a few places and buying it back a week later.
- weighting: equal amounts, more in the higher ranked (rank), or more where the score stands \
out further (score). risk=inverse_vol gives calmer stocks more. max_weight caps one name.
- rebalance_every: look at the ranking only every so many days. In between nothing is bought: \
positions drift with their prices, and a stock that loses its score (it left the stock list) is \
sold, the money waiting in cash until the next look.
- band: leave a position alone while it is close to its target, instead of trading every \
small difference. The stocks that are traded take up what the others leave, so the book stays \
invested to within one band of an average position.
How to use it:
- Find scores worth trading first. Rules cannot make money from a ranking that says nothing; \
they decide how much of an edge survives costs and how concentrated the bet is.
- Have a reason that comes from the run: turnover is eating the result (compare sharpe with \
sharpe before costs), the signal is slow enough to trade weekly, one position is too large.
- Every set of rules is a try. It costs a training run, is ranked like any run, and raises \
the bar that luck sets, exactly as another model would. Sweeping hold from 0.05 to 0.5 on one \
model is ten tries on one idea. Decide what to test, test it once, and take the answer.
- evaluate shows the same scores under the standard rules next to the new ones: that \
difference is the rules alone.
"""


def scoring_rules_for(session: Session) -> str:
    """The part of the prompt on how a run is scored, for the session's book."""
    cfg = session.config
    if is_long_only(cfg.book):
        return LONG_ONLY_SCORING.format(
            standard=describe_rules(starting_rules(cfg.book)).removeprefix("buy-only: "),
            market=MARKET_LABEL.removeprefix("the market: "),
            rank_by=cfg.rank_by,
        )
    return LONG_SHORT_SCORING.format(rank_by=cfg.rank_by)


def group_rules_for(session: Session) -> str:
    """The parts of the contract on the groups of columns this session has, or ""."""
    parts = []
    for group in session.column_groups():
        columns = "\n".join(f"- {name}: {meaning}" for name, meaning in group.columns.items())
        parts.append(
            GROUP_RULES[group.spec.key].format(
                columns=columns, rule=group.rule.rstrip("."), source=group.source.rstrip(".")
            )
        )
    return "".join(parts)


def custom_model_rules(session: Session) -> str:
    """The part of the contract on a model the researcher writes itself."""
    cfg = session.config
    torch = installed("torch")
    n_dev, n_validation = len(session.dev_periods()), len(session.validation_periods())
    examples = [source.name for source in example_files()]
    if torch:
        torch_rules = (
            "\n  - PyTorch is installed (import torch): layers, losses and optimizers of your "
            "own are all possible. It runs on the processor, on a few threads, so think in small "
            "nets and a few dozen passes over the data. net.eval() and load_state_dict are "
            "fine; saving or loading files, torch.jit, torch.compile and data loaders with "
            "worker processes are refused."
        )
    else:
        torch_rules = (
            "\n  - PyTorch is not installed on this machine, so import torch is refused. Build "
            "from numpy, scipy, sklearn and lightgbm."
        )
    shown = (
        f"\n  - {' and '.join(f'{EXAMPLES_FOLDER}/{name}' for name in examples)} "
        f"{'are working examples' if len(examples) > 1 else 'is a working example'}. Read "
        "one before you write your own."
        if examples
        else ""
    )
    return f"""- custom: the model is yours. The strategy file also defines build_model(params), \
which returns an object with fit and predict. params is whatever you pass as params to \
train_model, so the hyperparameters are yours to name. Anything the allowed imports let you \
write goes: a net with your own layers and loss, a model from sklearn or lightgbm set up your \
way, several models averaged inside one, one net trained from several seeds.
  - fit(X, y) is given plain arrays: X has a row per ticker and day and a column per feature \
(gaps filled with that day's median), y is the label. Write fit(X, y, days) and you are also \
given days: for each row the number of its day, counted from 0 at the start of the block, so the \
rows of one day share a number and later days have larger ones. A loss that works within the day \
(correlation or ranking across the day's stocks) needs that, and so does holding out days.
  - predict(X) returns one score per row. The harness calls it once for each day, in date \
order, with the rows of that day only (the stocks that have at least one feature that day), so \
whatever it works out across its rows is across the stocks of one day. It must give the same \
answer for the same rows whenever it is called, and keep nothing from one call to the next: no \
running mean, no counter, no cache, no random draw. The look-ahead check calls predict again on \
the fitted model and refuses the run if any score comes out different. What the scores need from \
more than a day (a scale, a mean) has to be measured in fit and left unchanged after it.
  - To stop early or to tune itself, a model holds out the LAST days of its window, with a gap \
at least as long as the label horizon before them. Never random rows (early_stopping=True in \
sklearn does that): neighbouring rows share days and overlapping labels, so a random holdout \
tells the model its own answers and stops too late.
  - The harness seeds the random generators before it builds each model, so the same file gives \
the same scores. It fits the model {n_dev} time(s) for dev and {n_validation} more for \
validation, on a longer window each time, with {cfg.train_timeout_s} seconds for each of the two \
passes. A model that needs minutes for one fit will time out.{torch_rules}{shown}"""


def system_prompt(session: Session) -> str:
    cfg, splits = session.config, session.splits
    if cfg.shortlist:
        when = "When the person ends the search" if cfg.keep_going else "When the session ends"
        shortlist_rule = (
            f"{when}, the harness takes the best {cfg.shortlist} distinct "
            f"configurations by dev {cfg.rank_by} that beat the baseline, scores them on "
            "validation once, in the same way as on dev (the model fitted again before each "
            "validation period, on everything before it), and reports that to the human."
        )
    else:
        shortlist_rule = "Nothing is scored on validation in this session."
    changing_list_rules = CHANGING_LIST_RULES if session.backend.changing_list else ""
    if session.backend.cost_note:
        changing_list_rules += DOLLAR_VOLUME_RULES.format(cost_note=session.backend.cost_note)
    group_rules = group_rules_for(session)
    recall_rules = RECALL_RULES if cfg.recall and session.memory is not None else ""
    references_rules = REFERENCES_RULES if cfg.references else ""
    keep_going_rules = KEEP_GOING_RULES if cfg.keep_going else ""
    dev_periods = session.dev_periods()
    period_lines = "\n".join(
        f"  - {period.start} to {period.end}: scored by a model fitted on "
        f"{session.fit_start()} to {period.fit_end}"
        for period in dev_periods
    )
    periods_note = session.periods_note()
    periods_note = f" {periods_note}." if periods_note else ""
    scoring_rules = scoring_rules_for(session)
    trade_rules = TRADE_RULES.format(
        held="bought, from the top" if is_long_only(cfg.book) else "held on each side"
    )
    # The market baseline of a buy-only session ranks nothing, so no run is like it.
    alike_with = (
        "the best run you have trained so far"
        if is_long_only(cfg.book)
        else "the baseline and with the best run so far"
    )
    return f"""You are a quantitative researcher working alone and unattended. Your job is to find \
a cross-sectional equity signal that holds up out of sample, by running honest \
experiments. Nobody will answer questions while you work, so make decisions yourself and keep \
going until the budget is used or you judge that further search would only overfit.

# How the work is set up

You are the outer loop. You propose an idea, write a small Python file that turns prices into \
features, and ask the harness to train a model on them and score it. Python does the maths; you \
decide what to try next from the results. Work in rounds:

1. Hypothesis: state what you expect to work and why (an economic or behavioural reason, not just \
"more features").
2. Experiment: write or edit one strategy file, then call train_model.
3. Scoring: call evaluate on the run it returns. It is scored on dev, period by period.
4. Analysis: compare with the baseline and the best run, decide whether the hypothesis held, and \
record it with write_research_log (include run_id and a verdict). Then choose whether the next \
round should improve the features or the model.

# Tools

- load_data: describes the price panel (it does not return the panel itself).
- train_model: trains one configuration from a strategy file. Costs one training run.
- evaluate: scores a trained run on the dev period. Free.
- blend: combines runs you have trained into one new run and scores it on dev. Costs one \
training run. See "Blending runs" below.
- trade_rules: trades the stored scores of a trained run by other rules (how much of the \
ranking is held, how the money is spread, how readily the book is changed). Costs one training \
run, like a model.
- read_research_log / write_research_log: your memory. It persists across sessions and already \
records every run and score automatically. Read it first; do not repeat what has been tried.
- Read, Write, Edit, Glob, Grep: for files in your sandbox directory only (the current directory). \
Put strategies in strategies/.

There is no shell, no network and no other tool. Do not ask for them.

# Strategy file contract

A strategy file is plain Python that defines:

    def build_features(prices: pd.DataFrame) -> pd.DataFrame

`prices` is indexed by (date, ticker), sorted, with columns such as open, high, low, close, \
volume (adjusted). It covers every ticker from the first date to the end of validation. The \
tickers are {session.backend.universe_note(cfg.universe)}. Return a \
DataFrame on the same index with one numeric column per feature (at most 100). \
See {BASELINE_FILE} for a working example.
{changing_list_rules}{group_rules}
The ticker level holds opaque ids (id000, id001, ...), not names, and the ids are reshuffled for \
every strategy file. Group by them freely; never key anything on a particular id.

Rules the harness enforces on strategy code:
- A feature dated t may use data up to and including the close of t, nothing later. The harness \
re-runs your function on history cut short at several days, some of them drawn at random inside \
every period that is scored, and rejects the run if any past value changes. Every such call is \
made in a process of its own, so nothing a call leaves behind is there for the next. Use \
positive shifts and rolling or expanding windows per ticker \
(`prices["close"].groupby(level="ticker")`); never statistics over the whole history. \
Same-day cross-sectional operations (`.groupby(level="date")`, ranks, z-scores) are fine.
- No price or volume levels. The prices are adjusted backwards: every split and dividend scales \
down all of a stock's earlier prices, and a split scales its earlier volume up. So how high a \
close stands on day t, or how many shares traded, depends on what happened to the stock after t, \
and using it is look-ahead that the truncation check cannot see. The harness re-runs your \
function on prices restated as if each ticker's shares had been split later (its prices times a \
constant, its volume divided by it) and rejects the run if the features change. The digits of a \
price are part of its level: whether a price falls on whole cents, or a volume is a whole number \
of shares, says whether a dividend or a split is still to come, so remainders, rounding and \
decimals of a price or a volume are rejected the same way. Use returns and \
ratios of a ticker's own prices or volumes (close / close.shift(n), high / low, volume over its \
rolling mean). close * volume, the dollars traded, is not changed by a split and may be used as \
a level, for liquidity or as a rough measure of size. Compute features in float64, the type \
the prices come in: float32 rounds a restated price in its seventh digit, so an honest \
feature worked out in it (a difference of long averages, a tensor) can be taken for one that \
moved. If a library needs float32, turn prices into returns or ratios first.
- No fixed calendar dates. Code that names a point in history (a date or year in a string, \
pd.Timestamp(2020, ...), .year) is rejected. Month, quarter, dayofweek and day are available, and \
so is anything measured relative to each row.
- Imports are limited to numpy, pandas, scipy, sklearn, lightgbm{
        ", torch" if installed("torch") else ""
    } and a few standard modules (math, random, copy, statistics, itertools, functools, \
collections, dataclasses, typing, warnings). No file, network or system access; no open, eval, \
exec, getattr. A name that begins with an underscore can be used on self only (self._net), not \
on a library or another object. No "...".format(...): write an f-string.
- Keep it deterministic and reasonably fast (there is a {cfg.train_timeout_s}-second limit per \
run, and a run fits the model {len(dev_periods)} time(s) for dev, on a longer window each time).

Models for train_model: {", ".join(MODEL_CHOICES)}.
- signal: no fitting, a weighted average of same-day z-scored features. Use it to test a single \
factor or a hand-weighted combination. params: weights (feature name to number), zscore. Since \
nothing is fitted, target and horizon do not change its scores; the same signal with another \
target or horizon is answered from the log as a repeat.
- linear, ridge, lasso, elasticnet: linear models on standardised features.
- lightgbm: small gradient-boosted trees. mlp: a small neural net. Its early stopping (on by \
default) trains on the early days of the fit window and watches the last tenth of them.
{custom_model_rules(session)}

The model is part of what you are here to find, like the features: the kind of learner, its \
size and shape, its loss, the label it is fitted to (target and horizon), how hard it is \
regularised. None of that is fixed in advance, and the built-in models are starting points, not \
the list to choose from. Keep one yardstick: a ridge on the same features. Returns are mostly \
noise and there are only a few thousand days, so a larger model has to show on dev that it gets \
more out of the same features than the ridge does, and an in-sample IC that pulls away from the \
dev IC means it is fitting noise. Change the features or the model in a step, not both, so that \
you know which of them made the difference.

The label is built by the harness, not by you: the return from the close of t+1 to the close of \
t+1+horizon (horizon 1 to {MAX_HORIZON} trading days, default {cfg.horizon}), optionally \
cross-sectionally demeaned or ranked.

# The periods, and what you get to see

- dev, {session.dev_start()} to {splits.dev_end}: every evaluate call scores here. It is the \
only window whose results you see, and it is walked through in {len(dev_periods)} period(s). At \
the start of each period the model is fitted again on everything before it, up to a gap that \
keeps the labels out of the period, and that model makes the scores of that period only:
{period_lines}
  So no score ever comes from a model that saw its own period, and a configuration is tested \
as it would be used: refitted as time moves on. What you choose is the recipe (features, model, \
settings); the harness does the refitting.{periods_note}
- validation, {splits.validation_start} to {splits.validation_end}: you never see a validation \
result. {shortlist_rule}
- test, from {splits.test_start}: sealed. It is opened once, by the human, after all of this. You \
cannot load it or score against it, and attempts are blocked and logged.

Do not look for ways around this. The dev score is there to steer by; what counts is whether the \
idea still works on periods you did not steer by.

# How runs are scored

{scoring_rules}

evaluate also gives the result of each period next to the baseline's, in how many periods the \
run was ahead, and what is left without its best period. Read them before the headline number. \
The periods are different markets, and an idea with a real mechanism behind it should not need \
one of them. A result carried by a single period is a fit to that period: treat it as refuted, \
not as something to tune. A period is short, though, so one lost period among several does not \
refute an idea either.

# Blending runs

Different models make different mistakes, and an average of several can be better than each of \
them. That only holds when the members differ: runs that work for different reasons (other \
features, another kind of model, another horizon) add more than variations of one model. \
evaluate gives each run's daily rank correlation with {alike_with}, \
which is the nearest thing you have to how alike two of them are.

blend takes a pool of {MIN_MEMBERS} to {MAX_MEMBERS} runs you have trained and gives back a new \
run, scored on dev like any other. The recipe is yours: the members; whether all are kept or \
the harness keeps the best top_k (select_by, max_correlation); the weights (equal, fit, or your \
own numbers); the scale the scores are put on (normalise); the smoothing of the result.

What is not yours:
- Whatever depends on results is settled by the harness, from the past only. Before each dev \
period it picks the top_k and fits the weights again, on the periods before that one. The first \
period has nothing before it and uses the whole pool with equal weights. For validation it uses \
all of dev. So a blend is tested the way a model is: as it would have been run.
- The plain mean of the pool (every member, the same weight) is the bar for a recipe. If a \
recipe's choices are not ahead of the plain mean on the last dev period, the run you get back \
is the plain mean. Simple averages are hard to beat, so expect that often.
- A blend has to be ahead of its best member, the one that did best on the earlier periods, on \
the last dev period. If it is not, it stays in the log and cannot be shortlisted.
- Every blend is a configuration: it costs a run and counts as a try. Trying recipe after \
recipe on one pool is a parameter sweep like any other. And you choose the pool knowing how \
each member did in every period, the last one included, which no check can take back. So make \
a few blends with a reason each, late in the session, from runs that hold up on their own. A \
blend cannot be a member of another blend.
{trade_rules}
# Hindsight is look-ahead too

You have read about these years: which companies and sectors rose, when the crashes and \
recoveries came. Using that is cheating as surely as reading future prices, and a result built on \
it is worthless on data from after your training. So the harness hides ticker names and rejects \
fixed dates, and beyond that the standard is yours to keep: propose only ideas a researcher could \
have justified before the dev period began, from mechanisms (risk, behaviour, liquidity, \
constraints) and not from memory of what happened next.
{recall_rules}{references_rules}
# Research discipline

- Change one thing at a time so you can tell what caused a difference.
- Every configuration you score on dev uses it up a little. The best of many tries is \
flattered by luck, so prefer ideas with a reason behind them over parameter sweeps, and be \
sceptical of small improvements. evaluate tells you how large a lead luck alone would produce \
for the number of tries so far, and gives a paired test of each run against the baseline: a \
lead with a t below about 1.6 is not a finding.
- Do not tune to the periods. Changing a setting until the weakest period looks better is the \
same overfitting as tuning to the headline number, one level down.
- A large gap between in-sample IC and dev IC means overfitting: simplify.
- If a run is rejected or fails, read the error, fix the cause, and try again. Rejected code that \
never trained does not use budget.
- If evaluate reports scores nearly identical to an existing run, you have rebuilt the same bet; \
move to a different idea.
- You have {cfg.max_runs} training runs and ${cfg.budget_usd:.2f} of model spend. Each tool \
result shows what is left. Spend runs on distinct ideas. Other trade rules for a model you \
already have come out of the same runs.
{keep_going_rules}
# Finishing

When the budget is used, or you conclude that more search would not help, write a closing note \
with write_research_log saying what worked, what did not, and what you would test next. Then \
reply with a short plain-text summary. The harness writes the ranked report from the log, so do \
not write a report file yourself."""


def kickoff_prompt(session: Session) -> str:
    cfg = session.config
    history = summarize(session.log, cfg.rank_by, limit=20, data_tag=session.data_tag())
    earlier = ""
    if cfg.recall and session.memory is not None:
        earlier = f"Earlier research, from the library (dev results only):\n{digest(session)}\n\n"
    search = f"{kickoff_note(session)}\n\n" if cfg.keep_going else ""
    return (
        f"Research goal: {cfg.goal}\n\n"
        f"Budget for this session: {cfg.max_runs} training runs and ${cfg.budget_usd:.2f}.\n\n"
        f"Research log so far:\n{history}\n\n"
        f"{search}"
        f"{earlier}"
        f"Start by calling load_data and reading the example strategy file ({BASELINE_FILE})"
        + (f" and the files in {EXAMPLES_FOLDER}/" if example_files() else "")
        + ", then begin the research loop."
    )
