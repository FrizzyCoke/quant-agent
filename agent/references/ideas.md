# Reading list: published price-and-volume ideas

Given to the researcher when a session is started with `--references`. It is a
list of mechanisms to test, not of things that work. Every idea here can be
built from daily open, high, low, close and volume. Nothing in this file says
how any of them did in the periods you are scored on.

## How much to expect

- Published effects shrink. Across 97 published predictors, returns were about a
  quarter lower just after the original sample ended and more than half lower
  after publication (McLean and Pontiff 2016).
- With hundreds of signals tried in the literature, a t-statistic of 2 is weak
  evidence; 3 is the suggested bar (Harvey, Liu and Zhu 2016).
- Trading costs take most of what fast signals earn. Strategies that turn their
  book over more than about half a month rarely survive costs unless trades are
  slowed down (Novy-Marx and Velikov 2016). Here that means smoothing, and
  preferring the long end of the label horizon.
- Most of these effects were measured on thousands of stocks, small ones
  included, and are weaker among large, liquid stocks.
- One fact about this harness: scores become ranks with a fixed total position.
  Multiplying every score on a day by the same number changes nothing, so a
  signal cannot scale its own exposure up or down. A market state can only
  change which signal is trusted, through interactions or a blend.

## Part 1: published before the last dev period began (before 2017)

A researcher could have known these, and the reason behind each, before the
last dev period. Dev now reaches back to 2011, so the papers dated 2011 to
2016 were written on samples that reach into your earliest dev periods. For
those, the dev periods after the year of publication are the fair test: look
at the per-period results, and give little weight to an idea that only holds
in the periods before it was published.

| Idea | Mechanism, and how to build it | Published | What to watch |
|---|---|---|---|
| Momentum, 12-1 | Past year's return, skipping the last month. Investors react slowly to news. This is the baseline. | Jegadeesh and Titman 1993 | Crowded and well known. |
| Residual momentum | Momentum of the part of a stock's return its market exposure does not explain: remove beta times the market return (a trailing regression on the average of the tradable stocks), then sum the residuals over 12-1 months and divide by their volatility. Steadier than plain momentum because it carries less of a bet on the market's direction. | Gutierrez and Prinsky 2007; Blitz, Huij and Martens 2011 | Needs a long window for beta. A direct upgrade of the baseline, so expect it to move with it. |
| Intermediate-horizon momentum | The return from 12 to 7 months ago predicts better than the return from 6 to 2 months ago. | Novy-Marx 2012 | A split of the baseline's window, not a new source. |
| Nearness to the 52-week high | Price divided by its highest price of the past year. Investors anchor on the high and are slow to bid through it. | George and Hwang 2004 | Close relative of momentum. Use adjusted prices on both sides. |
| Momentum and the state of the market | Momentum earns more after the market has risen, and loses badly when a fallen, volatile market rebounds. The risk of momentum is forecastable from its own recent volatility. | Cooper, Gutierrez and Hameed 2004; Barroso and Santa-Clara 2015; Daniel and Moskowitz 2016 | The harness cannot scale exposure (see above). Use the trailing market return and market volatility as features that interact with momentum, in a small tree model or a hand-made switch. |
| Short-term reversal | Last week's or last month's losers bounce back: buyers and sellers who need to trade move prices too far, and the price recovers. Stronger when the stock's return is measured against the market or similar stocks. | Jegadeesh 1990; Lehmann 1990; Da, Liu and Schaumburg 2014 | Very high turnover. Mostly a small, illiquid-stock effect, and little is left after costs (Avramov, Chordia and Goyal 2006). Only worth testing smoothed, or as one input among slower ones. |
| Unusual volume | A stock whose volume over a day or a week is high against its own recent average tends to rise over the following month: the attention brings in new holders. Separately, past volume changes how long momentum lasts. | Gervais, Kaniel and Mingelgrin 2001; Lee and Swaminathan 2000 | There are no shares outstanding in the data, so measure volume against the ticker's own trailing average, never against other tickers. |
| Low risk | Stocks with low volatility, low beta, or no recent extreme daily gain have earned more than their risk suggests, because investors who cannot borrow overpay for risky stocks and for lottery-like ones. | Ang, Hodrick, Xing and Zhang 2006; Bali, Cakici and Whitelaw 2011; Frazzini and Pedersen 2014 | In a dollar-neutral book, long calm stocks and short wild ones is a large bet against the market. Remove beta from the score, or use these as conditioning features. |
| Illiquidity | Stocks that move a lot per dollar traded (absolute return divided by dollar volume) earn a premium for being hard to trade. | Amihud 2002 | Small-stock effect. Among the most traded stocks there is little spread in liquidity to rank on. |
| Same-month seasonality | A stock tends to repeat its relative performance of the same calendar month in earlier years. | Heston and Sadka 2008 | Needs several years of history per ticker. Build it from lags of whole years, not from named dates. |
| Long-term reversal | Losers of the past three to five years outperform. | De Bondt and Thaler 1985 | Weak among large stocks, and partly the mirror image of value, which needs data that is not here. |
| Volatility from the daily range | Estimates that use the high, low, open and close of each day are far less noisy than those from closing prices alone. | Parkinson 1980; Garman and Klass 1980; Yang and Zhang 2000 | A better risk feature for scaling or conditioning other signals, not a signal by itself. |

## Part 2: published after the last dev period began (2017 or later)

The samples behind these overlap all the periods you are scored on, so they
carry hindsight. A dev result that agrees with one of them is weaker evidence than
it looks. They are listed so that the mechanism can be judged on its merits.

| Idea | Mechanism, and how to build it | Published | What to watch |
|---|---|---|---|
| Overnight and intraday returns apart | Split each day's return into close-to-open and open-to-close. Each part tends to persist in itself and to reverse in the other, as if different investors trade at the open and during the day. | Lou, Polk and Skouras 2019 | The referee trades close to close, so the pure overnight trade is not available. Check that adjusted opens are sane before relying on them. |
| Short-term momentum in heavily traded stocks | Last month's return continues when the stock's trading was unusually heavy and reverses when it was light. | Medhat and Schmeling 2022 | Volume must be measured against the ticker's own average. Fast, so smooth it. |
| A composite of short-term signals | Reversal, short-term momentum, short-term risk and seasonality each lose to costs alone, and do better combined and traded slowly. | Blitz and co-authors 2023 | Only as a composite with heavy smoothing. |
| Longer targets for fitted models | Models trained on one-month returns lost their edge to turnover, and models trained on longer returns kept more after costs. | Blitz, Hanauer, Hoogteijling and Howard 2023 | Supports a 21-day label and smoothing over a short label. |
| What machine learning finds in price data | Trees and neural nets rank momentum, liquidity and volatility features highest. Their profits sit mostly in small, hard-to-trade stocks and fall sharply after costs. | Gu, Kelly and Xiu 2020; Avramov, Cheng and Metzker 2023 | A larger model is not the missing ingredient. |
