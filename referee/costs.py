"""What a trade costs, stock by stock.

A flat rate treats a share of the most traded company and a share of the
1,500th alike. They are not alike: the less a stock is traded, the wider the
gap between the price buyers offer and the price sellers ask (the bid-ask
spread), and whoever trades at once pays half of that gap. With a stock list
that reaches down to smaller companies, the cost of a trade therefore depends
on the stock:

    cost in bps = BASE_BPS + min(SPREAD_CAP_BPS,
                                 SPREAD_AT_REFERENCE_BPS
                                 * sqrt(REFERENCE_DOLLAR_VOLUME / dollar volume))

(1 bp = 0.01% of the dollars traded.)

* ``BASE_BPS`` is the flat rate the referee has always charged. It stands for
  everything that does not depend on the stock: commission, and the price
  moving between the decision and the trade.
* The second term is half the bid-ask spread, estimated from how much the
  stock is traded. "Dollar volume" is the ``dollar_volume`` column of the price
  cache: the median dollars traded per day over the year before the last month
  end, the same number the stock list is ranked on. It is fixed for the month
  and uses only earlier data, so the cost of a trade is known before the
  trade.

Where the numbers come from. The SEC's study of small-company liquidity
(https://www.sec.gov/marketstructure/research/small_cap_liquidity.pdf, data
of 2013) gives the median daily dollar volume and the median effective spread
of stocks by size. Half of that spread, for stocks priced above $10:

    dollars traded a day     half the spread     this rule (spread part)
    about $15 million        2 to 3 bps          2.6 bps
    about $5.5 million       3.5 to 5 bps        4.3 bps
    about $2 million         5 to 10 bps         7.1 bps
    about $650,000           9 to 18 bps         12 bps
    about $180,000           22 to 32 bps        24 bps
    about $15,000            50 to 60 bps        50 bps (the cap)

So the spread falls with the square root of the dollar volume, which is also
what market-microstructure theory expects, and 10 bps at $1 million a day
fits the table.

What the rule leaves out, so nobody reads more into it than is there:

* It is a rule fitted to one year of published medians, not a measurement of
  each stock's spread. Spreads widen in a panic (2008, March 2020) and are
  wider for stocks priced under about $5; neither is modelled.
* It assumes orders that are small next to what the stock trades in a day, as
  in a personal account, so there is no term for moving the price with one's
  own order.
* A broker's minimum fee per order is not in it. On very small orders that
  minimum can be the largest cost of all.

A cache with a fixed stock list (Yahoo, the demo data) has no ``dollar_volume``
column, and neither has a Sharadar cache built before the column existed.
``cost_table`` returns None for them, and the referee charges the flat
``BASE_BPS``, as it always has.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from data import store
from referee.engine import DEFAULT_COST_BPS

# --- locked settings ---------------------------------------------------------
BASE_BPS = DEFAULT_COST_BPS  # charged on every trade, whatever the stock
REFERENCE_DOLLAR_VOLUME = 1_000_000.0  # dollars traded a day at which ...
SPREAD_AT_REFERENCE_BPS = 10.0  # ... half the spread is this many bps
SPREAD_CAP_BPS = 50.0  # half the spread is never taken to be more than this
# A stock whose dollar volume is not known pays the most a stock can pay. That
# is rare: a month after the stock was suspended or hardly traded, or a zero.
MAX_BPS = BASE_BPS + SPREAD_CAP_BPS


def describe() -> str:
    """The rule in one sentence, for whoever reads a result scored with it."""
    return (
        f"every trade pays {BASE_BPS:g} bps of the dollars traded plus half the stock's "
        "bid-ask spread, estimated from how much the stock is traded as "
        f"{SPREAD_AT_REFERENCE_BPS:g} bps x sqrt(${REFERENCE_DOLLAR_VOLUME / 1e6:g} million / "
        f"dollar_volume) and at most {SPREAD_CAP_BPS:g} bps (1 bp = 0.01%)"
    )


def cost_bps(dollar_volume):
    """The cost in bps of trading a dollar of a stock with this daily dollar volume.

    Takes a number, an array, a Series or a DataFrame and returns the same
    shape. Missing, zero and negative volumes give ``MAX_BPS``.
    """
    volume = np.asarray(dollar_volume, dtype="float64")
    known = np.isfinite(volume) & (volume > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = SPREAD_AT_REFERENCE_BPS * np.sqrt(
            REFERENCE_DOLLAR_VOLUME / np.where(known, volume, np.nan)
        )
    cost = BASE_BPS + np.where(known, np.minimum(spread, SPREAD_CAP_BPS), SPREAD_CAP_BPS)
    if isinstance(dollar_volume, pd.DataFrame):
        return pd.DataFrame(cost, index=dollar_volume.index, columns=dollar_volume.columns)
    if isinstance(dollar_volume, pd.Series):
        return pd.Series(cost, index=dollar_volume.index, name="cost_bps")
    return float(cost) if cost.ndim == 0 else cost


def cost_table(prices: pd.DataFrame) -> pd.DataFrame | None:
    """The cost of trading each ticker on each day, in bps: a date x ticker table.

    ``prices`` is the long table of ``data.loader.load_prices``. None when it
    has no ``dollar_volume`` column: the referee then charges the flat rate.

    The entry for (t, ticker) is what a trade made for a prediction dated t
    pays. A ticker without a row on a day (it had not come into view yet, or
    it has stopped trading and a position in it is being closed) pays the
    cost of its last row before, or ``MAX_BPS`` if it has none. Nothing here
    looks forward: an entry depends on rows dated t or earlier, and those
    hold a volume that was fixed at the month end before.
    """
    if store.DOLLAR_VOLUME_COLUMN not in prices.columns:
        return None
    volume = prices[store.DOLLAR_VOLUME_COLUMN].unstack("ticker")
    has_row = prices["close"].notna().unstack("ticker", fill_value=False)
    cost = cost_bps(volume)
    # Only days without a row are filled from the row before. A row whose
    # volume is unknown keeps the highest cost: that is what is known of it.
    return cost.where(has_row).ffill().fillna(MAX_BPS)
