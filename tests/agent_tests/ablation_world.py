"""A made-up price cache for the ablation tests: one input that helps, the rest noise.

The prices are the demo's. Beside them:

* company financials with ``revenue``, which says something true about the
  return a score of that day earns (planted here, by construction), and
  ``netinc``, which is noise;
* company events with noise for ``filings_90d`` and ``insider_buyers_90d``,
  and a ``sector`` and ``industry`` that no strategy below reads;
* announcement scores with noise for ``earn_text_tone``.

So a model that uses them all leans on the financials and on nothing else,
and an ablation has to say exactly that.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from agent.demo_data import make_demo_prices
from data import store

# How strongly ``revenue`` goes with the return its day's score earns. Enough
# to be found on forty tickers, far too little to trip the referee's alarms.
STRENGTH = 0.03

USES_EVERYTHING = '''"""Momentum, and a column or two from every group of inputs but the sectors."""
import pandas as pd


def build_features(prices):
    close = prices["close"].groupby(level="ticker")
    out = pd.DataFrame(index=prices.index)
    out["mom_12_1"] = close.shift(21) / close.shift(252) - 1
    out["revenue"] = prices["revenue"]
    out["netinc"] = prices["netinc"]
    out["filings"] = prices["filings_90d"]
    out["insiders"] = prices["insider_buyers_90d"]
    out["tone"] = prices["earn_text_tone"]
    return out
'''

# A model that picks its inputs: it keeps the one feature that went best with
# the label where it was fitted, and never looks at the other.
PICKS_ONE = '''"""Revenue or filings, whichever went best with the label in the fit window."""
import numpy as np
import pandas as pd


def build_features(prices):
    out = pd.DataFrame(index=prices.index)
    out["revenue"] = prices["revenue"]
    out["filings"] = prices["filings_90d"]
    return out


class Pick:
    def fit(self, X, y):
        X = np.nan_to_num(X)
        went = [float(np.corrcoef(X[:, j], y)[0, 1]) for j in range(X.shape[1])]
        self.j = int(np.argmax(np.abs(went)))
        self.sign = 1.0 if went[self.j] >= 0 else -1.0
        return self

    def predict(self, X):
        return self.sign * np.nan_to_num(X[:, self.j])


def build_model(params):
    return Pick()
'''

# The financials read only as whole-market figures of a day, which a scramble keeps.
MARKET_WIDE = '''"""Momentum, scaled by how the whole market's revenue stands that day."""
import pandas as pd


def build_features(prices):
    close = prices["close"].groupby(level="ticker")
    days = prices.index.get_level_values("date")
    mom = close.shift(21) / close.shift(126) - 1
    high = (prices["revenue"] > 0).groupby(days).transform("mean")
    wide = prices["revenue"].groupby(days).transform("std")
    return pd.DataFrame({"mom": mom, "mom_high": mom * high, "mom_wide": mom * wide})
'''

PRICES_ONLY = '''"""Two lookbacks of momentum: no column from any group."""
import pandas as pd


def build_features(prices):
    close = prices["close"].groupby(level="ticker")
    return pd.DataFrame(
        {
            "m12": close.shift(21) / close.shift(252) - 1,
            "m6": close.shift(21) / close.shift(126) - 1,
        }
    )
'''


def _noise(rng: np.random.Generator, like: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(rng.standard_normal(like.shape), index=like.index, columns=like.columns)


def write_world(directory: Path, n_tickers: int = 40, seed: int = 11, second: float = 0.0) -> Path:
    """Write the cache to ``directory`` (once) and return it.

    With ``second``, the events column ``filings_90d`` also says something
    true about the same return, that much (weaker than ``revenue``): two
    groups that can stand in for each other.
    """
    directory = Path(directory)
    if (directory / store.PRICES_FILE).exists():
        return directory
    prices = make_demo_prices(n_tickers)
    rng = np.random.default_rng(seed)
    close = prices["close"].unstack("ticker")
    # What a score dated t earns: the return from the close of t+1 to the close of t+2.
    earned = close.shift(-2) / close.shift(-1) - 1
    spread = earned.sub(earned.mean(axis=1), axis=0).div(earned.std(axis=1), axis=0)
    told = STRENGTH * spread.fillna(0.0) + np.sqrt(1 - STRENGTH**2) * _noise(rng, close)

    def long(wide: pd.DataFrame) -> pd.Series:
        return wide.stack(future_stack=True).reindex(prices.index)

    sector = pd.Series(rng.integers(0, 4, size=close.shape[1]), index=close.columns)
    by_ticker = prices.index.get_level_values("ticker")
    financials = pd.DataFrame(
        {"revenue": long(told), "netinc": long(_noise(rng, close))}, index=prices.index
    )
    also = second * spread.fillna(0.0) + np.sqrt(1 - second**2) * _noise(rng, close)
    events = pd.DataFrame(
        {
            "filings_90d": long(also),
            "insider_buyers_90d": long(_noise(rng, close)),
            "sector": sector.reindex(by_ticker).to_numpy(dtype="float64"),
            "industry": (sector * 2).reindex(by_ticker).to_numpy(dtype="float64"),
        },
        index=prices.index,
    )
    announcements = pd.DataFrame({"earn_text_tone": long(_noise(rng, close))}, index=prices.index)
    store.save_prices(prices, directory)
    store.save_fundamentals(financials.astype("float64"), directory)
    store.save_events(events.astype("float64"), directory)
    store.save_announcements(announcements.astype("float64"), directory)
    return directory
