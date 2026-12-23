"""Example of a `custom` model without PyTorch: a ridge and small trees, averaged.

Train it with model="custom". Settings read from params, all optional: alpha,
num_leaves, learning_rate, max_trees, gap_days.

It shows the two things a custom model has to get right here:
- Tuning itself on held-out data. The number of trees is chosen on the LAST
  tenth of the days of the window (days[i] is the day number of row i), with
  gap_days left out in between, and never on random rows: neighbouring rows
  share days and overlapping labels, so a random holdout tells the model its
  own answers.
- Putting two models on one scale. Each model's predictions are divided by a
  spread measured in fit and stored. predict is called once for each day, with
  the rows of that day only, so a spread measured there would be that one
  day's, a different scale every day.
"""

import lightgbm
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    close = prices["close"].groupby(level="ticker")
    daily = close.pct_change().groupby(level="ticker")
    features = pd.DataFrame(
        {
            "mom_12_1": close.shift(21) / close.shift(252) - 1,
            "mom_3_1": close.shift(21) / close.shift(63) - 1,
            "rev_5": -(close.shift(0) / close.shift(5) - 1),
            "vol_63": daily.rolling(63).std().droplevel(0),
        },
        index=prices.index,
    )
    return features.groupby(level="date").rank(pct=True) - 0.5


class RidgeAndTrees:
    def __init__(self, params: dict) -> None:
        self.alpha = float(params.get("alpha", 10.0))
        self.num_leaves = int(params.get("num_leaves", 7))
        self.learning_rate = float(params.get("learning_rate", 0.05))
        self.max_trees = int(params.get("max_trees", 200))
        self.gap_days = int(params.get("gap_days", 21))

    def trees(self, n: int):
        return lightgbm.LGBMRegressor(
            n_estimators=n,
            num_leaves=self.num_leaves,
            learning_rate=self.learning_rate,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=0,
            n_jobs=1,
            verbose=-1,
        )

    def fit(self, X, y, days):
        n_days = int(days.max()) + 1
        n_hold = max(1, n_days // 10)
        early = days < n_days - n_hold - self.gap_days
        late = days >= n_days - n_hold
        n_trees = self.max_trees
        if early.sum() >= 200 and late.sum() >= 20:
            # How many trees: watched on the last days, which are not trained on.
            trial = self.trees(self.max_trees).fit(
                X[early],
                y[early],
                eval_set=[(X[late], y[late])],
                callbacks=[lightgbm.early_stopping(20, verbose=False)],
            )
            n_trees = max(10, int(trial.best_iteration_ or self.max_trees))
        # Then both models are fitted on the whole window.
        self.ridge = Ridge(alpha=self.alpha).fit(X, y)
        self.boosted = self.trees(n_trees).fit(X, y)
        self.spread = [
            float(np.std(model.predict(X))) or 1.0 for model in (self.ridge, self.boosted)
        ]
        return self

    def predict(self, X):
        parts = [
            model.predict(X) / spread
            for model, spread in zip((self.ridge, self.boosted), self.spread, strict=True)
        ]
        return np.mean(parts, axis=0)


def build_model(params: dict) -> RidgeAndTrees:
    return RidgeAndTrees(params)
