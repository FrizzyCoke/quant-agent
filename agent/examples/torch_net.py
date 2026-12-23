"""Example of a `custom` model: a small neural net written in PyTorch.

Train it with model="custom". Everything about the net is yours to change: the
layers, the loss, the optimizer, how it stops. Settings read from params, all
optional: hidden (list of layer widths), dropout, lr, weight_decay, loss ("ic"
or "mse"), max_epochs, patience, days_per_batch, n_seeds, gap_days.

What to keep when you write your own:
- fit(X, y, days) is given plain arrays. days[i] is the number of the day row i
  belongs to, counted from 0 at the start of the block. Use it to group the rows
  of one day (the loss below is computed per day) and to hold out the LAST days
  for early stopping, never random rows.
- gap_days rows of days are left out between the days trained on and the days
  held out, so that no training label reaches into the held-out days. Keep it at
  least as long as the label horizon.
- predict(X) must score every row from that row alone (or, if it takes days,
  from the rows of the same day). A statistic over the whole block would use
  later days and is rejected as look-ahead.
- The harness seeds torch before each fit, and fits the model again before
  every period, so keep it small enough to train several times.
"""

import copy

import pandas as pd
import torch
from torch import nn


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    close = prices["close"].groupby(level="ticker")
    daily = close.pct_change()
    by_ticker = daily.groupby(level="ticker")
    spread = (prices["high"] / prices["low"] - 1).groupby(level="ticker")
    volume = prices["volume"].groupby(level="ticker")
    features = pd.DataFrame(
        {
            "mom_12_1": close.shift(21) / close.shift(252) - 1,
            "mom_6_1": close.shift(21) / close.shift(126) - 1,
            "rev_5": -(close.shift(0) / close.shift(5) - 1),
            "vol_63": by_ticker.rolling(63).std().droplevel(0),
            "range_21": spread.rolling(21).mean().droplevel(0),
            "volume_21_252": volume.rolling(21).mean().droplevel(0)
            / volume.rolling(252).mean().droplevel(0),
        },
        index=prices.index,
    )
    # Each day's values as ranks from -0.5 to 0.5: one scale for every feature,
    # and nothing for an outlier to pull on.
    return features.groupby(level="date").rank(pct=True) - 0.5


def day_ic(pred: torch.Tensor, target: torch.Tensor, day: torch.Tensor) -> torch.Tensor:
    """Mean over the days of the correlation, across that day's rows, of pred and target."""
    _, group = torch.unique(day, return_inverse=True)
    n = int(group.max()) + 1
    count = torch.zeros(n).index_add_(0, group, torch.ones_like(pred)).clamp(min=1)

    def centred(values: torch.Tensor) -> torch.Tensor:
        return values - (torch.zeros(n).index_add_(0, group, values) / count)[group]

    p, t = centred(pred), centred(target)
    cov = torch.zeros(n).index_add_(0, group, p * t)
    scale = torch.zeros(n).index_add_(0, group, p * p) * torch.zeros(n).index_add_(0, group, t * t)
    return (cov / scale.sqrt().clamp(min=1e-8)).mean()


class DayNet:
    def __init__(self, params: dict) -> None:
        self.hidden = [int(width) for width in params.get("hidden", [64, 32])]
        self.dropout = float(params.get("dropout", 0.3))
        self.lr = float(params.get("lr", 1e-3))
        self.weight_decay = float(params.get("weight_decay", 1e-4))
        self.loss = str(params.get("loss", "ic"))
        self.max_epochs = int(params.get("max_epochs", 20))
        self.patience = int(params.get("patience", 3))
        self.days_per_batch = int(params.get("days_per_batch", 16))
        self.n_seeds = int(params.get("n_seeds", 2))
        self.gap_days = int(params.get("gap_days", 21))
        self.nets: list = []

    def new_net(self, n_features: int) -> nn.Module:
        layers: list = []
        width = n_features
        for size in self.hidden:
            layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(self.dropout)]
            width = size
        return nn.Sequential(*layers, nn.Linear(width, 1))

    def fit(self, X, y, days):
        order = torch.argsort(torch.as_tensor(days), stable=True)
        x = torch.as_tensor(X, dtype=torch.float32)[order]
        target = torch.as_tensor(y, dtype=torch.float32)[order]
        day = torch.as_tensor(days)[order]
        n_days = int(day.max()) + 1
        # Rows of day d are first[d] .. first[d + 1] - 1.
        first = torch.searchsorted(day, torch.arange(n_days + 1))

        # The last tenth of the days is watched, not trained on, with a gap before it.
        n_hold = max(1, n_days // 10)
        n_train = n_days - n_hold - self.gap_days
        if n_train < 20:  # too short to hold anything out: train on all of it
            n_train, n_hold = n_days, 0
        held = slice(int(first[n_days - n_hold]), len(x)) if n_hold else None

        self.nets = []
        for seed in range(self.n_seeds):
            torch.manual_seed(seed)
            net = self.new_net(x.shape[1])
            optimizer = torch.optim.AdamW(
                net.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )
            best, best_score, stale = copy.deepcopy(net.state_dict()), -float("inf"), 0
            for _ in range(self.max_epochs):
                net.train()
                shuffled = torch.randperm(n_train)
                for start in range(0, n_train, self.days_per_batch):
                    picked = shuffled[start : start + self.days_per_batch].tolist()
                    rows = torch.cat(
                        [torch.arange(int(first[d]), int(first[d + 1])) for d in picked]
                    )
                    if len(rows) < 2:
                        continue
                    pred = net(x[rows]).squeeze(-1)
                    if self.loss == "mse":
                        loss = ((pred - target[rows]) ** 2).mean()
                    else:
                        loss = -day_ic(pred, target[rows], day[rows])
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                if held is None:
                    continue
                net.eval()
                with torch.no_grad():
                    score = float(day_ic(net(x[held]).squeeze(-1), target[held], day[held]))
                if score > best_score:
                    best, best_score, stale = copy.deepcopy(net.state_dict()), score, 0
                else:
                    stale += 1
                    if stale > self.patience:
                        break
            if held is not None:
                net.load_state_dict(best)
            net.eval()
            self.nets.append(net)
        return self

    def predict(self, X):
        x = torch.as_tensor(X, dtype=torch.float32)
        with torch.no_grad():
            # The seeds are averaged: an ensemble inside one model.
            return torch.stack([net(x).squeeze(-1) for net in self.nets]).mean(dim=0).numpy()


def build_model(params: dict) -> DayNet:
    return DayNet(params)
