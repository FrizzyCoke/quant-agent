"""Score the baselines with the referee and print a table.

Run:  python -m baselines.run                 (validation split)
      python -m baselines.run --split dev
"""

from __future__ import annotations

import argparse
import json
import sys

from baselines.strategies import BASELINES, BUY_AND_HOLD
from data.loader import load_prices
from data.seal import SealedTestError
from data.universe import BENCHMARK, ETFS
from referee.engine import DEFAULT_COST_BPS, PER_STOCK_COSTS
from referee.evaluate import evaluate
from referee.splits import WINDOWS


def run_baselines(split: str = "validation", cost_bps: float | None = None) -> dict[str, dict]:
    """Evaluate every baseline on ``split``; returns {name: referee result}."""
    prices = load_prices(include_test=(split == "test"))
    # A ranking is made among stocks only: a bond or gold fund ranked with
    # them would turn the long-short book into a bet between asset classes.
    # The baselines that hold given weights keep every ticker.
    tickers = prices.index.get_level_values("ticker")
    stocks = prices[~tickers.isin(ETFS)]
    results = {}
    for name, (make_predictions, mode) in BASELINES.items():
        if name == BUY_AND_HOLD and BENCHMARK not in tickers:
            # A cache of stocks only (data/sharadar.py) has no index fund to hold.
            continue
        panel = stocks if mode == "long_short" else prices
        results[name] = evaluate(make_predictions(panel), split, mode=mode, cost_bps=cost_bps)
    return results


def format_table(results: dict[str, dict]) -> str:
    first = next(iter(results.values()))
    if first.get("cost_model") == PER_STOCK_COSTS:
        # Each strategy trades other stocks, so each paid another average rate.
        costs = "costs by stock, see referee/costs.py"
    else:
        costs = f"costs {first['cost_bps']:g} bps"
    header = (
        f"split: {first['split']}  ({first['start']} to {first['end']}, {first['n_days']} days, "
        f"{costs})"
    )
    columns = (
        f"{'strategy':<20}{'mode':<12}{'IC':>8}{'Sharpe':>8}{'CAGR':>9}{'MaxDD':>9}"
        f"{'Turnover':>10}  valid"
    )
    lines = [header, columns]
    for name, r in results.items():
        lines.append(
            f"{name:<20}{r['mode']:<12}{r['ic']:>8.3f}{r['sharpe']:>8.2f}{r['cagr']:>9.1%}"
            f"{r['max_drawdown']:>9.1%}{r['turnover']:>10.1f}  {r['valid']}"
        )
    for name, r in results.items():
        for note in r["flags"] + r["warnings"]:
            lines.append(f"  {name}: {note}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Score the baseline strategies.")
    parser.add_argument("--split", default="validation", choices=WINDOWS)
    parser.add_argument(
        "--cost-bps",
        type=float,
        default=None,
        help="one rate for every trade, in basis points (default: a rate per stock where the "
        f"cache says how much each is traded, else {DEFAULT_COST_BPS:g})",
    )
    parser.add_argument("--json", action="store_true", help="print the raw result dicts as JSON")
    args = parser.parse_args(argv)

    try:
        results = run_baselines(args.split, args.cost_bps)
    except (SealedTestError, FileNotFoundError) as error:
        print(error, file=sys.stderr)
        return 2
    print(json.dumps(results, indent=2) if args.json else format_table(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
