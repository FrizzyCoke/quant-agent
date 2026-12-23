"""The regular calendar of the US stock exchanges: trading days and closing times.

Daily predictions (``agent/predict.py``) are dated by the last close they
use and are traded at the close of the next trading day. Whether a prediction
was written down in time is a question about that close: which day it falls
on, and at what hour. This module answers both from the exchanges' published
rules, with no data and no network:

* closed on Saturdays and Sundays and on ten holidays: New Year's Day, Martin
  Luther King Jr. Day, Washington's Birthday, Good Friday, Memorial Day,
  Juneteenth (from 2022), Independence Day, Labor Day, Thanksgiving and
  Christmas. A holiday on a Sunday is kept on the Monday, one on a Saturday
  on the Friday before, except New Year's Day, which is not moved back into
  the old year;
* the close is at 16:00 New York time, and at 13:00 on the day after
  Thanksgiving, on Christmas Eve, and on 3 July when the fourth is a weekday.

What it cannot know is a day the exchanges close out of turn (a day of
mourning, a storm). On such a day this calendar expects a close that does not
come, so a prediction is asked to be saved earlier than it had to be. The
error is always on that side.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)

EXCHANGE_ZONE = ZoneInfo("America/New_York")
CLOSE = time(16, 0)
EARLY_CLOSE = time(13, 0)


class _ExchangeHolidays(AbstractHolidayCalendar):
    rules = [  # noqa: RUF012 - the way pandas calendars are declared
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-06-19", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


@lru_cache(maxsize=64)
def _holidays(year: int) -> frozenset[date]:
    found = _ExchangeHolidays().holidays(start=f"{year}-01-01", end=f"{year}-12-31")
    return frozenset(day.date() for day in found)


def _as_date(day) -> date:
    return pd.Timestamp(day).date()


def is_trading_day(day) -> bool:
    """Whether the exchanges are open on ``day`` by their regular calendar."""
    day = _as_date(day)
    return day.weekday() < 5 and day not in _holidays(day.year)


def next_trading_day(day) -> date:
    """The first trading day after ``day``."""
    day = _as_date(day) + timedelta(days=1)
    while not is_trading_day(day):
        day += timedelta(days=1)
    return day


def closes_early(day) -> bool:
    """Whether ``day`` is one of the trading days that end at 13:00 New York time."""
    day = _as_date(day)
    if not is_trading_day(day):
        return False
    if (day.month, day.day) == (12, 24):
        return True
    if (day.month, day.day) == (7, 3):
        return date(day.year, 7, 4).weekday() < 5
    # The day after Thanksgiving, which is the fourth Thursday of November.
    return day.month == 11 and day.weekday() == 4 and 23 <= day.day <= 29


def close_utc(day) -> datetime:
    """The moment the exchanges close on trading day ``day``, in UTC."""
    day = _as_date(day)
    if not is_trading_day(day):
        raise ValueError(f"{day} is not a trading day")
    local = datetime.combine(day, EARLY_CLOSE if closes_early(day) else CLOSE, EXCHANGE_ZONE)
    return local.astimezone(timezone.utc)
