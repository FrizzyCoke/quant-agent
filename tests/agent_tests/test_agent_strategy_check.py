import pytest

from agent.strategy_check import StrategyError, check_source, find_problems

GOOD = """
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


class Shrunk(Ridge):
    def __init__(self, alpha=1.0):
        super().__init__(alpha=alpha)


def build_model(params):
    return Shrunk(alpha=params.get("alpha", 1.0))


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    close = prices["close"].groupby(level="ticker")
    vol = close.pct_change().groupby(level="ticker").rolling(20).std().droplevel(0)
    mom = close.shift(21) / close.shift(252) - 1
    rank = mom.groupby(level="date").rank(pct=True)
    return pd.DataFrame({"mom": mom, "rank": rank, "vol": np.log1p(vol)})
"""


def test_reasonable_strategy_passes():
    assert find_problems(GOOD) == []
    check_source(GOOD)


BODY = "def build_features(prices):\n    return prices\n"


@pytest.mark.parametrize(
    "snippet",
    [
        "import os",
        "import subprocess",
        "import requests",
        "import socket",
        "from pathlib import Path",
        "import pandas.io.common",
        "from pandas import io",
        "import numpy.ctypeslib",
        "from sklearn import datasets",
        "from sklearn.datasets import fetch_california_housing",
        "from . import something",
        "from numpy import *",
        "import data.loader",
        "from referee.evaluate import evaluate",
        "import pickle",
        "import joblib",
        "x = open('/etc/passwd').read()",
        "x = eval('1+1')",
        "exec('import os')",
        "m = __import__('os')",
        "g = globals()",
        "f = getattr(prices, 'to_csv')",
        "import pandas as pd\nx = pd.read_parquet('data/cache/prices.parquet')",
        "import pandas as pd\nx = pd.read_csv('http://example.com/x.csv')",
        "import numpy as np\nx = np.load('x.npy')",
        "import pandas as pd\npd.DataFrame().to_csv('/tmp/x.csv')",
        "import pandas as pd\npd.DataFrame().to_pickle('/tmp/x.pkl')",
        "import pandas as pd\nx = pd.io.common.os.system('ls')",
        "x = ().__class__.__bases__[0].__subclasses__()",
        "x = build_features.__globals__",
        "import numpy as np\nx = np.__builtins__",
        "import pandas as pd\nx = pd.eval('1+1')",
        "import numpy as np\nx = np.memmap('f', mode='r')",
        "import pandas as pd\nx = pd.DataFrame().query('@pd.read_csv(\"/etc/hosts\")')",
        "import numpy as np\nnp.savetxt('/tmp/x.txt', np.zeros(3))",
        # Ways to a file that the list of names missed until they were tried.
        "import numpy as np\nx = np.lib.npyio.DataSource(None).open('/proc/self/status')",
        "import numpy as np\nx = np.lib.npyio.NpzFile('/tmp/x.npz')",
        "import pandas as pd\npd.DataFrame().to_string(buf='/tmp/x.txt')",
        "import pandas as pd\nx = pd.DataFrame().to_string()",
    ],
)
def test_dangerous_constructs_are_rejected(snippet):
    problems = find_problems(snippet + "\n" + BODY)
    assert problems, f"expected a rejection for: {snippet}"
    with pytest.raises(StrategyError):
        check_source(snippet + "\n" + BODY)


# Ways from a strategy file to the harness's own variables, or to text run as
# code, that the check let through until they were tried (see also
# test_agent_guards.py, where the first is run for real).
WALKS_THE_STACK = """
def build_features(prices):
    def walk():
        yield me.gi_frame.f_back
    me = walk()
    frame = next(me)
    found = {}
    while frame is not None:
        found.update(frame.f_locals)
        frame = frame.f_back
    return prices[["close"]] * len(found["real_ticker"])
"""


@pytest.mark.parametrize(
    ("snippet", "refused"),
    [
        (WALKS_THE_STACK, ".gi_frame"),
        (WALKS_THE_STACK, ".f_back"),
        (WALKS_THE_STACK, ".f_locals"),
        ("async def later():\n    pass\nx = later().cr_frame", ".cr_frame"),
        ("x = (i for i in [1]).gi_code", ".gi_code"),
        ("def f(frame):\n    return frame.f_globals, frame.f_builtins", ".f_globals"),
        ("def f(trace):\n    return trace.tb_next.tb_frame", ".tb_frame"),
        # A template names its attributes in text, dunders included.
        ('x = "{0.__traceback__.tb_frame.f_locals}".format(ValueError())', ".format"),
        ('x = ("{0." + "__" + "class" + "__}").format(1)', ".format"),
        ('x = "{a.__class__}".format_map({"a": 1})', ".format_map"),
        ("x = str.format", ".format"),
        # An annotation written as text is evaluated, with the real builtins.
        (
            "import typing\nclass A:\n    x: \"__import__('os')\"\ny = typing.get_type_hints(A)",
            ".get_type_hints",
        ),
        ("from typing import get_type_hints", "importing 'get_type_hints'"),
        ("import typing\nx = typing.ForwardRef('1')", ".ForwardRef"),
        ("import functools\nf = functools.singledispatch(len)", ".singledispatch"),
        ("from functools import singledispatch", "importing 'singledispatch'"),
    ],
)
def test_ways_up_the_call_stack_and_text_run_as_code_are_rejected(snippet, refused):
    problems = find_problems(snippet + "\n" + BODY)
    assert any(refused in problem for problem in problems), problems
    with pytest.raises(StrategyError):
        check_source(snippet + "\n" + BODY)


@pytest.mark.parametrize(
    "snippet",
    [
        'name = f"mom_{21}_{252:03d}"',
        'name = "mom_%d" % 21',
        "text = format(0.5, '.2f')",
        "def gen():\n    yield 1\nx = sum(gen())",
        "from typing import Any, Optional\nx: Optional[Any] = None",
        "import functools\nf = functools.partial(max, 0)\ng = functools.reduce(max, [1, 2])",
        "import functools\n@functools.lru_cache\ndef f(n):\n    return n",
        # The open price is a column like any other, however it is spelt: only
        # the function open is refused.
        "def gap(prices):\n    return prices.open / prices['open'].shift(1) - 1",
        "def gap(prices):\n    return prices['close'] / prices.open - 1",
    ],
)
def test_what_honest_code_uses_instead_still_passes(snippet):
    assert find_problems(snippet + "\n" + BODY) == []


def test_the_message_about_a_template_says_what_to_write_instead():
    (problem,) = find_problems('x = "{}_{}".format(1, 2)\n' + BODY)
    assert "line 1: use of '.format' is not allowed" in problem and "f-string" in problem


def test_missing_build_features_is_rejected():
    assert any("build_features" in p for p in find_problems("x = 1\n"))


def test_syntax_error_is_reported_not_raised():
    problems = find_problems("def build_features(prices:\n")
    assert problems and "syntax error" in problems[0]


def test_oversized_file_is_rejected():
    assert find_problems("# " + "x" * 200_000 + "\n" + BODY)


def test_nested_build_features_does_not_count():
    source = "def outer():\n    def build_features(prices):\n        return prices\n"
    assert any("build_features" in p for p in find_problems(source))


# --- fixed dates: the LLM knows what happened after any date it can name ---


@pytest.mark.parametrize(
    "snippet",
    [
        "crash = '2020-02-20'",
        "x = prices.loc['2020':]",
        "x = prices.loc['2008-09':'2009-03']",
        "x = prices[prices.index.get_level_values('date') > '20/02/2020']",
        "label = 'covid 2020Q1'",
        "x = b'2020-03-23'",
        "x = f'{1}-2021-01-04'",
        "x = prices.loc[f'{2020}-02-20':]",
        "import pandas as pd\nstart = pd.Timestamp(2020, 2, 20)",
        "import pandas as pd\nstart = pd.Timestamp(year=2022, month=1, day=3)",
        "import pandas as pd\nstart = pd.to_datetime(20200220, format='%Y%m%d')",
        "import pandas as pd\ndays = pd.date_range(start=pd.Timestamp(2019, 1, 1), periods=5)",
        "import numpy as np\nstart = np.datetime64(2020, 'Y')",
        "year = prices.index.get_level_values('date').year",
        "week = prices.index.get_level_values('date').isocalendar()",
        "text = prices.index.get_level_values('date').strftime('%Y')",
        "n = prices.index.get_level_values('date').map(lambda d: d.toordinal())",
        "n = prices.index.get_level_values('date').asi8",
        "import pandas as pd\nstart = pd.Timestamp('2' + '020-02-20')",
        "import pandas as pd\nstart = pd.Timestamp(1582156800, unit='s')",
        "import pandas as pd\nstart = pd.to_datetime(1.5821568e18)",
        "import numpy as np\nstart = np.datetime64('20' + '20')",
        "periods = prices.index.get_level_values('date').to_period('A')",
        "n = prices.index.get_level_values('date').map(lambda d: d.timestamp())",
    ],
)
def test_fixed_dates_are_rejected(snippet):
    problems = find_problems(snippet + "\n" + BODY)
    assert problems, f"expected a rejection for: {snippet}"
    assert "point in history" in problems[-1]
    assert any(p.startswith("line ") for p in problems)
    with pytest.raises(StrategyError, match="point in history"):
        check_source(snippet + "\n" + BODY)


@pytest.mark.parametrize(
    "snippet",
    [
        '"""Momentum as in Jegadeesh and Titman (1993), tested here on 2010-2019."""',
        "# the 2020 crash is a comment and does nothing",
        "from sklearn.neural_network import MLPRegressor\nm = MLPRegressor(max_iter=2000)",
        "x = prices['close'].groupby(level='ticker').shift(2000)",
        "names = ['ret_252', 'vol_20', 'mom_12_1', 'rank_0.25']",
        "month = prices.index.get_level_values('date').month",
        "weekday = prices.index.get_level_values('date').dayofweek",
        "quarter = prices.index.get_level_values('date').quarter",
        "scale = 1900.5 + 2010.25",
        "x = prices['close'].groupby(level='ticker').rolling(1999).mean()",
        "label = 'window_2000d'",
        "text = '1,2000,3'",
        "n = 21\nname = f'mom_{n}_{252}'",
        "import pandas as pd\nd = pd.to_datetime(prices.index.get_level_values('date'))",
        "import pandas as pd\nd = pd.to_datetime(prices.index.levels[0], format='%Y-%m-%d')",
        "import pandas as pd\nstep = pd.date_range(prices.index[0][0], periods=5, freq='B')",
    ],
)
def test_ordinary_numbers_and_calendar_fields_are_allowed(snippet):
    assert find_problems(snippet + "\n" + BODY) == []


def test_a_function_docstring_may_mention_a_date_but_a_used_string_may_not():
    documented = (
        "def build_features(prices):\n"
        '    """Built after reading about the 2008 crisis."""\n'
        "    return prices\n"
    )
    assert find_problems(documented) == []
    used = "def build_features(prices):\n    cut = 'from 2008 on'\n    return prices\n"
    assert any("2008" in p for p in find_problems(used))


def test_the_date_help_is_given_once_however_many_dates_there_are():
    source = "a = '2020-01-01'\nb = '2021-01-01'\n" + BODY
    problems = find_problems(source)
    assert sum("point in history" in p for p in problems) == 1
    assert sum("names a fixed calendar date" in p for p in problems) == 2
