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
    ],
)
def test_dangerous_constructs_are_rejected(snippet):
    problems = find_problems(snippet + "\n" + BODY)
    assert problems, f"expected a rejection for: {snippet}"
    with pytest.raises(StrategyError):
        check_source(snippet + "\n" + BODY)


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
