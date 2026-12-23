"""Models the researcher writes itself: what they are told, what they may import, the examples."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from agent import modelspec, prompts, recall, runner
from agent.config import EXAMPLES_FOLDER, RESEARCH_TOOLS
from agent.prompts import kickoff_prompt, system_prompt
from agent.recall import MARK, example_files, prepare_sandbox
from agent.session import Session
from agent.strategy_check import OPTIONAL_IMPORTS, find_problems, imported_packages
from agent.training import RequestError, TrainRequest, load_predictions, train
from agent_tests.helpers import MOMENTUM, make_config, write_strategy

HAS_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is optional and not installed")


def request(session, source, name, **kwargs):
    kwargs.setdefault("model", "custom")
    kwargs.setdefault("hypothesis", "h")
    return TrainRequest(strategy_file=write_strategy(session, name, source), **kwargs)


# --- what a custom model is told about time ---------------------------------------
def test_day_numbers_count_the_days_of_a_block_from_zero():
    dates = pd.to_datetime(["2019-03-04", "2019-03-04", "2019-03-06", "2019-03-05", "2019-03-06"])
    index = pd.MultiIndex.from_arrays([dates, list("abacb")], names=["date", "ticker"])
    assert runner.day_numbers(index).tolist() == [0, 0, 2, 1, 2]
    # A later block starts at 0 again: the numbers do not say where in history it lies.
    later = pd.MultiIndex.from_arrays([dates + pd.Timedelta(days=900), list("abacb")])
    later.names = ["date", "ticker"]
    assert runner.day_numbers(later).tolist() == [0, 0, 2, 1, 2]


def test_days_are_given_only_to_a_method_that_asks_for_them():
    class Plain:
        def fit(self, X, y): ...

        def predict(self, X): ...

    class Asks:
        def fit(self, X, y, days): ...

        def predict(self, X, days=None): ...

    assert not runner.wants_days(Plain().fit) and not runner.wants_days(Plain().predict)
    assert runner.wants_days(Asks().fit) and runner.wants_days(Asks().predict)
    assert not runner.wants_days(len)  # no signature to read: asked for nothing


DAYS_MODEL = (
    MOMENTUM
    + """
import numpy as np

class Model:
    def fit(self, X, y, days):
        assert type(days) is np.ndarray and days.dtype == np.int64
        assert len(days) == len(X) == len(y)
        assert days.min() == 0 and np.all(np.diff(days) >= 0)
        self.fit_days = int(days.max()) + 1
        return self

    def predict(self, X, days):
        # Called once per day: every row it is handed belongs to one day, numbered 0.
        assert len(days) == len(X) and not days.any() and len(X) <= 12
        return X[:, 0] - X[:, 0].mean()

def build_model(params):
    return Model()
"""
)


def test_a_custom_model_gets_the_day_of_each_row_and_may_work_within_the_day(session):
    outcome = train(session, request(session, DAYS_MODEL, "days.py"))
    assert outcome.ok, outcome.message
    assert "passed" in outcome.record.train["lookahead_check"]
    scores = load_predictions(session, outcome.record.run_id, "dev").dropna()
    by_day = scores.groupby(level="date").mean()
    assert np.allclose(by_day.to_numpy(), 0.0, atol=1e-9)


RANDOM_MODEL = (
    MOMENTUM
    + """
import random
import numpy as np

class Model:
    def __init__(self):
        # Drawn without a seed of its own.
        self.weights = np.random.rand(2) + random.random()

    def fit(self, X, y):
        return self

    def predict(self, X):
        return X @ self.weights

def build_model(params):
    return Model()
"""
)


def test_an_unseeded_custom_model_gives_the_same_scores_twice(session):
    first = train(session, request(session, RANDOM_MODEL, "a.py", params={"try": 1}))
    second = train(session, request(session, RANDOM_MODEL, "a.py", params={"try": 2}))
    assert first.ok and second.ok, first.message + second.message
    assert first.record.run_id != second.record.run_id
    pd.testing.assert_series_equal(
        load_predictions(session, first.record.run_id, "dev"),
        load_predictions(session, second.record.run_id, "dev"),
    )


def test_seeding_covers_the_generators_a_model_may_draw_from():
    import random

    runner.seed_everything(7)
    drawn = (random.random(), float(np.random.rand()))
    runner.seed_everything(7)
    assert drawn == (random.random(), float(np.random.rand()))
    if HAS_TORCH:
        import torch

        runner.seed_everything(7)
        first = torch.rand(3)
        runner.seed_everything(7)
        assert torch.equal(first, torch.rand(3))


# --- what may be imported -----------------------------------------------------------
BODY = "def build_features(prices):\n    return prices\n"


@pytest.mark.parametrize(
    "snippet",
    [
        "import torch\ntorch.save({}, 'weights.pt')",
        "import torch\nstate = torch.load('weights.pt')",
        "import torch\nf = torch.jit.script(lambda x: x)",
        "import torch.jit",
        "from torch import jit",
        "from torch import serialization",
        "import torch\nnet = torch.compile(torch.nn.Linear(2, 1))",
        "import torch\nx = torch.from_file('prices.bin', size=10)",
        "import torch.onnx",
        "from torch.utils import cpp_extension",
        "import torch.utils.tensorboard",
        "import torch.distributed",
        "import torch\ntorch.ops.load_library('x.so')",
        "from torch import _C",
        "import torch\nnet = torch.hub.load('someone/models', 'net')",
        "from torch.autograd import profiler",
        # Ways to the same routines that do not name them (found in review).
        "import torch.overrides",
        "import torch\nfound = torch.overrides.get_ignored_functions()",
        "import torch\ntorch.storage._load_from_bytes(b'')",
        "import torch\nx = torch.zeros(2).untyped_storage()",
        "import typing, torch\nreader = typing.operator.attrgetter('from_file')(torch)",
        "import dataclasses\nsource = dataclasses.inspect.getsource",
        "import dataclasses\nmake = dataclasses.types.FunctionType",
        "import collections\nmodules = collections._sys.modules",
        "import random\nnames = random._os.listdir('.')",
        "from collections import _sys",
        "import torch._dynamo",
        "import torch\nprivate = torch._C",
        "from pandas import read_parquet",
        "from pandas import read_csv as harmless",
        (
            "import torch.utils.data\n"
            "loader = torch.utils.data.DataLoader([1], num_workers=1, "
            "multiprocessing_context='spawn')"
        ),
        "import torch\nctx = torch.multiprocessing.get_context('spawn')",
        "import torch\nnet = torch.nn.Linear(2, 1)\nnet.eval('1')",
        "import pandas as pd\ndef f(df):\n    return df.eval('a + b')",
    ],
)
def test_ways_from_pytorch_to_files_and_compilers_are_refused(snippet):
    assert find_problems(snippet + "\n" + BODY), snippet


@pytest.mark.parametrize(
    "snippet",
    [
        "import torch\nfrom torch import nn\nnet = nn.Linear(2, 1)\nnet.eval()",
        "import torch\nnet = torch.nn.Linear(2, 1)\nnet.load_state_dict(net.state_dict())",
        "import torch\nimport torch.nn.functional as F\nfrom torch.utils.data import DataLoader",
        "import copy\nimport random\nstate = copy.deepcopy({'a': random.random()})",
        # A model's own private attributes, and the modules of a net.
        (
            "import torch\n"
            "class Net(torch.nn.Module):\n"
            "    def __init__(self):\n"
            "        super().__init__()\n"
            "        self._layer = torch.nn.Linear(2, 1)\n"
            "    def forward(self, x):\n"
            "        for module in self.modules():\n"
            "            pass\n"
            "        return self._layer(x)\n"
            "    @classmethod\n"
            "    def make(cls):\n"
            "        return cls._default()\n"
        ),
    ],
)
def test_ordinary_pytorch_code_passes(snippet):
    assert find_problems(snippet + "\n" + BODY) == [], snippet


def test_a_private_name_is_allowed_on_self_only():
    ok = "class M:\n    def fit(self, X, y):\n        self._w = X.mean()\n        return self\n"
    assert find_problems(ok + BODY) == []
    other = "class M:\n    def fit(self, other):\n        return other._w\n"
    problems = find_problems(other + BODY)
    assert problems and "may only be used on self" in problems[0]


def test_the_packages_a_strategy_imports_are_found():
    source = "import torch.nn as nn\nfrom sklearn.linear_model import Ridge\nimport numpy\n" + BODY
    assert imported_packages(source) == {"torch", "sklearn", "numpy"}
    assert imported_packages("def broken(:") == set()


def test_a_strategy_that_needs_a_missing_package_is_turned_away_before_it_costs_a_run(
    session, monkeypatch
):
    monkeypatch.setattr(modelspec, "installed", lambda package: package != "torch")
    source = "import torch\n" + MOMENTUM + "\ndef build_model(params):\n    return None\n"
    with pytest.raises(RequestError, match="imports torch, which is not installed"):
        train(session, request(session, source, "net.py"))
    assert session.budget.runs_used == 0 and not session.log.runs()
    # A strategy that does not need it trains as before.
    assert train(session, request(session, MOMENTUM, "mom.py", model="ridge")).ok


# --- the example files ---------------------------------------------------------------
def test_every_example_passes_the_static_check():
    names = sorted(path.name for path in recall.EXAMPLES_SOURCE.glob("*.py"))
    assert names == ["torch_net.py", "two_models.py"]
    for path in recall.EXAMPLES_SOURCE.glob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert find_problems(source) == [], path.name
        assert "def build_model(params" in source and "def build_features(prices" in source


def example(name: str) -> str:
    return (recall.EXAMPLES_SOURCE / name).read_text(encoding="utf-8")


@pytest.fixture
def walked(tmp_path):
    """A session with three dev periods, so the examples are fitted three times."""
    return Session.create(make_config(tmp_path, start="2010-01-01"))


def test_the_example_without_pytorch_trains_and_passes_the_look_ahead_replay(walked):
    outcome = train(walked, request(walked, example("two_models.py"), "two_models.py"))
    assert outcome.ok, outcome.message
    info = outcome.record.train
    assert "passed" in info["lookahead_check"] and info["validation_fit"]["ok"]
    assert len(info["periods"]) == 3


@needs_torch
def test_the_pytorch_example_trains_inside_the_sandbox_and_can_be_repeated(walked):
    source = example("torch_net.py")
    small = {"max_epochs": 3, "n_seeds": 1, "hidden": [8]}
    first = train(walked, request(walked, source, "net.py", params=small))
    assert first.ok, first.message
    info = first.record.train
    assert "passed" in info["lookahead_check"] and info["validation_fit"]["ok"]
    scores = load_predictions(walked, first.record.run_id, "dev")
    assert scores.notna().mean() > 0.9 and scores.std() > 0
    # The same file and settings give the same scores: the harness seeds each fit.
    # ("tag" is a setting the example does not read; it makes this a new run.)
    again = train(walked, request(walked, source, "net.py", params={**small, "tag": 2}))
    assert again.ok and again.record.run_id != first.record.run_id, again.message
    pd.testing.assert_series_equal(
        scores, load_predictions(walked, again.record.run_id, "dev"), rtol=1e-4
    )


# --- what the researcher is given ---------------------------------------------------
def test_every_session_gets_the_examples_that_can_run_here(session, monkeypatch):
    written = prepare_sandbox(session)
    folder = session.config.sandbox_dir / EXAMPLES_FOLDER
    names = sorted(path.name for path in folder.glob("*.py"))
    assert (folder / MARK).is_file()
    assert names == [path.name for path in example_files()]
    assert "two_models.py" in names and ("torch_net.py" in names) == HAS_TORCH
    assert any(line.startswith(f"{EXAMPLES_FOLDER}/ (") for line in written)

    # Without PyTorch the example that needs it is left out, and the folder is rewritten.
    (folder / "two_models.py").write_text("# changed by the researcher\n")
    monkeypatch.setattr(modelspec, "installed", lambda package: package != "torch")
    prepare_sandbox(session)
    assert sorted(path.name for path in folder.glob("*.py")) == ["two_models.py"]
    assert "changed by the researcher" not in (folder / "two_models.py").read_text()


def test_a_folder_of_the_researchers_own_called_examples_is_kept(session):
    own = session.config.sandbox_dir / EXAMPLES_FOLDER
    own.mkdir(parents=True)
    (own / "mine.py").write_text("x = 1\n")
    prepare_sandbox(session)
    assert (session.config.sandbox_dir / f"{EXAMPLES_FOLDER}_own" / "mine.py").is_file()
    assert (own / MARK).is_file() and not (own / "mine.py").exists()


def test_the_prompt_opens_the_model_search_and_explains_blending(session, monkeypatch):
    prompt = system_prompt(session)
    assert "blend" in RESEARCH_TOOLS
    assert "The model is part of what you are here to find" in prompt
    assert "fit(X, y, days)" in prompt and "holds out the LAST days" in prompt
    assert "# Blending runs" in prompt
    assert "the run you get back is the plain mean" in prompt
    assert "cannot be shortlisted" in prompt and "counts as a try" in prompt
    assert f"{EXAMPLES_FOLDER}/two_models.py" in prompt
    assert f"{EXAMPLES_FOLDER}/" in kickoff_prompt(session)
    assert ("PyTorch is installed" in prompt) == HAS_TORCH
    assert (f"{EXAMPLES_FOLDER}/torch_net.py" in prompt) == HAS_TORCH

    monkeypatch.setattr(modelspec, "installed", lambda package: package != "torch")
    monkeypatch.setattr(prompts, "installed", lambda package: package != "torch")
    without = system_prompt(session)
    assert "PyTorch is not installed on this machine" in without
    assert "torch_net.py" not in without
    assert "numpy, pandas, scipy, sklearn, lightgbm and a few standard modules" in without
    if HAS_TORCH:
        assert "numpy, pandas, scipy, sklearn, lightgbm, torch and a few" in prompt
    assert OPTIONAL_IMPORTS == {"torch": "pip install torch"}
