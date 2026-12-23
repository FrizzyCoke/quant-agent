"""Fixtures for the agent tests.

Every test here runs on simulated prices written to a temporary price cache,
through the real loader and the real referee.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from agent.config import AgentConfig
from agent.session import Session
from agent_tests.helpers import make_config
from data import store
from data.seal import UNSEAL_ENV_VAR

# The agent has its own dependency group. Without it (`pip install -e ".[dev]"`
# only), these tests are left out instead of failing on import.
AGENT_DEPENDENCIES = ("claude_agent_sdk", "anyio", "sklearn", "lightgbm")
MISSING = [name for name in AGENT_DEPENDENCIES if importlib.util.find_spec(name) is None]
collect_ignore_glob = ["test_*.py"] if MISSING else []


def pytest_report_header() -> str | None:
    if MISSING:
        return (
            f"agent tests not collected: {', '.join(MISSING)} not installed "
            '(pip install -e ".[dev,agent]")'
        )
    return None


@pytest.fixture(autouse=True)
def _isolated_data_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep each test's price cache setting to itself, and the test period sealed.

    Demo mode points the data layer at its own cache through the environment;
    registering the variables here makes pytest put them back afterwards.
    """
    monkeypatch.delenv(store.DATA_DIR_ENV_VAR, raising=False)
    monkeypatch.delenv(UNSEAL_ENV_VAR, raising=False)


@pytest.fixture(autouse=True)
def _no_local_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the settings.toml and .env of whoever runs the tests out of them.

    The command line looks for both in the current directory. A test that
    wants one names its own file.
    """
    if MISSING:
        return
    import agent.settings

    monkeypatch.setattr(agent.settings, "DEFAULT_SETTINGS_FILE", tmp_path / "no-settings.toml")
    monkeypatch.setattr(agent.settings, "DEFAULT_ENV_FILE", tmp_path / "no-env")


@pytest.fixture(autouse=True)
def _library_of_its_own(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Give each test a library of its own, away from the folder the tests are run from.

    A command that names no ``--memory-dir`` files its workspace in the default
    one, which would otherwise be the repository's.
    """
    if MISSING:
        return
    import agent.config

    monkeypatch.setattr(agent.config, "DEFAULT_MEMORY_DIR", tmp_path / "library")


@pytest.fixture
def config(tmp_path: Path) -> AgentConfig:
    return make_config(tmp_path)


@pytest.fixture
def session(config: AgentConfig) -> Session:
    return Session.create(config)
