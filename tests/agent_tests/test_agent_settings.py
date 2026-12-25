"""Settings come from a file, a flag wins over it, and the API key stays out of both."""

import dataclasses
import os
from pathlib import Path

import pytest

import agent.run
import agent.settings
from agent.config import AgentConfig
from agent.prompts import system_prompt
from agent.run import build_options, config_from, main, parse_args, tool_timeout_ms
from agent.runner import SandboxGuard
from agent.session import Session
from agent.settings import (
    API_KEY_VAR,
    LAYOUT,
    SettingsError,
    describe_api_key,
    load_api_key,
    load_settings,
    read_env_file,
)
from agent_tests.helpers import make_config

REPO = Path(__file__).resolve().parents[2]
DEFAULTS = {f.name: f.default for f in dataclasses.fields(AgentConfig)}
FAKE_KEY = "sk-ant-test-0123456789"


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def config_for(*argv: str) -> AgentConfig:
    return config_from(parse_args(list(argv)))


# --- the file in the repository ---------------------------------------------------


def test_the_settings_file_in_the_repository_states_the_built_in_defaults():
    """Editing the file is the only way it changes a run: as shipped, it changes nothing."""
    shipped = load_settings(REPO / "settings.toml")
    for field, value in shipped.items():
        assert value == DEFAULTS[field], field
    # Everything that can be set is in the file, live or as a commented example.
    text = (REPO / "settings.toml").read_text()
    for section, keys in LAYOUT.items():
        assert section is None or f"[{section}]" in text
        for key in keys:
            assert f"{key} = " in text, key


def test_the_key_file_is_kept_out_of_git():
    ignored = (REPO / ".gitignore").read_text().splitlines()
    assert ".env" in ignored and "!.env.example" in ignored
    # The example holds a stand-in, which is never taken for a key.
    example = read_env_file(REPO / ".env.example")
    assert agent.settings._is_placeholder(example[API_KEY_VAR])
    # And the settings file has no place for one.
    assert not any("key" in key for keys in LAYOUT.values() for key in keys)


# --- defaults, file, flags ----------------------------------------------------------


def test_without_a_file_the_built_in_defaults_apply():
    args = parse_args(["--goal", "g"])
    assert args.settings_file is None
    config = config_from(args)
    for field in ("model", "budget_usd", "max_runs", "shortlist", "universe", "audit_model"):
        assert getattr(config, field) == DEFAULTS[field]
    assert config.audit and config.baseline and config.tickers is None


def test_the_file_sets_what_it_names_and_a_flag_wins_over_it(tmp_path):
    path = write(
        tmp_path / "mine.toml",
        """
goal = "find a carry signal"
workdir = "elsewhere"

[researcher]
model = "claude-sonnet-5-6"
budget_usd = 7
max_runs = 8

[search]
shortlist = 2
baseline = false

[trading]
book = "long_short"

[data]
universe = "etfs"
tickers = ["SPY", "TLT"]
start = "2012-01-01"

[audit]
enabled = false
model = "claude-opus-5-6"
budget_usd = 0.5
""",
    )
    config = config_for("--settings", str(path))
    assert config.goal == "find a carry signal"
    assert config.workdir == Path("elsewhere").resolve()
    assert (config.model, config.budget_usd, config.max_runs) == ("claude-sonnet-5-6", 7.0, 8)
    assert (config.shortlist, config.baseline) == (2, False)
    assert (config.universe, config.tickers, config.start) == ("etfs", ["SPY", "TLT"], "2012-01-01")
    assert (config.audit, config.audit_model, config.audit_budget_usd) == (
        False,
        "claude-opus-5-6",
        0.5,
    )
    # What the file does not name keeps its default.
    assert config.max_turns == DEFAULTS["max_turns"] and config.horizon == DEFAULTS["horizon"]

    flags = config_for(
        "--settings",
        str(path),
        "--goal",
        "something else",
        "--budget",
        "1.5",
        "--model",
        "claude-haiku-5-5",
        "--shortlist",
        "0",
        "--universe",
        "stocks",
        "--tickers",
        "AAPL,MSFT",
        "--baseline",
        "--audit",
    )
    assert flags.goal == "something else" and flags.budget_usd == 1.5
    assert flags.model == "claude-haiku-5-5" and flags.shortlist == 0
    assert flags.universe == "stocks" and flags.tickers == ["AAPL", "MSFT"]
    assert flags.baseline and flags.audit
    # The flags touched nothing else from the file.
    assert flags.max_runs == 8 and flags.audit_model == "claude-opus-5-6"


def test_settings_toml_in_the_current_directory_is_picked_up(tmp_path, monkeypatch):
    write(tmp_path / "settings.toml", "[researcher]\nmax_runs = 4\n")
    monkeypatch.setattr(agent.settings, "DEFAULT_SETTINGS_FILE", Path("settings.toml"))
    monkeypatch.chdir(tmp_path)
    args = parse_args(["--goal", "g"])
    assert args.settings_file == Path("settings.toml")
    assert config_from(args).max_runs == 4


def test_a_goal_in_the_file_is_enough_to_start(tmp_path):
    path = write(tmp_path / "s.toml", 'goal = "from the file"\n')
    assert config_for("--settings", str(path)).goal == "from the file"
    with pytest.raises(SystemExit):
        parse_args(["--settings", str(write(tmp_path / "empty.toml", ""))])


def test_asking_for_the_audit_by_name_overrides_a_file_that_switches_it_off(tmp_path):
    path = write(tmp_path / "s.toml", "[audit]\nenabled = false\n")
    assert not config_for("--settings", str(path), "--goal", "g").audit
    assert config_for("--settings", str(path), "--audit-shortlist").audit
    with pytest.raises(SystemExit):
        parse_args(["--no-audit", "--audit-shortlist"])


@pytest.mark.parametrize(
    "text, says",
    [
        ("[researcher]\nmodle = 'x'\n", "unknown setting 'modle' in [researcher]"),
        ("[reseacher]\nmodel = 'x'\n", "unknown section [reseacher]"),
        ("model = 'x'\n", "It belongs under [researcher]"),
        ("api_key = 'sk-ant-x'\n", "The key does not go in the settings file"),
        ("[researcher]\nanthropic_api_key = 'x'\n", "The key does not go in the settings file"),
        ("[researcher]\nbudget_usd = 'two'\n", "budget_usd in [researcher] must be a number"),
        ("[researcher]\nbudget_usd = nan\n", "budget_usd in [researcher] must be a number"),
        ("[audit]\nbudget_usd = inf\n", "budget_usd in [audit] must be a number"),
        ("[researcher]\nmax_runs = 2.5\n", "max_runs in [researcher] must be a whole number"),
        ("[researcher]\nmax_runs = true\n", "max_runs in [researcher] must be a whole number"),
        ("[audit]\nenabled = 'no'\n", "enabled in [audit] must be true or false"),
        ("[data]\ntickers = [1, 2]\n", "must be a list of tickers"),
        ("[researcher\nmodel = 'x'\n", "is not valid TOML"),
    ],
)
def test_a_mistake_in_the_file_is_named_not_skipped(tmp_path, capsys, text, says):
    path = write(tmp_path / "bad.toml", text)
    with pytest.raises(SettingsError) as caught:
        load_settings(path)
    assert says in str(caught.value)
    # On the command line it is a usage error, before anything is started.
    with pytest.raises(SystemExit) as stopped:
        main(["--settings", str(path), "--goal", "g", "--demo"])
    assert stopped.value.code == 2 and says in capsys.readouterr().err


def test_a_value_the_agent_cannot_run_with_is_refused_whichever_way_it_came(tmp_path, capsys):
    path = write(tmp_path / "s.toml", "[researcher]\nbudget_usd = 0\n")
    assert main(["--settings", str(path), "--goal", "g", "--demo"]) == 2
    assert "budget_usd must be positive" in capsys.readouterr().err
    # A cap that is not a number is no cap.
    for flag in ("--budget", "--audit-budget"):
        for value in ("nan", "inf"):
            assert main(["--goal", "g", "--demo", flag, value]) == 2
            assert "must be positive and finite" in capsys.readouterr().err


def test_a_settings_file_that_is_not_there_is_an_error(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["--settings", str(tmp_path / "nowhere.toml"), "--goal", "g"])
    assert "settings file not found" in capsys.readouterr().err


# --- the API key ---------------------------------------------------------------------


def test_env_file_lines_are_read_the_usual_way(tmp_path):
    path = write(
        tmp_path / ".env",
        "# a comment\n\n"
        f"export {API_KEY_VAR}='{FAKE_KEY}'\n"
        'OTHER="two words"\n'
        "PLAIN = value  # trailing note\n"
        'QUOTED="abc" # a comment after the closing quote\n'
        "TABBED=abc\t# a comment after a tab\n"
        "HASH=abc#def\n"
        "not a setting\n",
    )
    assert read_env_file(path) == {
        API_KEY_VAR: FAKE_KEY,
        "OTHER": "two words",
        "PLAIN": "value",
        "QUOTED": "abc",
        "TABBED": "abc",
        "HASH": "abc#def",
    }


# What Windows writes. "echo NAME=value > .env" in Windows PowerShell 5.1 gives
# UTF-16 with a byte order mark, PowerShell 7 and some editors give UTF-8 with a
# byte order mark, and Set-Content in 5.1 gives the machine's own code page.
WINDOWS_FILES = {
    "utf-16, as Windows PowerShell 5.1 writes with >": "utf-16",
    "utf-16 little endian without a byte order mark": "utf-16-le",
    "utf-8 with a byte order mark": "utf-8-sig",
    "the Windows code page": "cp1252",
}


@pytest.mark.parametrize("encoding", WINDOWS_FILES.values(), ids=WINDOWS_FILES.keys())
def test_an_env_file_written_on_windows_is_read_like_any_other(tmp_path, monkeypatch, encoding):
    monkeypatch.delenv(API_KEY_VAR, raising=False)
    path = tmp_path / ".env"
    # The key is the first line, where a byte order mark would stick to its name,
    # and the lines end the way Windows ends them.
    text = f"{API_KEY_VAR}={FAKE_KEY}\r\nSEC_USER_AGENT=José Ribeiro jose@mail.test\r\nOTHER=1\r\n"
    path.write_bytes(text.encode(encoding))
    found = read_env_file(path)
    assert list(found) == [API_KEY_VAR, "SEC_USER_AGENT", "OTHER"]
    assert found[API_KEY_VAR] == FAKE_KEY
    assert found["SEC_USER_AGENT"].endswith("jose@mail.test") and found["OTHER"] == "1"
    assert load_api_key(path) == ("file", path.resolve())
    assert os.environ[API_KEY_VAR] == FAKE_KEY


def test_an_env_file_that_is_not_text_holds_no_key_and_stops_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv(API_KEY_VAR, raising=False)
    path = tmp_path / ".env"
    path.write_bytes(b"\xff\xfe" + bytes(range(1, 40)))  # a byte order mark, then an odd count
    assert API_KEY_VAR not in read_env_file(path)
    assert load_api_key(path) == ("none", None)


def test_the_key_is_taken_from_the_env_file_when_the_environment_has_none(tmp_path, monkeypatch):
    monkeypatch.delenv(API_KEY_VAR, raising=False)
    path = write(tmp_path / ".env", f"{API_KEY_VAR}={FAKE_KEY}\nQUANT_UNSEAL_TEST=1\n")
    assert load_api_key(path) == ("file", path.resolve())
    assert os.environ[API_KEY_VAR] == FAKE_KEY
    # The key is all that is taken from the file.
    assert "QUANT_UNSEAL_TEST" not in os.environ


def test_a_key_in_the_environment_wins_over_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv(API_KEY_VAR, "sk-ant-from-the-shell")
    path = write(tmp_path / ".env", f"{API_KEY_VAR}={FAKE_KEY}\n")
    assert load_api_key(path) == ("environment", None)
    assert os.environ[API_KEY_VAR] == "sk-ant-from-the-shell"


@pytest.mark.parametrize("line", ["", f"{API_KEY_VAR}=", f"{API_KEY_VAR}=sk-ant-...", "OTHER=1"])
def test_no_key_is_reported_as_no_key(tmp_path, monkeypatch, line):
    monkeypatch.delenv(API_KEY_VAR, raising=False)
    assert load_api_key(write(tmp_path / ".env", line + "\n")) == ("none", None)
    assert load_api_key(tmp_path / "missing") == ("none", None)
    assert API_KEY_VAR not in os.environ
    assert ".env.example" in describe_api_key("none", None)


def test_a_run_uses_the_key_file_without_ever_showing_the_key(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(API_KEY_VAR, raising=False)
    env_file = write(tmp_path / ".env", f"{API_KEY_VAR}={FAKE_KEY}\n")
    monkeypatch.setattr(agent.settings, "DEFAULT_ENV_FILE", env_file)
    seen: dict = {}

    def fake_research(config):
        seen["config"] = config
        seen["key"] = os.environ.get(API_KEY_VAR)
        return None, {"stop_reason": "the agent finished", "failed": False}

    monkeypatch.setattr(agent.run, "run_research", fake_research)
    assert main(["--goal", "g", "--demo", "--workdir", str(tmp_path / "ws")]) == 0
    assert seen["key"] == FAKE_KEY
    printed = capsys.readouterr()
    assert f"API key: from {env_file.resolve()}" in printed.out
    assert FAKE_KEY not in printed.out + printed.err

    # Strategy code, which the LLM writes, is refused the file.
    protected = seen["config"].protected_dirs
    assert env_file.resolve() in protected
    guard = SandboxGuard(writable=[tmp_path / "run"], protected=protected)
    with pytest.raises(PermissionError):
        guard._check_open((str(env_file), "r", 0))

    # Also when the key came from the shell and the file was not needed.
    monkeypatch.setenv(API_KEY_VAR, "sk-ant-from-the-shell")
    assert main(["--goal", "g", "--demo", "--workdir", str(tmp_path / "ws")]) == 0
    assert env_file.resolve() in seen["config"].protected_dirs
    assert f"from the {API_KEY_VAR} environment variable" in capsys.readouterr().out


# --- how long one tool call may take --------------------------------------------------


def test_a_tool_call_may_last_as_long_as_both_phases_of_a_training_run():
    """A run that stays inside its limit in each phase is never given up on."""
    cfg = dataclasses.replace(config_for("--goal", "g"), train_timeout_s=1000)
    assert tool_timeout_ms(cfg) == (1000 + 1000 + 120) * 1000
    assert tool_timeout_ms(config_for("--goal", "g")) >= 2 * DEFAULTS["train_timeout_s"] * 1000


def test_the_session_is_started_with_that_wait(tmp_path):
    session = Session.create(make_config(tmp_path, train_timeout_s=77))
    options = build_options(session, server=None)
    assert options.env["MCP_TOOL_TIMEOUT"] == str((77 + 77 + 120) * 1000)


def test_the_instructions_are_handed_over_in_a_file_and_not_on_the_command_line(tmp_path):
    """Windows starts no command longer than 32,767 characters."""
    session = Session.create(
        make_config(tmp_path, book="long_only", keep_going=True, fundamentals=True, events=True)
    )
    text = system_prompt(session)
    assert len(text) > 32_767  # as text it could not even be passed on there
    given = build_options(session, server=None).system_prompt
    assert given["type"] == "file" and len(given["path"]) < 1000
    path = Path(given["path"])
    assert path.is_absolute() and path.read_text(encoding="utf-8") == text
    # Out of reach of the researcher's file tools and of strategy code.
    assert session.config.state_dir.resolve() in path.parents
    assert session.config.sandbox_dir.resolve() not in path.parents
