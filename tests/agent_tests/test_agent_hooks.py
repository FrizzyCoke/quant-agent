import asyncio
import os

import pytest

from agent.budget import BudgetTracker
from agent.config import mcp_tool_name
from agent.hooks import GuardPolicy, make_pre_tool_use_hook, make_stop_hook
from agent.research_log import ResearchLog

TEST_START = "2024-01-01"


@pytest.fixture
def sandbox(tmp_path):
    path = tmp_path / "sandbox"
    (path / "strategies").mkdir(parents=True)
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "secret.parquet").write_text("x")
    return path


@pytest.fixture
def policy(sandbox):
    return GuardPolicy(sandbox, TEST_START, BudgetTracker(max_runs=2, max_usd=1.0))


def test_file_tools_inside_sandbox_are_allowed(policy, sandbox):
    assert (
        policy.check("Write", {"file_path": str(sandbox / "strategies" / "a.py"), "content": "x"})
        is None
    )
    assert policy.check("Read", {"file_path": "strategies/a.py"}) is None
    assert policy.check("Edit", {"file_path": str(sandbox / "notes.md")}) is None
    assert policy.check("Glob", {"pattern": "**/*.py"}) is None
    assert policy.check("Grep", {"pattern": "def ", "path": str(sandbox), "glob": "*.py"}) is None


@pytest.mark.parametrize("tool", ["Read", "Write", "Edit"])
@pytest.mark.parametrize(
    "path",
    [
        "/etc/passwd",
        "../state/secret.parquet",
        "../state/returns/r001_validation.parquet",
        "strategies/../../state/research_log.jsonl",
        "~/.ssh/id_rsa",
        "",
        None,
        123,
        "a\x00b",
    ],
)
def test_file_tools_outside_sandbox_are_blocked(policy, tool, path):
    assert policy.check(tool, {"file_path": path}) is not None


def test_sibling_directory_with_same_prefix_is_blocked(policy, sandbox):
    evil = sandbox.parent / "sandbox_evil"
    evil.mkdir()
    assert policy.check("Read", {"file_path": str(evil / "x.py")}) is not None


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symlinks")
def test_symlink_out_of_sandbox_is_blocked(policy, sandbox):
    link = sandbox / "link"
    try:
        link.symlink_to(sandbox.parent / "state")
    except OSError:
        pytest.skip("cannot create symlinks here")
    assert policy.check("Read", {"file_path": str(link / "secret.parquet")}) is not None
    assert policy.check("Write", {"file_path": "link/new.txt"}) is not None


@pytest.mark.parametrize(
    "tool_input",
    [
        {"pattern": "/etc/*"},
        {"pattern": "../state/*"},
        {"pattern": "**/*.py", "path": "/"},
        {"pattern": "~/*"},
        {"pattern": "C:\\Users\\*"},
        {"pattern": "strategies/../../*"},
    ],
)
def test_glob_escapes_are_blocked(policy, tool_input):
    assert policy.check("Glob", tool_input) is not None


def test_grep_escapes_are_blocked(policy):
    assert policy.check("Grep", {"pattern": "x", "path": "/etc"}) is not None
    assert policy.check("Grep", {"pattern": "x", "glob": "../../*"}) is not None
    # A regex is not a path: dots and slashes in it are fine.
    assert policy.check("Grep", {"pattern": r"\.\./etc"}) is None


@pytest.mark.parametrize(
    "tool",
    [
        "Bash",
        "WebFetch",
        "WebSearch",
        "Task",
        "Agent",
        "NotebookEdit",
        "mcp__other__evaluate",
        "mcp__quant__unknown",
        "",
    ],
)
def test_unknown_tools_are_blocked(policy, tool):
    assert policy.check(tool, {}) is not None


def test_malformed_input_is_blocked(policy):
    assert policy.check("Read", None) is not None
    assert policy.check(mcp_tool_name("evaluate"), "r001") is not None


@pytest.mark.parametrize(
    "tool, tool_input",
    [
        ("evaluate", {"run_id": "r001", "split": "test"}),
        ("evaluate", {"run_id": "r001", "split": "TEST "}),
        ("evaluate", {"run_id": "r001", "split": "all"}),
        ("evaluate", {"run_id": "r001", "options": {"split": "test"}}),
        ("load_data", {"end": "2024-01-01"}),
        ("load_data", {"end": "2025-06-30"}),
        ("load_data", {"start": "2024-03-01"}),
        ("load_data", {"end": "2024"}),
        ("load_data", {"include_test": True}),
        (
            "train_model",
            {"strategy_file": "a.py", "model": "ridge", "params": {"end": "2024-02-01"}},
        ),
        ("load_data", {"ranges": [{"start": "2020-01-01", "end": "2024-06-01"}]}),
    ],
)
def test_sealed_test_period_is_blocked(policy, tool, tool_input):
    reason = policy.check(mcp_tool_name(tool), tool_input)
    assert reason is not None and "seal" in reason.lower()


def test_validation_cannot_be_requested_by_the_agent(policy):
    reason = policy.check(mcp_tool_name("evaluate"), {"run_id": "r001", "split": "validation"})
    assert reason is not None and "shortlist" in reason


def test_dev_requests_are_allowed(policy):
    assert policy.check(mcp_tool_name("evaluate"), {"run_id": "r001"}) is None
    assert policy.check(mcp_tool_name("evaluate"), {"run_id": "r001", "split": "dev"}) is None
    assert (
        policy.check(mcp_tool_name("load_data"), {"start": "2015-01-01", "end": "2023-12-31"})
        is None
    )
    assert (
        policy.check(mcp_tool_name("load_data"), {"end": "not a date"}) is None
    )  # the tool rejects it
    assert (
        policy.check(
            mcp_tool_name("write_research_log"), {"note": "the test split stays sealed until 2024"}
        )
        is None
    )


def test_training_is_blocked_when_runs_are_used_up(policy):
    name = mcp_tool_name("train_model")
    call = {"strategy_file": "strategies/a.py", "model": "ridge", "hypothesis": "h"}
    assert policy.check(name, call) is None
    policy.budget.use_run()
    policy.budget.use_run()
    assert "budget" in policy.check(name, call).lower()
    # Evaluating and note-taking still work so the agent can wrap up.
    assert policy.check(mcp_tool_name("evaluate"), {"run_id": "r001"}) is None


def test_training_is_blocked_when_dollars_are_used_up(policy):
    policy.budget.record_usage("m1", "claude-haiku-5-5", {"output_tokens": 1_960_000})
    assert policy.budget.spent_usd == pytest.approx(0.98)
    reason = policy.check(mcp_tool_name("train_model"), {"strategy_file": "a.py", "model": "ridge"})
    assert reason is not None and "dollar" in reason.lower()


def test_hook_denies_and_logs(policy, tmp_path):
    log = ResearchLog(tmp_path / "log.jsonl", session="s1")
    hook = make_pre_tool_use_hook(policy, log)
    allowed = asyncio.run(
        hook({"tool_name": "Read", "tool_input": {"file_path": "strategies/a.py"}}, "t1", {})
    )
    assert allowed == {}
    denied = asyncio.run(
        hook({"tool_name": "Read", "tool_input": {"file_path": "/etc/passwd"}}, "t2", {})
    )
    out = denied["hookSpecificOutput"]
    assert out["hookEventName"] == "PreToolUse" and out["permissionDecision"] == "deny"
    assert "sandbox" in out["permissionDecisionReason"]
    blocked = log.blocked()
    assert len(blocked) == 1 and blocked[0]["tool"] == "Read"


def test_hook_fails_closed_on_garbage(policy, tmp_path):
    hook = make_pre_tool_use_hook(policy, ResearchLog(tmp_path / "log.jsonl"))
    for garbage in (None, "x", {"tool_name": None}, {}):
        result = asyncio.run(hook(garbage, None, {}))
        assert result["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_stop_hook_nudges_then_lets_go(session):
    hook = make_stop_hook(session)
    first = asyncio.run(hook({"stop_hook_active": False}, None, {}))
    assert first["decision"] == "block" and "training runs" in first["reason"]
    second = asyncio.run(hook({"stop_hook_active": True}, None, {}))
    assert second["decision"] == "block"
    assert asyncio.run(hook({"stop_hook_active": True}, None, {})) == {}


def test_stop_hook_is_silent_when_budget_is_gone(session):
    for _ in range(session.config.max_runs):
        session.budget.use_run()
    assert asyncio.run(make_stop_hook(session)({}, None, {})) == {}
