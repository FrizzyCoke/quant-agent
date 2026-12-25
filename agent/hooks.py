"""Guard hooks: what the agent is not allowed to do, enforced outside the LLM.

A ``PreToolUse`` hook sees every tool call before it runs. The policy here is
an allowlist:

* only the seven research tools and five file tools exist;
* file tools may only touch the sandbox directory;
* nothing may name a split other than dev (validation is scored by the harness
  for a shortlist, the test split is sealed) or a date inside the test period;
* no new training, no new blend and no new trade rules once the run or dollar
  budget is used up.

The research tools repeat the same checks themselves, so a mistake in one
layer is caught by the other. A ``Stop`` hook keeps the agent working while
budget remains, so the loop runs without a human in the middle.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import pandas as pd

from .budget import BudgetTracker
from .config import ALLOWED_TOOLS, mcp_tool_name
from .research_log import ResearchLog
from .session import Session

DATE_KEYS = frozenset({"start", "end", "start_date", "end_date", "as_of", "date", "from", "to"})
SPLIT_KEYS = frozenset({"split", "splits", "segment", "period"})
PATH_TOOLS = frozenset({"Read", "Write", "Edit"})
SEARCH_TOOLS = frozenset({"Glob", "Grep"})
MAX_STOP_NUDGES = 2


class GuardPolicy:
    def __init__(self, sandbox_dir: Path, test_start: str, budget: BudgetTracker) -> None:
        self.sandbox = Path(sandbox_dir).resolve()
        self.test_start = pd.Timestamp(test_start)
        self.budget = budget

    def check(self, tool_name: str, tool_input: Any) -> str | None:
        """Return why this call is refused, or None to let it through."""
        if tool_name not in ALLOWED_TOOLS:
            return f"The tool {tool_name!r} is not available in the research sandbox."
        if not isinstance(tool_input, dict):
            return "Malformed tool input."

        if tool_name in PATH_TOOLS:
            return self._check_path(tool_input.get("file_path"), required=True)
        if tool_name in SEARCH_TOOLS:
            reason = self._check_path(tool_input.get("path"), required=False)
            if reason:
                return reason
            for key in ("pattern", "glob") if tool_name == "Glob" else ("glob",):
                reason = self._check_glob(tool_input.get(key))
                if reason:
                    return reason
            return None

        reason = self._check_sealed(tool_input)
        if reason:
            return reason
        if tool_name in (
            mcp_tool_name("train_model"),
            mcp_tool_name("blend"),
            mcp_tool_name("trade_rules"),
        ):
            return self.budget.training_blocked_reason()
        return None

    def _check_path(self, value: Any, required: bool) -> str | None:
        if value is None or value == "":
            return "A file path inside the sandbox is required." if required else None
        if not isinstance(value, str) or "\x00" in value:
            return "Malformed file path."
        if value.startswith("~"):
            return "Paths must be inside the sandbox directory."
        path = Path(value)
        try:
            resolved = (path if path.is_absolute() else self.sandbox / path).resolve()
        except (OSError, RuntimeError):
            return "That path could not be resolved."
        if resolved != self.sandbox and self.sandbox not in resolved.parents:
            return (
                f"Access outside the sandbox is blocked: {value}. "
                "You can only read and write files under the sandbox directory. "
                "Use the research tools for data and for the research log."
            )
        return None

    @staticmethod
    def _check_glob(value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            return "Malformed search pattern."
        absolute = (
            value.startswith(("/", "\\", "~"))
            or PureWindowsPath(value).is_absolute()
            or bool(PureWindowsPath(value).drive)
        )
        climbs = ".." in PurePosixPath(value.replace("\\", "/")).parts
        if absolute or climbs:
            return "Search patterns must stay inside the sandbox (relative, without '..')."
        return None

    def _check_sealed(self, value: Any, key: str = "") -> str | None:
        """Walk a research tool's input looking for the test split or test dates."""
        if isinstance(value, dict):
            for child_key, child in value.items():
                reason = self._check_sealed(child, str(child_key).lower())
                if reason:
                    return reason
            return None
        if isinstance(value, list):
            for child in value:
                reason = self._check_sealed(child, key)
                if reason:
                    return reason
            return None
        if key == "include_test" and value:
            return "The test period is sealed. Only training and validation data are available."
        if key in SPLIT_KEYS and isinstance(value, str) and value.strip().lower() != "dev":
            return (
                f"The split {value!r} cannot be scored from here. Your evaluations run on "
                "dev. Validation is scored by the harness, for the shortlist, when the "
                "session ends, and the test set stays sealed until the human opens it."
            )
        if key in DATE_KEYS and isinstance(value, str) and value.strip():
            try:
                stamp = pd.Timestamp(value)
            except (ValueError, TypeError):
                return None  # not a date; the tool will complain
            if not pd.isna(stamp) and stamp >= self.test_start:
                return (
                    f"{key}={value} is inside the sealed test period, which starts "
                    f"{self.test_start.date()}. Ask for earlier dates."
                )
        return None


def deny(reason: str) -> dict[str, Any]:
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }


def _preview(tool_input: Any) -> str:
    text = repr(tool_input)
    return text if len(text) <= 300 else text[:300] + "..."


def make_pre_tool_use_hook(policy: GuardPolicy, log: ResearchLog):
    """Build the PreToolUse callback. Any error inside it refuses the call."""

    async def pre_tool_use(
        input_data: Any, tool_use_id: str | None, context: Any
    ) -> dict[str, Any]:
        tool_name = ""
        try:
            tool_name = str(input_data.get("tool_name", ""))
            tool_input = input_data.get("tool_input")
            reason = policy.check(tool_name, tool_input)
        except Exception as exc:
            reason = (
                f"The guard could not check this call ({type(exc).__name__}), so it is refused."
            )
            tool_input = None
        if reason is None:
            return {}
        try:
            log.append("blocked", tool=tool_name, reason=reason, input=_preview(tool_input))
        except OSError:
            pass
        return deny(reason)

    return pre_tool_use


def make_stop_hook(session: Session):
    """Build the Stop callback: keep going while there is budget and ideas left."""

    async def on_stop(input_data: Any, tool_use_id: str | None, context: Any) -> dict[str, Any]:
        budget = session.budget
        if session.stop_nudges >= MAX_STOP_NUDGES or budget.training_blocked_reason():
            return {}
        session.stop_nudges += 1
        return {
            "decision": "block",
            "reason": (
                f"You stopped with {budget.runs_left} training runs and about "
                f"${budget.usd_left:.2f} left. Nobody is waiting to answer questions, so do "
                "not ask any. If you have an untested idea with a reason to believe in it, "
                "carry on. If you judge that more search would only overfit dev, "
                "write that as a closing note with write_research_log and then stop."
            ),
        }

    return on_stop
