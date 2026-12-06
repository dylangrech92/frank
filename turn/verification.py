from __future__ import annotations

from llm import ToolCall
from tools.result import ToolResult
from turn.state import _TurnState


_VERIFICATION_TOOLS = frozenset({"run_command", "run_tests", "verify_scratch"})
_PROFILING_TOOLS = frozenset({"profile_command", "profile_hotspots", "profile_memory", "trace_execution"})
_BROWSER_OBSERVE_TOOLS = frozenset({
    "report",
    "snapshot",
    "console_logs",
    "network_requests",
    "screenshot",
    "scroll",
    "wait_for",
})
_REPEAT_CALL_CAP = 3
_REPEAT_CAP_EXEMPT = _VERIFICATION_TOOLS | _PROFILING_TOOLS | _BROWSER_OBSERVE_TOOLS


def _verification_run_passed(name: str, result: ToolResult) -> bool:
    if result.status != "success":
        return False
    if name == "run_command":
        return result.meta.get("exit_code", 0) in (0, None)
    if name == "run_tests":
        return result.meta.get("failed", 0) == 0
    return True


def _record_verification_run(
    state: "_TurnState", call: ToolCall, result: ToolResult
) -> None:
    if call.name == "run_command":
        detail = str(call.arguments.get("cmd", ""))
    else:
        detail = str(call.arguments.get("path") or ".")
    passed = _verification_run_passed(call.name, result)
    state.turn_report["verification_runs"].append(
        {
            "tool": call.name,
            "status": result.status,
            "detail": detail,
            "passed": passed,
        }
    )
    if passed:
        state.needs_verification = False