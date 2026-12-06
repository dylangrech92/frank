from __future__ import annotations

from typing import Any

from tools._debug import format_stop
from tools.base import Tool
from tools.result import ToolResult


class DebugControl(Tool):
    """Resume or step a paused debug session: continue, step_over, step_into, step_out, or pause."""

    name = "debug_control"
    description = (
        'Resume or step a paused debug session: continue, step_over, step_into, step_out, or pause. '
        'Reports where execution stops next (or program termination).'
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["continue", "step_over", "step_into", "step_out", "pause"],
                "description": "Debug control action to perform.",
            },
        },
        "required": ["action"],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        import main as main_module  # pylint: disable=import-outside-toplevel

        if main_module.DEBUG_MANAGER is None:
            return ToolResult.err(
                "debugger not initialised",
                code="debug-unavailable",
            )

        action = kwargs["action"]

        if not main_module.DEBUG_MANAGER.active:
            return ToolResult.err(
                "no active debug session",
                code="debug-no-session",
            )

        try:
            d = main_module.DEBUG_MANAGER.control(action)
        except ValueError as exc:
            return ToolResult.err(str(exc), code="debug-bad-action")
        except Exception as exc:
            return ToolResult.err(f"debug {action} failed: {exc}", code="debug-error")

        return ToolResult.ok(format_stop(d), state=d.get("state", "?"))
