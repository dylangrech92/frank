from __future__ import annotations

import json

from tools.registry import get_tool
from tools.result import ToolResult
from turn.repeat_dedup import (
    _REPEAT_STEER_SUFFIX,
    _render_fingerprint,
    _repeat_render,
)
from turn.verification import (
    _REPEAT_CALL_CAP,
    _REPEAT_CAP_EXEMPT,
    _VERIFICATION_TOOLS,
)

_TEXT_RUNAWAY_CAP = 3


def _loop_guard_check(
    name: str,
    rendered: str,
    seen_errors: dict[tuple[str, str], int],
) -> str:
    if not rendered.startswith(f"[{name}(error"):
        return rendered

    key = (name, rendered)
    seen_errors[key] = seen_errors.get(key, 0) + 1
    if seen_errors[key] < 2:
        return rendered

    tool = get_tool(name)
    alternative = getattr(tool, "alternative", "a different tool or approach") if tool else "a different tool or approach"
    steer = (
        f"\n\n[loop-guard] {name} called with these exact arguments has failed "
        f"multiple times with the same error. Do not repeat this call. Fix the "
        f"specific problem named above, try {alternative}, or stop and tell the "
        f"user what error you are getting."
    )
    return rendered + steer


def _call_signature(arguments: dict) -> str:
    try:
        return json.dumps(arguments, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(arguments)


def _repeat_cap_block_count(
    name: str,
    arguments: dict,
    seen_calls: dict[tuple[str, str], int],
) -> int | None:
    if name in _REPEAT_CAP_EXEMPT:
        return None
    count = seen_calls.get((name, _call_signature(arguments)), 0)
    return count if count >= _REPEAT_CALL_CAP else None


def _batch_exceeds_repeat_cap(calls, seen_calls: dict[tuple[str, str], int]) -> bool:
    tally = dict(seen_calls)
    for call in calls:
        if _repeat_cap_block_count(call.name, call.arguments, tally) is not None:
            return True
        if call.name not in _REPEAT_CAP_EXEMPT:
            key = (call.name, _call_signature(call.arguments))
            tally[key] = tally.get(key, 0) + 1
    return False


def _round_abandoned_result(blocked_streak: int) -> ToolResult:
    return ToolResult.err(
        f"Not dispatched — the harness stopped this round after {blocked_streak} "
        f"consecutive blocked calls and is ending the turn.",
        code="round-abandoned",
    )


def _text_runaway_count(text: str, seen_texts: dict[str, int]) -> int:
    stripped = (text or "").strip()
    if not stripped:
        return 0
    seen_texts[stripped] = seen_texts.get(stripped, 0) + 1
    count = seen_texts[stripped]
    return count if count >= _TEXT_RUNAWAY_CAP else 0


def _repeat_call_check(
    name: str,
    arguments: dict,
    result: ToolResult,
    rendered: str,
    seen_calls: dict[tuple[str, str], int],
    seen_renders: dict[tuple[str, str], tuple[str, int, int]],
    compactions: int,
    mutations: int,
) -> str:
    key = (name, _call_signature(arguments))
    seen_calls[key] = seen_calls.get(key, 0) + 1

    if result.status != "success":
        return rendered

    is_verification = name in _VERIFICATION_TOOLS
    is_readonly = (
        name not in _REPEAT_CAP_EXEMPT
        and getattr(get_tool(name), "parallel_safe", False)
    )
    dedupable = is_verification or is_readonly

    if seen_calls[key] < 2:
        if dedupable:
            seen_renders[key] = (_render_fingerprint(rendered), compactions, mutations)
        return rendered

    if dedupable:
        return _repeat_render(
            name, key, rendered, seen_renders, compactions, mutations,
            verification=is_verification,
        )
    return rendered + _REPEAT_STEER_SUFFIX.format(name=name)

