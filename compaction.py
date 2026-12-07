from __future__ import annotations

import json
import sys
from typing import Any, Dict, List

import session_context
import ui
from session import Session  # noqa: E402


_IMAGE_PART_TOKENS = 2000


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else json.dumps(content)

    out: List[str] = []
    for part in content:
        if not isinstance(part, dict):
            out.append(json.dumps(part))
        elif part.get("type") == "image_url":
            out.append("[screenshot attached]" + ("x" * (_IMAGE_PART_TOKENS * 4)))
        elif part.get("type") == "text":
            out.append(str(part.get("text", "")))
        else:
            out.append(json.dumps(part))
    return "\n".join(out)


def _serialize_for_estimate(
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]] | None,
) -> str:
    parts: List[str] = []

    for m in messages:
        parts.append(str(m.get("role", "")))
        parts.append(_flatten_content(m.get("content", "")))
        reasoning = m.get("reasoning_content")
        if reasoning:
            parts.append(str(reasoning))
        name = m.get("name")
        if name:
            parts.append(str(name))
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", {}) if isinstance(tc, dict) else {}
            parts.append(str(fn.get("name", "")))
            parts.append(str(fn.get("arguments", "")))

    if tools:
        for t in tools:
            parts.append(json.dumps(t))

    return "\n".join(parts)


def estimate_tokens(
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]] | None = None,
) -> int:
    text = _serialize_for_estimate(messages, tools)
    if not text:
        return 0

    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, len(text) // 4)


def compute_cap(window: int, compaction_cfg: Dict[str, Any] | None = None) -> int:
    cfg = compaction_cfg or {}
    reserve_ratio = cfg.get("reserve_ratio", 0.10)
    reserve_min = cfg.get("reserve_min_tokens", 8000)
    reserve = max(reserve_ratio * window, reserve_min)
    return int(window - reserve)


HANDOVER_SYSTEM_PROMPT = """Write the hand-over for the next agent to continue this task. This will be the only context they will see so it's critical that you condense this content without loosing or making up facts.

Use these sections in this order, under these exact headings; leave out any that would be empty:

### Done
What jobs are completed and how they where achieved.

### Code facts
What you have learnt about the code and what you modified. Quote the lines and file name verbatim.

### Verification
What have you verified and how you verified them.

### Dead ends
Approaches and calls you tried, how and why they failed.

### Pending steps
Only the steps the task still requires. Write "None" if nothing is left. No optional follow-ups.

Copy identifiers verbatim: paths, line numbers, symbol names, commands, error messages, values. Write terse first-person bullets, and include nothing you did not see in this turn. No prose or fluff is allowed, stick to the facts. Your grade is based on how well the next agent carries on the task without re-checking your work and how terse your output is."""


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(part.get("text", "")) if part.get("type") == "text" else "[screenshot attached]"
            for part in content
            if isinstance(part, dict)
        ).strip()
    return "" if content is None else json.dumps(content)


def _transcript(messages: List[Dict[str, Any]]) -> str:
    blocks: List[str] = []
    for m in messages:
        role = m.get("role", "")
        if role == "tool":
            heading = f"#### result of {m.get('name', 'tool')}"
        elif m.get("steer"):
            heading = "#### harness"
        else:
            heading = f"#### {role}"
        lines = [heading]
        reasoning = (m.get("reasoning_content") or "").strip()
        if reasoning:
            lines.append(reasoning)
        text = _text(m.get("content")).strip()
        if text:
            lines.append(text)
        for call in m.get("tool_calls") or []:
            fn = call.get("function") or {}
            lines.append(f"→ {fn.get('name', '')}({fn.get('arguments', '')})")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _telemetry(text: str) -> None:
    print(ui.telemetry(text), file=sys.stderr)


def fold(session: "Session", client) -> bool:
    messages = session._messages
    first = session_context.first_task_index(messages)
    if first < 0:
        return False
    start = session._handover_covers if session._handover else first + 1
    if len(messages) <= start:
        _telemetry("compaction: nothing new to hand over")
        return False

    sections = ["# Task\n## The task you're working on\n" + _text(messages[first].get("content"))]
    if session._handover:
        sections.append("# Handover\n## What the previous agent before you did\n" + session._handover)
    sections.append("# Transcript\n## What you did\n" + _transcript(messages[start:]))
    request = [
        {"role": "system", "content": HANDOVER_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(sections)},
    ]
    try:
        response = client.chat(request, None)
    except Exception as exc:
        _telemetry(f"compaction: hand-over call failed ({type(exc).__name__}: {exc})")
        return False
    session.record_llm_call(response.prompt_tokens, response.completion_tokens, 0)
    text = (response.text or "").strip()
    if not text:
        _telemetry("compaction: hand-over call returned no text")
        return False
    session.set_handover(text, len(messages))
    _telemetry(
        f"compaction: handed over {len(messages) - start} message(s) as {len(text)} chars"
    )
    return True
