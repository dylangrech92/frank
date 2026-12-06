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


COMPACTION_SYSTEM_PROMPT = """You are handing off the current engineering task to the next agent. That agent will ONLY have this summary as the source of info regarding the conversation; anything not written here is forgotten. Condense everything necessary so work continues without missing a beat.

Input (when present):
- "Previous summary of even earlier turns" — your last memory. Carry it forward; change only what the new turns change. If absent, you are the first to compact this session.
- "Conversation since that summary" — the turns since then. Reference only; never reply to them or address the user.

Produce one living document with these sections, each under its exact markdown heading and in this order:

## Task
The user's overall goal(s) and any explicit requirements or constraints.

## State
What has been accomplished so far and the current state of the work — only what is relevant to active work.

## Files-touched
Every file created, edited, or examined, as `path:start-end` with the symbol name, and a one-line note on what changed there or what was learned. Exact paths and line numbers, verbatim, so the next agent can go straight to the lines instead of re-reading the file.

## Open
Unresolved problems, TODOs, failing tests, or questions still outstanding.

## Decisions
Key technical decisions taken and the reasoning behind them.

## Last
What was happening most recently and the immediate next step — in enough detail that work resumes seamlessly.

Rules:
- Include verbatim any identifier needed to continue: file paths, function/class names, error messages, shell commands, URLs, IDs, key values. Never paraphrase these.
- Acknowledge failed attempts and dead ends in terse bullets so the next agent does not retry them.
- Omit any section that is empty or describes fully-resolved, settled work — the next agent should see only what it needs to continue.
- Never invent anything not present in the conversation.
- Before outputting, draft the summary in your thinking space and collapse it to the tersest version that keeps every identifier and open thread.
- Output ONLY the document."""


def _render_messages_for_summary(messages):
    lines = []
    for m in messages:
        role = "harness" if m.get("steer") else m.get("role", "")
        content = m.get("content", "")
        if isinstance(content, list):
            content = " ".join(
                str(part.get("text", ""))
                if part.get("type") == "text"
                else "[screenshot attached]"
                for part in content
                if isinstance(part, dict)
            ).strip()
        elif not isinstance(content, str):
            content = json.dumps(content)
        calls = m.get("tool_calls") or []
        if calls:
            rendered_calls = ", ".join(
                f"{fn.get('name', '')}({fn.get('arguments', '')})"
                for fn in ((c.get("function") or {}) for c in calls if isinstance(c, dict))
            )
            content = (content + f"  [tool_calls: {rendered_calls}]").strip()
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


HANDOVER_PROMPT = (
    "Write the hand-over you will resume this task from. After it, your context "
    "keeps only the task, this hand-over and your newest round: every earlier tool "
    "result is dropped. Anything you do not write down you will have to fetch "
    "again, so write it so you never need to re-read a file or re-run a command to "
    "recover what you already know. Do not call tools.\n"
    "\n"
    "Use these sections in this order, under these exact headings; leave out any "
    "that would be empty:\n"
    "\n"
    "## Done\n"
    "What is complete, and how it was verified (the command and its result).\n"
    "\n"
    "## Code facts\n"
    "Each fact about the code that the rest of the task needs, with its pointer: "
    "`path:start-end` and the symbol name. Quote verbatim the short excerpts you "
    "would otherwise re-read: signatures, values, and the exact lines you still "
    "have to edit.\n"
    "\n"
    "## Changes\n"
    "Every file you created or edited: its path, the function or line range "
    "changed, what changed, and whether its diagnostics are clean.\n"
    "\n"
    "## Commands\n"
    "Commands whose outcome matters, with the exit code and the deciding output "
    "line.\n"
    "\n"
    "## Dead ends\n"
    "Approaches and calls that failed, and why, so you do not retry them.\n"
    "\n"
    "## Pending\n"
    "What is left, in order, each step naming the files and line ranges it needs.\n"
    "\n"
    "Copy identifiers verbatim: paths, line numbers, symbol names, commands, error "
    "messages, values. Write terse first-person bullets, and include nothing you "
    "did not see in this turn."
)

_HANDOVER_FALLBACK = (
    "My earlier work on this task was cut off to fit the context window and could "
    "not be summarized. I must use my tools to pick up where I left off."
)


def _telemetry(text: str) -> None:
    print(ui.telemetry(text), file=sys.stderr)


def _summarize(client, session: "Session", system_prompt: str, material: str, what: str) -> str:
    try:
        response = client.chat(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": material}],
            None,
        )
    except Exception as exc:
        _telemetry(f"compaction: {what} call failed ({type(exc).__name__}: {exc})")
        return ""
    session.record_llm_call(response.prompt_tokens, response.completion_tokens, 0)
    text = (response.text or "").strip()
    if not text:
        _telemetry(f"compaction: {what} call returned no text")
    return text


def _hand_over_in_place(
    session: "Session", client, newest: int, tool_schemas: List[Dict[str, Any]]
) -> str:
    context = session.assemble_context()
    anchor = id(session._messages[newest])
    cut = next((i for i, m in enumerate(context) if id(m) == anchor), None)
    if cut is None:
        _telemetry("compaction: newest round not in the assembled context; hand-over read separately")
        return ""
    try:
        response = client.chat(
            context[:cut] + [{"role": "user", "content": HANDOVER_PROMPT}], tool_schemas
        )
    except Exception as exc:
        _telemetry(f"compaction: in-place hand-over failed ({type(exc).__name__}: {exc})")
        return ""
    session.record_llm_call(response.prompt_tokens, response.completion_tokens, 0)
    text = (response.text or "").strip()
    if not text:
        _telemetry(
            f"compaction: in-place hand-over returned no text "
            f"({len(response.tool_calls)} tool call(s) ignored)"
        )
    return text


def _hand_over(
    session: "Session", client, task: int, tool_schemas: List[Dict[str, Any]] | None
) -> bool:
    messages = session._messages
    newest = next(
        (i for i in range(len(messages) - 1, task, -1) if messages[i].get("role") == "assistant"),
        -1,
    )
    current = bool(session._handover) and session._handover_covers > task
    start = session._handover_covers if current else task + 1
    if newest <= start:
        return False

    text = _hand_over_in_place(session, client, newest, tool_schemas) if tool_schemas is not None else ""
    how = "in place"
    if not text:
        parts = [_render_messages_for_summary([messages[task]])]
        if current:
            parts.append(f"your earlier hand-over: {session._handover}")
        parts.append(_render_messages_for_summary(messages[start:newest]))
        material = "\n".join(parts)
        text = _summarize(client, session, HANDOVER_PROMPT, material, "hand-over") or _HANDOVER_FALLBACK
        how = f"from {len(material)} chars"
    session.set_handover(text, newest)
    _telemetry(
        f"compaction: handed over {newest - start} message(s) ({how}) as {len(text)} chars"
    )
    return True


def _summarize_earlier(session: "Session", client, task: int) -> bool:
    covers = session._summary_covers
    if task <= covers:
        return False
    material = _render_messages_for_summary(
        session_context.collapse_turns(session._messages[covers:task])
    )
    prior = session._summary or ""
    if not material.strip():
        session.set_summary(prior or None, task)
        return True
    if prior:
        material = (
            "Previous summary of even earlier turns:\n" + prior
            + "\n\nConversation since that summary:\n" + material
        )
    text = _summarize(client, session, COMPACTION_SYSTEM_PROMPT, material, "summary")
    session.set_summary(text or prior or None, task)
    return True


def fold(session: "Session", client, tool_schemas: List[Dict[str, Any]] | None = None) -> bool:
    task = session_context.task_index(session._messages)
    if task < 0:
        return False
    handed_over = _hand_over(session, client, task, tool_schemas)
    summarized = _summarize_earlier(session, client, task)
    return handed_over or summarized
