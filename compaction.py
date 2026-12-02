"""Context compaction: the token estimate, the cap, and the fold itself.

``estimate_tokens`` mirrors what the provider will count (assembled messages
*and* tool schemas); the oversize-result guard sizes tool results with it.
``compute_cap`` is the one cap definition the compaction gate compares the
provider's real prompt size against. ``fold`` is what runs when the gate
fires: the in-flight turn's work becomes a hand-over the model writes for
itself, and earlier turns become a running summary.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, List

import session_context
import ui
from session import Session  # noqa: E402


# What one attached screenshot is counted as costing. A vision part is billed by
# the provider as a fixed tile budget, NOT by the length of its base64 payload:
# a 200KB PNG is ~270k base64 characters, which chars/4 would score as ~67k
# tokens against a real cost nearer 1-2k. Left unhandled, a single screenshot
# would appear to blow the window, and the oversize-result guard would refuse
# tool results on a context that was never full. This is a deliberate over-estimate of the
# real tile cost — over-counting a screenshot is safe, under-counting is not.
_IMAGE_PART_TOKENS = 2000


def _flatten_content(content: Any) -> str:
    """Render a message's ``content`` as countable/summarizable text.

    A plain string passes through. A content-parts list (vision messages — see
    ``Session.append_screenshot``) is flattened part by part, with an
    ``image_url`` part replaced by a fixed-size marker rather than its base64
    data URI: the payload is neither worth summarizing nor countable by
    character length (see ``_IMAGE_PART_TOKENS``).
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else json.dumps(content)

    out: List[str] = []
    for part in content:
        if not isinstance(part, dict):
            out.append(json.dumps(part))
        elif part.get("type") == "image_url":
            # Padded to _IMAGE_PART_TOKENS' worth of chars/4 so the estimator
            # bills the image without depending on the base64 length.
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
    """Flatten messages and tool schemas into one text blob for counting.

    Everything that occupies real context is included: each message's role and
    content, any resent ``reasoning_content`` trace, any native ``tool_calls`` (name +
    arguments), tool-result linkage fields, and the full JSON of every tool
    schema. Non-string content is JSON-encoded so structured payloads are
    counted, not skipped.
    """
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
    """Estimate the token count of an assembled request.

    Uses ``tiktoken`` (``cl100k_base``) when it can be imported; otherwise falls
    back to the spec's chars/4 heuristic. Tool schemas are always counted — they
    occupy real context on every call.

    Args:
        messages: The assembled message list that would be sent to the provider.
        tools: Optional tool/function schema list included in the request.

    Returns:
        An integer token estimate (at least 1 for any non-empty input).
    """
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
    """Return the usable token cap below the model's context window.

    The single shared definition::

        cap = window - max(reserve_ratio * window, reserve_min_tokens)

    ``reserve_ratio`` (default 0.10) and ``reserve_min_tokens`` (default 8000)
    are read from the ``compaction`` config block when present.

    Args:
        window: The model's full context window (``llm.context_limit``).
        compaction_cfg: The ``compaction`` config block, or None for defaults.

    Returns:
        The integer token cap; assembled requests should stay at or below it.
    """
    cfg = compaction_cfg or {}
    reserve_ratio = cfg.get("reserve_ratio", 0.10)
    reserve_min = cfg.get("reserve_min_tokens", 8000)
    reserve = max(reserve_ratio * window, reserve_min)
    return int(window - reserve)


# ---------------------------------------------------------------------------
# Compaction: the in-flight turn's work becomes a hand-over the model writes for
# itself; earlier turns become a running six-section summary.
# ---------------------------------------------------------------------------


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
Every file created, edited, or examined, each with a one-line note on what changed or why it mattered. Exact paths, verbatim.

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
    """Flatten messages into readable text for the summarizer and hand-over.

    Harness steer messages (``steer`` flag set — see ``Session.append_steer``)
    are relabeled ``harness`` instead of ``user`` so the summarizer never
    attributes harness guidance to the human. This keeps the "## Task — the
    user's overall goal(s)" section grounded in real user input; a steer's
    ``STEER_PREFIX``-marked content stays visible under the ``harness`` label as
    context the summarizer can weigh but not misread as a stated goal.
    """
    lines = []
    for m in messages:
        role = "harness" if m.get("steer") else m.get("role", "")
        content = m.get("content", "")
        if isinstance(content, list):
            # Vision message: keep the label, drop the base64 — the summarizer
            # cannot read an image and must not be fed a data URI as prose.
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
            # Name AND arguments: the paths and commands a call carried are the
            # identifiers a summary or hand-over must keep verbatim.
            rendered_calls = ", ".join(
                f"{fn.get('name', '')}({fn.get('arguments', '')})"
                for fn in ((c.get("function") or {}) for c in calls if isinstance(c, dict))
            )
            content = (content + f"  [tool_calls: {rendered_calls}]").strip()
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


# The hand-over the model writes for itself when its turn is folded. Chalie's
# prompt, verbatim: proven on the same job (resuming one long agentic turn).
HANDOVER_PROMPT = (
    "Summarize this turn's messages and tool results into a hand-over that will "
    "carry you forward when you resume. Trim heavily — keep only the data you need "
    "to continue this task. Include verbatim any identifiers needed to continue: "
    "file paths, URLs, commands, IDs, key values — never paraphrase them. "
    "Acknowledge prose, failed tool calls, and pivots in terse bullets so you do "
    "not retry dead ends. Keep the hand-over to a maximum of 3 paragraphs; the "
    "shorter the better. CRITICAL: you MUST end with a list of what is pending and "
    "your current plan to accomplish it. Write in first person — this hand-over "
    "will be provided to you when you resume."
)

# Stands in for the hand-over when its call fails or returns nothing, so a fold
# never leaves a gap. The task itself is always shown verbatim above it.
_HANDOVER_FALLBACK = (
    "My earlier work on this task was cut off to fit the context window and could "
    "not be summarized. I must use my tools to pick up where I left off."
)


def _telemetry(text: str) -> None:
    print(ui.telemetry(text), file=sys.stderr)


def _summarize(client, session: "Session", system_prompt: str, material: str, what: str) -> str:
    """One no-tools call; returns its text, or "" when it failed or said nothing."""
    try:
        response = client.chat(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": material}],
            None,
        )
    except Exception as exc:  # the fold must still happen; say why it is degraded
        _telemetry(f"compaction: {what} call failed ({type(exc).__name__}: {exc})")
        return ""
    session.record_llm_call(response.prompt_tokens, response.completion_tokens, 0)
    text = (response.text or "").strip()
    if not text:
        _telemetry(f"compaction: {what} call returned no text")
    return text


def _hand_over(session: "Session", client, task: int) -> bool:
    """Fold the in-flight turn's work, up to its newest round, into a hand-over.

    The newest round (the last assistant message and everything after it) stays
    verbatim. Everything the hand-over reads was therefore part of a request
    the provider already accepted, so the hand-over call itself always fits,
    even when the newest tool results are what pushed the context over.
    A previous hand-over of this turn is read in place of the rows it replaced,
    so a second fold builds on the first.

    Returns:
        True when a hand-over was installed; False when there was no work
        between the task (or the previous hand-over) and the newest round.
    """
    messages = session._messages
    newest = next(
        (i for i in range(len(messages) - 1, task, -1) if messages[i].get("role") == "assistant"),
        -1,
    )
    current = bool(session._handover) and session._handover_covers > task
    start = session._handover_covers if current else task + 1
    if newest <= start:
        return False

    parts = [_render_messages_for_summary([messages[task]])]
    if current:
        parts.append(f"your earlier hand-over: {session._handover}")
    parts.append(_render_messages_for_summary(messages[start:newest]))
    material = "\n".join(parts)

    text = _summarize(client, session, HANDOVER_PROMPT, material, "hand-over") or _HANDOVER_FALLBACK
    session.set_handover(text, newest)
    _telemetry(
        f"compaction: handed over {newest - start} message(s) "
        f"({len(material)} chars) as {len(text)} chars"
    )
    return True


def _summarize_earlier(session: "Session", client, task: int) -> bool:
    """Fold the earlier turns, never the in-flight one, into the running summary.

    Reads them as the model saw them (collapsed to user rows and final
    answers), chained onto the previous summary. The watermark advances even
    when the summary call fails, so a fold can never silently make no progress;
    the previous summary is kept in that case.

    Returns:
        True when the watermark advanced; False when no earlier turn was left.
    """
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


def fold(session: "Session", client) -> bool:
    """Make room in the context: hand over this turn's work, then fold earlier turns.

    The hand-over is written first, so nothing is erased before its stand-in
    exists. The in-flight turn's task is never folded: it stays verbatim in
    the assembled context.

    Args:
        session: The active Session.
        client: An LLMClient for the hand-over and summary calls (no tools).

    Returns:
        True when the assembled context changed; False when nothing was left to
        fold, so the caller must not expect a smaller context.
    """
    task = session_context.task_index(session._messages)
    if task < 0:
        return False
    handed_over = _hand_over(session, client, task)
    summarized = _summarize_earlier(session, client, task)
    return handed_over or summarized
