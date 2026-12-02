"""Assembling the message list sent to the LLM: providers, folding, pruning."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

# Shown right after the task when this turn's earlier work was folded into a
# hand-over (compaction.fold). Worded as Chalie's frame, which is proven on the
# same failure: the model must not mistake the fold for a new conversation.
_HANDOVER_FRAME = (
    "You hit your context limit mid-task and are continuing the same task "
    "— this is not a new conversation. Below is the hand-over you produced. "
    "Trust it: do not re-verify or repeat completed work; continue from the "
    "pending list.\n\n"
)

_SUMMARY_FRAME = "Summary of the earlier conversation (older turns compacted to fit context):\n\n"


def task_index(messages: List[Dict[str, Any]]) -> int:
    """Index of the in-flight turn's task (the last real user message), or -1.

    Steers (harness guidance) and screenshots (a tool's image) ride the user
    role but are produced inside a turn, so they never start one. Treating
    either as a turn start would collapse the turn's own tool calls and results
    behind it: the model would lose its work the moment it was steered, and a
    verify run its evidence the moment it took a screenshot.
    """
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m.get("role") == "user" and not m.get("steer") and not m.get("screenshot"):
            return i
    return -1


def collapse_turns(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collapse completed turns to their user rows and final answers.

    Keeps every user-role row (real requests and the steers a turn was given)
    and each assistant answer. Tool results and the assistant rows that made
    tool calls are dropped, so no tool-call id is left without its partner.
    The input list and its messages are never mutated.
    """
    kept: List[Dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role == "user":
            kept.append(m)
        elif role == "assistant" and not m.get("tool_calls") and m.get("content"):
            if "tool_calls" in m:
                m = {k: v for k, v in m.items() if k != "tool_calls"}
            kept.append(m)
    return kept


def assemble_context(
    session: Any,
    providers: List[Callable[[Any], str]],
) -> List[Dict[str, Any]]:
    """Return the list of message dicts to send to the LLM.

    The layout keeps a stable prefix, so the server's prompt cache is reused:

    1. The system message: ``session.system_prompt`` plus every non-empty
       block from the registered context providers.
    2. The summary of earlier turns, when compaction has folded any.
    3. Earlier turns still above that watermark, collapsed to their user rows
       and final answers.
    4. The in-flight turn's task, verbatim. The summary watermark never passes
       it, so it is always shown.
    5. When this turn was folded: the hand-over, then every message from the
       newest round onward, verbatim. Otherwise every message after the task.

    Between folds the list only grows at the end; a fold rewrites only what
    follows the task.

    Returns:
        The assembled message list ready for the provider API.
    """
    blocks = [session.system_prompt]
    for provider in providers:
        block = provider(session)
        if block:
            blocks.append(block)

    result: List[Dict[str, Any]] = [{"role": "system", "content": "\n\n".join(blocks)}]
    if session._summary:
        result.append({"role": "user", "content": _SUMMARY_FRAME + session._summary})

    messages = session._messages
    covers = session._summary_covers
    task = task_index(messages)
    if task < covers:
        # No turn in flight above the watermark.
        view = collapse_turns(messages[covers:])
    else:
        view = collapse_turns(messages[covers:task])
        view.append(messages[task])
        if session._handover and task < session._handover_covers:
            view.append({"role": "user", "content": _HANDOVER_FRAME + session._handover})
            view.extend(messages[session._handover_covers:])
        else:
            view.extend(messages[task + 1:])

    result.extend(_prune_images(session, view))
    return result


def _prune_images(session: Any, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep only the most recent ``MAX_IMAGES`` screenshots as actual image data.

    Runs on the assembled view, after the collapse, so it prunes what is
    actually being sent rather than what happens to be stored. Older screenshots
    collapse to a one-line placeholder naming the file — the model can still
    cite the artifact as evidence, it just no longer carries the pixels.

    ``session._image_refs`` indexes into ``session._messages``, but this list has
    been folded and pruned, so the two cannot be joined by position. They are
    matched by identity instead: the shared message dicts are the same objects,
    so ``id()`` says exactly which assembled row is which screenshot.

    The input list and its messages are never mutated — a pruned screenshot is
    emitted as a fresh text-only dict, leaving the session's own record intact.
    """
    refs = getattr(session, "_image_refs", None)
    if not refs:
        return messages

    # Imported here, not at module scope: session.py imports this module, so a
    # top-level import back into it would close the cycle at import time.
    from session import MAX_IMAGES, _PRUNED_IMAGE

    path_by_id = {id(session._messages[ref.index]): ref.path for ref in refs}
    present = [m for m in messages if id(m) in path_by_id]
    keep = {id(m) for m in present[-MAX_IMAGES:]} if MAX_IMAGES > 0 else set()

    out: List[Dict[str, Any]] = []
    for m in messages:
        key = id(m)
        if key not in path_by_id or key in keep:
            out.append(m)
            continue
        out.append({
            "role": m.get("role", "user"),
            "content": _PRUNED_IMAGE.format(path=path_by_id[key]),
            "screenshot": True,
        })
    return out
