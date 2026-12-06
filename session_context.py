from __future__ import annotations

from typing import Any, Callable, Dict, List

_HANDOVER_FRAME = (
    "You hit your context limit mid-task and are continuing the same task "
    "— this is not a new conversation. Below is the hand-over you produced. "
    "Trust it: do not re-verify or repeat completed work, and go straight to "
    "the lines its pointers name instead of re-reading whole files; continue "
    "from the pending list.\n\n"
)

_SUMMARY_FRAME = "Summary of the earlier conversation (older turns compacted to fit context):\n\n"

_ORIENTATION_FRAME = "Orientation for the task below, from the harness's memory of this project:\n\n"


def task_index(messages: List[Dict[str, Any]]) -> int:
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m.get("role") == "user" and not m.get("steer") and not m.get("screenshot"):
            return i
    return -1


def collapse_turns(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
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


def _system_message(
    session: Any, providers: List[Callable[[Any], str]], task: int
) -> Dict[str, Any]:
    cached = getattr(session, "_system_cache", None)
    if cached is not None and cached[0] == task:
        return cached[1]
    blocks = [session.system_prompt]
    for provider in providers:
        block = provider(session)
        if block:
            blocks.append(block)
    message = {"role": "system", "content": "\n\n".join(blocks)}
    session._system_cache = (task, message)
    return message


def assemble_context(
    session: Any,
    providers: List[Callable[[Any], str]],
) -> List[Dict[str, Any]]:
    messages = session._messages
    covers = session._summary_covers
    task = task_index(messages)

    result: List[Dict[str, Any]] = [_system_message(session, providers, task)]
    if session._summary:
        result.append({"role": "user", "content": _SUMMARY_FRAME + session._summary})

    if task < covers:
        view = collapse_turns(messages[covers:])
    else:
        view = collapse_turns(messages[covers:task])
        orientation = getattr(session, "_orientation_block", "") or ""
        if orientation:
            view.append({"role": "user", "content": _ORIENTATION_FRAME + orientation})
        view.append(messages[task])
        if session._handover and task < session._handover_covers:
            view.append({"role": "user", "content": _HANDOVER_FRAME + session._handover})
            view.extend(messages[session._handover_covers:])
        else:
            view.extend(messages[task + 1:])

    result.extend(_prune_images(session, view))
    return result


def _prune_images(session: Any, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    refs = getattr(session, "_image_refs", None)
    if not refs:
        return messages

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
