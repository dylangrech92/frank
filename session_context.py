from __future__ import annotations

from typing import Any, Callable, Dict, List

_PREVIOUS_AGENT = (
    "# Task\n{task}\n\n"
    "# Previous Agent\n"
    "*The agent before you did the work below on this same working tree, and nothing has "
    "changed since. Treat everything under Done, Code facts and Verification as true now: "
    "do not run git status or git diff, re-read the files it names, or re-run the checks it "
    "lists. If Pending steps lists work, start with its first step. If it says None, reply "
    "at once with no tool calls: a terse summary of what was done, how, and the problems "
    "and decisions along the way.*\n\n"
    "{handover}"
)


def first_task_index(messages: List[Dict[str, Any]]) -> int:
    return next(
        (
            i for i, m in enumerate(messages)
            if m.get("role") == "user" and not m.get("steer") and not m.get("screenshot")
        ),
        -1,
    )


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
    task = task_index(messages)

    result: List[Dict[str, Any]] = [_system_message(session, providers, task)]

    if session._handover:
        first = messages[first_task_index(messages)].get("content")
        fresh = _PREVIOUS_AGENT.format(task=first, handover=session._handover)
        view = [{"role": "user", "content": fresh}] + messages[session._handover_covers:]
    else:
        view = collapse_turns(messages[:task])
        view.extend(messages[task:])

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
