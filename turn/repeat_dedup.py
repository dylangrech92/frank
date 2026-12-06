from __future__ import annotations

import hashlib



_REPEAT_STEER_SUFFIX = (
    "\n\n[loop-guard] {name} was just called with these exact arguments "
    "and succeeded. Repeating the identical successful call makes no "
    "progress. Do not re-issue it. If the result was not what you needed, "
    "change your arguments or approach; otherwise move on or tell the "
    "user you are done."
)

_REPEAT_DEDUP_STUB = (
    "[loop-guard] {name} was already called with these exact arguments this "
    "turn and the result has not changed — output omitted; use the earlier "
    "result above. Do not re-issue this call. If you need something different, "
    "change your arguments or approach."
)

_VERIFY_NOCHANGE_STUB = (
    "[no-change] {name} already ran with these exact arguments and nothing has "
    "been modified since — its output is identical to the result shown above. "
    "Make a change before re-running verification."
)


def _render_fingerprint(rendered: str) -> str:
    return hashlib.sha256(rendered.encode("utf-8", "replace")).hexdigest()


def _repeat_render(
    name: str,
    key: tuple[str, str],
    rendered: str,
    seen_renders: dict[tuple[str, str], tuple[str, int, int]],
    compactions: int,
    mutations: int,
    *,
    verification: bool,
) -> str:
    fingerprint = _render_fingerprint(rendered)
    prev = seen_renders.get(key)
    if verification:
        matched = prev is not None and prev == (fingerprint, compactions, mutations)
        stub = _VERIFY_NOCHANGE_STUB
        full = rendered
    else:
        matched = (
            prev is not None
            and prev[0] == fingerprint
            and prev[1] == compactions
        )
        stub = _REPEAT_DEDUP_STUB
        full = rendered + _REPEAT_STEER_SUFFIX.format(name=name)
    if matched:
        return stub.format(name=name)
    seen_renders[key] = (fingerprint, compactions, mutations)
    return full
