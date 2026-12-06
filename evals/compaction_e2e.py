from __future__ import annotations

import contextlib
import io
import os
import shutil
import sys
import tempfile
from pathlib import Path

from evals._stub import _StubClient, disable_memory_hooks

TASK = "ZEBRA-7731: in target.py change VALUE from 'OLD-7731' to 'NEW-7731'."
TARGET = "VALUE = 'OLD-7731'\nTARGET_ONLY_MARKER = 1\n"
OTHER = "OTHER_ONLY_MARKER = 55\n"
HANDOVER = "HANDOVER-TEXT: I read target.py (VALUE = 'OLD-7731'). Pending: edit it."
FINAL = "Changed VALUE to NEW-7731."
WINDOW = 200_000


def _project() -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="compaction-e2e-"))
    (tmp / "target.py").write_text(TARGET, encoding="utf-8")
    (tmp / "other.py").write_text(OTHER, encoding="utf-8")
    return tmp


def _call(name: str, arguments: dict, prompt_tokens: int = 1000):
    from evals._stub import _next_call_id
    from llm import ChatResponse, ToolCall

    def factory():
        tc = ToolCall(id=_next_call_id("call"), name=name, arguments=dict(arguments))
        return ChatResponse(text="", tool_calls=[tc], prompt_tokens=prompt_tokens)

    return factory


def _final():
    from llm import ChatResponse

    return lambda: ChatResponse(text=FINAL, tool_calls=[], prompt_tokens=1000)


def _empty():
    from llm import ChatResponse

    return lambda: ChatResponse(text="", tool_calls=[], prompt_tokens=1000)


def _raise_overcap():
    from llm import OverCapError

    def factory():
        raise OverCapError("prompt is too long for the context window")

    return factory


def _handover_ok(seen: list):
    from llm import ChatResponse

    def summarizer(messages):
        seen.append(messages)
        return ChatResponse(text=HANDOVER)

    return summarizer


def _run(script, summarizer, mode: str = "code"):
    disable_memory_hooks()
    import agent
    import tools.registry as registry
    from session import Session

    saved_mode = registry.current_mode()
    registry.activate_mode(mode)
    original_cwd = os.getcwd()
    tmp = _project()
    os.chdir(tmp)
    err = io.StringIO()
    try:
        session = Session(str(tmp), "test-model", "You are a test agent.")
        client = _StubClient(script, max_calls=20, context_limit=WINDOW, summarizer=summarizer)
        with contextlib.redirect_stderr(err):
            answer = agent.handle_user_message(
                TASK, session, client, compaction_cfg={}, on_delta=None  # pyright: ignore[reportArgumentType]
            )
        session.close()
        return answer, client, err.getvalue(), (tmp / "target.py").read_text(encoding="utf-8")
    finally:
        os.chdir(original_cwd)
        shutil.rmtree(tmp, ignore_errors=True)
        if saved_mode is not None:
            registry.activate_mode(saved_mode)


def _cap() -> int:
    import compaction

    return compaction.compute_cap(WINDOW, {})


def _text(messages) -> str:
    return "\n".join(str(m.get("content", "")) for m in messages)


def check_fold_mid_edit() -> list[str]:
    from compaction import HANDOVER_PROMPT
    from session_context import _HANDOVER_FRAME

    seen: list = []
    script = [
        _call("read_file", {"path": "target.py"}),
        _call("read_file", {"path": "other.py"}, prompt_tokens=_cap()),
        _call("read_file", {"path": "target.py"}),
        _call("edit_file", {"path": "target.py", "search": "'OLD-7731'", "replace": "'NEW-7731'"}),
        _empty(),
        _final(),
    ]
    answer, client, err, target = _run(script, _handover_ok(seen))
    failures: list[str] = []

    if len(seen) != 1:
        return [f"expected exactly 1 hand-over call, got {len(seen)}"]
    handover_request = seen[0]
    if handover_request[:-1] != client.requests[1]:
        failures.append("the hand-over request does not start with exactly the previous request")
    if handover_request[-1] != {"role": "user", "content": HANDOVER_PROMPT}:
        failures.append(f"the hand-over request ends with {handover_request[-1]!r}, not the hand-over prompt")
    material = _text(handover_request)
    calls = [c for m in handover_request for c in (m.get("tool_calls") or [])]
    if TASK not in material:
        failures.append("hand-over input is missing the task")
    if not any('"path": "target.py"' in str(c) or "'path': 'target.py'" in str(c) for c in calls):
        failures.append("hand-over input is missing the first read's call arguments")
    if "TARGET_ONLY_MARKER" not in material:
        failures.append("hand-over input is missing the first read's full result")
    if "OTHER_ONLY_MARKER" in material:
        failures.append("hand-over input contains the newest round, which must stay verbatim")

    post = client.requests[2]
    roles = [m.get("role") for m in post]
    if roles != ["system", "user", "user", "assistant", "tool"]:
        failures.append(f"post-fold layout is {roles}, expected system/user/user/assistant/tool")
    else:
        if post[1].get("content") != TASK:
            failures.append(f"message 1 after the fold is not the task verbatim: {post[1].get('content')!r}")
        if post[2].get("content") != _HANDOVER_FRAME + HANDOVER:
            failures.append(f"message 2 after the fold is not the framed hand-over: {post[2].get('content')!r}")
        if "OTHER_ONLY_MARKER" not in str(post[4].get("content")):
            failures.append("the newest round's result is not verbatim after the hand-over")
    if "TARGET_ONLY_MARKER" in _text(post):
        failures.append("the folded read's result is still in the post-fold request")

    if len(client.requests) < 4 or "TARGET_ONLY_MARKER" not in _text(client.requests[3]):
        failures.append("the re-read after the fold is not visible in the next request")

    if "NEW-7731" not in target:
        failures.append("the edit did not land on disk")
    if "blocked" in err.lower() and "exact arguments" in err:
        failures.append("a call was blocked by the repeat cap")
    if "nothing left to fold" in err:
        failures.append("the gate fired again on the count from before the fold")
    if not str(answer).endswith(FINAL):
        failures.append(f"turn did not complete with the scripted answer: {answer!r}")

    last = client.requests[-1]
    if not any(m.get("steer") for m in last):
        failures.append("no steer reached the last request — the anchor check proves nothing")
    if last[1].get("content") != TASK:
        failures.append("after a steer, message 1 is no longer the task")

    for i in range(2, len(client.requests) - 1):
        a, b = client.requests[i], client.requests[i + 1]
        if b[: len(a)] != a:
            failures.append(f"request {i + 1} does not extend request {i}: the cached prefix broke")
            break
    return failures


def check_folds_again() -> list[str]:
    seen: list = []
    script = [
        _call("read_file", {"path": "target.py"}),
        _call("read_file", {"path": "other.py"}, prompt_tokens=_cap()),
        _call("read_file", {"path": "target.py"}),
        _call("read_file", {"path": "other.py"}, prompt_tokens=_cap()),
        _final(),
    ]
    answer, _client_, _err, _target = _run(script, _handover_ok(seen), mode="research")
    failures = []
    if len(seen) != 2:
        failures.append(f"expected a second fold after a later response at the cap, got {len(seen)} hand-over(s)")
    if answer != FINAL:
        failures.append(f"turn did not complete after two folds: {answer!r}")
    return failures


def check_stall_after_fold() -> list[str]:
    from llm import StreamStalledError

    def stall():
        raise StreamStalledError("stream died mid-drain")

    seen: list = []
    script = [
        _call("read_file", {"path": "target.py"}),
        _call("read_file", {"path": "other.py"}, prompt_tokens=_cap()),
        stall,
        _final(),
    ]
    answer, _client_, err, _target = _run(script, _handover_ok(seen), mode="research")
    failures = []
    if answer != FINAL:
        failures.append(f"turn did not complete after the stall retry: {answer!r}")
    if len(seen) != 1 or "nothing left to fold" in err:
        failures.append("the stall retry folded again on the count from before the fold")
    return failures


def check_rejected_request() -> list[str]:
    from llm import ChatResponse

    seen: list = []
    script = [
        _call("read_file", {"path": "target.py"}),
        _call("read_file", {"path": "other.py"}),
        _raise_overcap(),
        lambda: ChatResponse(text=FINAL, tool_calls=[], prompt_tokens=1000),
    ]
    answer, client, _err, _target = _run(script, _handover_ok(seen), mode="research")
    failures = []
    if len(seen) != 1:
        failures.append(f"expected 1 hand-over after the rejection, got {len(seen)}")
    if answer != FINAL:
        failures.append(f"turn did not complete after the rejection: {answer!r}")
    retried = client.requests[-1]
    if [m.get("role") for m in retried][:3] != ["system", "user", "user"] or "TARGET_ONLY_MARKER" in _text(retried):
        failures.append("the request re-sent after the rejection is not the post-fold layout")
    return failures


def check_nothing_left_to_fold() -> list[str]:
    seen: list = []
    script = [
        _call("read_file", {"path": "target.py"}),
        _call("read_file", {"path": "other.py"}),
        _raise_overcap(),
    ]
    answer, client, _err, _target = _run(script, _handover_ok(seen), mode="research")
    failures = []
    if "token budget" not in str(answer):
        failures.append(f"expected the over-cap answer, got {answer!r}")
    if len(seen) != 1:
        failures.append(f"expected exactly 1 hand-over before giving up, got {len(seen)}")
    if client.calls > 5:
        failures.append(f"{client.calls} turn calls — the rejection loop is not bounded")
    return failures


def check_recovery_bound() -> list[str]:
    import compaction
    import turn.llm_call as llm_call

    saved = compaction.fold
    folds = {"n": 0}

    def always_progress(_session, _client, _tool_schemas=None):
        folds["n"] += 1
        return True

    compaction.fold = always_progress
    try:
        script = [_call("read_file", {"path": "target.py"}), _raise_overcap()]
        answer = _run(script, None, mode="research")[0]
    finally:
        compaction.fold = saved
    failures = []
    if "token budget" not in str(answer):
        failures.append(f"expected the over-cap answer, got {answer!r}")
    if folds["n"] != llm_call._FOLD_RECOVERY_LIMIT:
        failures.append(f"{folds['n']} folds before giving up, expected {llm_call._FOLD_RECOVERY_LIMIT}")
    return failures


def check_handover_failure_falls_back() -> list[str]:
    import compaction

    def broken(_messages):
        raise RuntimeError("hand-over backend down")

    script = [
        _call("read_file", {"path": "target.py"}),
        _call("read_file", {"path": "other.py"}, prompt_tokens=_cap()),
        _final(),
    ]
    answer, client, err, _target = _run(script, broken, mode="research")
    failures = []
    if answer != FINAL:
        failures.append(f"turn did not complete after a failed hand-over: {answer!r}")
    if compaction._HANDOVER_FALLBACK not in _text(client.requests[-1]):
        failures.append("the fallback did not stand in for the failed hand-over")
    if "hand-over call failed (RuntimeError: hand-over backend down)" not in err:
        failures.append("the failed hand-over was not reported on stderr")
    return failures


def main() -> int:
    all_failures: list[str] = []
    for label, fn in (
        ("fold-mid-edit", check_fold_mid_edit),
        ("folds-again", check_folds_again),
        ("stall-after-fold", check_stall_after_fold),
        ("rejected-request", check_rejected_request),
        ("nothing-left-to-fold", check_nothing_left_to_fold),
        ("recovery-bound", check_recovery_bound),
        ("handover-failure-falls-back", check_handover_failure_falls_back),
    ):
        try:
            failures = fn()
        except Exception as exc:
            failures = [f"raised {type(exc).__name__}: {exc}"]
        for f in failures:
            print(f"FAIL [{label}]: {f}", file=sys.stderr)
        all_failures.extend(failures)
    if all_failures:
        return 1
    print(
        "PASS: a mid-turn fold hands over everything but the newest round, keeps the "
        "task and the newest round verbatim, shows post-fold reads, lets the edit land, "
        "keeps the cached prefix between folds, folds again when full again, recovers "
        "from a rejection, and is bounded"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
