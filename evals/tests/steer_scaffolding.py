from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile


def _tool_call_response(name: str, arguments: dict):
    from llm import ChatResponse, ToolCall

    counter = {"n": 0}

    def factory():
        counter["n"] += 1
        tc = ToolCall(id=f"call-{counter['n']}", name=name, arguments=dict(arguments))
        return ChatResponse(text="", tool_calls=[tc])

    return factory


def _final_answer_response(text: str):
    from llm import ChatResponse

    def factory():
        return ChatResponse(text=text, tool_calls=[])

    return factory


def _is_tool_calls_row(m: dict, tool_name: str) -> bool:
    if m.get("role") != "assistant":
        return False
    for tc in m.get("tool_calls") or []:
        if tc.get("function", {}).get("name") == tool_name:
            return True
    return False


def _is_tool_result_row(m: dict, tool_name: str) -> bool:
    return m.get("role") == "tool" and m.get("name") == tool_name


_NUDGE_OPENING = "You produced no answer this turn."


def _nudge_steer_index(messages: list[dict]) -> int:
    from session import STEER_PREFIX

    for i, m in enumerate(messages):
        if (
            m.get("role") == "user"
            and m.get("steer")
            and str(m.get("content", "")).startswith(STEER_PREFIX)
            and _NUDGE_OPENING in str(m.get("content", ""))
        ):
            return i
    return -1


def check_e2e_scaffolding_survives() -> list[str]:
    import agent
    import tools.registry as registry
    from evals._stub import _StubClient
    from session import Session

    saved_mode = registry.current_mode()
    registry.activate_mode("code")

    failures: list[str] = []

    original_cwd = os.getcwd()
    tmp = tempfile.mkdtemp(prefix="steer-scaffolding-e2e-")
    os.chdir(tmp)
    try:
        session = Session(tmp, "test-model", "You are a test agent.")
        script = [
            _tool_call_response("write_file", {"path": "buggy_a.py", "contents": "x = 1\n"}),
            _final_answer_response(""),
            _tool_call_response("read_file", {"path": "buggy_a.py"}),
            _final_answer_response("Edited and read the file."),
        ]
        client = _StubClient(script)

        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            agent.handle_user_message(
                "fix the wrong output", session, client, on_delta=None  # pyright: ignore[reportArgumentType]
            )

        ctx = session.assemble_context()
        if not ctx or ctx[0].get("role") != "system":
            failures.append("assembled context did not open with a system message")
            return failures
        sent = ctx[1:]

        create_tc_idx = next(
            (i for i, m in enumerate(sent) if _is_tool_calls_row(m, "write_file")), -1
        )
        create_result_idx = next(
            (i for i, m in enumerate(sent) if _is_tool_result_row(m, "write_file")), -1
        )
        steer_idx = _nudge_steer_index(sent)

        if create_tc_idx < 0:
            failures.append(
                "the first round's write_file assistant tool_calls row was "
                "collapsed out of the sent view (the steer moved the boundary)"
            )
        if create_result_idx < 0:
            failures.append(
                "the first round's write_file tool result was collapsed out of "
                "the sent view (the steer moved the boundary)"
            )
        if steer_idx < 0:
            failures.append("the empty-answer steer row is absent from the sent view")

        if create_tc_idx >= 0 and create_result_idx >= 0 and steer_idx >= 0:
            if not (create_tc_idx < create_result_idx < steer_idx):
                failures.append(
                    f"steer not positioned after the first round's scaffolding: "
                    f"create_tc={create_tc_idx}, create_result={create_result_idx}, "
                    f"steer={steer_idx}"
                )
    finally:
        os.chdir(original_cwd)
        if saved_mode is not None:
            registry.activate_mode(saved_mode)

    return failures


def _sent(messages: list[dict]) -> list[dict]:
    from types import SimpleNamespace

    from session_context import assemble_context

    session = SimpleNamespace(
        system_prompt="sys", _summary=None, _summary_covers=0,
        _handover=None, _handover_covers=0, _messages=messages, _image_refs=[],
    )
    return assemble_context(session, [])[1:]


def check_prune_keeps_in_turn_steer() -> list[str]:
    failures: list[str] = []

    in_turn = [
        {"role": "user", "content": "fix the bug"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "write_file", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "write_file", "content": "wrote file"},
        {"role": "user", "content": "[harness] reproduce before editing on", "steer": True},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c2", "type": "function",
                 "function": {"name": "read_file", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c2", "name": "read_file", "content": "x = 1"},
    ]
    pruned = _sent(in_turn)
    if pruned != in_turn:
        failures.append(
            "an in-flight turn carrying a mid-turn steer lost rows: expected all "
            f"{len(in_turn)} rows verbatim, got {len(pruned)} "
            f"(roles {[m.get('role') for m in pruned]})"
        )

    two_turn = [
        {"role": "user", "content": "first task"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "d1", "type": "function",
                 "function": {"name": "read_file", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "d1", "name": "read_file", "content": "old content"},
        {"role": "assistant", "content": "First task done."},
        {"role": "user", "content": "second task"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "d2", "type": "function",
                 "function": {"name": "read_file", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "d2", "name": "read_file", "content": "new content"},
    ]
    expected = [
        {"role": "user", "content": "first task"},
        {"role": "assistant", "content": "First task done."},
        {"role": "user", "content": "second task"},
        two_turn[5],
        two_turn[6],
    ]
    pruned2 = _sent(two_turn)
    if pruned2 != expected:
        failures.append(
            "completed-turn collapse regressed: expected the first turn folded to "
            f"[user, final answer] with the in-flight turn verbatim, got "
            f"{[m.get('role') for m in pruned2]}"
        )

    return failures


# Bug reported on 2026-07-10: a mid-turn steer collapsed the in-flight turn's own tool scaffolding, three context wipes per run.
def main() -> int:
    all_failures: list[str] = []
    for label, fn in (
        ("e2e-scaffolding-survives", check_e2e_scaffolding_survives),
        ("prune-keeps-in-turn-steer", check_prune_keeps_in_turn_steer),
    ):
        try:
            failures = fn()
        except Exception as exc:
            failures = [f"{label} raised {type(exc).__name__}: {exc}"]
        for f in failures:
            print(f"FAIL [{label}]: {f}", file=sys.stderr)
        all_failures.extend(failures)

    if all_failures:
        return 1
    print(
        "PASS: a mid-turn steer never moves the in-flight boundary — pre-steer "
        "scaffolding survives verbatim and completed turns still collapse"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
