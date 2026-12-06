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


def _drive_turn(task: str, script: list, tmp_prefix: str, seed: dict[str, str]):
    import agent
    import tools.registry as registry
    from evals._stub import _StubClient, disable_memory_hooks
    disable_memory_hooks()
    from session import Session

    saved_mode = registry.current_mode()
    registry.activate_mode("code")

    original_cwd = os.getcwd()
    tmp = tempfile.mkdtemp(prefix=tmp_prefix)
    os.chdir(tmp)
    try:
        for rel, content in seed.items():
            with open(os.path.join(tmp, rel), "w", encoding="utf-8") as fh:
                fh.write(content)
        session = Session(tmp, "test-model", "You are a test agent.")
        client = _StubClient(script)
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            agent.handle_user_message(
                task, session, client, on_delta=None  # pyright: ignore[reportArgumentType]
            )
        return session
    finally:
        os.chdir(original_cwd)
        if saved_mode is not None:
            registry.activate_mode(saved_mode)


def _entry_for(session, suffix: str) -> dict | None:
    for entry in session.turn_report["files_changed"]:
        if str(entry.get("path", "")).endswith(suffix):
            return entry
    return None


def check_edit_then_revert() -> list[str]:
    original = "value = 1\n"
    script = [
        _tool_call_response("read_file", {"path": "mod.py"}),
        _tool_call_response("write_file", {"path": "mod.py", "contents": "value = 2\n"}),
        _tool_call_response("write_file", {"path": "mod.py", "contents": original}),
        _tool_call_response("run_command", {"cmd": "exit 0"}),
        _final_answer_response("Reverted the speculative edit; nothing changed."),
    ]
    session = _drive_turn(
        "mod.py mishandles the empty case; reproduce and fix",
        script,
        "envelope-revert-",
        {"mod.py": original},
    )

    failures: list[str] = []
    entry = _entry_for(session, "mod.py")
    if entry is None:
        failures.append("edit-then-revert: mod.py missing from files_changed")
        return failures
    if entry.get("reverted") is not True:
        failures.append(
            f"edit-then-revert: expected reverted=True on mod.py, entry={entry!r}"
        )
    if session.turn_report["verified"] is not None:
        failures.append(
            f"edit-then-revert: mod.py is the turn's only mutation and it was "
            f"reverted (net no-op), so verified must be None, got "
            f"{session.turn_report['verified']!r}"
        )
    return failures


def check_edit_no_revert() -> list[str]:
    script = [
        _tool_call_response("read_file", {"path": "mod.py"}),
        _tool_call_response("write_file", {"path": "mod.py", "contents": "value = 2\n"}),
        _tool_call_response("run_command", {"cmd": "exit 0"}),
        _final_answer_response("Applied the fix."),
    ]
    session = _drive_turn(
        "bump the value in mod.py",
        script,
        "envelope-changed-",
        {"mod.py": "value = 1\n"},
    )

    failures: list[str] = []
    entry = _entry_for(session, "mod.py")
    if entry is None:
        failures.append("edit-no-revert: mod.py missing from files_changed")
        return failures
    if "reverted" in entry:
        failures.append(
            f"edit-no-revert: mod.py was left changed but carries a reverted key, "
            f"entry={entry!r}"
        )
    return failures


def check_create_then_delete() -> list[str]:
    script = [
        _tool_call_response("write_file", {"path": "scratch.py", "contents": "tmp = 1\n"}),
        _tool_call_response("run_command", {"cmd": "rm scratch.py"}),
        _final_answer_response("Created a scratch file then removed it."),
    ]
    session = _drive_turn(
        "add a throwaway scratch.py then clean it up",
        script,
        "envelope-create-delete-",
        {},
    )

    failures: list[str] = []
    entry = _entry_for(session, "scratch.py")
    if entry is None:
        failures.append("create-then-delete: scratch.py missing from files_changed")
        return failures
    if entry.get("reverted") is not True:
        failures.append(
            f"create-then-delete: expected reverted=True on scratch.py "
            f"(created then deleted), entry={entry!r}"
        )
    if session.turn_report["verified"] is not None:
        failures.append(
            f"create-then-delete: scratch.py is the turn's only mutation and it "
            f"no longer exists (net no-op), so verified must be None, got "
            f"{session.turn_report['verified']!r}"
        )
    return failures


def check_partial_revert() -> list[str]:
    a_original = "a = 1\n"
    b_original = "b = 1\n"
    script = [
        _tool_call_response("read_file", {"path": "a.py"}),
        _tool_call_response("write_file", {"path": "a.py", "contents": "a = 2\n"}),
        _tool_call_response("write_file", {"path": "a.py", "contents": a_original}),
        _tool_call_response("read_file", {"path": "b.py"}),
        _tool_call_response("write_file", {"path": "b.py", "contents": "b = 2\n"}),
        _tool_call_response("run_command", {"cmd": "exit 0"}),
        _final_answer_response("Reverted a.py, kept the b.py fix."),
    ]
    session = _drive_turn(
        "a.py and b.py both look wrong; investigate and fix",
        script,
        "envelope-partial-revert-",
        {"a.py": a_original, "b.py": b_original},
    )

    failures: list[str] = []
    a_entry = _entry_for(session, "a.py")
    b_entry = _entry_for(session, "b.py")
    if a_entry is None:
        failures.append("partial-revert: a.py missing from files_changed")
    elif a_entry.get("reverted") is not True:
        failures.append(
            f"partial-revert: expected reverted=True on the reverted a.py, "
            f"entry={a_entry!r}"
        )
    if b_entry is None:
        failures.append("partial-revert: b.py missing from files_changed")
    elif "reverted" in b_entry:
        failures.append(
            f"partial-revert: b.py was left changed but carries a reverted key, "
            f"entry={b_entry!r}"
        )
    if session.turn_report["verified"] is not True:
        failures.append(
            f"partial-revert: a genuine change (b.py) survived alongside a "
            f"reverted file, so the net effect is a real change and verified must "
            f"stay True, got {session.turn_report['verified']!r}"
        )
    return failures


def check_unknown_preimage() -> list[str]:
    original = "line = 1\n"
    script = [
        _tool_call_response("run_command", {"cmd": "echo 'extra = 2' >> notes.py"}),
        _tool_call_response("read_file", {"path": "notes.py"}),
        _tool_call_response("write_file", {"path": "notes.py", "contents": original}),
        _tool_call_response("run_command", {"cmd": "exit 0"}),
        _final_answer_response("Touched notes.py via the shell then rewrote it."),
    ]
    session = _drive_turn(
        "append a note to notes.py",
        script,
        "envelope-unknown-",
        {"notes.py": original},
    )

    failures: list[str] = []
    entry = _entry_for(session, "notes.py")
    if entry is None:
        failures.append("unknown-preimage: notes.py missing from files_changed")
        return failures
    if "reverted" in entry:
        failures.append(
            f"unknown-preimage: notes.py's first mutation was a shell side effect "
            f"(no pre-image) but it carries a reverted key — unknown was guessed. "
            f"entry={entry!r}"
        )
    if session.turn_report["verified"] is not True:
        failures.append(
            f"unknown-preimage: notes.py's revert is unknown (no flag), so it must "
            f"not cascade verified to None; a passing run leaves it True, got "
            f"{session.turn_report['verified']!r}"
        )
    return failures


def main() -> int:
    all_failures: list[str] = []
    for label, fn in (
        ("edit-then-revert", check_edit_then_revert),
        ("edit-no-revert", check_edit_no_revert),
        ("create-then-delete", check_create_then_delete),
        ("partial-revert", check_partial_revert),
        ("unknown-preimage", check_unknown_preimage),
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
        "PASS: files_changed entries are annotated reverted only on a known net "
        "no-op, and verified folds that in — a whole-turn revert (byte-for-byte "
        "or create-then-delete) reports verified None like a read-only turn; a "
        "left-changed file carries no flag; a partial revert alongside a kept "
        "change keeps verified True with only the reverted file flagged; and a "
        "file first mutated by run_command is never flagged even when later "
        "restored, so its unknown revert never cascades verified to None"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
