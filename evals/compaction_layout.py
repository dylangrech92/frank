"""Dispatch-level check of what a fold reads and what the model sees after it.

Drives ``compaction.fold`` on a real ``Session`` (in a throwaway project dir,
removed afterwards) with a stub client that records each hand-over and summary
call. No turn loop, no network. Asserts:

a. Earlier turns: the summary reads them as the model saw them (user rows and
   final answers, no tool results), its watermark stops exactly at the
   in-flight task, the hand-over is written first and reads only this turn, and
   the next context is [system, summary, task, hand-over, newest round].
b. A steer inside the folded range reaches the hand-over labelled ``harness``,
   and does not displace the task as the in-flight turn's start.
c. A second fold builds on the first: it reads the earlier hand-over and only
   the rows after it, and the context shows only the new hand-over.
d. Nothing to fold: a turn with one round, and a fold with no new round since
   the last one, both return False without calling the model.
e. The hand-over and its watermark survive a save and ``Session.resume``.

Exits 0 on success, prints ``FAIL [...]`` lines and exits 1 otherwise. Runs with
the repo root on ``sys.path`` and touches no repo files.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from evals._stub import _next_call_id, _StubClient

SYSTEM = "You are a test agent."


class _Recorder:
    """Answers compaction calls; keeps (kind, material) for each, in order."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def __call__(self, messages):
        from compaction import HANDOVER_PROMPT
        from llm import ChatResponse

        kind = "handover" if messages[0]["content"] == HANDOVER_PROMPT else "summary"
        self.calls.append((kind, messages[1]["content"]))
        n = sum(1 for k, _ in self.calls if k == kind)
        return ChatResponse(text=f"{kind.upper()}-{n}")

    def material(self, kind: str, n: int = 1) -> str:
        return [m for k, m in self.calls if k == kind][n - 1]


def _session(tmp: Path):
    from session import Session

    return Session(str(tmp), "test-model", SYSTEM)


def _round(session, path: str, result: str) -> None:
    """One tool round: the assistant reads *path*, the tool returns *result*."""
    from llm import ToolCall

    call = ToolCall(id=_next_call_id("call"), name="read_file", arguments={"path": path})
    session.append_assistant("", [call])
    session.append_tool_result(call.id, "read_file", result)


def _sent(session) -> list[dict]:
    from session_context import assemble_context

    return assemble_context(session, [])


def _client(recorder: _Recorder) -> _StubClient:
    # Turn calls must never happen here: an empty script makes one fail loudly.
    return _StubClient([], max_calls=0, summarizer=recorder)


def check_earlier_turns(tmp: Path) -> list[str]:
    import compaction
    from session_context import _HANDOVER_FRAME, _SUMMARY_FRAME

    s = _session(tmp)
    s.append_user("TASK-ONE")
    _round(s, "a.py", "T1_RESULT_MARKER")
    s.append_assistant("ANSWER-ONE")
    s.append_user("TASK-TWO")
    task = len(s._messages) - 1
    _round(s, "b.py", "T2_FIRST_MARKER")
    _round(s, "c.py", "T2_NEWEST_MARKER")
    rec = _Recorder()
    folded = compaction.fold(s, _client(rec))
    failures = []
    if not folded:
        return ["fold reported nothing to fold"]
    if [k for k, _ in rec.calls] != ["handover", "summary"]:
        failures.append(f"calls were {[k for k, _ in rec.calls]}, expected the hand-over first, then the summary")
        return failures

    summary_in = rec.material("summary")
    if "TASK-ONE" not in summary_in or "ANSWER-ONE" not in summary_in:
        failures.append("the summary did not read the earlier turn's request and answer")
    if "T1_RESULT_MARKER" in summary_in:
        failures.append("the summary read an earlier turn's tool result, which the model never saw")
    if "TASK-TWO" in summary_in or "T2_" in summary_in:
        failures.append("the summary read the in-flight turn")
    if s._summary_covers != task:
        failures.append(f"summary watermark is {s._summary_covers}, expected the task index {task}")

    handover_in = rec.material("handover")
    if "TASK-TWO" not in handover_in or "T2_FIRST_MARKER" not in handover_in:
        failures.append("the hand-over did not read the task and the first round")
    if "T2_NEWEST_MARKER" in handover_in:
        failures.append("the hand-over read the newest round, which stays verbatim")
    if "T1_RESULT_MARKER" in handover_in or "ANSWER-ONE" in handover_in:
        failures.append("the hand-over read an earlier turn")

    sent = _sent(s)
    expected = [
        ("system", SYSTEM),
        ("user", _SUMMARY_FRAME + "SUMMARY-1"),
        ("user", "TASK-TWO"),
        ("user", _HANDOVER_FRAME + "HANDOVER-1"),
    ]
    if [(m.get("role"), m.get("content")) for m in sent[:4]] != expected:
        failures.append(f"context head is {[(m.get('role'), str(m.get('content'))[:30]) for m in sent[:4]]}")
    if sent[4:] != s._messages[-2:]:
        failures.append("the newest round is not sent verbatim after the hand-over")
    s.close()
    return failures


def check_steer_in_folded_range(tmp: Path) -> list[str]:
    import compaction

    s = _session(tmp)
    s.append_user("TASK")
    _round(s, "a.py", "R1")
    s.append_steer("STEER-MARKER")
    _round(s, "b.py", "R2")
    rec = _Recorder()
    compaction.fold(s, _client(rec))
    failures = []
    handover_in = rec.material("handover")
    if "harness: " not in handover_in or "STEER-MARKER" not in handover_in.split("harness: ", 1)[-1]:
        failures.append("the steer did not reach the hand-over labelled 'harness'")
    if _sent(s)[1].get("content") != "TASK":
        failures.append("the steer displaced the task as the turn's start")
    s.close()
    return failures


def check_second_fold_chains(tmp: Path) -> list[str]:
    import compaction
    from session_context import _HANDOVER_FRAME

    s = _session(tmp)
    s.append_user("TASK")
    _round(s, "a.py", "R1")
    _round(s, "b.py", "R2")
    rec = _Recorder()
    client = _client(rec)
    compaction.fold(s, client)
    _round(s, "c.py", "R3")
    _round(s, "d.py", "R4")
    folded = compaction.fold(s, client)
    failures = []
    if not folded or len([k for k, _ in rec.calls if k == "handover"]) != 2:
        return ["the second fold did not write a second hand-over"]
    second = rec.material("handover", 2)
    if "your earlier hand-over: HANDOVER-1" not in second:
        failures.append("the second hand-over did not read the first")
    if "R2" not in second or "R3" not in second:
        failures.append("the second hand-over missed rows written after the first")
    if "R1" in second:
        failures.append("the second hand-over re-read rows the first already covered")
    if "R4" in second:
        failures.append("the second hand-over read the newest round")
    sent = _sent(s)
    if [m.get("content") for m in sent[1:3]] != ["TASK", _HANDOVER_FRAME + "HANDOVER-2"]:
        failures.append("the context does not show the task, then only the newest hand-over")
    if sent[3:] != s._messages[-2:]:
        failures.append("the newest round is not sent verbatim after the second hand-over")
    s.close()
    return failures


def check_nothing_to_fold(tmp: Path) -> list[str]:
    import compaction

    s = _session(tmp)
    s.append_user("TASK")
    _round(s, "a.py", "R1")
    rec = _Recorder()
    failures = []
    if compaction.fold(s, _client(rec)):
        failures.append("a turn with one round reported a fold")
    _round(s, "b.py", "R2")
    compaction.fold(s, _client(rec))
    calls = len(rec.calls)
    if compaction.fold(s, _client(rec)):
        failures.append("a fold with no new round since the last one reported a fold")
    if len(rec.calls) != calls or not rec.calls:
        failures.append(f"the model was called when nothing could be folded ({rec.calls})")
    s.close()
    return failures


def check_survives_resume(tmp: Path) -> list[str]:
    import compaction
    from session import Session

    s = _session(tmp)
    s.append_user("TASK")
    _round(s, "a.py", "R1")
    _round(s, "b.py", "R2")
    compaction.fold(s, _client(_Recorder()))
    _round(s, "c.py", "R3")  # the fold itself is saved with the next append
    before = _sent(s)
    session_id = s.session_id
    s.close()
    resumed = Session.resume(str(tmp), "test-model", SYSTEM, session_id)
    failures = []
    if (resumed._handover, resumed._handover_covers) != (s._handover, s._handover_covers):
        failures.append(
            f"resume restored hand-over {resumed._handover!r}@{resumed._handover_covers}, "
            f"saved {s._handover!r}@{s._handover_covers}"
        )
    if _sent(resumed) != before:
        failures.append("the resumed session sends a different context")
    resumed.close()
    return failures


def main() -> int:
    all_failures: list[str] = []
    for label, fn in (
        ("earlier-turns", check_earlier_turns),
        ("steer-in-folded-range", check_steer_in_folded_range),
        ("second-fold-chains", check_second_fold_chains),
        ("nothing-to-fold", check_nothing_to_fold),
        ("survives-resume", check_survives_resume),
    ):
        tmp = Path(tempfile.mkdtemp(prefix="compaction-layout-"))
        try:
            failures = fn(tmp)
        except Exception as exc:  # a raised exception is itself a failure
            failures = [f"raised {type(exc).__name__}: {exc}"]
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        for f in failures:
            print(f"FAIL [{label}]: {f}", file=sys.stderr)
        all_failures.extend(failures)
    if all_failures:
        return 1
    print(
        "PASS: a fold reads earlier turns as the model saw them and stops at the task, "
        "hands over this turn up to its newest round (steers included), chains a "
        "second hand-over onto the first, declines when nothing is left, and survives resume"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
