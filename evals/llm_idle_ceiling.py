"""No-progress ceiling on the streaming LLM path, driven directly.

``llm._read_sse_response`` consumes an SSE ``text/event-stream`` chat response.
Its ``requests`` timeouts bound the connect phase and the per-read *gap*, but
any SSE line resets the gap timer — keep-alive lines and empty deltas
included — so a stream can stay open forever without generating anything.
The no-progress ceiling bounds exactly that: the time since the last chunk that
carried answer text, reasoning, or a tool-call fragment. Total time is not
bounded: a reply that keeps generating runs for as long as it needs.

This script drives the real production code — ``llm._read_sse_response``
directly and ``LLMClient.chat`` end-to-end with a stubbed request seam (no
network) — and asserts:

a. A stream that sends only keep-alive lines and empty deltas raises
   ``ResponseIdleError`` within the idle limit + 1s.
b. The message reports how long the stream went without progress and the work
   thrown away (accumulated assistant-text characters, tool-call fragments).
c. A stream that keeps producing answer text for 4x the idle limit completes —
   total time is never a reason to abandon a productive reply.
d. Progress that never reaches ``on_delta`` — reasoning alone, then tool-call
   fragments alone, each for 2x the idle limit — also keeps the stream alive, and a "still generating" notice reaches stderr
   while it lasts, so an output-watching supervisor sees the agent is working.
e. A normal stream (content + tool-call fragments split across chunks + a final
   usage chunk with empty choices + ``[DONE]``) parses unchanged.
f. A breach does NOT retry: driven through ``chat`` with the request seam
   counted, it raises after exactly one request issue.

The limits are injected by monkeypatching ``llm._IDLE_CEILING_SECONDS`` and
``llm._GENERATION_NOTICE_SECONDS`` (read once at ``_read_sse_response`` entry),
always restored in a finally.

Exits 0 on success, prints ``FAIL: <reason>`` to stderr and exits 1 otherwise.
Runs with the repo root on ``sys.path`` (evals/run.py inserts it before exec'ing
this file); touches no repo files and makes no network calls.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import time

_IDLE = 0.3


def _sse(obj) -> str:
    """Render one SSE ``data:`` line carrying *obj* as JSON."""
    return "data: " + json.dumps(obj)


def _keepalive_source(sleep_s: float = 0.05, first: list[str] | None = None):
    """Yield *first* lines, then keep-alive lines forever — open, but no progress."""
    yield from first or []
    while True:
        yield ": keep-alive"
        time.sleep(sleep_s)
        yield _sse({"choices": [{"delta": {}}]})
        time.sleep(sleep_s)


def _timed_source(make_chunk, seconds: float, sleep_s: float = 0.05, done: bool = True):
    """Yield ``make_chunk(i)`` every *sleep_s* for *seconds*, then ``[DONE]`` if *done*."""
    end = time.monotonic() + seconds
    i = 0
    while time.monotonic() < end:
        yield make_chunk(i)
        i += 1
        time.sleep(sleep_s)
    if done:
        yield "data: [DONE]"


@contextlib.contextmanager
def _limits(idle: float, notice: float = 3600.0):
    import llm

    saved = (llm._IDLE_CEILING_SECONDS, llm._GENERATION_NOTICE_SECONDS)
    llm._IDLE_CEILING_SECONDS, llm._GENERATION_NOTICE_SECONDS = idle, notice
    try:
        yield
    finally:
        llm._IDLE_CEILING_SECONDS, llm._GENERATION_NOTICE_SECONDS = saved


def check_idle_stream_raises_bounded() -> list[str]:
    """a. Keep-alives only: ResponseIdleError within idle + 1s."""
    import llm

    with _limits(_IDLE):
        started = time.monotonic()
        try:
            llm._read_sse_response(_keepalive_source(), lambda _p: None, started)
        except llm.ResponseIdleError:
            pass
        except Exception as exc:
            return [f"raised {type(exc).__name__}, expected ResponseIdleError: {exc}"]
        else:
            return ["a keep-alive-only stream never raised"]
        took = time.monotonic() - started
    if took > _IDLE + 1.0:
        return [f"breach took {took:.2f}s, expected <= {_IDLE + 1.0:.2f}s"]
    return []


def check_breach_message_reports_work() -> list[str]:
    """b. The message names the idle time and the work thrown away."""
    import llm

    first = [_sse({"choices": [{"delta": {"content": "abc"}}]})]
    with _limits(_IDLE):
        try:
            llm._read_sse_response(_keepalive_source(first=first), lambda _p: None, time.monotonic())
        except llm.ResponseIdleError as exc:
            msg = str(exc)
        else:
            return ["stream did not raise — cannot inspect the message"]
    failures = []
    if re.search(r"no progress for \d+(\.\d+)?s", msg) is None:
        failures.append(f"message does not report the idle time: {msg!r}")
    if "3 accumulated assistant-text" not in msg:
        failures.append(f"message does not report the 3 accumulated characters: {msg!r}")
    if "tool-call fragment" not in msg:
        failures.append(f"message does not report tool-call fragments: {msg!r}")
    return failures


def check_productive_stream_outlives_limit() -> list[str]:
    """c. Answer text for 4x the idle limit: completes with every fragment."""
    import llm

    seen: list[str] = []
    source = _timed_source(
        lambda _i: _sse({"choices": [{"delta": {"content": "x"}}]}), seconds=4 * _IDLE
    )
    with _limits(_IDLE):
        try:
            resp = llm._read_sse_response(source, seen.append, time.monotonic())
        except Exception as exc:
            return [f"a productive stream was abandoned: {type(exc).__name__}: {exc}"]
    if not resp.text or resp.text != "x" * len(seen):
        return [f"text not assembled from every fragment: {len(resp.text)} chars vs {len(seen)} deltas"]
    return []


def check_hidden_progress_keeps_alive_and_is_announced() -> list[str]:
    """d. Reasoning and tool-call fragments count as progress and are announced."""
    import llm

    def fragment(arguments: str) -> str:
        return _sse({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "c1", "function": {"name": "write_file", "arguments": arguments}}
        ]}}]})

    def source():
        # Each kind alone outlasts the limit, so dropping either from progress fails.
        yield from _timed_source(
            lambda _i: _sse({"choices": [{"delta": {"reasoning_content": "think "}}]}),
            seconds=2 * _IDLE, done=False,
        )
        yield fragment('{"content": "')
        yield from _timed_source(lambda _i: fragment("y"), seconds=2 * _IDLE, done=False)
        yield fragment('"}')
        yield _sse({"choices": [{"delta": {"content": "done"}}]})
        yield "data: [DONE]"

    err = io.StringIO()
    with _limits(_IDLE, notice=0.2), contextlib.redirect_stderr(err):
        try:
            resp = llm._read_sse_response(source(), lambda _p: None, time.monotonic())
        except Exception as exc:
            return [f"hidden progress did not keep the stream alive: {type(exc).__name__}: {exc}"]
    failures = []
    if resp.text != "done" or not resp.reasoning or len(resp.tool_calls) != 1:
        failures.append(
            f"stream not assembled: text={resp.text!r} reasoning={len(resp.reasoning)} "
            f"tool_calls={len(resp.tool_calls)}"
        )
    notices = err.getvalue().count("llm: still generating")
    if notices < 2:
        failures.append(f"expected >= 2 'still generating' notices on stderr, got {notices}: {err.getvalue()!r}")
    return failures


def check_normal_stream_parses_unchanged() -> list[str]:
    """e. A normal stream (usage chunk + [DONE]) parses exactly as before."""
    import llm

    lines = [
        _sse({"choices": [{"delta": {"content": "Hello "}}]}),
        _sse({"choices": [{"delta": {"content": "world"}}]}),
        _sse({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "call_abc", "function": {"name": "do_it", "arguments": '{"a"'}}
        ]}}]}),
        _sse({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ": 1}"}}]}}]}),
        _sse({"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 7}}),
        "data: [DONE]",
    ]
    seen: list[str] = []
    resp = llm._read_sse_response(iter(lines), seen.append, time.monotonic())

    failures = []
    if resp.text != "Hello world":
        failures.append(f"text not joined correctly: {resp.text!r}")
    if seen != ["Hello ", "world"]:
        failures.append(f"on_delta did not receive each fragment once: {seen!r}")
    if len(resp.tool_calls) != 1:
        failures.append(f"expected exactly 1 tool call, got {len(resp.tool_calls)}")
    elif resp.tool_calls[0].name != "do_it" or resp.tool_calls[0].arguments != {"a": 1}:
        failures.append(f"tool call not merged/parsed: {resp.tool_calls[0]!r}")
    if (resp.prompt_tokens, resp.completion_tokens) != (11, 7):
        failures.append(f"usage not captured: {resp.prompt_tokens!r}/{resp.completion_tokens!r}")
    return failures


class _StreamResponse:
    """Minimal stand-in for a streaming 2xx ``requests.Response``."""

    def __init__(self, line_source) -> None:
        self.status_code = 200
        self.headers = {"Content-Type": "text/event-stream"}
        self._line_source = line_source

    def iter_lines(self):
        return self._line_source


def check_breach_does_not_retry() -> list[str]:
    """f. End-to-end via chat(): a breach raises after exactly one request issue."""
    import llm
    from config import LLMConfig

    client = llm.LLMClient(LLMConfig(base_url="http://stub", api_key="k", model="m", stream=True))
    issues = {"n": 0}

    def _stub_request_with_retry(_url, _body, _headers, _stream):
        issues["n"] += 1
        return _StreamResponse(_keepalive_source()), time.monotonic()

    client._request_with_retry = _stub_request_with_retry  # type: ignore[method-assign]

    with _limits(_IDLE):
        try:
            client.chat([{"role": "user", "content": "hi"}], on_delta=lambda _p: None)
        except llm.ResponseIdleError:
            pass
        except Exception as exc:
            return [f"chat raised {type(exc).__name__}, expected ResponseIdleError: {exc}"]
        else:
            return ["chat did not raise — the idle ceiling never fired end-to-end"]
    if issues["n"] != 1:
        return [f"request was issued {issues['n']} times — an idle breach must not retry"]
    return []


def main() -> int:
    all_failures: list[str] = []
    for label, fn in (
        ("idle-stream-raises-bounded", check_idle_stream_raises_bounded),
        ("breach-message-reports-work", check_breach_message_reports_work),
        ("productive-stream-outlives-limit", check_productive_stream_outlives_limit),
        ("hidden-progress-alive-and-announced", check_hidden_progress_keeps_alive_and_is_announced),
        ("normal-stream-parses-unchanged", check_normal_stream_parses_unchanged),
        ("breach-does-not-retry", check_breach_does_not_retry),
    ):
        try:
            failures = fn()
        except Exception as exc:  # a raised exception is itself a failure
            failures = [f"{label} raised {type(exc).__name__}: {exc}"]
        for f in failures:
            print(f"FAIL [{label}]: {f}", file=sys.stderr)
        all_failures.extend(failures)

    if all_failures:
        return 1
    print(
        "PASS: a stream with no progress trips the idle ceiling (bounded, message "
        "reports the idle time and discarded work, never retried); a productive "
        "stream outlives it, hidden progress included and announced on stderr; a "
        "normal stream parses unchanged"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
