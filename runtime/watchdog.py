"""Run a child agent process that is stopped only when it goes quiet.

An agent run may legitimately take hours, so nothing here bounds total time by
default. What a supervisor can bound is inactivity: the agent writes telemetry
to stderr as it works (tool calls, context sizes, streamed answer text, and
llm.py's generation notice while a long reply is being produced), so a child
that writes no new stderr bytes for *idle_timeout_s* seconds is stuck. It is
then killed together with its whole process group, so the language servers
it started die with it instead of being orphaned.

stdout is not an activity signal: a one-shot child writes it once, at the end.
"""

from __future__ import annotations

import os
import signal
import subprocess  # noqa: S404 - runs this harness's own main.py, never user input
import threading
import time
from typing import IO, TypedDict

_POLL_SECONDS = 1.0
_READ_CHUNK_BYTES = 65536


class SupervisedRun(TypedDict):
    """Outcome of ``run_until_idle``."""

    stdout: str
    stderr: str
    returncode: int | None
    timed_out: bool
    timeout_reason: str | None
    wall_s: float


def run_until_idle(
    cmd: list[str],
    *,
    cwd: str,
    env: dict[str, str] | None,
    idle_timeout_s: float,
    stdin_text: str | None = None,
    hard_timeout_s: float | None = None,
    pass_fds: tuple[int, ...] = (),
    stop: threading.Event | None = None,
) -> SupervisedRun:
    """Run *cmd* to completion unless its stderr stays silent for *idle_timeout_s*.

    Both pipes are drained by reader threads in raw chunks, so activity counts
    the moment any stderr byte arrives — a streamed reply with no newline yet
    still proves the child is alive. *stdin_text* is written by its own thread
    and the pipe closed, so a child that never reads stdin cannot block the
    watchdog. *hard_timeout_s* is a total-time cap for callers that want one
    (the benchmark runner); agent supervisors leave it ``None``. Setting
    *stop* kills the child the same way, for a caller that was cancelled.

    Returns:
        The captured output, the exit code (``None`` only if the child could
        not be reaped after a kill), and whether and why it was killed.

    Raises:
        OSError: When the child cannot be started.
    """
    start = time.monotonic()
    proc = subprocess.Popen(  # noqa: S603
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=pass_fds,
        start_new_session=True,
    )

    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    last_activity = [time.monotonic()]

    def _drain(stream: IO[bytes], chunks: list[bytes], is_activity: bool) -> None:
        fd = stream.fileno()
        try:
            while chunk := os.read(fd, _READ_CHUNK_BYTES):
                chunks.append(chunk)
                if is_activity:
                    last_activity[0] = time.monotonic()
        finally:
            stream.close()

    def _feed(stream: IO[bytes], text: str) -> None:
        try:
            stream.write(text.encode("utf-8"))
        except BrokenPipeError:
            pass  # the child exited first; its return code says why
        finally:
            try:
                stream.close()
            except BrokenPipeError:
                pass

    assert proc.stdout is not None and proc.stderr is not None
    threads = [
        threading.Thread(target=_drain, args=(proc.stdout, stdout_chunks, False), daemon=True),
        threading.Thread(target=_drain, args=(proc.stderr, stderr_chunks, True), daemon=True),
    ]
    if stdin_text is not None:
        assert proc.stdin is not None
        threads.append(threading.Thread(target=_feed, args=(proc.stdin, stdin_text), daemon=True))
    for t in threads:
        t.start()

    timeout_reason = None
    while True:
        try:
            proc.wait(timeout=_POLL_SECONDS)
            break
        except subprocess.TimeoutExpired:
            now = time.monotonic()
            idle_for = now - last_activity[0]
            if idle_for > idle_timeout_s:
                timeout_reason = f"no stderr output for {idle_for:.0f}s (idle limit {idle_timeout_s:g}s)"
                break
            if hard_timeout_s is not None and now - start > hard_timeout_s:
                timeout_reason = f"hard timeout after {hard_timeout_s:g}s"
                break
            if stop is not None and stop.is_set():
                timeout_reason = "stopped by the caller"
                break

    if timeout_reason is not None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # pgid == pid: start_new_session
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass

    # A grandchild that outlived a normal exit can hold the pipes open; the
    # child's own output is already complete, so don't wait on it forever.
    for t in threads:
        t.join(timeout=5)

    return {
        "stdout": b"".join(stdout_chunks).decode("utf-8", errors="replace"),
        "stderr": b"".join(stderr_chunks).decode("utf-8", errors="replace"),
        "returncode": proc.returncode,
        "timed_out": timeout_reason is not None,
        "timeout_reason": timeout_reason,
        "wall_s": time.monotonic() - start,
    }
