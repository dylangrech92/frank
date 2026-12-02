"""The agent supervisor stops a run on inactivity, never on total time.

``runtime/watchdog.run_until_idle`` supervises every agent the MCP server and
the benchmark runner start. These checks run REAL child processes (small
``python -c`` programs; no mocks) with the limits shrunk to fractions of a
second, and assert:

a. A child that keeps writing to stderr runs past several idle limits and is
   not stopped — even when its writes carry no newline (a streamed reply).
b. A child that goes silent is stopped after the idle limit, and the
   grandchild it started dies with it (the whole process group is killed).
c. Output on stdout is not activity: a child that writes only to stdout is
   stopped as idle.
d. stdin is delivered whole (a 256 KB prompt) and stdout is captured.
e. The optional total-time cap still stops a busy child (benchmark runner).
f. The MCP server's runner reports an idle stop as an error naming the cause,
   and returns the child's JSON envelope on a normal exit.
g. Cancelling the MCP server's runner (a client that gives up) kills the busy
   agent instead of leaving it running and holding the instance lock.

Exits 0 on success, prints ``FAIL [...]`` lines to stderr and exits 1
otherwise. Runs with the repo root on ``sys.path`` (evals/run.py sets it).
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import textwrap
import time
from pathlib import Path

from runtime.watchdog import run_until_idle

_IDLE = 0.5
# The watchdog polls once a second, so a stop lands within idle + poll + slack.
_STOP_WITHIN = _IDLE + 2.5


def _py(code: str) -> list[str]:
    return [sys.executable, "-c", textwrap.dedent(code)]


def _run(code: str, **kwargs):
    kwargs.setdefault("idle_timeout_s", _IDLE)
    return run_until_idle(_py(code), cwd=tempfile.gettempdir(), env=dict(os.environ), **kwargs)


def check_busy_child_survives() -> list[str]:
    """a. stderr writes without newlines keep a 4x-idle child alive."""
    run = _run(
        f"""
        import sys, time
        end = time.monotonic() + {4 * _IDLE}
        while time.monotonic() < end:
            sys.stderr.write("."); sys.stderr.flush(); time.sleep(0.1)
        print("done")
        """
    )
    if run["timed_out"]:
        return [f"a busy child was stopped: {run['timeout_reason']}"]
    if run["returncode"] != 0 or run["stdout"].strip() != "done":
        return [f"busy child did not finish cleanly: rc={run['returncode']} stdout={run['stdout']!r}"]
    return []


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def check_silent_child_stopped_with_group() -> list[str]:
    """b. A silent child is stopped after the idle limit, its grandchild too."""
    started = time.monotonic()
    run = _run(
        """
        import subprocess, sys, time
        grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        sys.stderr.write(f"grandchild={grandchild.pid}\\n"); sys.stderr.flush()
        time.sleep(60)
        """
    )
    took = time.monotonic() - started
    failures = []
    if not run["timed_out"] or "no stderr output" not in (run["timeout_reason"] or ""):
        failures.append(f"silent child not stopped as idle: {run['timeout_reason']!r}")
    if took > _STOP_WITHIN:
        failures.append(f"stop took {took:.1f}s, expected <= {_STOP_WITHIN:.1f}s")
    line = next((ln for ln in run["stderr"].splitlines() if ln.startswith("grandchild=")), None)
    if line is None:
        return failures + [f"grandchild pid not reported: {run['stderr']!r}"]
    pid = int(line.split("=", 1)[1])
    deadline = time.monotonic() + 3
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    if _alive(pid):
        os.kill(pid, 9)
        failures.append("the grandchild outlived the stop — the process group was not killed")
    return failures


def check_stdout_is_not_activity() -> list[str]:
    """c. A child writing only to stdout is stopped as idle."""
    run = _run(
        """
        import sys, time
        while True:
            sys.stdout.write("x\\n"); sys.stdout.flush(); time.sleep(0.1)
        """,
        hard_timeout_s=8 * _IDLE,  # backstop so a regression fails instead of hanging
    )
    if not (run["timeout_reason"] or "").startswith("no stderr output"):
        return [f"a stdout-only child was not stopped as idle — stdout counted as activity: {run['timeout_reason']!r}"]
    return []


def check_stdin_delivered_stdout_captured() -> list[str]:
    """d. A 256 KB prompt reaches the child whole; its stdout comes back."""
    prompt = "p" * (256 * 1024)
    run = _run(
        """
        import sys
        data = sys.stdin.read()
        print(len(data), data[:3])
        """,
        stdin_text=prompt,
    )
    if run["timed_out"] or run["stdout"].strip() != f"{len(prompt)} ppp":
        return [f"stdin not delivered whole: timed_out={run['timed_out']} stdout={run['stdout'][:80]!r}"]
    return []


def check_hard_cap_still_works() -> list[str]:
    """e. hard_timeout_s stops a child that is busy forever."""
    run = _run(
        """
        import sys, time
        while True:
            sys.stderr.write("."); sys.stderr.flush(); time.sleep(0.1)
        """,
        idle_timeout_s=30,
        hard_timeout_s=0.8,
    )
    if not run["timed_out"] or not (run["timeout_reason"] or "").startswith("hard timeout"):
        return [f"hard cap did not stop a busy child: {run['timeout_reason']!r}"]
    return []


def check_mcp_runner_wiring() -> list[str]:
    """f. mcp_server's runner: idle stop becomes a named error; a normal exit returns the envelope."""
    import mcp_server

    failures = []
    saved = (mcp_server.MAIN_PY, mcp_server.IDLE_TIMEOUT_S)
    with tempfile.TemporaryDirectory() as tmp:
        silent = Path(tmp, "silent.py")
        silent.write_text("import sys, time\nsys.stderr.write('booting\\n')\ntime.sleep(60)\n")
        ok = Path(tmp, "ok.py")
        ok.write_text(
            "import json, sys\nprompt = sys.stdin.read()\n"
            "print(json.dumps({'envelope': 1, 'status': 'ok', 'answer': prompt}))\n"
        )
        read_fd, write_fd = os.pipe()  # stands in for the instance-lock fd
        try:
            mcp_server.IDLE_TIMEOUT_S = _IDLE
            mcp_server.MAIN_PY = silent
            try:
                asyncio.run(mcp_server._run_agent_locked("code", "task", tmp, None, write_fd))
            except RuntimeError as exc:
                if "stopped: no stderr output" not in str(exc) or "booting" not in str(exc):
                    failures.append(f"idle stop error lacks cause or stderr tail: {exc}")
            else:
                failures.append("a silent agent was not stopped by the MCP runner")

            mcp_server.MAIN_PY = ok
            envelope = asyncio.run(mcp_server._run_agent_locked("code", "  hello  ", tmp, None, write_fd))
            if envelope != {"envelope": 1, "status": "ok", "answer": "hello"}:
                failures.append(f"normal exit did not return the envelope: {envelope!r}")
        finally:
            mcp_server.MAIN_PY, mcp_server.IDLE_TIMEOUT_S = saved
            os.close(read_fd)
            os.close(write_fd)
    return failures


def check_mcp_cancel_kills_agent() -> list[str]:
    """g. A cancelled MCP call kills the agent it started."""
    import mcp_server

    saved = mcp_server.MAIN_PY
    with tempfile.TemporaryDirectory() as tmp:
        pid_file = Path(tmp, "pid")
        busy = Path(tmp, "busy.py")
        busy.write_text(
            "import os, sys, time\n"
            f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
            # Busy for 10s, then exits by itself, so a regression fails instead of hanging.
            "end = time.monotonic() + 10\n"
            "while time.monotonic() < end:\n    sys.stderr.write('.'); sys.stderr.flush(); time.sleep(0.1)\n"
        )
        read_fd, write_fd = os.pipe()

        async def scenario() -> bool:
            """Return whether the agent died within 3s of the cancel."""
            task = asyncio.create_task(mcp_server._run_agent_locked("code", "task", tmp, None, write_fd))
            deadline = time.monotonic() + 10
            while not pid_file.exists() or not pid_file.read_text():
                if time.monotonic() > deadline or task.done():
                    raise RuntimeError("the busy agent never started")
                await asyncio.sleep(0.05)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            pid = int(pid_file.read_text())
            deadline = time.monotonic() + 3
            while _alive(pid) and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            return not _alive(pid)

        try:
            mcp_server.MAIN_PY = busy
            died = asyncio.run(scenario())
        finally:
            mcp_server.MAIN_PY = saved
            os.close(read_fd)
            os.close(write_fd)
    if not died:
        return ["a cancelled MCP call left its agent running"]
    return []


def main() -> int:
    all_failures: list[str] = []
    for label, fn in (
        ("busy-child-survives", check_busy_child_survives),
        ("silent-child-stopped-with-group", check_silent_child_stopped_with_group),
        ("stdout-is-not-activity", check_stdout_is_not_activity),
        ("stdin-delivered-stdout-captured", check_stdin_delivered_stdout_captured),
        ("hard-cap-still-works", check_hard_cap_still_works),
        ("mcp-runner-wiring", check_mcp_runner_wiring),
        ("mcp-cancel-kills-agent", check_mcp_cancel_kills_agent),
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
        "PASS: agents are stopped only after the idle limit with no stderr output "
        "(group killed, stdout not counted), never for total time unless a hard "
        "cap is asked for; stdin/stdout round-trip; the MCP runner reports both outcomes "
        "and kills the agent when the call is cancelled"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
