"""MCP server exposing coding_agent behind five mode-specific tools.

Each tool takes a ``prompt`` (simple natural-language direction from the
orchestrator) and a ``working_dir`` (the target project root).  The server
invokes the coding agent as a one-shot subprocess (``main.py -p - --json
--mode <mode>``), parses the JSON envelope, and returns the result.

The five tools:

- ``research`` — read-only investigation (LSP, search, navigation).  Returns
  natural-language findings.
- ``code`` — make precise code changes (edit, refactor, format).  Returns JSON
  with files-changed, verification status, and a summary.
- ``qa`` — run tests and debug (test runner, commands, DAP).  Returns JSON
  with verification runs and findings.
- ``performance_debug`` — profile runtime performance and report hotspots.
- ``verify`` — drive a real browser to check a running system against a brief.
  Returns JSON with an evidence-backed verdict, per-assertion breakdown, and
  the run's artifact paths.

Each mode's instructions and complete tool set live in ``modes.py``. The
agent subprocess loads them itself via ``--mode``; this server forwards the
orchestrator's prompt unmodified and never alters the agent's own
SYSTEM_PROMPT.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from pathlib import Path

from mcp.server.fastmcp import FastMCP, Context

import instance_lock
from runtime.watchdog import run_until_idle

# ---------------------------------------------------------------------------
# Paths and defaults
# ---------------------------------------------------------------------------

AGENT_DIR = Path(__file__).resolve().parent
MAIN_PY = AGENT_DIR / "main.py"

# A run is stopped only after this long with no stderr output from the agent.
# There is no total-time cap: a task may run for hours while it keeps working.
IDLE_TIMEOUT_S = 1800

_STDERR_TAIL_LINES = 20

_HEARTBEAT_INTERVAL_S = 10


# ---------------------------------------------------------------------------
# Agent invocation
# ---------------------------------------------------------------------------


def _stderr_tail(stderr: str) -> str:
    """Return the last N lines of stderr for error diagnostics."""
    lines = stderr.splitlines()
    if len(lines) <= _STDERR_TAIL_LINES:
        return stderr.strip()
    return "\n".join(lines[-_STDERR_TAIL_LINES:])


async def _run_agent(
    mode: str,
    prompt: str,
    working_dir: str,
    ctx: Context | None = None,
) -> dict:
    """Invoke the coding agent as a subprocess and return the parsed JSON envelope.

    Sends a progress notification every ``_HEARTBEAT_INTERVAL_S`` while the
    subprocess runs, so clients that set ``resetTimeoutOnProgress`` (e.g.
    opencode) keep the call open for as long as the agent works. The agent is
    stopped only after ``IDLE_TIMEOUT_S`` with no stderr output — never for
    total time.

    Args:
        mode: One of ``"research"``, ``"code"``, ``"qa"``, ``"performance_debug"``,
            ``"verify"`` — passed to the subprocess as ``--mode``, which loads that
            mode's complete tool set and instructions inside the agent itself.
        prompt: The orchestrator's natural-language direction, sent as-is.
        working_dir: The target project root (becomes the agent's CWD).
        ctx: Optional MCP context for progress notifications.

    Returns:
        The parsed JSON envelope dict from the agent's ``--json`` output.

    Raises:
        RuntimeError: If the subprocess goes idle, fails to start, or produces
            unparseable output.
    """
    lock_fd = instance_lock.acquire()
    try:
        return await _run_agent_locked(mode, prompt, working_dir, ctx, lock_fd)
    finally:
        os.close(lock_fd)


async def _run_agent_locked(
    mode: str,
    prompt: str,
    working_dir: str,
    ctx: Context | None,
    lock_fd: int,
) -> dict:
    """Body of ``_run_agent`` once the machine-wide instance lock is held."""
    working_path = Path(working_dir).expanduser().resolve()
    if not working_path.is_dir():
        raise RuntimeError(f"working_dir does not exist or is not a directory: {working_path}")

    async def _heartbeat() -> None:
        elapsed = 0
        while True:
            await asyncio.sleep(_HEARTBEAT_INTERVAL_S)
            elapsed += _HEARTBEAT_INTERVAL_S
            if ctx is not None:
                await ctx.report_progress(elapsed, None, f"agent running ({elapsed}s elapsed)")

    heartbeat = asyncio.create_task(_heartbeat())
    # A cancelled call must not leave the agent running (and holding the
    # instance lock): the supervising thread outlives the await, so signal it.
    stop = threading.Event()
    try:
        run = await asyncio.to_thread(
            run_until_idle,
            [sys.executable, str(MAIN_PY), "-p", "-", "--json", "--mode", mode],
            cwd=str(working_path),
            env={**os.environ, instance_lock.ENV_FD: str(lock_fd)},
            idle_timeout_s=IDLE_TIMEOUT_S,
            stdin_text=prompt.strip(),
            pass_fds=(lock_fd,),
            stop=stop,
        )
    except OSError as exc:
        raise RuntimeError(f"failed to start coding agent subprocess: {exc}") from exc
    finally:
        stop.set()
        heartbeat.cancel()
        try:
            await heartbeat
        except asyncio.CancelledError:
            pass

    stdout_text = run["stdout"]
    stderr_text = run["stderr"]

    if run["timed_out"]:
        raise RuntimeError(
            f"coding agent stopped: {run['timeout_reason']}.\n"
            f"stderr (tail):\n{_stderr_tail(stderr_text)}"
        )

    if run["returncode"] != 0:
        # A nonzero exit usually still carries the real failure reason in the
        # stdout JSON envelope (main.py exits 1 on a status=error envelope) —
        # include its head so the caller sees the cause, not just telemetry.
        tail = _stderr_tail(stderr_text)
        raise RuntimeError(
            f"coding agent exited with code {run['returncode']}.\n"
            f"stdout (first 500 chars): {stdout_text[:500]}\n"
            f"stderr (tail):\n{tail}"
        )

    try:
        return json.loads(stdout_text)
    except json.JSONDecodeError as exc:
        tail = _stderr_tail(stderr_text)
        raise RuntimeError(
            f"coding agent produced unparseable JSON output: {exc}\n"
            f"stdout (first 500 chars): {stdout_text[:500]}\n"
            f"stderr (tail):\n{tail}"
        ) from exc


def _envelope_error(envelope: dict) -> str:
    """Extract a human-readable error from a status=error envelope."""
    return envelope.get("error") or "(agent returned an error with no message)"


def _format_code_result(envelope: dict) -> str:
    """Format the envelope for code mode as a focused JSON string."""
    return json.dumps({
        "status": envelope.get("status"),
        "error": envelope.get("error"),
        "answer": envelope.get("answer"),
        "files_changed": envelope.get("files_changed", []),
        "verified": envelope.get("verified"),
        "declared_unverified": envelope.get("declared_unverified", False),
    }, indent=2)


def _format_qa_result(envelope: dict) -> str:
    """Format the envelope for qa mode as a focused JSON string."""
    return json.dumps({
        "status": envelope.get("status"),
        "error": envelope.get("error"),
        "answer": envelope.get("answer"),
        "verification_runs": envelope.get("verification_runs", []),
    }, indent=2)


def _format_verify_result(envelope: dict) -> str:
    """Format the envelope for verify mode as a focused JSON string.

    The verdict fields are lifted out of the envelope's ``report`` object so the
    orchestrator reads ``verdict`` / ``plan`` / ``assertions`` / ``observations``
    at the top level. When no report was submitted, ``report`` is absent and
    every one of those is reported as null/empty rather than defaulted — a run
    that ended without a verdict must not be readable as one that returned a
    verdict, so the caller can tell "no verdict" from "inconclusive".
    """
    report = envelope.get("report") or {}
    return json.dumps({
        "status": envelope.get("status"),
        "error": envelope.get("error"),
        "verdict": report.get("verdict"),
        "plan": report.get("plan", []),
        "assertions": report.get("assertions", []),
        "observations": report.get("observations", ""),
        "artifacts_dir": envelope.get("artifacts_dir"),
        "trace": envelope.get("trace"),
        "answer": envelope.get("answer"),
    }, indent=2)


def _format_perf_result(envelope: dict) -> str:
    """Format the envelope for performance_debug mode as a focused JSON string."""
    return json.dumps({
        "status": envelope.get("status"),
        "error": envelope.get("error"),
        "answer": envelope.get("answer"),
        "files_changed": envelope.get("files_changed", []),
        "duration_s": envelope.get("duration_s"),
    }, indent=2)


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------

app = FastMCP("coding-agent")


@app.tool()
async def research(prompt: str, working_dir: str, ctx: Context) -> str:
    """Investigate a codebase in read-only mode using LSP code intelligence,
    fuzzy search, and file reading.  Returns findings as natural language.

    Use for: understanding code structure, finding symbol usages, tracing call
    chains, locating implementations, answering questions about the codebase.
    Cannot modify files.

    Args:
        prompt: Natural-language research direction, e.g. "Find all subclasses
            of BaseRepository and show how they override save()".
        working_dir: Absolute path to the target project root.
    """
    try:
        envelope = await _run_agent("research", prompt, working_dir, ctx=ctx)
    except instance_lock.InstanceBusy as exc:
        return str(exc)
    except RuntimeError as exc:
        return f"Error: {exc}"

    if envelope.get("status") != "ok":
        return f"Agent error: {_envelope_error(envelope)}"

    return envelope.get("answer") or "(agent returned no answer)"


@app.tool()
async def code(prompt: str, working_dir: str, ctx: Context) -> str:
    """Make precise code changes in a project using LSP-aware editing tools,
    refactoring, and formatting.  Returns JSON with files-changed, verification
    status, and a summary of what was done.

    Does NOT run tests — use the 'qa' tool for verification.

    Use for: implementing features, fixing bugs, refactoring, renaming symbols,
    applying quick-fixes, formatting.

    Args:
        prompt: Natural-language coding direction, e.g. "Merge UserRepository
            and AccountRepository into a single Repository class following SRP".
        working_dir: Absolute path to the target project root.
    """
    try:
        envelope = await _run_agent("code", prompt, working_dir, ctx=ctx)
    except instance_lock.InstanceBusy as exc:
        return str(exc)
    except RuntimeError as exc:
        return json.dumps({"status": "error", "error": str(exc)}, indent=2)

    return _format_code_result(envelope)


@app.tool()
async def qa(prompt: str, working_dir: str, ctx: Context) -> str:
    """Run tests and verify code correctness in a project.  Returns JSON with
    test results and findings.

    Can run test suites, execute commands, run verification snippets, and debug
    failures with breakpoints and stepping (DAP).

    Does NOT modify code — use the 'code' tool for changes.  Does NOT drive a
    browser — use the 'verify' tool to check a running system end to end.

    Use for: running tests, reproducing bugs, debugging failures, verifying
    changes made by the code tool.

    Args:
        prompt: Natural-language QA direction, e.g. "Run the test suite in
            tests/ and report any failures with their stack traces".
        working_dir: Absolute path to the target project root.
    """
    try:
        envelope = await _run_agent("qa", prompt, working_dir, ctx=ctx)
    except instance_lock.InstanceBusy as exc:
        return str(exc)
    except RuntimeError as exc:
        return json.dumps({"status": "error", "error": str(exc)}, indent=2)

    return _format_qa_result(envelope)


@app.tool()
async def performance_debug(prompt: str, working_dir: str, ctx: Context) -> str:
    """Profile a project's runtime performance and report where improvements
    can be gained.  Measures wall time, CPU, memory, per-function hotspots,
    call counts, and stack depth using native profiling tools (Python/Node/PHP).
    Returns a measured performance report plus any files the profiled runs
    touched.

    Does NOT modify code — use the 'code' tool for changes.

    Use for: finding performance bottlenecks, measuring wall/CPU/memory costs,
    identifying hot functions, profiling memory allocations, tracing call counts
    and recursion depth.

    Args:
        prompt: Natural-language profiling direction, e.g. "Profile
            scripts/import.py and find why it is slow".
        working_dir: Absolute path to the target project root.
    """
    try:
        envelope = await _run_agent("performance_debug", prompt, working_dir, ctx=ctx)
    except instance_lock.InstanceBusy as exc:
        return str(exc)
    except RuntimeError as exc:
        return json.dumps({"status": "error", "error": str(exc)}, indent=2)

    return _format_perf_result(envelope)


@app.tool()
async def verify(prompt: str, working_dir: str, ctx: Context) -> str:
    """Drive a real browser (Playwright) to verify that a RUNNING system behaves
    as described.  Returns JSON with an evidence-backed verdict ('pass', 'fail',
    or 'inconclusive'), the plan it checked, a per-assertion breakdown with the
    evidence behind each one, and the run's artifact paths (screenshots plus a
    Playwright trace.zip).

    Every 'pass' or 'fail' assertion must cite evidence captured during the run —
    an ARIA snapshot, a console message, a network status, an HTTP response, a
    screenshot, or the page URL.  A claim it could not reach or observe comes
    back 'inconclusive', never 'fail'.

    Does NOT modify code and does NOT run unit tests — use 'code' for changes and
    'qa' for the test suite.

    Use for: confirming a deployed change actually works, checking a user flow
    end to end, catching console/network errors on a real page, verifying visual
    or rendered state that a unit test cannot see.

    Args:
        prompt: The verification brief — what changed, the URL and how to reach
            it, and what must not regress.  e.g. "At http://localhost:3000,
            verify the login form rejects a wrong password with a visible error
            and logs no console errors".
        working_dir: Absolute path to the target project root (run artifacts are
            written under its .coding_agent/runs/ directory).
    """
    try:
        envelope = await _run_agent("verify", prompt, working_dir, ctx=ctx)
    except instance_lock.InstanceBusy as exc:
        return str(exc)
    except RuntimeError as exc:
        return json.dumps({"status": "error", "error": str(exc)}, indent=2)

    return _format_verify_result(envelope)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(transport="stdio")
