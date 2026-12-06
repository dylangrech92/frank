from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from pathlib import Path

from mcp.server.fastmcp import FastMCP, Context

from runtime.watchdog import run_until_idle

AGENT_DIR = Path(__file__).resolve().parent
MAIN_PY = AGENT_DIR / "main.py"

IDLE_TIMEOUT_S = 1800

_STDERR_TAIL_LINES = 20

_HEARTBEAT_INTERVAL_S = 10


def _stderr_tail(stderr: str) -> str:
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
    stop = threading.Event()
    try:
        run = await asyncio.to_thread(
            run_until_idle,
            [sys.executable, str(MAIN_PY), "-p", "-", "--json", "--mode", mode],
            cwd=str(working_path),
            env=dict(os.environ),
            idle_timeout_s=IDLE_TIMEOUT_S,
            stdin_text=prompt.strip(),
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
    return envelope.get("error") or "(agent returned an error with no message)"


def _format_code_result(envelope: dict) -> str:
    return json.dumps({
        "status": envelope.get("status"),
        "error": envelope.get("error"),
        "answer": envelope.get("answer"),
        "files_changed": envelope.get("files_changed", []),
        "verified": envelope.get("verified"),
    }, indent=2)


def _format_qa_result(envelope: dict) -> str:
    return json.dumps({
        "status": envelope.get("status"),
        "error": envelope.get("error"),
        "answer": envelope.get("answer"),
        "verification_runs": envelope.get("verification_runs", []),
    }, indent=2)


def _format_verify_result(envelope: dict) -> str:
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
    return json.dumps({
        "status": envelope.get("status"),
        "error": envelope.get("error"),
        "answer": envelope.get("answer"),
        "files_changed": envelope.get("files_changed", []),
        "duration_s": envelope.get("duration_s"),
    }, indent=2)


app = FastMCP("coding-agent")


RESEARCH_DESCRIPTION = """Investigate a codebase in read-only mode using LSP code intelligence,
regex search, file reading, and read-only shell commands such as git
history.  Returns findings as natural language.

Use for: understanding code structure, finding symbol usages, tracing call
chains, locating implementations, answering questions about the codebase.
Cannot modify files.

Args:
    prompt: Natural-language research direction, e.g. "Find all subclasses
        of BaseRepository and show how they override save()".
    working_dir: Absolute path to the target project root."""

CODE_DESCRIPTION = """Make precise code changes in a project with file-editing tools, LSP
diagnostics, and a shell.  Returns JSON with files-changed, verification
status, and a summary of what was done.

Never use this tool for testing: running test suites, reproducing bugs and
verifying behaviour belong to the 'qa' tool.

Use for: implementing features, fixing bugs, refactoring.

Args:
    prompt: Natural-language coding direction, e.g. "Merge UserRepository
        and AccountRepository into a single Repository class following SRP".
    working_dir: Absolute path to the target project root."""

QA_DESCRIPTION = """Run tests and verify code correctness in a project.  Returns JSON with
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
    working_dir: Absolute path to the target project root."""

PERFORMANCE_DEBUG_DESCRIPTION = """Profile a project's runtime performance and report where improvements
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
    working_dir: Absolute path to the target project root."""

VERIFY_DESCRIPTION = """Drive a real browser (Playwright) to verify that a RUNNING system behaves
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
        written under its .coding_agent/runs/ directory)."""


@app.tool(description=RESEARCH_DESCRIPTION)
async def research(prompt: str, working_dir: str, ctx: Context) -> str:
    try:
        envelope = await _run_agent("research", prompt, working_dir, ctx=ctx)
    except RuntimeError as exc:
        return f"Error: {exc}"

    if envelope.get("status") != "ok":
        return f"Agent error: {_envelope_error(envelope)}"

    return envelope.get("answer") or "(agent returned no answer)"


@app.tool(description=CODE_DESCRIPTION)
async def code(prompt: str, working_dir: str, ctx: Context) -> str:
    try:
        envelope = await _run_agent("code", prompt, working_dir, ctx=ctx)
    except RuntimeError as exc:
        return json.dumps({"status": "error", "error": str(exc)}, indent=2)

    return _format_code_result(envelope)


@app.tool(description=QA_DESCRIPTION)
async def qa(prompt: str, working_dir: str, ctx: Context) -> str:
    try:
        envelope = await _run_agent("qa", prompt, working_dir, ctx=ctx)
    except RuntimeError as exc:
        return json.dumps({"status": "error", "error": str(exc)}, indent=2)

    return _format_qa_result(envelope)


@app.tool(description=PERFORMANCE_DEBUG_DESCRIPTION)
async def performance_debug(prompt: str, working_dir: str, ctx: Context) -> str:
    try:
        envelope = await _run_agent("performance_debug", prompt, working_dir, ctx=ctx)
    except RuntimeError as exc:
        return json.dumps({"status": "error", "error": str(exc)}, indent=2)

    return _format_perf_result(envelope)


@app.tool(description=VERIFY_DESCRIPTION)
async def verify(prompt: str, working_dir: str, ctx: Context) -> str:
    try:
        envelope = await _run_agent("verify", prompt, working_dir, ctx=ctx)
    except RuntimeError as exc:
        return json.dumps({"status": "error", "error": str(exc)}, indent=2)

    return _format_verify_result(envelope)


if __name__ == "__main__":
    app.run(transport="stdio")
