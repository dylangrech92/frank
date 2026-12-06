from __future__ import annotations

import re
import shlex

from runtime.process import run_one_shot

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_TARGET = re.compile(r"^\s+(?:Running |Doc-tests )")
_RESULT = re.compile(r"^test (.+?) \.\.\. (ok|FAILED|ignored)(?:, (.*))?$")
_RUNNING = re.compile(r"^running (\d+) tests?$")
_RERUN = re.compile(r"^error: (?:test|doctest) failed, to rerun pass `(.+)`$")
_CRASH = re.compile(r"^\s+process didn't exit successfully: `[^`]*` \((.+)\)$")
_SECTION = re.compile(r"^---- (.+) stdout ----$")
_THREAD = re.compile(r"^thread '[^']*'(?: \(\d+\))? panicked at ")
_STATUS = {"ok": "passed", "FAILED": "failed", "ignored": "skipped"}


def _attach(block: list[dict], sections: dict[str, list[str]]) -> None:
    for entry in block:
        lines = sections.get(entry["name"])
        if not lines:
            continue
        kept = [
            _THREAD.sub("panicked at ", line)
            for line in lines
            if line.strip() and not line.startswith("note: run with `RUST_BACKTRACE")
        ]
        entry["message"] = "\n".join(kept)


def _parse(output: str) -> tuple[list[dict], int]:
    tests: list[dict] = []
    started = 0
    rerun = "test binary"
    block: list[dict] = []
    sections: dict[str, list[str]] = {}
    section: str | None = None
    for line in output.splitlines():
        if _TARGET.match(line):
            _attach(block, sections)
            block, sections, section = [], {}, None
            continue
        result = _RESULT.match(line)
        if result:
            entry = {
                "name": result.group(1).removesuffix(" - should panic"),
                "status": _STATUS[result.group(2)],
                "message": result.group(3) or "",
                "duration": 0.0,
            }
            tests.append(entry)
            block.append(entry)
            continue
        header = _SECTION.match(line)
        if header:
            section = header.group(1)
            sections[section] = []
            continue
        running = _RUNNING.match(line)
        if running:
            started += int(running.group(1))
            continue
        failed_target = _RERUN.match(line)
        if failed_target:
            rerun = failed_target.group(1)
            continue
        crash = _CRASH.match(line)
        if crash:
            tests.append({
                "name": rerun,
                "status": "error",
                "message": f"the test binary crashed ({crash.group(1)})",
                "duration": 0.0,
            })
            continue
        if line == "failures:":
            section = None
        elif section is not None:
            sections[section].append(line)
    _attach(block, sections)
    return tests, started


def run_cargo(
    target_dir: str,
    project_root: str,
    pattern: str | None = None,
    timeout: int = 120,
) -> dict:
    cmd = "cargo test --no-fail-fast"
    if pattern is not None:
        cmd += f" {shlex.quote(pattern)}"
    result = run_one_shot(f"{cmd} 2>&1", target_dir, timeout_seconds=timeout)
    output = _ANSI.sub("", str(result.get("stdout", "")) + str(result.get("stderr", "")))
    tail = output.strip()[-2000:]
    tests, started = _parse(output)
    summary = {
        "passed": sum(1 for t in tests if t["status"] == "passed"),
        "failed": sum(1 for t in tests if t["status"] == "failed"),
        "skipped": sum(1 for t in tests if t["status"] == "skipped"),
        "errors": sum(1 for t in tests if t["status"] == "error"),
        "total": len(tests),
    }
    results = summary["total"] - summary["errors"]
    exit_code = result.get("exit_code")
    note = ""
    if result.get("timed_out"):
        note = f"cargo test timed out after {timeout}s; last output:\n{tail[-1500:]}"
    elif not tests and exit_code != 0:
        note = f"cargo test exited {exit_code} before any test ran; last output:\n{tail[-1500:]}"
    elif results != started and summary["errors"]:
        note = f"{started - results} of {started} started tests reported no result because a test binary crashed"
    elif results != started or (exit_code != 0 and not summary["failed"] and not summary["errors"]):
        note = (
            f"cargo test exited {exit_code} with {results} results for {started} started tests; "
            f"last output:\n{tail[-1500:]}"
        )
    return dict(
        framework="cargo",
        degraded=bool(note),
        tests=tests,
        summary=summary,
        output_tail=tail,
        note=note,
    )
