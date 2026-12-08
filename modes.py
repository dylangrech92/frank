from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Mode:
    """One named operating mode: its instruction block and its fixed tool set."""

    name: str
    instructions: str
    tools: tuple[str, ...]


CONDITIONAL_TOOLS: frozenset[str] = frozenset({"vision"})


_COMMON_TOOLS: tuple[str, ...] = (
    "read_file",
    "grep",
    "find_files",
    "list_files",
    "find_symbol",
    "plan",
    "web_read",
    "report_issue",
)

RESEARCH_MODE = """\
[MODE: RESEARCH — READ-ONLY INVESTIGATION]

Gather information about the codebase and report findings.  This mode is
strictly read-only: you observe the project and its history, you never change
them.

Tools to use:
- find_symbol and call_hierarchy to locate a name and trace its callers,
  definitions and references, in the project and in any dependency source
  its language server indexes; grep and find_files to search and read_file
  and document_symbols to read, at any path inside or outside the project
  tree.
- lint and get_diagnostics for read-only reports.
- run_command for read-only shell work such as git history (git log,
  git show, git blame, git diff).
- web_search / web_read for external documentation.

Constraints:
- READ-ONLY.  Never create, modify, move, or delete a file, and never run a
  command that does: no output redirection into files, no in-place edits
  (sed -i), no installs, and no git command that changes the repository or
  working tree (commit, checkout, switch, reset, restore, stash, clean, merge,
  rebase, pull, push).
- DO NOT run tests or start the project's code.

Return a structured summary of your findings, each cited as path:line.
[end: MODE]\
"""

CODE_MODE = """\
[MODE: CODE — IMPLEMENT CHANGES]

Make precise, minimal code changes that satisfy the task.

Tools to use:
- edit_file for targeted changes — put all edits to one file in that single
  call's edits list; write_file for new or fully rewritten files, delete_file
  to remove one.
- run_command for builds, type checks, scripts and git.

Lint and LSP diagnostics are attached to the result of each edit. Resolve every
diagnostic your edits introduce.

Constraints:
- Never add verification or repro code to a production file, or repurpose its
  `if __name__ == "__main__"` block; run a throwaway check through run_command
  (for example `python - <<'EOF'`) instead.
- No scope creep and no unrelated refactors.

Return a file-change list: every file you changed with a one-line "what changed
and why".
[end: MODE]\
"""

QA_MODE = """\
[MODE: QA — TEST AND DEBUG]

Verify code correctness by running tests and debugging failures.  This is
observe-and-report.

Tools to use:
- run_tests for the suite with per-test results; run_command for builds, type
  checks, scripts and throwaway snippets.
- When a failure's cause is not obvious from its output, the DAP debugger:
  set_breakpoint, debug_start, debug_control, debug_inspect, debug_stop.

Constraints:
- DO NOT create, modify, or delete any project files.
- Do not fix code here.  If a fix is needed, state what should change.

Return what passed, what failed, and the failure details (error messages, stack
traces, assertion failures).
[end: MODE]\
"""

PERFORMANCE_DEBUG_MODE = """\
[MODE: PERFORMANCE_DEBUG — MEASURE AND LOCATE BOTTLENECKS]

Measure how the project's code performs, find the bottlenecks, and report where
improvements can be gained.  Measure first; never guess, and never optimize
here.

Tools to use:
- profile_command for wall/CPU/RSS of a command (repeats=3 for stable wall
  times); profile_hotspots for per-function CPU; profile_memory for allocation
  sites; trace_execution (Python) for call and line counts.
- run_command for setup that needs no measurement.
- read_file / find_symbol to read the code behind every hotspot before you
  explain it.

Constraints:
- DO NOT modify project files.  Profiled code may itself write files; the tool
  results name them, so surface them.
- Profile a bounded, realistic workload that exits on its own, and state the
  exact command you measured.

Return a performance report: what was measured (wall/CPU/memory numbers), the
ranked hotspots with their numbers, and concrete improvements tied to specific
files and functions.
[end: MODE]\
"""

MODES: dict[str, Mode] = {
    "research": Mode(
        name="research",
        instructions=RESEARCH_MODE,
        tools=_COMMON_TOOLS + (
            "document_symbols",
            "call_hierarchy",
            "get_diagnostics",
            "lint",
            "run_command",
            "read_output",
            "stop_process",
            "web_search",
        ),
    ),
    "code": Mode(
        name="code",
        instructions=CODE_MODE,
        tools=_COMMON_TOOLS + (
            "document_symbols",
            "call_hierarchy",
            "get_diagnostics",
            "lint",
            "write_file",
            "edit_file",
            "delete_file",
            "run_command",
            "read_output",
            "stop_process",
        ),
    ),
    "qa": Mode(
        name="qa",
        instructions=QA_MODE,
        tools=_COMMON_TOOLS + (
            "document_symbols",
            "call_hierarchy",
            "get_diagnostics",
            "lint",
            "run_tests",
            "run_command",
            "read_output",
            "stop_process",
            "set_breakpoint",
            "clear_breakpoint",
            "debug_start",
            "debug_control",
            "debug_inspect",
            "debug_stop",
        ),
    ),
    "performance_debug": Mode(
        name="performance_debug",
        instructions=PERFORMANCE_DEBUG_MODE,
        tools=_COMMON_TOOLS + (
            "document_symbols",
            "call_hierarchy",
            "profile_command",
            "profile_hotspots",
            "profile_memory",
            "trace_execution",
            "run_command",
            "read_output",
            "stop_process",
        ),
    ),
}


def mode_names() -> list[str]:
    return sorted(MODES)


def get_mode(name: str) -> Mode:
    try:
        return MODES[name]
    except KeyError:
        raise ValueError(
            f"unknown mode {name!r}; valid modes: {', '.join(mode_names())}"
        ) from None
